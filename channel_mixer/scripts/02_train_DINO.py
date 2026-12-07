"""
02_train_DINO.py - Train DINO self-supervised model

This script trains DINO (self-Distillation with NO labels) on microscopy images.
Supports multi-GPU/multi-node training and optional Channel Mixer tokenizer.

Usage (paths=<name> selects your paths config, see conf/paths/example.yaml):
    # Standard tokenizer
    python 02_train_DINO.py paths=mycluster data=pbmc

    # With Channel Mixer tokenizer
    python 02_train_DINO.py paths=mycluster model=channel_mixer data=pbmc

    # Override config values via CLI
    python 02_train_DINO.py paths=mycluster data=pbmc model.lr=0.0005 training.epochs=200 \\
        training.devices=4

    # The paper's BSCCM recipe (reproduce/dino.sh submits it)
    python 02_train_DINO.py paths=mycluster experiment=repro/dino paths.repro_run_dir=/path/to/output
"""

import os
import json
from functools import partial
from types import SimpleNamespace

import torch
import hydra
from omegaconf import DictConfig, OmegaConf
from torchvision import datasets, transforms
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning import Trainer, seed_everything

from channel_mixer.datasets import (
    CellDatamodule,
    MultiDatasetDatamodule,
)
from channel_mixer.models import DINO
from channel_mixer.models import model_utils
from channel_mixer.models import tokenizer_utils
from channel_mixer.datasets.transforms import collate_fn
from channel_mixer.config_utils import flatten_config

torch.set_float32_matmul_precision("medium")


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main DINO training function."""
    # Convert the hierarchical config to the flat namespace the code reads
    config = flatten_config(cfg)

    # Print resolved config
    if getattr(config, "verbose", True):
        print("=" * 60)
        print("Resolved Configuration:")
        print("=" * 60)
        print(OmegaConf.to_yaml(cfg))
        print("=" * 60)

    # Seed everything for reproducibility
    seed_everything(getattr(config, "seed", 42), workers=True)

    # Handle checkpoint auto-loading
    checkpoint_path = getattr(config, "checkpoint_path", None)
    output_path = getattr(config, "output_path", ".")
    if checkpoint_path == "auto":
        checkpoint_dir = os.path.join(output_path, "checkpoints")
        best_model_path = os.path.join(checkpoint_dir, "last.ckpt")
        if os.path.exists(best_model_path):
            checkpoint_path = best_model_path
            print(f"Auto checkpoint loading enabled. Using {best_model_path}")
        else:
            checkpoint_path = None
    elif checkpoint_path == "none":
        checkpoint_path = None

    # Check if multi-dataset mode is enabled
    dataset_config_path = getattr(config, "dataset_config", None)
    train_loader_prefetch_factor = getattr(config, "train_loader_prefetch_factor", 4)

    # When an external probe split file is provided, the probe uses its own
    # separate datamodule — the SSL datamodule must NOT include labels (otherwise
    # BsccmDataset filters to labeled-only samples, breaking the unlabeled SSL set).
    run_probe = getattr(config, "run_probe", False)
    probe_split_file = getattr(config, "probe_split_file", None)
    ssl_include_labels = run_probe and not probe_split_file
    augmentation_mode = getattr(config, "augmentation_mode", "full")
    augmentation_type = getattr(config, "augmentation_type", "cell")

    if dataset_config_path:
        # Load dataset configuration from JSON
        with open(dataset_config_path, "r") as f:
            dataset_paths = json.load(f)

        print(f"Multi-dataset mode enabled with datasets: {list(dataset_paths.keys())}")

        # Parse dataset-specific cache paths if provided
        dataset_cache_paths = getattr(config, "dataset_cache_paths", None)
        if isinstance(dataset_cache_paths, str):
            dataset_cache_paths = json.loads(dataset_cache_paths)

        datamodule = MultiDatasetDatamodule(
            dataset_paths=dataset_paths,
            config=config,
            batch_size=getattr(config, "batch_size_per_gpu", 32),
            num_workers=getattr(config, "num_workers", 12),
            max_channels=getattr(config, "max_channels", None),
            augmentation_mode=augmentation_mode,
            augmentation_type=augmentation_type,
            pretrain=True,
            fraction_for_mean_std=getattr(config, "fraction_for_mean_std", 0.1),
            device=("cuda" if torch.cuda.is_available() else "cpu"),
            verbose=True,
            cache_path=getattr(config, "cache_path", None),
            dataset_cache_paths=dataset_cache_paths,
            include_labels=ssl_include_labels,
            train_loader_prefetch_factor=train_loader_prefetch_factor,
            channel_embed_sharing=getattr(config, "channel_embed_sharing", "separate"),
            chammi_split="train",
            split_proportions=[0.9, 0.1, 0],
        )
    else:
        # Single dataset mode
        image_path = getattr(config, "image_path", None)
        if not image_path:
            raise ValueError("data.image_path is required")

        datamodule_kwargs = dict(
            image_path=image_path,
            cache_path=getattr(config, "cache_path", None),
            pretrain=True,
            augmentation_mode=augmentation_mode,
            augmentation_type=augmentation_type,
            batch_size=getattr(config, "batch_size_per_gpu", 32),
            num_workers=getattr(config, "num_workers", 12),
            fraction_for_mean_std=getattr(config, "fraction_for_mean_std", 0.1),
            include_labels=ssl_include_labels,
            device=("cuda" if torch.cuda.is_available() else "cpu"),
            verbose=True,
            config=config,
            train_loader_prefetch_factor=train_loader_prefetch_factor,
        )

        if "chammi" in image_path.lower() and not any(
            dataset in image_path for dataset in ["HPA", "CP", "Allen"]
        ):
            # Build dataset_paths for CHAMMI
            dataset_subset = getattr(config, "dataset_subset", None)
            if dataset_subset:
                dataset_paths = {
                    f"chammi_{ds.lower()}": image_path for ds in dataset_subset
                }
            else:
                dataset_paths = {"chammi_mix": image_path}

            datamodule = MultiDatasetDatamodule(
                dataset_paths=dataset_paths,
                config=config,
                batch_size=getattr(config, "batch_size_per_gpu", 32),
                num_workers=getattr(config, "num_workers", 12),
                max_channels=getattr(config, "max_channels", None),
                augmentation_mode=augmentation_mode,
                augmentation_type=augmentation_type,
                pretrain=True,
                fraction_for_mean_std=getattr(config, "fraction_for_mean_std", 0.1),
                device=("cuda" if torch.cuda.is_available() else "cpu"),
                verbose=True,
                cache_path=getattr(config, "cache_path", None),
                include_labels=ssl_include_labels,
                train_loader_prefetch_factor=train_loader_prefetch_factor,
                chammi_split="train",
                split_proportions=[0.9, 0.1, 0],
                channel_embed_sharing=getattr(
                    config, "channel_embed_sharing", "shared"
                ),
            )
        else:
            datamodule = CellDatamodule(**datamodule_kwargs)

    # Handle selected channels
    selected_channels = getattr(config, "selected_channels", None)
    if selected_channels is not None:
        config.selected_channels = [int(ch) for ch in selected_channels]
        print("Selected channels:", config.selected_channels)

    # Adapt tokenizer kwargs if pretrained tokenizer is provided
    tokenizer_utils.adapt_tokenizer_kwargs_if_needed(
        config,
        config,
        overwrite_channel_embed_mode=getattr(
            config, "overwrite_channel_embed_mode", None
        ),
    )

    # Get tokenizer kwargs
    tokenizer_kwargs = getattr(config, "tokenizer_kwargs", {})
    if isinstance(tokenizer_kwargs, DictConfig):
        tokenizer_kwargs = OmegaConf.to_container(tokenizer_kwargs, resolve=True)

    # ── Config validation (fail fast & loud) ──────────────────────────────
    print("\n" + "=" * 70)
    print("DINO TRAINING CONFIG VALIDATION")
    print("=" * 70)
    print(f"  tokenizer_type      : {getattr(config, 'tokenizer_type', 'standard')}")
    print(f"  tokenizer_kwargs    : {tokenizer_kwargs}")
    print(f"  epochs              : {getattr(config, 'epochs', '???')}")
    print(
        f"  batch_size_per_gpu  : {getattr(config, 'batch_size_per_gpu', getattr(config, 'batch_size', '???'))}"
    )
    print(f"  devices             : {getattr(config, 'devices', 1)}")
    print(f"  num_nodes           : {getattr(config, 'num_nodes', 1)}")
    print(f"  lr                  : {getattr(config, 'lr', '???')}")
    print(f"  warmup_epochs       : {getattr(config, 'warmup_epochs', '???')}")
    print(f"  weight_decay_end    : {getattr(config, 'weight_decay_end', '???')}")
    print(f"  do_ibot             : {getattr(config, 'do_ibot', False)}")
    print(f"  do_koleo            : {getattr(config, 'do_koleo', False)}")
    print(
        f"  use_tokenizer_reconstruction_loss: "
        f"{getattr(config, 'use_tokenizer_reconstruction_loss', False)}"
    )
    if getattr(config, "use_tokenizer_reconstruction_loss", False):
        print(
            f"  tokenizer_reconstruction_loss_weight: "
            f"{getattr(config, 'tokenizer_reconstruction_loss_weight', 0.3)}"
        )
    print(f"  local_crops_number  : {getattr(config, 'local_crops_number', 8)}")
    print(f"  augmentation mode   : {getattr(config, 'augmentation_mode', 'full')}")
    print(f"  augmentation type   : {getattr(config, 'augmentation_type', 'cell')}")
    print(f"  use_ada_norm        : {tokenizer_kwargs.get('use_ada_norm', False)}")
    print(
        f"  adaln_init_gate_bias: {tokenizer_kwargs.get('adaln_init_gate_bias', 1.0)}"
    )
    print(
        f"  adaln_init_from_ln  : {tokenizer_kwargs.get('adaln_init_from_pretrained_ln', False)}"
    )
    print(
        f"  pretrained_ckpt     : {getattr(config, 'pretrained_tokenizer_ckpt', None)}"
    )
    print(
        f"  freeze_tokenizer    : {getattr(config, 'freeze_pretrained_tokenizer', False)}"
    )
    print(f"  tokenizer_lr_factor : {getattr(config, 'tokenizer_lr_factor', None)}")
    print(f"  run_probe           : {getattr(config, 'run_probe', False)}")
    print(f"  checkpoint_path     : {checkpoint_path}")

    # Validate masking config for channel_mixer tokenizer
    if getattr(config, "tokenizer_type", "standard") == "channel_mixer":
        masking_cfg = tokenizer_kwargs.get("masking")
        if masking_cfg is None:
            print("\n  WARNING: masking=null — no channel dropout/masking active!")
        elif isinstance(masking_cfg, dict) and "_target_" in masking_cfg:
            print(f"\n  masking strategy    : {masking_cfg['_target_']}")
            for k, v in masking_cfg.items():
                if k != "_target_":
                    print(f"    {k:20s}: {v}")
        mlp_ratio = tokenizer_kwargs.get("mlp_ratio")
        if mlp_ratio is None:
            raise ValueError(
                "tokenizer_kwargs.mlp_ratio is missing! "
                "This likely means the pretrained config was not loaded correctly. "
                "Check pretrained_tokenizer_config path."
            )
    print("=" * 70 + "\n")
    # ── End config validation ─────────────────────────────────────────────

    # Create model
    model = DINO(
        datamodule,
        config=config,
        pretrain=True,
        tokenizer_kwargs=tokenizer_kwargs,
    )

    # ── Runtime tokenizer verification ────────────────────────────────────
    tokenizer_type = getattr(config, "tokenizer_type", "standard")
    patch_embed = model.student.backbone.patch_embed
    patch_embed_class = type(patch_embed).__name__

    expected_classes = {
        "standard": "PatchEmbed",
        "channel_mixer": "ChannelMixingTokenizer",
        "rolled_out": "RolledOutTokenizer",
    }
    expected = expected_classes.get(tokenizer_type)
    if expected and expected not in patch_embed_class:
        raise RuntimeError(
            f"Tokenizer mismatch: config says tokenizer_type={tokenizer_type} "
            f"but model has patch_embed={patch_embed_class} (expected {expected})"
        )
    print(f"Tokenizer verified: {patch_embed_class} (type={tokenizer_type})")

    # Verify no masking leaks into standard tokenizer
    if tokenizer_type == "standard":
        if (
            hasattr(patch_embed, "masking_strategy")
            and patch_embed.masking_strategy is not None
        ):
            raise RuntimeError(
                f"Standard tokenizer should not have masking, but found: "
                f"{patch_embed.masking_strategy}"
            )
        print("Standard tokenizer: no masking (correct)")
    elif tokenizer_type in ("channel_mixer", "rolled_out"):
        masking = getattr(patch_embed, "masking_strategy", None)
        print(f"Tokenizer masking strategy: {masking}")
    print()
    # ── End tokenizer verification ────────────────────────────────────────

    # Load pretrained tokenizer weights, if provided
    tokenizer_utils.maybe_load_channel_mixing_tokenizer_weights(
        model, config, config, verbose=True
    )

    # Initialize tokenizer reconstruction decoder from the same autoencoder ckpt.
    pretrained_tokenizer_ckpt = getattr(config, "pretrained_tokenizer_ckpt", None)
    if getattr(config, "use_tokenizer_reconstruction_loss", False):
        if pretrained_tokenizer_ckpt is None:
            raise ValueError(
                "training.use_tokenizer_reconstruction_loss=true requires "
                "training.pretrained_tokenizer_ckpt to initialize the decoder."
            )
        tokenizer_utils.load_pretrained_channel_mixer_decoder_weights(
            model,
            tokenizer_ckpt_path=pretrained_tokenizer_ckpt,
            verbose=True,
        )

    # For resume (checkpoint_path is not None), trainer.fit(ckpt_path=...)
    # handles full state restoration (model weights, optimizer, schedulers, epoch).

    # torch.compile: safe for single-dataset (fixed channel count) but breaks
    # with multi-dataset (variable channels cause dynamic symbolic shapes).
    if getattr(config, "compile", False) and torch.cuda.is_available():
        print("Compiling model with torch.compile (inductor)...")
        model = torch.compile(model, backend="inductor")
        print("Model compiled.")

    # Set up external probe dataloader if probe_split_file is configured
    # This is used when SSL data has no labels (exclude_labeled=True)
    probe_split_file = getattr(config, "probe_split_file", None)
    if probe_split_file and run_probe:
        print(f"\nSetting up external probe dataloader from: {probe_split_file}")
        probe_label_map_file = getattr(config, "probe_label_map_file", None)

        # Create a separate config for the probe datamodule that:
        # - Does NOT exclude labeled data (we WANT the labeled subset)
        # - Uses the supervised_split_file for proper train/val split

        probe_config = SimpleNamespace(
            **{k: getattr(config, k) for k in dir(config) if not k.startswith("_")}
        )
        probe_config.bsccm_exclude_labeled = False
        probe_config.supervised_split_file = probe_split_file
        probe_config.label_map_file = probe_label_map_file
        probe_config.local_crops_number = 0  # supervised mode, no local crops

        probe_cache = os.path.join(output_path, "probe_cache")
        probe_dm = CellDatamodule(
            image_path=getattr(config, "image_path", None),
            cache_path=probe_cache,
            pretrain=False,
            batch_size=getattr(config, "batch_size_per_gpu", 32),
            include_labels=True,
            device=("cuda" if torch.cuda.is_available() else "cpu"),
            verbose=True,
            config=probe_config,
        )

        probe_train_dl = torch.utils.data.DataLoader(
            probe_dm.train_dataset,
            batch_size=getattr(config, "batch_size_per_gpu", 32),
            shuffle=False,
            drop_last=False,
            num_workers=4,
            collate_fn=partial(
                collate_fn,
                device=("cuda" if torch.cuda.is_available() else "cpu"),
            ),
        )
        probe_val_dl = torch.utils.data.DataLoader(
            probe_dm.val_dataset,
            batch_size=getattr(config, "batch_size_per_gpu", 32),
            shuffle=False,
            drop_last=False,
            num_workers=4,
            collate_fn=partial(
                collate_fn,
                device=("cuda" if torch.cuda.is_available() else "cpu"),
            ),
        )
        model.set_probe_dataloader(probe_train_dl, probe_val_dl)
        print(
            f"  Probe train: {len(probe_dm.train_dataset)} samples, "
            f"val: {len(probe_dm.val_dataset)} samples"
        )

    # Set up loggers
    wandb_tags = getattr(config, "wandb_tags", None)
    run_tags = None
    if wandb_tags:
        if isinstance(wandb_tags, (list, tuple)):
            run_tags = [str(tag).strip() for tag in wandb_tags if str(tag).strip()]
        else:
            run_tags = [tag.strip() for tag in wandb_tags.split(",") if tag.strip()]

    wandb_entity = getattr(config, "wandb_entity", None)
    wandb_logger = (
        model_utils.setup_wandb_logger(config, config, run_tags=run_tags)
        if wandb_entity
        else None
    )

    # Set up callbacks
    callbacks = []
    if getattr(config, "run_probe", False):
        # best_model.ckpt by the probe metric. Without run_probe no such metric is logged
        # and only last.ckpt is saved.
        callbacks.append(
            ModelCheckpoint(
                dirpath=os.path.join(output_path, "checkpoints"),
                filename="best_model",
                monitor="val_probe/combined/f1_macro",
                mode="max",
                save_top_k=getattr(config, "save_top_k", 1),
                save_last=False,
                every_n_epochs=1,
            )
        )

    # Checkpoint callback that saves last.ckpt unconditionally every epoch.
    # monitor=None + save_top_k=1 calls _save_none_monitor_checkpoint (no improvement
    # check), working around the Lightning 2.6 regression where save_last=True only
    # writes last.ckpt when the top-k checkpoint also improved.
    last_ckpt_callback = ModelCheckpoint(
        dirpath=os.path.join(output_path, "checkpoints"),
        filename="last",
        monitor=None,
        save_top_k=1,
        save_last=False,
        every_n_epochs=1,
    )

    callbacks.append(last_ckpt_callback)

    # Create trainer
    dino_trainer = Trainer(
        devices=getattr(config, "devices", 1),
        num_nodes=getattr(config, "num_nodes", 1),
        max_epochs=getattr(config, "epochs", 100),
        callbacks=callbacks,
        logger=wandb_logger,
        min_epochs=1,
        precision=getattr(config, "precision", "bf16-mixed"),
        accelerator=getattr(config, "accelerator", "auto"),
        reload_dataloaders_every_n_epochs=0,
        strategy="ddp_find_unused_parameters_false",
        sync_batchnorm=True,
        limit_train_batches=getattr(config, "limit_train_batches", None),
        limit_val_batches=getattr(config, "limit_val_batches", None),
    )

    # Train model
    dino_trainer.fit(
        model=model,
        datamodule=datamodule,
        ckpt_path=checkpoint_path,
    )


if __name__ == "__main__":
    main()
