"""
01_pretrain_channel_mixer.py - Pretrain Channel Mixing AutoEncoder

This script trains the Channel Mixing AutoEncoder for learning channel-agnostic
representations from multi-channel microscopy images.

Usage (paths=<name> selects your paths config, see conf/paths/example.yaml):
    # Pretrain on one dataset
    python 01_pretrain_channel_mixer.py paths=mycluster model=channel_mixer training=pretrain \\
        data=pbmc

    # Override any config value
    python 01_pretrain_channel_mixer.py paths=mycluster model=channel_mixer training=pretrain \\
        data=pbmc model.lr=0.0005 training.epochs=50

    # The paper's pretraining recipes (reproduce/pretrain.sh submits them)
    python 01_pretrain_channel_mixer.py paths=mycluster experiment=repro/pretrain/so2sat_e3d1 \\
        paths.repro_run_dir=/path/to/output
"""

import os
from types import SimpleNamespace
import uuid
import json

import torch
import hydra
from omegaconf import DictConfig, OmegaConf
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning import Trainer, seed_everything

from channel_mixer.datasets import (
    CellDatamodule,
    MultiDatasetDatamodule,
)
from channel_mixer.models import ChannelMixingAutoEncoder
from channel_mixer.models import model_utils
from channel_mixer.config_utils import flatten_config

torch.set_float32_matmul_precision("medium")


def generate_run_name(config):
    """
    Generate a short, readable, and unique run name for wandb.

    Example: TD3-M4-DD1-NH6-DMR4-lr0.0025-1a2b3c4d
    """
    tk = getattr(config, "tokenizer_kwargs", {})
    if isinstance(tk, DictConfig):
        tk = OmegaConf.to_container(tk, resolve=True)
    elif not isinstance(tk, dict):
        tk = {}
    shortkey = lambda key, default="": tk.get(key, default)

    parts = [
        f"TD{shortkey('tokenizer_depth')}",
        f"M{shortkey('mlp_ratio')}",
        f"DD{shortkey('decoder_depth')}",
        f"NH{shortkey('decoder_num_heads')}",
        f"DMR{shortkey('decoder_mlp_ratio')}",
        f"lr{config.lr:g}",
    ]
    rand_uid = str(uuid.uuid4())[:8]
    return "-".join(str(p) for p in parts) + f"-{rand_uid}"


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main training function."""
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
    # Read from training section directly to avoid extraction.checkpoint_path clobbering
    checkpoint_path = (
        cfg.training.get("checkpoint_path", None)
        if "training" in cfg
        else getattr(config, "checkpoint_path", None)
    )
    output_path = getattr(config, "output_path", ".")
    if checkpoint_path == "auto":
        checkpoint_dir = os.path.join(output_path, "checkpoints")
        best_model_path = os.path.join(checkpoint_dir, "last.ckpt")
        if os.path.exists(best_model_path):
            checkpoint_path = best_model_path
            print(f"Auto checkpoint loading enabled. Using {best_model_path}")
        else:
            checkpoint_path = None

    # Multi-dataset mode: {dataset name: data dir} from data.dataset_paths or a JSON (data.dataset_config)
    dataset_paths = getattr(config, "dataset_paths", None)
    dataset_config_path = getattr(config, "dataset_config", None)
    if dataset_paths and dataset_config_path:
        raise ValueError("Set data.dataset_paths or data.dataset_config, not both")
    if dataset_config_path:
        with open(dataset_config_path, "r") as f:
            dataset_paths = json.load(f)

    if dataset_paths:
        if getattr(config, "verbose", True):
            print(
                f"Multi-dataset mode enabled with datasets: {list(dataset_paths.keys())}"
            )

        # Get per-dataset cache paths from config (if available)
        ds_cache_paths = getattr(config, "dataset_cache_paths", None)
        if isinstance(ds_cache_paths, SimpleNamespace):
            ds_cache_paths = vars(ds_cache_paths)

        datamodule = MultiDatasetDatamodule(
            dataset_paths=dataset_paths,
            config=config,
            batch_size=getattr(config, "batch_size_per_gpu", 32),
            num_workers=getattr(config, "num_workers", 12),
            max_channels=getattr(config, "max_channels", None),
            augmentation_mode=getattr(config, "augmentation_mode", "full"),
            augmentation_modes=getattr(config, "augmentation_modes", None),
            pretrain=True,
            fraction_for_mean_std=getattr(config, "fraction_for_mean_std", 0.1),
            device=("cuda" if torch.cuda.is_available() else "cpu"),
            verbose=getattr(config, "verbose", True),
            cache_path=getattr(
                config, "multi_dataset_cache_path", getattr(config, "cache_path", None)
            ),
            dataset_cache_paths=ds_cache_paths,
            include_labels=getattr(config, "run_probe", False),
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
            augmentation_mode=getattr(config, "augmentation_mode", "full"),
            batch_size=getattr(config, "batch_size_per_gpu", 32),
            num_workers=getattr(config, "num_workers", 12),
            fraction_for_mean_std=getattr(config, "fraction_for_mean_std", 0.1),
            include_labels=getattr(config, "run_probe", False),
            device=("cuda" if torch.cuda.is_available() else "cpu"),
            verbose=getattr(config, "verbose", True),
            config=config,
        )

        if "chammi" in image_path.lower() and not any(
            dataset in image_path for dataset in ["HPA", "CP", "Allen"]
        ):
            # Build dataset_paths for CHAMMI mix
            dataset_subset = getattr(config, "dataset_subset", None)
            if dataset_subset:
                # Use specific CHAMMI datasets
                dataset_paths = {
                    f"chammi_{ds.lower()}": image_path for ds in dataset_subset
                }
            else:
                # Use all CHAMMI datasets (chammi_mix)
                dataset_paths = {"chammi_mix": image_path}

            datamodule = MultiDatasetDatamodule(
                dataset_paths=dataset_paths,
                config=config,
                batch_size=getattr(config, "batch_size_per_gpu", 32),
                num_workers=getattr(config, "num_workers", 12),
                max_channels=getattr(config, "max_channels", None),
                augmentation_mode=getattr(config, "augmentation_mode", "full"),
                augmentation_modes=getattr(config, "augmentation_modes", None),
                pretrain=True,
                fraction_for_mean_std=getattr(config, "fraction_for_mean_std", 0.1),
                device=("cuda" if torch.cuda.is_available() else "cpu"),
                verbose=getattr(config, "verbose", True),
                cache_path=getattr(config, "cache_path", None),
                include_labels=getattr(config, "run_probe", False),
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

    # Create model. Pass img_size and patch_size explicitly so config overrides are
    # never silently ignored (the constructor cross-checks against config.image_size /
    # config.patch_size and raises if they disagree).
    channel_mixer_model = ChannelMixingAutoEncoder(
        datamodule,
        config=config,
        pretrain=True,
        img_size=getattr(config, "image_size", 224),
        patch_size=getattr(config, "patch_size", 16),
    )

    if getattr(config, "verbose", True):
        print("ChannelMixingAutoEncoder named parameters:")
        for name, param in channel_mixer_model.named_parameters():
            print(f"  {name}: {tuple(param.shape)} requires_grad={param.requires_grad}")

    # Load checkpoint if provided
    if checkpoint_path is not None:
        print(f"Loading checkpoint from {checkpoint_path}")
        channel_mixer_model = ChannelMixingAutoEncoder.load_from_checkpoint(
            checkpoint_path,
            pretrain=True,
            datamodule=datamodule,
            config=config,
        )
        channel_mixer_model.datamodule = datamodule

    # Set up loggers
    run_name = generate_run_name(config)
    wandb_tags = getattr(config, "wandb_tags", None)
    run_tags = None
    if wandb_tags:
        run_tags = [tag.strip() for tag in wandb_tags.split(",") if tag.strip()]

    wandb_entity = getattr(config, "wandb_entity", None)
    wandb_logger = (
        model_utils.setup_wandb_logger(
            config, config, run_name=run_name, run_tags=run_tags
        )
        if wandb_entity
        else None
    )

    # Set up callbacks
    run_probe = getattr(config, "run_probe", False)
    monitor_metric = "val_total_loss"
    monitor_mode = "min"

    print(f"Monitoring: {monitor_metric} (mode={monitor_mode})")

    callbacks = [
        EarlyStopping(
            monitor=monitor_metric,
            patience=getattr(config, "patience", 20),
            mode=monitor_mode,
            verbose=True,
        ),
        ModelCheckpoint(
            monitor=monitor_metric,
            dirpath=os.path.join(output_path, "checkpoints"),
            filename="best_model",
            save_top_k=getattr(config, "save_top_k", 1),
            save_last=getattr(config, "save_last", True),
            every_n_epochs=1,
            mode=monitor_mode,
        ),
    ]

    # Create trainer
    cm_trainer = Trainer(
        devices=getattr(config, "devices", 1),
        num_nodes=getattr(config, "num_nodes", 1),
        # stop_after_epochs ends the run early; the LR/WD schedules still span `epochs`.
        max_epochs=getattr(config, "stop_after_epochs", None)
        or getattr(config, "epochs", 100),
        callbacks=callbacks,
        logger=wandb_logger,
        min_epochs=1,
        precision=getattr(config, "precision", "bf16-mixed"),
        accelerator=getattr(config, "accelerator", "auto"),
        reload_dataloaders_every_n_epochs=1,
        strategy="ddp_find_unused_parameters_false",
        sync_batchnorm=True,
        limit_train_batches=getattr(config, "limit_train_batches", None),
    )

    # Train model
    cm_trainer.fit(
        model=channel_mixer_model,
        datamodule=datamodule,
        ckpt_path=checkpoint_path,
    )


if __name__ == "__main__":
    main()
