"""
05_train_supervised.py - Train supervised Vision Transformer models

This script trains a supervised ViT model for cell classification tasks,
with options for fine-tuning from pretrained DINO checkpoints.

Logs to Weights & Biases: run `wandb login` first, or set WANDB_MODE=offline or disabled.

Usage (paths=<name> selects your paths config, see conf/paths/example.yaml):
    # Train from scratch
    python 05_train_supervised.py paths=mycluster training=supervised data=pbmc \\
        training.num_classes=8 training.project_name=my-project \\
        paths.output_path=/path/to/output

    # Fine-tune from DINO checkpoint
    python 05_train_supervised.py paths=mycluster training=supervised data=pbmc \\
        training.num_classes=8 training.project_name=my-project \\
        training.pretrained_checkpoint_path=/path/to/dino.ckpt

    # With proxy loss (metric learning)
    python 05_train_supervised.py paths=mycluster training=supervised data=pbmc \\
        training.num_classes=8 training.project_name=my-project training.use_proxies=true

    # A paper recipe (reproduce/table4.sh submits them; see the README)
    python 05_train_supervised.py paths=mycluster experiment=repro/main repro/method=cm \\
        repro/dataset=pbmc paths.repro_run_dir=/path/to/output
"""

import json
import os
import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import wandb

# PyTorch 2.6+ requires explicit allowlisting of types for checkpoint loading
torch.serialization.add_safe_globals([SimpleNamespace])

import hydra
from lightning import Trainer, seed_everything
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from omegaconf import DictConfig, OmegaConf

from channel_mixer.config_utils import flatten_config
from channel_mixer.datasets import CellDatamodule, MultiDatasetDatamodule
from channel_mixer.evaluation import bootstrap_metrics, collect_predictions
from channel_mixer.models import SupervisedViT, model_utils, tokenizer_utils

torch.set_float32_matmul_precision("medium")


def _get_dict_from_obj(obj):
    """Convert an object to a dict, handling SimpleNamespace, dicts, and other objects."""
    if isinstance(obj, dict):
        return obj
    elif hasattr(obj, "__dict__"):
        return vars(obj)
    else:
        return dict(obj)


def _log_tokenizer_param_status(model):
    """Print a diagnostic summary of all tokenizer parameters after weight loading."""
    tokenizer = getattr(getattr(model, "backbone", None), "patch_embed", None)
    if tokenizer is None:
        print("WARNING: No backbone.patch_embed found, skipping parameter status log.")
        return

    pretrained_names = getattr(model, "_pretrained_tokenizer_param_names", set())

    print(f"\n{'='*80}")
    print("TOKENIZER PARAMETER STATUS (after weight loading + initialization)")
    print(f"{'='*80}")
    print(f"  {'Name':<50} {'Shape':<18} {'Grad':<7} {'Source':<11} {'L2 Norm'}")
    print(f"  {'-'*50} {'-'*18} {'-'*7} {'-'*11} {'-'*10}")

    total = trainable = frozen = pretrained_n = new_n = 0
    for name, param in tokenizer.named_parameters():
        source = "pretrained" if name in pretrained_names else "new"
        grad = "yes" if param.requires_grad else "FROZEN"
        norm = f"{param.data.norm().item():.4f}"
        shape = str(tuple(param.shape))
        print(f"  {name:<50} {shape:<18} {grad:<7} {source:<11} {norm}")
        n = param.numel()
        total += n
        if param.requires_grad:
            trainable += n
        else:
            frozen += n
        if source == "pretrained":
            pretrained_n += n
        else:
            new_n += n

    print(f"  {'-'*50} {'-'*18} {'-'*7} {'-'*11} {'-'*10}")
    print(f"  Total: {total:,} | Trainable: {trainable:,} | Frozen: {frozen:,}")
    print(f"  Pretrained: {pretrained_n:,} | Newly initialized: {new_n:,}")
    print(f"{'='*80}\n")


def _resolve_resume_checkpoint(cfg, output_path):
    """Determine the checkpoint path for resumption, if any.

    Returns the resolved checkpoint path (str) or None if not resuming.
    """
    resume_checkpoint_path = None
    if hasattr(cfg, "training") and hasattr(cfg.training, "checkpoint_path"):
        ckpt_val = cfg.training.checkpoint_path
        if ckpt_val is not None and str(ckpt_val) not in ("???", "null", "None", ""):
            resume_checkpoint_path = str(ckpt_val)

    if resume_checkpoint_path:
        if resume_checkpoint_path.lower() == "auto":
            last_ckpt = os.path.join(output_path, "checkpoints", "last.ckpt")
            if os.path.exists(last_ckpt):
                resume_checkpoint_path = last_ckpt
                print(
                    f"Auto-detected checkpoint for resuming: {resume_checkpoint_path}"
                )
            else:
                print(f"No last.ckpt found at {last_ckpt}, starting from scratch.")
                resume_checkpoint_path = None
        elif not os.path.exists(resume_checkpoint_path):
            raise FileNotFoundError(
                f"training.checkpoint_path not found: {resume_checkpoint_path}"
            )
        else:
            print(f"Resuming training from checkpoint: {resume_checkpoint_path}")

    return resume_checkpoint_path


def setup_wandb_logger(
    config, use_pretrained, has_pretrained_tokenizer, resume_checkpoint_path=None
):
    """
    Set up and return a WandbLogger instance.
    Creates comprehensive tags from config parameters.

    If resume_checkpoint_path is set, attempts to resume the previous WandB run
    by loading the saved run ID from {output_path}/wandb_run_id.txt.
    """
    # Base tags
    run_tags = [
        "channel_mixer",
        "supervised",
    ]

    # Add CLI tags if provided (merge with auto-generated tags)
    wandb_tags = getattr(config, "wandb_tags", None)
    if wandb_tags:
        if isinstance(wandb_tags, (list, tuple)):
            cli_tags = [str(tag).strip() for tag in wandb_tags if str(tag).strip()]
        else:
            cli_tags = [
                tag.strip() for tag in str(wandb_tags).split(",") if tag.strip()
            ]
        run_tags.extend(cli_tags)

    # Add CLI argument tags
    if use_pretrained:
        run_tags.append("pretrained-full")
        run_tags.append("layerwise-lr-decay")
        lr_decay_rate = getattr(config, "lr_decay_rate", None)
        if lr_decay_rate:
            run_tags.append(f"lr_decay:{lr_decay_rate}")
    elif has_pretrained_tokenizer:
        run_tags.append("pretrained-tokenizer")
        tokenizer_lr_factor = getattr(config, "tokenizer_lr_factor", None)
        if tokenizer_lr_factor is not None:
            run_tags.append("tokenizer-lr-factor")
            run_tags.append(f"tok_lr_factor:{tokenizer_lr_factor}")
    else:
        run_tags.append("from-scratch")

    # Add number of classes
    num_classes = getattr(config, "num_classes", None)
    if num_classes:
        run_tags.append(f"n_classes:{num_classes}")

    # Add reconstruction loss tags
    if getattr(config, "use_reconstruction_loss", False):
        run_tags.append("reconstruction-loss")
        supervised_loss_weight = getattr(config, "supervised_loss_weight", 1.0)
        if supervised_loss_weight != 1.0:
            run_tags.append(f"sup_weight:{supervised_loss_weight}")
        reconstruction_loss_weight = getattr(config, "reconstruction_loss_weight", 1.0)
        if reconstruction_loss_weight != 1.0:
            run_tags.append(f"rec_weight:{reconstruction_loss_weight}")

    # Add key config parameters as tags
    for param in ["arch", "tokenizer_type"]:
        if hasattr(config, param):
            value = getattr(config, param)
            if value is True:
                run_tags.append(param)
            elif value is not False and value is not None:
                run_tags.append(f"{param}:{value}")

    # Add tokenizer_kwargs parameters as tags (skip complex nested objects)
    if hasattr(config, "tokenizer_kwargs") and config.tokenizer_kwargs is not None:
        tokenizer_kwargs = _get_dict_from_obj(config.tokenizer_kwargs)
        for key, value in tokenizer_kwargs.items():
            # Skip complex nested objects (dicts) - they're too verbose for tags
            if isinstance(value, dict):
                # For masking, just add the strategy type
                if key == "masking" and "_target_" in value:
                    strategy_name = value["_target_"].split(".")[-1]
                    run_tags.append(f"masking:{strategy_name}")
                continue
            if value is True:
                run_tags.append(key)
            elif value and value not in [False, None, 0, ""]:
                run_tags.append(f"{key}:{value}")

    # Add selected channels count if applicable
    if hasattr(config, "selected_channels") and config.selected_channels is not None:
        run_tags.append(f"n_channels:{len(config.selected_channels)}")

    project_name = getattr(config, "project_name", None)
    if not project_name:
        raise ValueError("training.project_name is required")
    output_path = getattr(config, "output_path", ".")

    # Resume previous WandB run if checkpoint resumption is active
    wandb_resume_kwargs = {}
    run_id_file = os.path.join(output_path, "wandb_run_id.txt")
    if resume_checkpoint_path and os.path.exists(run_id_file):
        with open(run_id_file) as f:
            saved_run_id = f.read().strip()
        if saved_run_id:
            wandb_resume_kwargs = {"id": saved_run_id, "resume": "must"}
            print(f"Resuming WandB run: {saved_run_id}")

    wandb_logger = WandbLogger(
        project=project_name,
        save_dir=output_path,
        name=f"{config.arch}_ps{config.patch_size}_supervised",
        tags=run_tags,
        settings=wandb.Settings(init_timeout=120),
        **wandb_resume_kwargs,
    )

    # Save WandB run ID for future resumption (skip when WandB is disabled)
    run_id = getattr(wandb_logger.experiment, "id", None)
    if run_id and not callable(run_id):
        os.makedirs(output_path, exist_ok=True)
        with open(run_id_file, "w") as f:
            f.write(run_id)

    # Log full config to wandb (only on main process for DDP)
    if model_utils.is_main_process():
        config_obj = getattr(wandb_logger.experiment, "config", None)
        if (
            config_obj is not None
            and hasattr(config_obj, "update")
            and callable(config_obj.update)
        ):
            # Log model config (including tokenizer_kwargs)
            config_dict = _get_dict_from_obj(config)
            # Ensure tokenizer_kwargs is properly serialized as a dict
            if (
                "tokenizer_kwargs" in config_dict
                and config_dict["tokenizer_kwargs"] is not None
            ):
                config_dict["tokenizer_kwargs"] = _get_dict_from_obj(
                    config_dict["tokenizer_kwargs"]
                )
            config_obj.update(config_dict, allow_val_change=True)

    return wandb_logger


def _validate_supervised_resolution(cfg: DictConfig) -> None:
    """Enforce that data.image_size and model.image_size agree before flattening.

    flatten_config() merges the two sections into one namespace, where
    data.image_size replaces model.image_size. Without this check, e.g.
    "model.image_size=224 model.patch_size=16" with the so2sat default
    data.image_size=32 would run the model on 2x2 patches without any error.
    """
    if "model" not in cfg or "data" not in cfg:
        return
    model_img = (
        cfg.model.get("image_size")
        if hasattr(cfg.model, "get")
        else getattr(cfg.model, "image_size", None)
    )
    data_img = (
        cfg.data.get("image_size")
        if hasattr(cfg.data, "get")
        else getattr(cfg.data, "image_size", None)
    )
    if model_img is None or data_img is None:
        return  # one isn't set; trust whichever is.
    if int(model_img) != int(data_img):
        raise ValueError(
            "Supervised resolution mismatch: "
            f"model.image_size={model_img} != data.image_size={data_img}.\n"
            "Set both to the same value (e.g. model.image_size=32 "
            "data.image_size=32): the flattened config keeps only one of them, so "
            "the model would otherwise be built for a different resolution than "
            "the data it receives."
        )


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main training routine for supervised ViT models."""
    _validate_supervised_resolution(cfg)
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
    seed = getattr(config, "seed", 42)
    seed_everything(seed, workers=True)

    # Verify seed was applied correctly
    torch_seed = torch.initial_seed() % (2**32)  # torch seed can be large
    np_seed = np.random.get_state()[1][0]
    py_seed = random.getstate()[1][0]
    print(f"\n{'='*70}")
    print("SEED VERIFICATION")
    print(f"{'='*70}")
    print(f"  config.seed        : {seed}")
    print(f"  torch.initial_seed : {torch_seed}")
    print(f"  numpy seed state[0]: {np_seed}")
    print(f"  python random[0]   : {py_seed}")
    print(f"{'='*70}\n")

    # Get required parameters
    image_path = getattr(config, "image_path", None)
    if not image_path:
        raise ValueError("data.image_path is required")

    num_classes = getattr(config, "num_classes", None)
    if not num_classes:
        raise ValueError("training.num_classes is required")

    print(f"image-path: {image_path}")

    # Override config with tokenizer_kwargs if provided
    tokenizer_kwargs_override = getattr(config, "tokenizer_kwargs_override", None)
    if tokenizer_kwargs_override:
        if not hasattr(config, "tokenizer_kwargs"):
            config.tokenizer_kwargs = {}
        if isinstance(tokenizer_kwargs_override, str):
            tokenizer_kwargs_dict = json.loads(tokenizer_kwargs_override)
        else:
            tokenizer_kwargs_dict = _get_dict_from_obj(tokenizer_kwargs_override)

        if isinstance(config.tokenizer_kwargs, dict):
            for key, value in tokenizer_kwargs_dict.items():
                config.tokenizer_kwargs[key] = value
                print(f"Overriding config.tokenizer_kwargs['{key}'] = {value}")
        else:
            for key, value in tokenizer_kwargs_dict.items():
                setattr(config.tokenizer_kwargs, key, value)
                print(f"Overriding config.tokenizer_kwargs.{key} = {value}")

    # Create datamodule
    batch_size = getattr(config, "batch_size_per_gpu", 128)
    augmentation_mode = getattr(config, "augmentation_mode", "full")

    # Resolve split_proportions and splits_path from config
    split_proportions = getattr(config, "split_proportions", None)
    splits_path = getattr(config, "splits_path", None)

    datamodule_kwargs = dict(
        image_path=image_path,
        cache_path=getattr(config, "cache_path", None),
        pretrain=False,
        augmentation_mode=augmentation_mode,
        batch_size=batch_size,
        num_workers=getattr(config, "num_workers", 12),
        fraction_for_mean_std=getattr(config, "fraction_for_mean_std", 0.1),
        # Labels are required for supervised training. BSCCM selects its label set by
        # name (data.include_labels: three_classes | ten_classes); True is its ten classes.
        include_labels=getattr(config, "include_labels", None) or True,
        verbose=True,
        config=config,
    )
    if split_proportions is not None:
        datamodule_kwargs["split_proportions"] = split_proportions
    if splits_path is not None:
        datamodule_kwargs["splits_path"] = splits_path

    # Automatically choose CHAMMI datamodule if appropriate
    if "chammi" in image_path.lower() and not any(
        dataset in image_path for dataset in ["HPA", "CP", "Allen"]
    ):
        # Build dataset_paths for CHAMMI. The paper runs train on the merged set
        # (chammi_mix); data.dataset_subset of conf/data/chammi.yaml is not used here.
        dataset_subset = getattr(config, "selected_dataset_subset", None)
        if dataset_subset:
            dataset_paths = {
                f"chammi_{ds.lower()}": image_path for ds in dataset_subset
            }
        else:
            dataset_paths = {"chammi_mix": image_path}

        datamodule = MultiDatasetDatamodule(
            dataset_paths=dataset_paths,
            config=config,
            batch_size=batch_size,
            num_workers=getattr(config, "num_workers", 12),
            pretrain=False,
            augmentation_mode=augmentation_mode,
            fraction_for_mean_std=getattr(config, "fraction_for_mean_std", 0.1),
            device=("cuda" if torch.cuda.is_available() else "cpu"),
            verbose=True,
            cache_path=getattr(config, "cache_path", None),
            include_labels=True,  # Labels required for supervised training
            chammi_split="train",  # NOTE: CHAMMI authors provided their own train split
            split_proportions=getattr(config, "split_proportions", [0.9, 0.1, 0]),
            channel_embed_sharing=getattr(config, "channel_embed_sharing", "separate"),
        )
    else:
        datamodule = CellDatamodule(**datamodule_kwargs)

    # Validate num_classes matches actual data labels
    actual_num_classes = None
    if hasattr(datamodule, "label_mapper") and datamodule.label_mapper:
        actual_num_classes = len(datamodule.label_mapper)
    if actual_num_classes is not None and actual_num_classes != num_classes:
        raise ValueError(
            f"num_classes={num_classes} does not match actual number of classes "
            f"in training data ({actual_num_classes}). "
            f"Set training.num_classes={actual_num_classes}."
        )

    # ── Dataset split diagnostic ──────────────────────────────────────────
    print(f"\n{'='*70}")
    print("DATASET SPLIT SUMMARY")
    print(f"{'='*70}")
    cfg_split_props = getattr(config, "split_proportions", None)
    cfg_splits_path = getattr(config, "splits_path", None)
    print(f"  split_proportions (config) : {cfg_split_props}")
    print(f"  splits_path (config)       : {cfg_splits_path}")

    n_train = n_val = n_test = 0
    for split_name in ["train_dataset", "val_dataset", "test_dataset"]:
        ds = getattr(datamodule, split_name, None)
        if ds is None:
            n = 0
        else:
            n = len(ds) if hasattr(ds, "__len__") else 0
        print(f"  {split_name:25s}: {n} samples")
        if "train" in split_name:
            n_train = n
        elif "val" in split_name:
            n_val = n
        elif "test" in split_name:
            n_test = n

    n_total = n_train + n_val + n_test
    if n_total > 0:
        actual_ratios = [n_train / n_total, n_val / n_total, n_test / n_total]
        print(
            f"  actual split ratios        : [{actual_ratios[0]:.3f}, {actual_ratios[1]:.3f}, {actual_ratios[2]:.3f}]"
        )

    # Sanity check: if split_proportions=[1,0,0] was requested, verify no val/test
    if cfg_split_props is not None:
        expected_val_zero = len(cfg_split_props) < 2 or cfg_split_props[1] == 0
        if expected_val_zero and n_val > 0:
            raise RuntimeError(
                f"split_proportions={cfg_split_props} requests no validation set, "
                f"but val_dataset has {n_val} samples. This indicates the "
                f"split_proportions config was not applied to the datamodule. "
                f"Delete stale split caches and retry."
            )

    if hasattr(datamodule, "dataset_id_to_name"):
        print(f"  dataset_id_to_name         : {datamodule.dataset_id_to_name}")
    print(f"{'='*70}\n")
    # ── End dataset split diagnostic ──────────────────────────────────────

    # Determine if we're using pretrained weights
    pretrained_checkpoint_path = getattr(config, "pretrained_checkpoint_path", None)
    use_pretrained = (
        pretrained_checkpoint_path and str(pretrained_checkpoint_path).lower() != "none"
    )

    # Determine if we're using a pretrained tokenizer
    has_pretrained_tokenizer = (
        getattr(config, "pretrained_tokenizer_ckpt", None) is not None
    )

    # Arguments object that the tokenizer_utils functions expect
    class Args:
        pass

    args = Args()
    for attr in ["tokenizer_lr_factor", "freeze_tokenizer"]:
        setattr(args, attr, getattr(config, attr, None))

    # Adapt tokenizer kwargs if pretrained tokenizer is provided
    tokenizer_utils.adapt_tokenizer_kwargs_if_needed(
        config,
        args,
        overwrite_channel_embed_mode=getattr(
            config, "overwrite_channel_embed_mode", None
        ),
    )

    # Convert DictConfig to plain dict (may come from pretrained config YAML)
    tokenizer_kwargs = getattr(config, "tokenizer_kwargs", {})
    if isinstance(tokenizer_kwargs, DictConfig):
        config.tokenizer_kwargs = OmegaConf.to_container(tokenizer_kwargs, resolve=True)

    # Get tokenizer_lr_factor
    tokenizer_lr_factor = None
    if has_pretrained_tokenizer and not use_pretrained:
        tokenizer_lr_factor = getattr(config, "tokenizer_lr_factor", None)

    # Get training parameters
    lr_decay_rate = getattr(config, "lr_decay_rate", 0.65)
    use_proxies = getattr(config, "use_proxies", False)
    use_reconstruction_loss = getattr(config, "use_reconstruction_loss", False)
    use_tokenizer_reconstruction_loss = getattr(
        config, "use_tokenizer_reconstruction_loss", False
    )
    supervised_loss_weight = getattr(config, "supervised_loss_weight", 1.0)
    reconstruction_loss_weight = getattr(config, "reconstruction_loss_weight", 0.3)
    tokenizer_reconstruction_loss_weight = getattr(
        config, "tokenizer_reconstruction_loss_weight", 0.3
    )

    # ── Config validation (fail fast & loud) ──────────────────────────────
    tokenizer_kwargs = getattr(config, "tokenizer_kwargs", {})

    print("\n" + "=" * 70)
    print("SUPERVISED FINETUNING CONFIG VALIDATION")
    print("=" * 70)
    print(f"  arch                : {getattr(config, 'arch', '???')}")
    print(f"  patch_size          : {getattr(config, 'patch_size', '???')}")
    print(f"  image_size          : {getattr(config, 'image_size', '???')}")
    n_patches = (
        getattr(config, "image_size", 224) // getattr(config, "patch_size", 16)
    ) ** 2
    print(f"  num_patches         : {n_patches}")
    print(f"  tokenizer_type      : {getattr(config, 'tokenizer_type', 'standard')}")
    print(f"  tokenizer_kwargs    : {tokenizer_kwargs}")
    print(f"  num_classes         : {num_classes}")
    print(f"  use_proxies         : {use_proxies}")
    print(f"  use_layerwise_lr_decay: {use_pretrained}")
    print(f"  lr_decay_rate       : {lr_decay_rate}")
    print(f"  epochs              : {getattr(config, 'epochs', '???')}")
    print(
        f"  batch_size          : {getattr(config, 'batch_size', getattr(config, 'batch_size_per_gpu', '???'))}"
    )
    print(f"  lr                  : {getattr(config, 'lr', '???')}")
    print(f"  weight_decay        : {getattr(config, 'weight_decay', '???')}")
    print(f"  weight_decay_end    : {getattr(config, 'weight_decay_end', '???')}")
    print(f"  augmentation_mode   : {augmentation_mode}")
    print(f"  pretrained_ckpt     : {pretrained_checkpoint_path}")
    print(
        f"  pretrained_tok_ckpt : {getattr(config, 'pretrained_tokenizer_ckpt', None)}"
    )
    print(
        f"  freeze_pretrained_tokenizer: {getattr(config, 'freeze_pretrained_tokenizer', False)}"
    )
    print(f"  tokenizer_lr_factor : {tokenizer_lr_factor}")
    print(f"  use_reconstruction_loss: {use_reconstruction_loss}")
    if use_reconstruction_loss:
        print(f"  supervised_loss_weight    : {supervised_loss_weight}")
        print(f"  reconstruction_loss_weight: {reconstruction_loss_weight}")
        print(
            f"  decoder_embed_dim   : {getattr(config, 'decoder_embed_dim', '??? (default 384)')}"
        )
        print(
            f"  decoder_depth       : {getattr(config, 'decoder_depth', '??? (default 1)')}"
        )
        print(
            f"  decoder_num_heads   : {getattr(config, 'decoder_num_heads', '??? (default 4)')}"
        )
        print(
            f"  decoder_mlp_ratio   : {getattr(config, 'decoder_mlp_ratio', '??? (default 1.0)')}"
        )
    print(f"  use_tokenizer_reconstruction_loss: {use_tokenizer_reconstruction_loss}")
    if use_tokenizer_reconstruction_loss:
        print(
            f"  tokenizer_reconstruction_loss_weight: "
            f"{tokenizer_reconstruction_loss_weight}"
        )
        print(
            f"  tokenizer_decoder: dim={tokenizer_kwargs.get('decoder_embed_dim')}, "
            f"depth={tokenizer_kwargs.get('decoder_depth')}, "
            f"heads={tokenizer_kwargs.get('decoder_num_heads')}, "
            f"mlp_ratio={tokenizer_kwargs.get('decoder_mlp_ratio')}"
        )
    print(f"  patience            : {getattr(config, 'patience', 100)}")
    print(f"  warmup_epochs       : {getattr(config, 'warmup_epochs', '???')}")
    print(f"  min_lr              : {getattr(config, 'min_lr', '???')}")

    # Validate critical params for channel_mixer tokenizer
    if getattr(config, "tokenizer_type", "standard") == "channel_mixer":
        tk = tokenizer_kwargs if isinstance(tokenizer_kwargs, dict) else {}
        masking = tk.get("masking")
        if masking is not None:
            print(f"  WARNING: masking is active during supervised training: {masking}")
        else:
            print(f"  masking: None (disabled)")
        mlp_ratio = tk.get("mlp_ratio")
        if mlp_ratio is None:
            raise ValueError(
                "tokenizer_kwargs.mlp_ratio is missing! "
                "This likely means the pretrained config was not loaded correctly. "
                "Set model.tokenizer_kwargs.mlp_ratio explicitly."
            )
        # Log all tokenizer kwargs for debugging
        for k, v in tk.items():
            print(f"  tokenizer_kwargs.{k:20s}: {v}")
    print("=" * 70 + "\n")
    # ── End config validation ─────────────────────────────────────────────

    # ── Checkpoint architecture validation ────────────────────────────────
    if (
        use_pretrained
        and getattr(config, "tokenizer_type", "standard") == "channel_mixer"
    ):
        ckpt = torch.load(
            pretrained_checkpoint_path, map_location="cpu", weights_only=False
        )
        ckpt_state = ckpt.get("state_dict", ckpt)

        # Distinguish Decoupled PE vs Shared PE by proj weight shape:
        #   PatchEmbedPerChannel:       proj.weight.shape[0] = embed_dim * in_chans (e.g. 1920)
        #   PatchEmbedSharedPerChannel: proj.weight.shape[0] = embed_dim             (e.g. 384)
        proj_key = next(
            (
                k
                for k in ckpt_state
                if "patch_embed.patch_embed.proj.weight" in k
                and "student.backbone" in k
            ),
            None,
        )
        if proj_key is not None:
            proj_out_channels = ckpt_state[proj_key].shape[0]
            # Infer embed_dim from norm layer (always has shape [embed_dim])
            norm_key = next(
                (k for k in ckpt_state if "student.backbone.norm.weight" in k), None
            )
            embed_dim = ckpt_state[norm_key].shape[0] if norm_key else 384
            ckpt_is_decoupled = proj_out_channels > embed_dim

            model_shared_pe = tokenizer_kwargs.get("shared_patch_embed", True)
            if ckpt_is_decoupled and model_shared_pe:
                raise ValueError(
                    f"DINO checkpoint uses Decoupled PE (proj.weight out_channels="
                    f"{proj_out_channels} > embed_dim={embed_dim}) but model has "
                    f"shared_patch_embed=true. "
                    f"Pass model.tokenizer_kwargs.shared_patch_embed=false"
                )
            if not ckpt_is_decoupled and not model_shared_pe:
                raise ValueError(
                    f"DINO checkpoint uses Shared PE (proj.weight out_channels="
                    f"{proj_out_channels} == embed_dim={embed_dim}) but model has "
                    f"shared_patch_embed=false. "
                    f"Pass model.tokenizer_kwargs.shared_patch_embed=true"
                )
            print(
                f"Checkpoint architecture check passed "
                f"(shared_patch_embed={model_shared_pe}, "
                f"proj_out_channels={proj_out_channels}, embed_dim={embed_dim})"
            )
        del ckpt, ckpt_state  # Free memory
    # ── End checkpoint architecture validation ────────────────────────────

    # Create model
    model = SupervisedViT(
        datamodule=datamodule,
        config=config,
        num_classes=num_classes,
        use_layerwise_lr_decay=use_pretrained,
        lr_decay_rate=lr_decay_rate,
        tokenizer_lr_factor=tokenizer_lr_factor,
        use_proxies=use_proxies,
        use_reconstruction_loss=use_reconstruction_loss,
        use_tokenizer_reconstruction_loss=use_tokenizer_reconstruction_loss,
        supervised_loss_weight=supervised_loss_weight,
        reconstruction_loss_weight=reconstruction_loss_weight,
        tokenizer_reconstruction_loss_weight=tokenizer_reconstruction_loss_weight,
    )

    # Load pre-trained weights based on what's provided
    if use_pretrained:
        print(f"Loading pre-trained DINO weights from: {pretrained_checkpoint_path}")
        model_utils.load_pretrained_weights(
            model,
            pretrained_checkpoint_path,
            "state_dict",
            config.arch,
            config.patch_size,
            strict=False,
        )
        print("Pre-trained weights loaded successfully.")
        print(f"Using full model layerwise LR decay with rate={lr_decay_rate}")

        # Override config freeze_pretrained_tokenizer if CLI arg provided
        freeze_tokenizer = getattr(config, "freeze_tokenizer", None)
        if freeze_tokenizer is not None:
            config.freeze_pretrained_tokenizer = str(freeze_tokenizer).lower() == "true"
            print(
                f"Override: freeze_pretrained_tokenizer = {config.freeze_pretrained_tokenizer}"
            )

        # Apply tokenizer freezing if configured
        tokenizer_utils.freeze_all_tokenizer_params(model, config, verbose=True)
    else:
        # Load pretrained tokenizer weights, if provided
        if has_pretrained_tokenizer:
            print("Model initialized from scratch with pretrained tokenizer.")
            tokenizer_utils.maybe_load_channel_mixing_tokenizer_weights(
                model, config, args, verbose=True
            )

            # Log tokenizer parameter status for verification
            _log_tokenizer_param_status(model)

            if tokenizer_lr_factor is not None:
                print(f"Using tokenizer reduced LR with factor={tokenizer_lr_factor}")
            else:
                print(
                    "No tokenizer_lr_factor specified - using standard LR for tokenizer."
                )
        else:
            print("Training from scratch (no pretrained weights).")
            print(
                f"  pretrained_tokenizer_ckpt: {getattr(config, 'pretrained_tokenizer_ckpt', None)}"
            )
            print(f"  pretrained_checkpoint_path: {pretrained_checkpoint_path}")
            print(f"  use_reconstruction_loss: {use_reconstruction_loss}")
            if use_reconstruction_loss:
                print(f"  reconstruction_loss_weight: {reconstruction_loss_weight}")
                print(f"  supervised_loss_weight: {supervised_loss_weight}")
                print(
                    f"  decoder_depth: {getattr(config, 'decoder_depth', getattr(getattr(config, 'tokenizer_kwargs', {}), 'decoder_depth', 'default=1'))}"
                )

    if use_tokenizer_reconstruction_loss:
        if not has_pretrained_tokenizer:
            raise ValueError(
                "Tokenizer reconstruction requires training.pretrained_tokenizer_ckpt "
                "to initialize the pretrained decoder."
            )
        tokenizer_utils.load_pretrained_channel_mixer_decoder_weights(
            model,
            tokenizer_ckpt_path=config.pretrained_tokenizer_ckpt,
            verbose=True,
        )

    # Resolve checkpoint resumption early (needed by WandB logger for run ID)
    output_path = getattr(config, "output_path", ".")
    resume_checkpoint_path = _resolve_resume_checkpoint(cfg, output_path)

    # Set up logger
    wandb_logger = setup_wandb_logger(
        config,
        use_pretrained,
        has_pretrained_tokenizer,
        resume_checkpoint_path=resume_checkpoint_path,
    )

    # Set up callbacks

    # Determine monitor metric: use per-dataset mean for multi-dataset training,
    # fall back to aggregate metric for single-dataset training
    is_multi_dataset = (
        hasattr(datamodule, "dataset_id_to_name")
        and datamodule.dataset_id_to_name
        and len(datamodule.dataset_id_to_name) > 1
    )
    monitor_metric = "val/f1_macro/mean" if is_multi_dataset else "val_f1_macro"

    # Detect full-train mode (no validation set)
    split_props = getattr(config, "split_proportions", None)
    no_val_set = split_props is not None and (
        len(split_props) < 2 or split_props[1] == 0
    )

    if no_val_set:
        print(
            "Full-train mode: no validation set — disabling early stopping and val-based checkpointing"
        )
        checkpoint_callback = ModelCheckpoint(
            dirpath=os.path.join(output_path, "checkpoints"),
            filename="best_model",
            save_top_k=0,  # No best-model saving (no val metric)
            save_last=False,
        )
        # Do NOT add this no-op checkpoint to the Trainer: with monitor=None it has
        # the same ModelCheckpoint state_key as last_ckpt_callback below, which
        # Lightning 2.6 rejects ("Found more than one stateful callback of type
        # ModelCheckpoint"). It saves nothing (save_top_k=0, save_last=False), and in
        # full-train mode eval reads last.ckpt — not checkpoint_callback — so dropping
        # it from the callback list is functionally lossless. last_ckpt_callback
        # (appended below) is the sole checkpoint here.
        callbacks = []
    else:
        print(f"Early stopping monitor: {monitor_metric}")
        checkpoint_callback = ModelCheckpoint(
            dirpath=os.path.join(output_path, "checkpoints"),
            filename="best_model",
            save_top_k=config.save_top_k,
            monitor=monitor_metric,
            mode="max",
            save_last=False,
        )
        patience = getattr(config, "patience", 100)
        early_stop_callback = EarlyStopping(
            monitor=monitor_metric,
            patience=patience,
            verbose=False,
            mode="max",
        )
        callbacks = [early_stop_callback, checkpoint_callback]

    # Saves last.ckpt unconditionally every epoch (monitor=None bypasses the
    # improvement gate added in Lightning 2.6, where save_last=True only writes
    # last.ckpt when the top-k checkpoint also improved).
    last_ckpt_callback = ModelCheckpoint(
        dirpath=os.path.join(output_path, "checkpoints"),
        filename="last",
        monitor=None,
        save_top_k=1,
        save_last=False,
        every_n_epochs=1,
    )
    callbacks.append(last_ckpt_callback)

    # Initialize Trainer
    epochs = getattr(config, "epochs", 250)
    devices = getattr(config, "devices", 1)
    num_nodes = getattr(config, "num_nodes", 1)
    log_every_n_steps = getattr(config, "log_every_n_steps", 10)
    limit_train_batches = getattr(config, "limit_train_batches", None)
    gradient_clip_val = getattr(config, "clip_grad", None)

    trainer = Trainer(
        max_epochs=epochs,
        devices=devices,
        num_nodes=num_nodes,
        logger=wandb_logger,
        callbacks=callbacks,
        log_every_n_steps=log_every_n_steps,
        min_epochs=1,
        precision=config.precision,
        accelerator=config.accelerator,
        strategy="auto",
        sync_batchnorm=(devices > 1 or num_nodes > 1),
        enable_progress_bar=False,
        limit_train_batches=limit_train_batches,
        gradient_clip_val=gradient_clip_val,
    )

    # Log actual Trainer/callback config (confirms no silent defaults)
    print(f"\n{'='*70}")
    print("TRAINER CONFIG (actual values used)")
    print(f"{'='*70}")
    print(f"  max_epochs          : {trainer.max_epochs}")
    if no_val_set:
        print(f"  early_stop          : DISABLED (full-train mode)")
    else:
        print(f"  early_stop patience : {early_stop_callback.patience}")
        print(f"  early_stop monitor  : {early_stop_callback.monitor}")
    print(f"  gradient_clip_val   : {trainer.gradient_clip_val}")
    print(f"  limit_train_batches : {trainer.limit_train_batches}")
    print(f"  devices             : {trainer.num_devices}")
    print(f"  precision           : {trainer.precision}")
    print(f"{'='*70}\n")

    # Start training (resume_checkpoint_path resolved earlier, before WandB setup)
    trainer.fit(model, datamodule, ckpt_path=resume_checkpoint_path)

    # Test the best model (use last.ckpt in full-train mode since no best is saved)
    test_ckpt = "last" if no_val_set else "best"
    print(f"Training finished. Testing with {test_ckpt} checkpoint...")
    test_results = trainer.test(datamodule=datamodule, ckpt_path=test_ckpt)

    # --- Compute Metrics with Bootstrap Uncertainty ---
    # Only run on main process (rank 0)
    if not model_utils.is_main_process():
        return

    print("\n" + "=" * 60)
    print("Computing metrics with bootstrap uncertainty...")
    print("=" * 60)

    # The main process is local rank 0.
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Load checkpoint for evaluation (last.ckpt in full-train mode, best otherwise)
    eval_ckpt_path = (
        os.path.join(output_path, "checkpoints", "last.ckpt")
        if no_val_set
        else checkpoint_callback.best_model_path
    )
    best_model = SupervisedViT.load_from_checkpoint(
        eval_ckpt_path,
        datamodule=datamodule,
        config=config,
        num_classes=num_classes,
        use_proxies=use_proxies,
    )
    best_model = best_model.to(device)

    # Skip empty splits in bootstrap evaluation
    splits = ["train", "test"] if no_val_set else ["train", "val", "test"]
    rows = []

    n_bootstrap = getattr(config, "n_bootstrap", 1000)

    for split in splits:
        print(f"Processing {split} split...")
        dataloader = getattr(datamodule, f"{split}_dataloader")()

        # Skip empty splits (e.g., test split when split_proportions=[0.9, 0.1, 0])
        if len(dataloader) == 0:
            print(f"  Skipping {split} split (empty)")
            continue

        y_true, y_pred = collect_predictions(best_model, dataloader, device)
        results = bootstrap_metrics(y_true, y_pred, n_bootstrap=n_bootstrap)
        for metric_name, metric_values in results.items():
            rows.append(
                {
                    "split": split,
                    "metric": metric_name,
                    "value": metric_values["value"],
                    "mean": metric_values["mean"],
                    "std": metric_values["std"],
                    "formatted": f"{metric_values['mean']:.4f} ± {metric_values['std']:.4f}",
                }
            )

    # Create DataFrame and save
    metrics_df = pd.DataFrame(rows)
    output_csv_path = os.path.join(output_path, "supervised_metrics.csv")
    metrics_df.to_csv(output_csv_path, index=False)

    # Print formatted table
    print("\n" + "=" * 60)
    print("Final Results (mean ± std from bootstrap)")
    print("=" * 60)
    for split in splits:
        print(f"\n{split.upper()}:")
        split_df = metrics_df[metrics_df["split"] == split]
        for _, row in split_df.iterrows():
            print(f"  {row['metric']}: {row['formatted']}")
    print("\n" + "=" * 60)

    print(f"\nMetrics saved to {output_csv_path}")


if __name__ == "__main__":
    main()
