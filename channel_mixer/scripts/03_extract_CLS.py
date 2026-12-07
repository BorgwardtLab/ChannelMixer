"""
03_extract_CLS.py - Extract CLS token embeddings from trained models

This script extracts CLS token embeddings from DINO or SupervisedViT models
for downstream analysis (probing, visualization, etc.).

Usage (paths=<name> selects your paths config, see conf/paths/example.yaml):
    # Extract embeddings from a DINO or SupervisedViT checkpoint (all data, one file)
    python 03_extract_CLS.py paths=mycluster data=pbmc \\
        extraction.checkpoint_path=/path/to/checkpoint.ckpt \\
        paths.output_path=/path/to/output

    # Extract per data partition
    python 03_extract_CLS.py paths=mycluster data=pbmc \\
        extraction.checkpoint_path=/path/to/checkpoint.ckpt \\
        extraction.data_partition=train-val-test paths.output_path=/path/to/output
"""

import os
import json
from functools import partial

import torch
import numpy as np
import hydra
from omegaconf import DictConfig, OmegaConf
from torchvision import datasets, transforms
from torch.utils.data import ConcatDataset

from lightning import seed_everything

from channel_mixer.datasets import CellDatamodule, MultiDatasetDatamodule
from channel_mixer.datasets.cell_datamodules import TransformedImageSubset
from channel_mixer.datasets.channel_padding import ChannelPaddedDatasetWrapper
from channel_mixer.datasets.transforms import collate_fn
from channel_mixer.models import DINO, SupervisedViT
from channel_mixer.models import model_utils
from channel_mixer.config_utils import flatten_config

torch.set_float32_matmul_precision("medium")


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main extraction function."""
    # Convert the hierarchical config to the flat namespace the code reads
    config = flatten_config(cfg, extraction=True)

    # Print resolved config
    if getattr(config, "verbose", True):
        print("=" * 60)
        print("Resolved Configuration:")
        print("=" * 60)
        print(OmegaConf.to_yaml(cfg))
        print("=" * 60)

    # Get extraction-specific parameters
    checkpoint_path = getattr(config, "checkpoint_path", None)
    if not checkpoint_path:
        raise ValueError("extraction.checkpoint_path is required for extraction")

    output_path = getattr(config, "output_path", ".")
    data_partition = getattr(config, "data_partition", "train-val-test")
    include_labels = getattr(config, "include_labels", False)
    task_name = getattr(config, "task_name", None)
    dataset_name = getattr(config, "dataset_name", None)
    num_classes = getattr(config, "num_classes", 10)

    # Override tokenizer_kwargs if provided
    tokenizer_kwargs_override = getattr(config, "tokenizer_kwargs_override", None)
    if tokenizer_kwargs_override:
        if isinstance(tokenizer_kwargs_override, str):
            tokenizer_kwargs_dict = json.loads(tokenizer_kwargs_override)
        else:
            tokenizer_kwargs_dict = tokenizer_kwargs_override

        print(f"Overriding tokenizer_kwargs with: {tokenizer_kwargs_dict}")

        tokenizer_kwargs = getattr(config, "tokenizer_kwargs", {})
        if isinstance(tokenizer_kwargs, dict):
            tokenizer_kwargs.update(tokenizer_kwargs_dict)
        else:
            for key, value in tokenizer_kwargs_dict.items():
                setattr(tokenizer_kwargs, key, value)

    # Seed for reproducible train/val splits (must match training)
    seed = getattr(config, "seed", 42)
    print(f"Setting seed: {seed}")
    seed_everything(seed)

    # Create datamodule
    dataset_config_path = getattr(config, "dataset_config", None)
    image_path = getattr(config, "image_path", None)

    if dataset_config_path:
        # Multi-dataset mode via JSON config (same as 02_train_DINO.py)
        with open(dataset_config_path, "r") as f:
            dataset_paths = json.load(f)
        print(f"Multi-dataset extraction with datasets: {list(dataset_paths.keys())}")

        dataset_cache_paths = getattr(config, "dataset_cache_paths", None)
        if isinstance(dataset_cache_paths, str):
            dataset_cache_paths = json.loads(dataset_cache_paths)

        datamodule = MultiDatasetDatamodule(
            dataset_paths=dataset_paths,
            config=config,
            batch_size=getattr(config, "batch_size_per_gpu", 32),
            num_workers=getattr(config, "num_workers", 12),
            pretrain=False,
            fraction_for_mean_std=getattr(config, "fraction_for_mean_std", 0.1),
            device=("cuda" if torch.cuda.is_available() else "cpu"),
            verbose=True,
            cache_path=getattr(config, "cache_path", None),
            dataset_cache_paths=dataset_cache_paths,
            include_labels=include_labels,
            split_proportions=(
                [1.0, 0.0, 0.0] if data_partition == "merged" else [0.9, 0.1, 0.0]
            ),
            channel_embed_sharing=getattr(config, "channel_embed_sharing", "shared"),
            chammi_split="train",
        )
    else:
        if not image_path:
            raise ValueError("data.image_path or data.dataset_config is required")

        datamodule_kwargs = dict(
            image_path=image_path,
            cache_path=getattr(config, "cache_path", None),
            pretrain=False,
            batch_size=getattr(config, "batch_size_per_gpu", 32),
            num_workers=getattr(config, "num_workers", 12),
            fraction_for_mean_std=getattr(config, "fraction_for_mean_std", 0.1),
            include_labels=include_labels,
            device=("cuda" if torch.cuda.is_available() else "cpu"),
            verbose=True,
            config=config,
        )

        if "chammi" in image_path.lower() and not any(
            dataset in image_path for dataset in ["Allen", "HPA", "CP"]
        ):
            dataset_paths = {"chammi_mix": image_path}

            datamodule = MultiDatasetDatamodule(
                dataset_paths=dataset_paths,
                config=config,
                batch_size=getattr(config, "batch_size_per_gpu", 32),
                num_workers=getattr(config, "num_workers", 12),
                pretrain=False,
                fraction_for_mean_std=getattr(config, "fraction_for_mean_std", 0.1),
                device=("cuda" if torch.cuda.is_available() else "cpu"),
                verbose=True,
                cache_path=getattr(config, "cache_path", None),
                include_labels=include_labels,
                chammi_split=(None if data_partition == "merged" else "train"),
                split_proportions=(
                    [1.0, 0.0, 0.0] if data_partition == "merged" else [0.9, 0.1, 0.0]
                ),
                channel_embed_sharing=getattr(
                    config, "channel_embed_sharing", "shared"
                ),
            )
        else:
            datamodule = CellDatamodule(**datamodule_kwargs)

    # Get selected channels (access dataset directly, not via dataloader)
    selected_channels = getattr(config, "selected_channels", None)
    if selected_channels is None:
        selected_channels = range(
            datamodule.train_dataset[0]["images"].shape[0]
        )

    # Create model and load checkpoint
    checkpoint_weights = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )

    # Extract architecture config from checkpoint to ensure model matches training
    ckpt_config = model_utils.extract_model_config_from_checkpoint(checkpoint_path)

    # Update config with checkpoint values for architecture-critical params

    for key, value in ckpt_config.items():
        if hasattr(config, key):
            old_val = getattr(config, key)
            if old_val != value:
                print(f"  Overriding {key}: {old_val} -> {value}")
        setattr(config, key, value)

    if any("student" in key for key in checkpoint_weights["state_dict"].keys()):
        model = DINO(
            datamodule,
            config=config,
            pretrain=False,
        )
    else:
        # Get architecture params from checkpoint config
        ckpt_num_classes = ckpt_config.get("num_classes", num_classes)
        use_proxies = ckpt_config.get("use_proxies", True)

        model = SupervisedViT(
            datamodule,
            config=config,
            use_proxies=use_proxies,
            num_classes=ckpt_num_classes,
        )

    model_utils.load_pretrained_weights(
        model,
        checkpoint_path,
        "state_dict",
        config.arch,
        config.patch_size,
    )

    if torch.cuda.is_available():
        model = model.cuda()

    model.eval()
    model.half()

    # Select specific dataset if using a multi-dataset datamodule
    if dataset_name is not None:
        # Normalize dataset_name to MultiDatasetDatamodule key format
        if dataset_name in ["HPA", "Allen", "CP"]:
            dataset_name = f"chammi_{dataset_name.lower()}"
        datamodule = datamodule.datamodules[dataset_name]

    # Determine output directory name
    output_dir_name = "CLS"
    if task_name is not None:
        output_dir_name = f"CLS_{task_name}"

    # Create output directory if it does not exist
    os.makedirs(os.path.join(output_path, output_dir_name), exist_ok=True)

    # Get and save CLS tokens in the specified partitions
    with torch.no_grad():
        if data_partition == "merged":
            # Handle both single-dataset and multi-dataset datamodules
            if hasattr(datamodule, "datamodules"):
                # Multi-dataset: wrap each base_dataset with inference transforms + padding

                inference_datasets = []
                # Get name -> dataset_id mapping
                name_to_id = {
                    v: k for k, v in datamodule._dataset_id_to_name.items()
                }

                for name, dm in datamodule.datamodules.items():
                    dataset_id = name_to_id.get(name, 0)
                    # Get channel offset for separate embedding mode
                    channel_offset = datamodule.get_channel_offset(dataset_id)
                    # Apply inference transform (no augmentations) to full base dataset
                    transformed = TransformedImageSubset(
                        dm.base_dataset, transform=dm.val_transform
                    )
                    # Wrap with channel padding for consistent tensor shapes
                    padded = ChannelPaddedDatasetWrapper(
                        transformed,
                        target_channels=datamodule.max_channels,
                        dataset_id=dataset_id,
                        channel_offset=channel_offset,
                    )
                    inference_datasets.append(padded)
                merged_dataset = ConcatDataset(inference_datasets)
            else:
                # Single dataset: wrap base_dataset with inference transform

                merged_dataset = TransformedImageSubset(
                    datamodule.base_dataset,
                    transform=datamodule.test_transform,
                )

            merged_dataloader = torch.utils.data.DataLoader(
                merged_dataset,
                batch_size=getattr(config, "batch_size_per_gpu", 32),
                shuffle=False,
                drop_last=False,
                collate_fn=partial(
                    collate_fn,
                    device=("cuda" if torch.cuda.is_available() else "cpu"),
                ),
                num_workers=datamodule.num_workers,
            )

            CLS_outputs = model_utils.extract_CLS_tokens(
                model,
                merged_dataloader,
                "merged",
            )

            np.save(
                os.path.join(output_path, output_dir_name, "CLS_X.npy"),
                CLS_outputs[0],
            )
            idx = 1
            if include_labels and idx < len(CLS_outputs):
                np.save(
                    os.path.join(output_path, output_dir_name, "CLS_y.npy"),
                    CLS_outputs[idx],
                )
                idx += 1
            # Save dataset_ids if present (multi-dataset merged extraction)
            if idx < len(CLS_outputs):
                np.save(
                    os.path.join(output_path, output_dir_name, "CLS_dataset_ids.npy"),
                    CLS_outputs[idx],
                )
            # Save dataset_id_to_name mapping for downstream scripts
            if hasattr(datamodule, "_dataset_id_to_name"):
                id_map = {
                    int(k): v
                    for k, v in datamodule._dataset_id_to_name.items()
                }
                with open(
                    os.path.join(
                        output_path, output_dir_name, "dataset_id_to_name.json"
                    ),
                    "w",
                ) as f:
                    json.dump(id_map, f, indent=2)
        else:
            for partition in data_partition.split("-"):
                CLS_outputs = model_utils.extract_CLS_tokens(
                    model,
                    getattr(datamodule, f"{partition}_dataloader")(),
                    partition,
                )
                np.save(
                    os.path.join(
                        output_path, output_dir_name, f"{partition}_CLS_X.npy"
                    ),
                    CLS_outputs[0],
                )
                idx = 1
                if include_labels:
                    np.save(
                        os.path.join(
                            output_path, output_dir_name, f"{partition}_CLS_y.npy"
                        ),
                        CLS_outputs[idx],
                    )
                    idx += 1
                # Save dataset_ids if present (multi-dataset extraction)
                if idx < len(CLS_outputs):
                    np.save(
                        os.path.join(
                            output_path,
                            output_dir_name,
                            f"{partition}_CLS_dataset_ids.npy",
                        ),
                        CLS_outputs[idx],
                    )

        # Save dataset_id_to_name mapping for downstream scripts
        if hasattr(datamodule, "_dataset_id_to_name"):
            id_map = {
                int(k): v for k, v in datamodule._dataset_id_to_name.items()
            }
            with open(
                os.path.join(output_path, output_dir_name, "dataset_id_to_name.json"),
                "w",
            ) as f:
                json.dump(id_map, f, indent=2)

    print(f"CLS tokens saved to {os.path.join(output_path, output_dir_name)}")


if __name__ == "__main__":
    main()
