"""Data modules for cell microscopy datasets."""

import json
import os
import warnings
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import lightning as L
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torchvision import transforms

from channel_mixer.datasets.augmentations import (
    CellAugmentations,
    ZeroPreservingNormalize,
)
from channel_mixer.datasets.BSCCM import BsccmDataset
from channel_mixer.datasets.cell_dataset import CellDataset, write_json_atomic
from channel_mixer.datasets.CHAMMI import ChammiDataset
from channel_mixer.datasets.channel_padding import ChannelPaddedDatasetWrapper
from channel_mixer.datasets.PBMC import PBMCDataset
from channel_mixer.datasets.So2Sat import So2SatDataset
from channel_mixer.datasets.transforms import collate_fn
from channel_mixer.models.model_utils import load_model_config


class TransformedImageSubset(Dataset):
    """A subset of a dataset with an optional transform applied to the data."""

    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, idx):
        x = self.subset[idx]
        if self.transform:
            x["images"] = self.transform(x["images"])
        return x

    def __len__(self):
        return len(self.subset)


class CellDatamodule(L.LightningDataModule):
    """Data module for handling multichannel microscopy data.

    This module handles the setup and management of data loaders for training,
    validation, and testing of models on multichannel microscopy data.

    Parameters
    ----------
    image_path : str
        Path to the image data
    cache_path : Optional[str], optional
        Path to cache directory. If None, no cache is read or written.
    config : Optional[Dict[str, Any]], optional
        Configuration dictionary, by default None
    pretrain : bool, optional
        Whether to use pretraining mode, by default False
    split_proportions : List[float], optional
        Proportions for train/val/test split, by default [0.85, 0.05, 0.1]. Only the
        validation and test shares are used; the training set is what remains.
    batch_size : int, optional
        Batch size for data loaders, by default 128
    num_workers : Optional[int], optional
        Number of worker processes for data loading, by default 64
    transform : Optional[Callable], optional
        Transform to apply to images, by default None
    target_transform : Optional[Callable], optional
        Transform to apply to targets, by default None
    selected_channels : Optional[List[int]], optional
        List of selected channel indices, by default None
    center_crop : bool, optional
        Whether to apply center cropping, by default False
    fraction_for_mean_std : float, optional
        Fraction of data to use for computing mean and std, by default 0.1
    device : str, optional
        Device to use for computations, by default "cpu"
    include_labels : bool, optional
        Whether to include labels in the dataset, by default True
    verbose : bool, optional
        Whether to print verbose output, by default False
    intensity_normalization_target : Optional[str], optional
        Target for intensity normalization, by default "image"
    """

    def __init__(
        self,
        image_path: str,
        cache_path: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        pretrain: bool = False,
        split_proportions: List[float] = [0.85, 0.05, 0.1],
        batch_size: int = 128,
        num_workers: Optional[int] = 64,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        center_crop: bool = False,
        fraction_for_mean_std: float = 0.1,
        device: str = "cpu",
        include_labels: bool = True,
        verbose: bool = False,
        intensity_normalization_target: Optional[str] = "image",
        train_loader_prefetch_factor: int = 8,
        splits_path: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.config = load_model_config(config, **kwargs)
        self.image_path = image_path
        self.splits_path = splits_path
        self.cache_path = cache_path
        self.cache_file = os.path.basename(self.cache_path) if self.cache_path else None
        self.pretrain = pretrain
        # Get augmentation_mode from kwargs or config, default to "full"
        self.augmentation_mode = kwargs.get(
            "augmentation_mode",
            getattr(self.config, "augmentation_mode", "full"),
        )
        # Get augmentation_type from kwargs or config, default to "cell" (our custom augmentations)
        # Only CellAugmentations are supported.
        self.augmentation_type = kwargs.get(
            "augmentation_type",
            getattr(self.config, "augmentation_type", "cell"),
        )
        self.split_proportions = split_proportions
        self.batch_size = batch_size
        self.selected_channels = kwargs.get(
            "selected_channels",
            (
                None
                if not hasattr(self.config, "selected_channels")
                else self.config.selected_channels
            ),
        )
        self.center_crop = center_crop
        self.fraction_for_mean_std = fraction_for_mean_std
        self.include_labels = include_labels
        self.device = device
        self.verbose = verbose
        self.train_loader_prefetch_factor = train_loader_prefetch_factor

        self.intensity_normalization_target = (
            intensity_normalization_target
            if intensity_normalization_target is not None
            else getattr(self.config, "intensity_normalization_target", "image")
        )
        self.num_workers = (
            num_workers
            if num_workers is not None
            else getattr(self.config, "num_workers", 12)
        )

        if self.verbose:
            print("DataModule initialized. Loading data...")
        self._setup()
        # So2Sat provides its own train/validation/test splits.
        if not hasattr(self, "_skip_split"):
            self._split()

        # Apply dataset transforms
        try:
            self.train_dataset = TransformedImageSubset(
                self.train_dataset, transform=self.train_transform
            )
            self.val_dataset = TransformedImageSubset(
                self.val_dataset, transform=self.val_transform
            )
            self.test_dataset = TransformedImageSubset(
                self.test_dataset, transform=self.test_transform
            )
        except AttributeError:
            pass

        if self.verbose:
            print("Data loaded successfully.")

    def _get_common_params(self) -> Dict[str, any]:
        """
        Collect and return a dictionary of common parameters for dataset instantiation.

        Returns
        -------
        Dict[str, any]
            Dictionary containing common configuration parameters.
        """
        return {
            "cache_path": self.cache_path,
            "selected_channels": self.selected_channels,
            "fraction_for_mean_std": self.fraction_for_mean_std,
            "include_labels": self.include_labels,
            "device": self.device,
            "intensity_normalization_target": self.intensity_normalization_target,
        }

    def _setup(self) -> None:
        """Set up the datasets for training, validation, and testing."""
        # Common parameters shared across all dataset types
        common_params = self._get_common_params()
        # Create base dataset based on image path
        if isinstance(self.image_path, str) and any(
            [
                dataset in self.image_path.lower()
                for dataset in [
                    "pbmc",
                    "chammi",
                    "bsccm",
                    "livecell",
                    "so2sat",
                ]
            ]
        ):
            if "pbmc" in self.image_path.lower():
                self.base_dataset = PBMCDataset(
                    image_path=os.path.join(self.image_path, "Training"),
                    **common_params,
                )
                common_params["task_label"] = self.include_labels
                self.test_dataset = PBMCDataset(
                    image_path=os.path.join(self.image_path, "Test"),
                    **common_params,
                )
                # Update normalization factors based on training set
                self.test_dataset.normalization_factors = (
                    self.base_dataset.normalization_factors
                )

            elif "chammi" in self.image_path.lower() and any(
                dataset in self.image_path for dataset in ["HPA", "Allen", "CP"]
            ):
                self.base_dataset = ChammiDataset(
                    image_path=self.image_path,
                    metadata_csv_path=os.path.join(
                        self.image_path, "enriched_meta.csv"
                    ),
                    channel_padding=self.config.channel_padding,
                    target_label_name=(None if not self.include_labels else "Label"),
                    **common_params,
                )

            elif "bsccm" in self.image_path.lower():
                pretrain_split_cache = getattr(
                    self.config, "pretrain_split_cache", None
                )
                # bsccm_exclude_labeled (config flag): if True and pretraining
                # (include_labels=False), exclude the ~2.5% labeled samples
                # so they remain held out for downstream supervised evaluation.
                bsccm_exclude_labeled = getattr(
                    self.config, "bsccm_exclude_labeled", False
                )
                supervised_split_file = getattr(
                    self.config, "supervised_split_file", None
                )
                label_map_file = getattr(self.config, "label_map_file", None)
                self.base_dataset = BsccmDataset(
                    image_path=self.image_path,
                    cache_data=True,
                    pretrain_split_cache=pretrain_split_cache,
                    exclude_labeled=bsccm_exclude_labeled,
                    supervised_split_file=supervised_split_file,
                    label_map_file=label_map_file,
                    **common_params,
                )

            elif "so2sat" in self.image_path.lower():
                # So2Sat uses pre-split h5 files (training.h5, validation.h5, testing.h5)
                channels = (
                    self.selected_channels
                    if self.selected_channels
                    else list(range(So2SatDataset.NUM_CHANNELS))
                )

                so2sat_path = Path(self.image_path)

                # Load pre-split datasets
                self.base_dataset = self.train_dataset = So2SatDataset(
                    data_path=so2sat_path / "training.h5",
                    transform=None,
                    cache_dir=so2sat_path,
                    include_labels=self.include_labels,
                    selected_channels=channels,
                )
                self.val_dataset = So2SatDataset(
                    data_path=so2sat_path / "validation.h5",
                    transform=None,
                    cache_dir=so2sat_path,
                    include_labels=self.include_labels,
                    selected_channels=channels,
                )
                self.test_dataset = So2SatDataset(
                    data_path=so2sat_path / "testing.h5",
                    transform=None,
                    cache_dir=so2sat_path,
                    include_labels=self.include_labels,
                    selected_channels=channels,
                )

                # Use training set statistics for all splits (consistent normalization)
                train_stats = self.base_dataset._compute_or_load_stats()
                self.val_dataset._stats = train_stats
                self.test_dataset._stats = train_stats

                # Set flag to skip _split() call (So2Sat has pre-defined splits)
                self._skip_split = True

        else:
            self.base_dataset = CellDataset(
                self.image_path,
                **common_params,
            )

        # Get one sample to determine the number of channels if not specified
        if self.selected_channels is None:
            _ = self.base_dataset[0]
            self.selected_channels = self.base_dataset.selected_channels

        # Get image_size from config, default to 224 if not specified (standard ViT size)
        image_size = getattr(self.config, "image_size", 224)

        # Define inference transform (no augmentation)
        # Use Resize + CenterCrop pattern following SOTA practices:
        # - Resize(size) scales so smaller dimension = size, preserving aspect ratio
        # - CenterCrop(size) extracts the center square
        # Note: Images are resized to square in ChammiDataset._read_data(), but this pattern
        # is robust for any input aspect ratio.
        inference_transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                ZeroPreservingNormalize(
                    self.base_dataset.normalization_factors["mean"],
                    self.base_dataset.normalization_factors["std"],
                ),
            ]
        )

        # Build augmentation kwargs from config (allows overriding defaults)
        # These include: local_crops_number, global_crops_scale, local_crops_scale, do_* flags
        augmentation_kwargs = {}
        augmentation_config_keys = [
            "local_crops_number",
            "global_crops_number",
            "global_crops_scale",
            "local_crops_scale",
            "global_crop_size",
            "local_crop_size",
            "do_rotate",
            "do_crop",
            "do_flip",
            "do_noise",
            "do_brightness",
            "do_blur",
            "do_solarize",
            "do_normalize",
            "p_noise",
            "p_brightness",
            "p_blur_global1",
            "p_blur_global2",
            "p_blur_local",
        ]
        for key in augmentation_config_keys:
            if hasattr(self.config, key):
                augmentation_kwargs[key] = getattr(self.config, key)

        aug_transform = CellAugmentations(
            predefined_augmentations=self.augmentation_mode,
            predefined_output="DINO" if self.pretrain else "supervised",
            mean_for_selected_channels=self.base_dataset.normalization_factors["mean"],
            std_for_selected_channels=self.base_dataset.normalization_factors["std"],
            image_size=image_size,
            augmentation_kwargs=augmentation_kwargs if augmentation_kwargs else None,
        )

        # Store transforms for later application in dataloaders
        # This allows dataset-agnostic transform application
        self.train_transform = aug_transform
        self.val_transform = inference_transform
        self.test_transform = inference_transform

    def _split(self) -> None:
        """
        Split the dataset into train, validation, and test sets.
        Handles the case where the test split has no entries (e.g., split_proportions = [0.85, 0.15, 0]).
        Warns if val_prop <= 0, in which case there is no validation split.
        """
        if self.splits_path is not None:
            filename = self.splits_path
        elif self.cache_path and self.cache_file:
            filename = os.path.join(self.cache_path, self.cache_file + "_splits.json")
        else:
            filename = None

        def _ensure_indices(x):
            # Try to convert to numpy array, then to list of ints
            if isinstance(x, np.ndarray):
                x = x.tolist()
            if isinstance(x, list):
                # Convert contents to ints, as json may load as list of floats
                return [int(i) for i in x]
            if isinstance(x, (tuple, set)):
                return [int(i) for i in list(x)]
            # Try to coerce single index to singleton list of int
            if x is None:
                return []
            try:
                return [int(x)]
            except (TypeError, ValueError):
                return list(x)

        # Check if cache file exists and is non-empty (avoid DDP race conditions)
        cache_valid = False
        if filename and os.path.isfile(filename) and os.path.getsize(filename) > 0:
            try:
                if self.verbose:
                    print("Loading splits from cache...")
                with open(filename, "r") as f:
                    splits = json.load(f)
                    self.train_indices = _ensure_indices(splits["train"])
                    self.val_indices = _ensure_indices(splits["val"])
                    self.test_indices = _ensure_indices(splits.get("test", []))

                # Validate cached splits against current dataset size.
                # Stale caches (e.g., from a run without split filtering) will have
                # indices for the full dataset, causing silent test set leakage.
                cached_total = (
                    len(self.train_indices)
                    + len(self.val_indices)
                    + len(self.test_indices)
                )
                n_dataset = len(self.base_dataset)
                if cached_total != n_dataset:
                    raise RuntimeError(
                        f"Stale split cache detected: cached splits cover "
                        f"{cached_total} samples but base_dataset has {n_dataset} "
                        f"samples. This can cause test set leakage. Delete the "
                        f"cache file and rerun: {filename}"
                    )

                all_indices = self.train_indices + self.val_indices + self.test_indices
                max_idx = max(all_indices) if all_indices else 0
                if max_idx >= n_dataset:
                    raise RuntimeError(
                        f"Stale split cache detected: max cached index is "
                        f"{max_idx} but base_dataset has only {n_dataset} "
                        f"samples. Delete the cache file and rerun: {filename}"
                    )

                cache_valid = True
            except (json.JSONDecodeError, KeyError) as e:
                # A different split than the one training used would leak test data.
                raise RuntimeError(
                    f"Cannot read the split cache {filename}: {e!r}. "
                    "Delete it to create a new split."
                ) from e

        if not cache_valid:
            n = len(self.base_dataset)
            # The training set is what remains after the validation and test shares.
            test_prop = self.split_proportions[2]
            val_prop = self.split_proportions[1]

            if val_prop <= 0:
                warnings.warn(
                    "val_prop must be greater than 0 to create a validation split."
                )

            if self.verbose:
                print("Splitting data randomly...")

            all_indices = np.arange(n)
            if self.include_labels and hasattr(self.base_dataset, "labels"):
                stratify = self.base_dataset.labels
            else:
                stratify = None

            if test_prop > 0:
                trainval_indices, test_indices = train_test_split(
                    all_indices,
                    test_size=test_prop,
                    stratify=stratify,
                )
                # Slice stratify to match trainval subset for the next split
                if stratify is not None:
                    stratify = stratify[trainval_indices]
            else:
                trainval_indices = all_indices
                test_indices = []

            if test_prop < 1.0:
                val_size = val_prop / (1.0 - test_prop)
            else:
                val_size = 0

            if len(trainval_indices) > 0 and val_size > 0:
                train_indices, val_indices = train_test_split(
                    trainval_indices, test_size=val_size, stratify=stratify
                )
            else:
                train_indices = trainval_indices
                val_indices = []

            # Ensure indices are always lists of ints (for later use)
            self.train_indices = _ensure_indices(locals().get("train_indices", []))
            self.val_indices = _ensure_indices(locals().get("val_indices", []))
            self.test_indices = _ensure_indices(locals().get("test_indices", []))

            splits = {
                "train": self.train_indices,
                "val": self.val_indices,
                "test": self.test_indices,
            }
            if filename:
                # Atomic write, so concurrent DDP ranks never read a partial file
                os.makedirs(os.path.dirname(filename), exist_ok=True)
                write_json_atomic(filename, splits)

        self.train_dataset = Subset(self.base_dataset, self.train_indices)
        self.val_dataset = Subset(self.base_dataset, self.val_indices)

        # Handle case where test data is defined beforehand
        if not hasattr(self, "test_dataset"):
            self.test_dataset = Subset(self.base_dataset, self.test_indices)

        total_split = (
            len(self.train_indices) + len(self.val_indices) + len(self.test_indices)
        )
        assert len(self.base_dataset) == total_split, (
            f"Splits are invalid: {len(self.base_dataset)} != {total_split} "
            f"({len(self.train_indices)} + {len(self.val_indices)} + {len(self.test_indices)})"
        )

    def train_dataloader(self) -> DataLoader:
        """Get the training data loader.

        Returns
        -------
        DataLoader
            Training data loader
        """
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True,
            collate_fn=partial(collate_fn, device=self.device),
            num_workers=self.num_workers,
            # Both options are only valid with worker processes
            prefetch_factor=(
                self.train_loader_prefetch_factor if self.num_workers > 0 else None
            ),
            persistent_workers=self.num_workers > 0,
            pin_memory=True,
        )

    def val_dataloader(self) -> DataLoader:
        """Get the validation data loader.

        Returns
        -------
        DataLoader
            Validation data loader
        """
        return torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=partial(collate_fn, device=self.device),
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self) -> DataLoader:
        """Get the test data loader.

        Returns
        -------
        DataLoader
            Test data loader
        """
        return torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=partial(collate_fn, device=self.device),
            num_workers=self.num_workers,
            pin_memory=True,
        )


class CellDatamoduleWithMaxChannels(CellDatamodule):
    """CellDatamodule with support for CHAMMI-specific parameters.

    Extends CellDatamodule to support:
    - CHAMMI metadata-based splits (train/test/OOD)
    - Channel padding to max_channels
    - Unified label mapping across datasets

    Parameters
    ----------
    split : str, optional
        CHAMMI split to use ('train', 'test', 'OOD'). Default is None.
    max_channels : int, optional
        Maximum channels for padding. Default is None.
    label_mapper : dict, optional
        Mapping from label string to class index. Default is None.
    metadata_csv_path : str, optional
        Path to metadata CSV file. Default is None (auto-detect).
    *args, **kwargs
        Passed to parent CellDatamodule.
    """

    def __init__(
        self,
        *args,
        split: str = None,
        max_channels: int = None,
        label_mapper: dict = None,
        metadata_csv_path: str = None,
        **kwargs,
    ):
        self.split = split
        self.max_channels = max_channels
        self.label_mapper = label_mapper
        self.metadata_csv_path = metadata_csv_path
        super().__init__(*args, **kwargs)

    def _get_common_params(self) -> Dict[str, any]:
        """
        Collect and return a dictionary of common parameters for dataset instantiation,
        including split, max_channels, and label_mapper.

        Returns
        -------
        Dict[str, any]
            Dictionary containing common configuration parameters.
        """
        params = {
            "cache_path": self.cache_path,
            "selected_channels": self.selected_channels,
            "fraction_for_mean_std": self.fraction_for_mean_std,
            "include_labels": self.include_labels,
            "device": self.device,
            "intensity_normalization_target": self.intensity_normalization_target,
            "split": self.split,
            "max_channels": self.max_channels,
            "label_mapper": self.label_mapper,
        }
        return params

    def _setup(self) -> None:
        """Set up the datasets for training, validation, and testing.

        Overrides parent to use metadata_csv_path if provided.
        """
        # If metadata_csv_path is provided and this is a CHAMMI dataset, use custom setup
        if self.metadata_csv_path is not None and "chammi" in self.image_path.lower():
            common_params = self._get_common_params()

            self.base_dataset = ChammiDataset(
                image_path=self.image_path,
                metadata_csv_path=self.metadata_csv_path,
                target_label_name=(None if not self.include_labels else "Label"),
                **common_params,
            )

            # Get one sample to determine the number of channels if not specified
            if self.selected_channels is None:
                _ = self.base_dataset[0]
                self.selected_channels = self.base_dataset.selected_channels

            # Get image_size from config, default to 224 if not specified
            image_size = getattr(self.config, "image_size", 224) if self.config else 224

            # Define inference transform
            # Use Resize + CenterCrop to handle non-square images consistently
            inference_transform = transforms.Compose(
                [
                    transforms.Resize(image_size),
                    transforms.CenterCrop(image_size),
                    ZeroPreservingNormalize(
                        self.base_dataset.normalization_factors["mean"],
                        self.base_dataset.normalization_factors["std"],
                    ),
                ]
            )

            # Build augmentation kwargs
            augmentation_kwargs = {}
            augmentation_config_keys = [
                "local_crops_number",
                "global_crops_number",
                "global_crops_scale",
                "local_crops_scale",
                "global_crop_size",
                "local_crop_size",
                "do_rotate",
                "do_crop",
                "do_flip",
                "do_noise",
                "do_brightness",
                "do_blur",
                "do_solarize",
                "do_normalize",
                "p_noise",
                "p_brightness",
                "p_blur_global1",
                "p_blur_global2",
                "p_blur_local",
            ]
            if self.config:
                for key in augmentation_config_keys:
                    if hasattr(self.config, key):
                        augmentation_kwargs[key] = getattr(self.config, key)

            aug_transform = CellAugmentations(
                predefined_augmentations=self.augmentation_mode,
                predefined_output="DINO" if self.pretrain else "supervised",
                mean_for_selected_channels=self.base_dataset.normalization_factors[
                    "mean"
                ],
                std_for_selected_channels=self.base_dataset.normalization_factors[
                    "std"
                ],
                image_size=image_size,
                augmentation_kwargs=(
                    augmentation_kwargs if augmentation_kwargs else None
                ),
            )

            self.train_transform = aug_transform
            self.val_transform = inference_transform
            self.test_transform = inference_transform
        else:
            # Use parent implementation for non-CHAMMI or when metadata_csv_path is not provided
            super()._setup()


# Registry of dataset configurations with their channel counts, types, and class counts
DATASET_REGISTRY = {
    # CHAMMI datasets
    "chammi_hpa": {"type": "chammi", "subdir": "HPA", "channels": 4, "num_classes": 4},
    "chammi_allen": {
        "type": "chammi",
        "subdir": "Allen",
        "channels": 3,
        "num_classes": 6,
    },
    "chammi_cp": {"type": "chammi", "subdir": "CP", "channels": 5, "num_classes": 4},
    "chammi_mix": {
        "type": "chammi_mix",
        "subdirs": ["HPA", "Allen", "CP"],
        "channels": 5,
        "num_classes": 14,
    },  # HPA(4) + Allen(6) + CP(4)
    # Other datasets
    "pbmc": {"type": "pbmc", "channels": 5, "num_classes": 8},
    "bsccm": {
        "type": "bsccm",
        "channels": 29,
        "num_classes": 10,
    },  # 6 fluorescence + 23 LED array; 10-class (default), 3-class via aggregation
    # Remote sensing datasets
    "so2sat": {
        "type": "so2sat",
        "channels": 18,
        "num_classes": 17,
    },  # 8 Sentinel-1 + 10 Sentinel-2 channels
}

# CHAMMI dataset labels for unified label mapping
# Note: Labels are read dynamically from metadata to ensure correctness.
# These defaults are kept for reference and used if metadata is unavailable.
CHAMMI_DATASET_LABELS = {
    "HPA": [
        "cytosol",
        "endoplasmic reticulum",
        "golgi apparatus",
        "microtubules",
        "mitochondria",
        "nuclear speckles",
        "nucleoli",
        "nucleoplasm",
        "plasma membrane",
        "vesicles",
    ],
    "Allen": ["M0", "M1M2", "M3", "M4M5", "M6M7_complete", "M6M7_single"],
    "CP": ["BRD-A29260609", "BRD-K04185004", "BRD-K21680192", "DMSO"],
}


class MultiDatasetDatamodule(L.LightningDataModule):
    """Datamodule that combines multiple imaging datasets for large-scale pretraining.

    This module supports combining different datasets (CHAMMI, PBMC, BSCCM, etc.)
    with automatic channel padding to ensure consistent tensor shapes for batching.

    The module handles:
    - Channel padding to a common maximum across all datasets
    - Per-dataset normalization factors
    - Combined train/val/test splits via ConcatDataset
    - Multi-GPU training compatibility via DDP
    - CHAMMI-specific splits (train/test/OOD) via chammi_split parameter
    - Combined CHAMMI datasets via chammi_mix type with unified label mapping

    Parameters
    ----------
    dataset_paths : Dict[str, str]
        Dictionary mapping dataset names to their root paths.
        Keys should be from DATASET_REGISTRY (e.g., 'pbmc', 'bsccm', 'chammi_cp').
        Example: {'pbmc': '/path/to/PBMC', 'chammi_cp': '/path/to/CHAMMI/CP'}
        For chammi_mix, provide the CHAMMI parent directory path.
    config : str or Dict, optional
        Path to config file or config dict
    batch_size : int
        Batch size for dataloaders
    num_workers : int
        Number of dataloader workers
    max_channels : int, optional
        Maximum channels for padding. Auto-detected from datasets if None.
    pretrain : bool
        Whether in pretraining mode (enables augmentations)
    fraction_for_mean_std : float
        Fraction of data for computing normalization stats
    device : str
        Device for computations
    verbose : bool
        Whether to print progress information
    cache_path : str, optional
        Base path for caching. Per-dataset caches will be created as subdirs.
    train_loader_prefetch_factor : int
        Prefetch factor for training dataloader
    split_proportions : List[float]
        Train/val/test split proportions (for non-CHAMMI or when chammi_split is None)
    include_labels : bool
        Whether to include labels in the dataset output
    chammi_split : str, optional
        CHAMMI-specific split to use ('train', 'test', 'OOD'). If provided, uses
        CHAMMI's metadata-based train_test_split column instead of random splitting.
        Only applies to CHAMMI datasets. Default is None (use random split).
    """

    def __init__(
        self,
        dataset_paths: Dict[str, str],
        config: Optional[Union[str, Dict[str, Any]]] = None,
        batch_size: int = 128,
        num_workers: int = 64,
        max_channels: Optional[int] = None,
        pretrain: bool = True,
        fraction_for_mean_std: float = 0.1,
        device: str = "cpu",
        verbose: bool = False,
        cache_path: Optional[str] = None,
        dataset_cache_paths: Optional[Dict[str, str]] = None,
        train_loader_prefetch_factor: int = 8,
        split_proportions: List[float] = [0.9, 0.1, 0],
        include_labels: bool = False,
        chammi_split: Optional[str] = None,
        augmentation_type: str = "cell",
        channel_embed_sharing: str = "separate",
        **kwargs,
    ):
        super().__init__()
        self.dataset_paths = dataset_paths
        self.config = load_model_config(config, **kwargs) if config else None
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pretrain = pretrain
        self.fraction_for_mean_std = fraction_for_mean_std
        self.device = device
        self.verbose = verbose
        self.cache_path = cache_path
        self.dataset_cache_paths = dataset_cache_paths or {}
        self.train_loader_prefetch_factor = train_loader_prefetch_factor
        self.split_proportions = split_proportions
        self.include_labels = include_labels
        self.chammi_split = chammi_split
        self.augmentation_type = augmentation_type
        self.channel_embed_sharing = channel_embed_sharing
        self.augmentation_mode = kwargs.get(
            "augmentation_mode",
            (
                getattr(self.config, "augmentation_mode", "full")
                if self.config
                else "simple"
            ),
        )
        # Optional per-dataset override of augmentation_mode.
        # Keys are top-level dataset names from `dataset_paths` (e.g. "so2sat",
        # "chammi_mix", "pbmc", "bsccm"). Missing keys fall back to
        # self.augmentation_mode. The "chammi_mix" key, if present, propagates
        # to all CHAMMI subdirs.
        self.augmentation_modes: Dict[str, str] = (
            kwargs.get(
                "augmentation_modes",
                (
                    getattr(self.config, "augmentation_modes", None)
                    if self.config
                    else None
                ),
            )
            or {}
        )
        if self.verbose:
            print("Using augmentation_mode: ", self.augmentation_mode)
            if self.augmentation_modes:
                print("  per-dataset overrides:", dict(self.augmentation_modes))

        # Validate dataset names
        for name in dataset_paths.keys():
            if name not in DATASET_REGISTRY:
                raise ValueError(
                    f"Unknown dataset '{name}'. Available: {list(DATASET_REGISTRY.keys())}"
                )

        # Auto-detect max channels if not specified
        if max_channels is None:
            self.max_channels = max(
                DATASET_REGISTRY[name]["channels"] for name in dataset_paths.keys()
            )
        else:
            self.max_channels = max_channels

        # Build label_mapper for CHAMMI datasets when include_labels is True
        self.label_mapper = self._build_label_mapper() if self.include_labels else None

        if self.verbose:
            print(f"MultiDatasetDatamodule: max_channels={self.max_channels}")
            print(f"Datasets: {list(dataset_paths.keys())}")
            if self.label_mapper:
                print(f"Label mapper: {len(self.label_mapper)} classes")

        # Storage for individual datamodules and wrapped datasets
        self.datamodules: Dict[str, CellDatamodule] = {}
        self.wrapped_train_datasets = []
        self.wrapped_val_datasets = []
        self.wrapped_test_datasets = []

        # Mapping from dataset_id (int) to dataset name (str)
        # Populated during _setup_datasets
        self._dataset_id_to_name: Dict[int, str] = {}

        # Channel offsets for separate embedding mode
        # Will be populated during _setup_datasets via _precompute_dataset_order_and_offsets
        self._channel_offsets: Dict[int, int] = {}

        self._setup_datasets()

    def _build_label_mapper(self) -> Optional[Dict[str, int]]:
        """Build unified label mapper for CHAMMI datasets.

        Creates a mapping from label strings to class indices, combining
        labels from all CHAMMI datasets (HPA, Allen, CP) when chammi_mix is used.
        Labels are read dynamically from metadata to ensure correctness.

        Returns
        -------
        Dict[str, int] or None
            Mapping from label string to class index, or None if no CHAMMI datasets.
        """
        # Check if any CHAMMI datasets are included
        chammi_info = []  # List of (subdir, path) tuples
        for name, path in self.dataset_paths.items():
            ds_config = DATASET_REGISTRY[name]
            if ds_config["type"] == "chammi":
                chammi_info.append((ds_config["subdir"], path))
            elif ds_config["type"] == "chammi_mix":
                for subdir in ds_config["subdirs"]:
                    chammi_info.append((subdir, path))

        if not chammi_info:
            return None

        # Build unified label mapper by reading labels from metadata
        label_mapper = {}
        class_idx = 0

        # Process in consistent order: HPA, Allen, CP
        for subdir in ["HPA", "Allen", "CP"]:
            # Find the path for this subdir
            subdir_path = None
            for s, p in chammi_info:
                if s == subdir:
                    subdir_path = p
                    break

            if subdir_path is None:
                continue

            # Read labels from metadata
            metadata_path = os.path.join(subdir_path, subdir, "enriched_meta.csv")
            if os.path.exists(metadata_path):
                # An unreadable metadata file must raise: other labels would give the
                # classifier head a different class order.
                metadata = pd.read_csv(
                    metadata_path,
                    usecols=["Label", "train_test_split"],
                )
                # Filter by chammi_split if set (case-insensitive match)
                if self.chammi_split is not None:
                    split_col = metadata["train_test_split"].astype(str)
                    metadata = metadata[
                        split_col.str.lower() == self.chammi_split.lower()
                    ]
                unique_labels = sorted(
                    metadata["Label"].dropna().astype(str).unique().tolist()
                )
                for label in unique_labels:
                    if label not in label_mapper:
                        label_mapper[label] = class_idx
                        class_idx += 1
            else:
                # Fall back to hardcoded labels
                for label in CHAMMI_DATASET_LABELS.get(subdir, []):
                    if label not in label_mapper:
                        label_mapper[label] = class_idx
                        class_idx += 1

        return label_mapper

    def _get_dataset_cache_path(self, dataset_name: str) -> Optional[str]:
        """Get cache path for a specific dataset.

        Uses dataset-specific override if available, otherwise creates
        a subdirectory in the base cache path.
        """
        # Check for dataset-specific cache path override
        if self.dataset_cache_paths and dataset_name in self.dataset_cache_paths:
            return self.dataset_cache_paths[dataset_name]
        if self.cache_path is None:
            return None
        return os.path.join(self.cache_path, dataset_name)

    def _setup_datasets(self) -> None:
        """Set up all individual datasets with channel padding wrappers."""

        # First pass: determine dataset order and compute channel offsets
        # This must be done before wrapping so offsets are available
        self._precompute_dataset_order_and_offsets()

        # Compute label offsets for non-CHAMMI datasets.
        # CHAMMI labels use label_mapper (already global), non-CHAMMI get offsets.
        # Stored in _label_offsets for reuse by dataset_valid_labels.
        non_chammi_label_offset = len(self.label_mapper) if self.label_mapper else 0
        self._label_offsets = {}  # name → (offset, num_classes)

        dataset_idx = 0
        for name, path in self.dataset_paths.items():
            ds_config = DATASET_REGISTRY[name]
            ds_type = ds_config["type"]

            if self.verbose:
                print(f"Setting up dataset '{name}' from {path}...")

            # Handle chammi_mix type (combines HPA, Allen, CP)
            if ds_type == "chammi_mix":
                self._setup_chammi_mix(path, dataset_idx)
                dataset_idx += len(ds_config["subdirs"])
            else:
                dm = self._create_single_datamodule(name, path, ds_config, dataset_idx)
                self.datamodules[name] = dm

                # CHAMMI sub-datasets use label_mapper (offset=0),
                # non-CHAMMI get cumulative offset into global label space
                if ds_type == "chammi":
                    label_offset = 0
                else:
                    label_offset = non_chammi_label_offset
                    num_classes = self._get_num_classes(name, ds_config)
                    self._label_offsets[name] = (label_offset, num_classes)
                    non_chammi_label_offset += num_classes

                self._wrap_and_append_datasets(dm, dataset_idx, label_offset)
                self._dataset_id_to_name[dataset_idx] = name
                dataset_idx += 1

        # Create combined datasets
        self.train_dataset = ConcatDataset(self.wrapped_train_datasets)
        self.val_dataset = ConcatDataset(self.wrapped_val_datasets)
        self.test_dataset = ConcatDataset(self.wrapped_test_datasets)

        # Set base_dataset to the dataset with most channels for compatibility
        if self.datamodules:
            # Find datamodule with most channels
            best_dm = max(
                self.datamodules.values(),
                key=lambda dm: len(dm.selected_channels) if dm.selected_channels else 0,
            )
            self.base_dataset = best_dm.base_dataset

        if self.verbose:
            print(
                f"Combined: train={len(self.train_dataset)}, "
                f"val={len(self.val_dataset)}, test={len(self.test_dataset)}"
            )

    def _precompute_dataset_order_and_offsets(self) -> None:
        """Precompute dataset order and channel offsets before setup.

        This determines the dataset_id to name mapping and channel offsets
        based on the iteration order, so they are available during wrapping.
        """
        dataset_idx = 0
        cumulative_offset = 0

        for name in self.dataset_paths.keys():
            ds_config = DATASET_REGISTRY[name]
            ds_type = ds_config["type"]

            if ds_type == "chammi_mix":
                # Process each subdirectory in order
                for subdir in ds_config["subdirs"]:
                    subdir_name = f"chammi_{subdir.lower()}"
                    subdir_config = DATASET_REGISTRY[subdir_name]
                    self._dataset_id_to_name[dataset_idx] = subdir_name

                    if self.channel_embed_sharing == "separate":
                        self._channel_offsets[dataset_idx] = cumulative_offset
                        cumulative_offset += subdir_config["channels"]
                    else:
                        self._channel_offsets[dataset_idx] = 0

                    dataset_idx += 1
            else:
                self._dataset_id_to_name[dataset_idx] = name

                if self.channel_embed_sharing == "separate":
                    self._channel_offsets[dataset_idx] = cumulative_offset
                    cumulative_offset += ds_config["channels"]
                else:
                    self._channel_offsets[dataset_idx] = 0

                dataset_idx += 1

        if self.verbose and self.channel_embed_sharing == "separate":
            print(f"Channel offsets (separate mode): {self._channel_offsets}")
            print(f"Total channel embeddings: {cumulative_offset}")

    def _aug_mode(self, name: str) -> str:
        """Resolve augmentation_mode for a top-level dataset name.

        Falls back to self.augmentation_mode when there is no per-dataset
        override in self.augmentation_modes.
        """
        return self.augmentation_modes.get(name, self.augmentation_mode)

    def _create_single_datamodule(
        self, name: str, path: str, ds_config: dict, dataset_idx: int
    ) -> CellDatamodule:
        """Create a single datamodule for a dataset.

        Parameters
        ----------
        name : str
            Dataset name from registry
        path : str
            Path to dataset
        ds_config : dict
            Dataset configuration from DATASET_REGISTRY
        dataset_idx : int
            Index for dataset identification

        Returns
        -------
        CellDatamodule
            Configured datamodule instance
        """
        ds_type = ds_config["type"]
        ds_cache = self._get_dataset_cache_path(name)

        if ds_type == "chammi":
            # For CHAMMI, path should point to the parent CHAMMI folder
            # and we use the subdir to get the specific dataset
            subdir = ds_config["subdir"]
            full_path = os.path.join(path, subdir)
            metadata_csv_path = os.path.join(full_path, "enriched_meta.csv")

            # Use CellDatamoduleWithMaxChannels for CHAMMI to support split and label_mapper
            dm = CellDatamoduleWithMaxChannels(
                image_path=full_path,
                cache_path=ds_cache,
                config=self.config,
                pretrain=self.pretrain,
                split_proportions=self.split_proportions,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                fraction_for_mean_std=self.fraction_for_mean_std,
                device=self.device,
                include_labels=self.include_labels,
                verbose=self.verbose,
                augmentation_mode=self._aug_mode(name),
                augmentation_type=self.augmentation_type,
                split=self.chammi_split,
                max_channels=self.max_channels,
                label_mapper=self.label_mapper,
                metadata_csv_path=metadata_csv_path,
            )
        elif ds_type == "pbmc":
            dm = CellDatamodule(
                image_path=path,
                cache_path=ds_cache,
                config=self.config,
                pretrain=self.pretrain,
                split_proportions=self.split_proportions,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                fraction_for_mean_std=self.fraction_for_mean_std,
                device=self.device,
                include_labels=self.include_labels,
                verbose=self.verbose,
                augmentation_mode=self._aug_mode(name),
                augmentation_type=self.augmentation_type,
            )
        elif ds_type == "bsccm":
            dm = CellDatamodule(
                image_path=path,
                cache_path=ds_cache,
                cache_data=True,
                config=self.config,
                pretrain=self.pretrain,
                split_proportions=self.split_proportions,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                fraction_for_mean_std=self.fraction_for_mean_std,
                device=self.device,
                include_labels=self.include_labels,
                verbose=self.verbose,
                augmentation_mode=self._aug_mode(name),
                augmentation_type=self.augmentation_type,
            )
        elif ds_type == "so2sat":
            dm = CellDatamodule(
                image_path=path,
                config=self.config,
                pretrain=self.pretrain,
                split_proportions=self.split_proportions,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                fraction_for_mean_std=self.fraction_for_mean_std,
                include_labels=self.include_labels,
                device=self.device,
                verbose=self.verbose,
                augmentation_mode=self._aug_mode(name),
                augmentation_type=self.augmentation_type,
            )
        else:
            raise ValueError(f"Unknown dataset type: {ds_type}")

        if self.verbose:
            print(
                f"  {name}: train={len(dm.train_dataset)}, "
                f"val={len(dm.val_dataset)}, test={len(dm.test_dataset)}"
            )

        return dm

    def _setup_chammi_mix(self, base_path: str, start_idx: int) -> None:
        """Set up combined CHAMMI datasets (HPA, Allen, CP).

        Parameters
        ----------
        base_path : str
            Path to CHAMMI parent directory containing HPA, Allen, CP subdirs
        start_idx : int
            Starting dataset index for identification
        """

        ds_config = DATASET_REGISTRY["chammi_mix"]
        subdirs = ds_config["subdirs"]

        # CHAMMI subdirs all use the override registered under "chammi_mix"
        # (or under the per-subdir name if explicitly set).
        chammi_mix_aug_mode = self._aug_mode("chammi_mix")

        for i, subdir in enumerate(subdirs):
            subdir_name = f"chammi_{subdir.lower()}"
            subdir_config = DATASET_REGISTRY[subdir_name]
            full_path = os.path.join(base_path, subdir)
            ds_cache = self._get_dataset_cache_path(subdir_name)
            metadata_csv_path = os.path.join(full_path, "enriched_meta.csv")
            subdir_aug_mode = self.augmentation_modes.get(
                subdir_name, chammi_mix_aug_mode
            )

            if self.verbose:
                print(
                    f"  Setting up CHAMMI/{subdir} from {full_path}"
                    f" (augmentation_mode={subdir_aug_mode})..."
                )

            dm = CellDatamoduleWithMaxChannels(
                image_path=full_path,
                cache_path=ds_cache,
                config=self.config,
                pretrain=self.pretrain,
                split_proportions=self.split_proportions,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                fraction_for_mean_std=self.fraction_for_mean_std,
                device=self.device,
                include_labels=self.include_labels,
                verbose=self.verbose,
                augmentation_mode=subdir_aug_mode,
                augmentation_type=self.augmentation_type,
                split=self.chammi_split,
                max_channels=self.max_channels,
                label_mapper=self.label_mapper,
                metadata_csv_path=metadata_csv_path,
            )

            self.datamodules[subdir_name] = dm
            self._wrap_and_append_datasets(dm, start_idx + i)
            self._dataset_id_to_name[start_idx + i] = subdir_name

            if self.verbose:
                print(
                    f"    {subdir}: train={len(dm.train_dataset)}, "
                    f"val={len(dm.val_dataset)}, test={len(dm.test_dataset)}"
                )

    def _wrap_and_append_datasets(
        self, dm: CellDatamodule, dataset_id: int, label_offset: int = 0
    ) -> None:
        """Wrap datasets with channel padding and append to collection.

        Parameters
        ----------
        dm : CellDatamodule
            Datamodule containing train/val/test datasets
        dataset_id : int
            Unique identifier for this dataset
        label_offset : int
            Offset to add to local labels to map them to the global label space.
            CHAMMI labels use label_mapper (offset=0), non-CHAMMI labels are
            shifted by this offset.
        """

        # Get channel offset for this dataset (0 for shared mode, cumulative for separate)
        channel_offset = self.get_channel_offset(dataset_id)

        wrapped_train = ChannelPaddedDatasetWrapper(
            dm.train_dataset,
            target_channels=self.max_channels,
            dataset_id=dataset_id,
            channel_offset=channel_offset,
            label_offset=label_offset,
        )
        wrapped_val = ChannelPaddedDatasetWrapper(
            dm.val_dataset,
            target_channels=self.max_channels,
            dataset_id=dataset_id,
            channel_offset=channel_offset,
            label_offset=label_offset,
        )
        wrapped_test = ChannelPaddedDatasetWrapper(
            dm.test_dataset,
            target_channels=self.max_channels,
            dataset_id=dataset_id,
            channel_offset=channel_offset,
            label_offset=label_offset,
        )

        self.wrapped_train_datasets.append(wrapped_train)
        self.wrapped_val_datasets.append(wrapped_val)
        self.wrapped_test_datasets.append(wrapped_test)

    def _get_num_classes(self, name: str, ds_config: dict) -> int:
        """Get the number of classes for a non-CHAMMI dataset."""
        return ds_config.get("num_classes", 0)

    def get_channel_offset(self, dataset_id: int) -> int:
        """Get channel embedding offset for a dataset.

        Parameters
        ----------
        dataset_id : int
            Dataset identifier

        Returns
        -------
        int
            Channel embedding offset (0 for shared mode)
        """
        return self._channel_offsets.get(dataset_id, 0)

    @property
    def total_channels(self) -> int:
        """Total channels across all datasets (sum, not max).

        For CHAMMI with HPA(4), Allen(3), CP(5): returns 12.
        """
        return sum(
            DATASET_REGISTRY[name]["channels"]
            for name in self._dataset_id_to_name.values()
        )

    @property
    def num_channel_embeds(self) -> int:
        """Number of channel embeddings to create.

        Returns max_channels for "shared" mode (embeddings shared by index),
        total_channels for "separate" mode (each dataset gets unique indices).
        """
        if self.channel_embed_sharing == "separate":
            return self.total_channels
        return self.max_channels

    @property
    def normalization_factors(self) -> Dict[str, torch.Tensor]:
        """Get combined normalization factors (uses first dataset as reference).

        For multi-dataset training, per-dataset normalization is applied
        within each dataset's transforms. This property is for compatibility.
        """
        first_dm = next(iter(self.datamodules.values()))
        return first_dm.base_dataset.normalization_factors

    @property
    def selected_channels(self) -> List[int]:
        """Get selected channels reflecting the padded channel count.

        Returns list of indices [0, 1, ..., max_channels-1] to reflect
        that all channels up to max_channels are available after padding.
        """
        return list(range(self.max_channels))

    @property
    def dataset_id_to_name(self) -> Dict[int, str]:
        """Get mapping from dataset_id (int) to dataset name (str).

        This mapping is populated during _setup_datasets and allows converting
        the integer dataset_id in batch items to human-readable dataset names
        for per-dataset metrics and logging.

        Returns
        -------
        Dict[int, str]
            Mapping from dataset_id to dataset name (e.g., {0: 'chammi_hpa', 1: 'chammi_allen'})
        """
        return self._dataset_id_to_name

    @property
    def dataset_valid_labels(self) -> Dict[str, List[int]]:
        """Get mapping from dataset name to its valid label indices.

        For per-dataset evaluation, we need to know which labels (class indices)
        are valid for each dataset. This is especially important when using
        a unified label space across multiple datasets (e.g., CHAMMI).

        Returns
        -------
        Dict[str, List[int]]
            Mapping from dataset name to list of valid label indices.
            E.g., {'chammi_hpa': [0, 1, 2, 3], 'chammi_allen': [4, 5, 6, 7, 8, 9]}
        """
        if not self.include_labels:
            return {}

        valid_labels = {}

        for dataset_name in self.datamodules.keys():
            ds_config = DATASET_REGISTRY.get(dataset_name, {})
            ds_type = ds_config.get("type", "")

            if ds_type == "chammi":
                if self.label_mapper is None:
                    continue
                subdir = ds_config.get("subdir", "")
                # Get labels for this CHAMMI subdataset
                dataset_labels = CHAMMI_DATASET_LABELS.get(subdir, [])
                # Map to class indices using label_mapper
                valid_labels[dataset_name] = sorted(
                    [
                        self.label_mapper[label]
                        for label in dataset_labels
                        if label in self.label_mapper
                    ]
                )
            elif dataset_name in self._label_offsets:
                # Reuse offsets computed in _setup_datasets (single source of truth)
                offset, num_classes = self._label_offsets[dataset_name]
                valid_labels[dataset_name] = list(range(offset, offset + num_classes))

        return valid_labels

    @property
    def num_datasets(self) -> int:
        """Get the number of datasets in this datamodule."""
        return len(self._dataset_id_to_name)

    def train_dataloader(self) -> DataLoader:
        """Get the training data loader."""
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True,
            collate_fn=partial(collate_fn, device=self.device),
            num_workers=self.num_workers,
            # Both options are only valid with worker processes
            prefetch_factor=(
                self.train_loader_prefetch_factor if self.num_workers > 0 else None
            ),
            persistent_workers=self.num_workers > 0,
            pin_memory=True,
        )

    def val_dataloader(self) -> DataLoader:
        """Get the validation data loader."""
        return torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=partial(collate_fn, device=self.device),
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self) -> DataLoader:
        """Get the test data loader."""
        return torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=partial(collate_fn, device=self.device),
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def prepare_data(self) -> None:
        """Prepare data (called once per node in DDP)."""
        pass
