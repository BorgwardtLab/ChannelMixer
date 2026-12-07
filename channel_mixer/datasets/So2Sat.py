"""So2Sat dataset for satellite imagery land use classification.

This module provides a So2SatDataset class for loading So2Sat LCZ42
(Local Climate Zones) dataset, which contains multi-spectral satellite
imagery from Sentinel-1 and Sentinel-2.

The dataset structure:
- training.h5, validation.h5, testing.h5 files
- Each h5 file contains:
  - sen1: Sentinel-1 SAR data (N, 32, 32, 8)
  - sen2: Sentinel-2 multispectral data (N, 32, 32, 10)
  - label: One-hot encoded labels (N, 17)

References
----------
Zhu, X. X., et al. "So2Sat LCZ42: A Benchmark Dataset for the Classification
of Global Local Climate Zones." IEEE GRSM, 2020.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from channel_mixer.datasets.cell_dataset import write_json_atomic


class So2SatDataset(Dataset):
    """So2Sat dataset for land use classification from Sentinel-1/2 imagery.

    The dataset contains 32x32 patches with:
    - 8 Sentinel-1 SAR channels (VV, VH polarizations, multiple bands)
    - 10 Sentinel-2 multispectral channels (RGB, NIR, SWIR, etc.)
    - 17 Local Climate Zone classes

    The data is loaded lazily from h5py files for memory efficiency.

    Parameters
    ----------
    data_path : str or Path
        Path to the h5 file (training.h5, validation.h5, or testing.h5)
    transform : callable, optional
        Transform to apply to images after normalization
    cache_dir : str or Path, optional
        Directory to cache normalization statistics. Defaults to parent of data_path.
    include_labels : bool, optional
        Whether to include labels in output. Default True.
    selected_channels : List[int], optional
        Subset of channels to use. Default uses all 18 channels.
        Channels 0-7 are Sentinel-1, channels 8-17 are Sentinel-2.
    intensity_normalization_target : str, optional
        Normalization mode: "image" (per-image) or "channel" (dataset-wide).
        Default is "channel" for consistent scaling.

    Attributes
    ----------
    NUM_CHANNELS : int
        Total number of channels (18 = 8 sen1 + 10 sen2)
    NUM_CLASSES : int
        Number of classes (17 LCZ types)
    IMAGE_SIZE : int
        Spatial size of patches (32x32)
    CLASS_NAMES : list
        Names of the 17 Local Climate Zone classes

    Examples
    --------
    >>> dataset = So2SatDataset("/path/to/So2Sat/training.h5")
    >>> sample = dataset[0]
    >>> sample["images"].shape
    torch.Size([18, 32, 32])
    >>> sample["label"]
    5
    """

    # So2Sat Local Climate Zone class names (17 classes)
    CLASS_NAMES = [
        "Compact high-rise",
        "Compact mid-rise",
        "Compact low-rise",
        "Open high-rise",
        "Open mid-rise",
        "Open low-rise",
        "Lightweight low-rise",
        "Large low-rise",
        "Sparsely built",
        "Heavy industry",
        "Dense trees",
        "Scattered trees",
        "Bush/scrub",
        "Low plants",
        "Bare rock/paved",
        "Bare soil/sand",
        "Water",
    ]

    NUM_CHANNELS = 18  # 8 (Sentinel-1) + 10 (Sentinel-2)
    NUM_CLASSES = 17
    IMAGE_SIZE = 32
    SENTINEL1_CHANNELS = 8
    SENTINEL2_CHANNELS = 10

    def __init__(
        self,
        data_path: Union[str, Path],
        transform: Optional[callable] = None,
        cache_dir: Optional[Union[str, Path]] = None,
        include_labels: bool = True,
        selected_channels: Optional[List[int]] = None,
        intensity_normalization_target: str = "channel",
    ):
        self.data_path = Path(data_path)
        self.transform = transform
        self.cache_dir = Path(cache_dir) if cache_dir else self.data_path.parent
        self.include_labels = include_labels
        self.selected_channels = (
            selected_channels if selected_channels else list(range(self.NUM_CHANNELS))
        )
        self.intensity_normalization_target = intensity_normalization_target

        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")

        # Validate selected channels
        for ch in self.selected_channels:
            if ch < 0 or ch >= self.NUM_CHANNELS:
                raise ValueError(
                    f"Channel index {ch} out of range [0, {self.NUM_CHANNELS})"
                )

        # Open h5 file for lazy loading
        self._h5_file: Optional[h5py.File] = None
        self._sen1: Optional[h5py.Dataset] = None
        self._sen2: Optional[h5py.Dataset] = None
        self._labels_onehot: Optional[h5py.Dataset] = None
        self._length: int = 0

        # Initialize file handles
        self._open_h5_file()

        # Statistics for normalization (computed lazily)
        self._stats: Optional[Dict[str, np.ndarray]] = None

    def _open_h5_file(self) -> None:
        """Open HDF5 file and initialize dataset references."""
        if self._h5_file is not None:
            return  # Already open

        self._h5_file = h5py.File(self.data_path, "r")
        self._sen1 = self._h5_file["sen1"]  # (N, 32, 32, 8)
        self._sen2 = self._h5_file["sen2"]  # (N, 32, 32, 10)
        self._labels_onehot = self._h5_file["label"]  # (N, 17)
        self._length = self._sen1.shape[0]

    def _ensure_open(self) -> None:
        """Ensure HDF5 file is open (needed after pickling for multiprocessing)."""
        if self._h5_file is None:
            self._open_h5_file()

    @property
    def normalization_factors(self) -> Dict[str, np.ndarray]:
        """Get per-channel normalization factors (mean, std).

        These are computed on [0,1]-normalized data and cached to disk.

        Returns
        -------
        dict
            Dictionary with "mean" and "std" arrays of shape (num_selected_channels,)
        """
        if self._stats is None:
            self._stats = self._compute_or_load_stats()

        # Return stats for selected channels only
        selected_mean = self._stats["mean_normalized"][self.selected_channels]
        selected_std = self._stats["std_normalized"][self.selected_channels]

        return {"mean": selected_mean, "std": selected_std}

    @property
    def channel_min_max(self) -> Dict[str, torch.Tensor]:
        """Get per-channel min/max for [0,1] normalization.

        Returns
        -------
        dict
            Dictionary with "min" and "max" tensors of shape (num_selected_channels,)
        """
        if self._stats is None:
            self._stats = self._compute_or_load_stats()

        selected_min = self._stats["min"][self.selected_channels]
        selected_max = self._stats["max"][self.selected_channels]

        return {
            "min": torch.from_numpy(selected_min).float(),
            "max": torch.from_numpy(selected_max).float(),
        }

    def _compute_or_load_stats(self) -> Dict[str, np.ndarray]:
        """Compute or load cached normalization statistics.

        Statistics include:
        - min, max: Per-channel min/max (1st/99th percentiles for robustness)
        - mean_normalized, std_normalized: Mean/std after [0,1] normalization

        Returns
        -------
        dict
            Dictionary containing min, max, mean_normalized, std_normalized arrays
        """
        # Cache file path based on h5 filename
        split_name = self.data_path.stem  # e.g., "training", "validation", "testing"
        cache_path = self.cache_dir / f"so2sat_{split_name}_stats.json"

        if cache_path.exists():
            try:
                with open(cache_path, "r") as f:
                    data = json.load(f)
                return {
                    "min": np.array(data["min"], dtype=np.float32),
                    "max": np.array(data["max"], dtype=np.float32),
                    "mean_normalized": np.array(
                        data["mean_normalized"], dtype=np.float32
                    ),
                    "std_normalized": np.array(
                        data["std_normalized"], dtype=np.float32
                    ),
                }
            except (json.JSONDecodeError, KeyError) as e:
                raise ValueError(
                    f"Cannot read the normalization cache {cache_path}: {e!r}. "
                    "Delete it to recompute the statistics."
                ) from e

        print(f"Computing normalization statistics for {self.data_path.name}...")

        self._ensure_open()

        # Use a uniform random sample for efficiency
        n_total = len(self)
        n_samples = min(10000, n_total)
        indices = np.random.choice(n_total, n_samples, replace=False)

        # Collect samples for percentile computation
        samples = []
        for idx in indices:
            sen1_data = self._sen1[idx]  # (32, 32, 8)
            sen2_data = self._sen2[idx]  # (32, 32, 10)
            image = np.concatenate([sen1_data, sen2_data], axis=-1)  # (32, 32, 18)
            samples.append(image)

        samples = np.stack(samples, axis=0)  # (N, 32, 32, 18)

        # Compute robust min/max using percentiles (handles outliers)
        flat_samples = samples.reshape(-1, self.NUM_CHANNELS)  # (N*32*32, 18)
        channel_min = np.percentile(flat_samples, 1, axis=0).astype(np.float32)
        channel_max = np.percentile(flat_samples, 99, axis=0).astype(np.float32)

        # Ensure min != max to avoid division by zero
        channel_range = channel_max - channel_min
        channel_range = np.maximum(channel_range, 1e-6)

        # Normalize samples to [0,1] using computed min/max
        normalized = (samples - channel_min) / channel_range
        normalized = np.clip(normalized, 0, 1)  # Clip outliers

        # Compute mean/std on normalized data
        mean_normalized = normalized.mean(axis=(0, 1, 2)).astype(np.float32)
        std_normalized = normalized.std(axis=(0, 1, 2)).astype(np.float32)
        std_normalized = np.maximum(std_normalized, 1e-6)  # Avoid zero std

        stats = {
            "min": channel_min,
            "max": channel_max,
            "mean_normalized": mean_normalized,
            "std_normalized": std_normalized,
        }

        # Save cache
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(
            cache_path,
            {
                "min": channel_min.tolist(),
                "max": channel_max.tolist(),
                "mean_normalized": mean_normalized.tolist(),
                "std_normalized": std_normalized.tolist(),
            },
            indent=2,
        )

        print(f"Statistics cached to {cache_path}")
        return stats

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        self._ensure_open()
        return self._length

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, int, str]]:
        """Get a single sample from the dataset.

        Parameters
        ----------
        idx : int
            Index of the sample to retrieve

        Returns
        -------
        dict
            Dictionary containing:
            - "images": torch.Tensor of shape (C, H, W) in float16
            - "idx": int, sample index
            - "cell_id": str, unique identifier for this sample
            - "dataset_name": str, "so2sat"
            - "n_channels": int, number of channels
            - "label": int, class index (0-16), only if include_labels=True
        """
        self._ensure_open()

        # Load data from h5
        sen1_data = self._sen1[idx]  # (32, 32, 8)
        sen2_data = self._sen2[idx]  # (32, 32, 10)

        # Concatenate channels: (32, 32, 18)
        image = np.concatenate([sen1_data, sen2_data], axis=-1).astype(np.float32)

        # Convert one-hot label to class index
        label = int(np.argmax(self._labels_onehot[idx]))

        # Normalize to [0, 1] range
        if self.intensity_normalization_target == "channel":
            # Use precomputed dataset-wide min/max
            if self._stats is None:
                self._stats = self._compute_or_load_stats()

            channel_min = self._stats["min"]
            channel_max = self._stats["max"]
            channel_range = channel_max - channel_min

            image = (image - channel_min) / channel_range
            image = np.clip(image, 0, 1)
        else:
            # Per-image normalization: normalize each image independently
            for c in range(self.NUM_CHANNELS):
                c_min = image[:, :, c].min()
                c_max = image[:, :, c].max()
                if c_max > c_min:
                    image[:, :, c] = (image[:, :, c] - c_min) / (c_max - c_min)
                else:
                    image[:, :, c] = 0

        # Convert to tensor and transpose to (C, H, W)
        image = torch.from_numpy(image).permute(2, 0, 1).float()  # (18, 32, 32)

        # Apply channel selection
        if self.selected_channels != list(range(self.NUM_CHANNELS)):
            image = image[self.selected_channels]

        # Apply transform
        if self.transform is not None:
            image = self.transform(image)

        # Build output dict matching CellDataset format
        outputs = {
            "images": image.half(),
            "idx": idx,
            "cell_id": f"so2sat_{self.data_path.stem}_{idx}",
            "dataset_name": "so2sat",
            "n_channels": len(self.selected_channels),
        }

        if self.include_labels:
            outputs["label"] = label

        return outputs

    def get_channel_names(self) -> List[str]:
        """Get human-readable names for the selected channels.

        Returns
        -------
        list
            List of channel names for the selected channels
        """
        # Full channel names for all 18 channels
        all_channel_names = [
            # Sentinel-1 SAR (8 channels)
            "S1-VV-Re",
            "S1-VV-Im",
            "S1-VH-Re",
            "S1-VH-Im",
            "S1-VV-Amp",
            "S1-VH-Amp",
            "S1-VV-Phase",
            "S1-VH-Phase",
            # Sentinel-2 MSI (10 channels)
            "S2-B2-Blue",
            "S2-B3-Green",
            "S2-B4-Red",
            "S2-B5-RE1",
            "S2-B6-RE2",
            "S2-B7-RE3",
            "S2-B8-NIR",
            "S2-B8A-NIR2",
            "S2-B11-SWIR1",
            "S2-B12-SWIR2",
        ]

        return [all_channel_names[i] for i in self.selected_channels]

    def __getstate__(self):
        """Prepare state for pickling (needed for multiprocessing DataLoader)."""
        state = self.__dict__.copy()
        # Close and remove h5 file references - they'll be reopened in worker
        state["_h5_file"] = None
        state["_sen1"] = None
        state["_sen2"] = None
        state["_labels_onehot"] = None
        return state

    def __setstate__(self, state):
        """Restore state after unpickling."""
        self.__dict__.update(state)
        # File will be reopened lazily via _ensure_open()

    def __del__(self):
        """Close h5 file on deletion."""
        if hasattr(self, "_h5_file") and self._h5_file is not None:
            try:
                self._h5_file.close()
            except Exception:
                pass  # Ignore errors during cleanup


def get_so2sat_dataloaders(
    data_dir: Union[str, Path],
    batch_size: int = 32,
    num_workers: int = 4,
    train_transform: Optional[callable] = None,
    val_transform: Optional[callable] = None,
    selected_channels: Optional[List[int]] = None,
) -> Tuple[torch.utils.data.DataLoader, ...]:
    """Create DataLoaders for So2Sat train/val/test splits.

    This is a convenience function for creating standard DataLoaders
    for all three So2Sat splits.

    Parameters
    ----------
    data_dir : str or Path
        Directory containing training.h5, validation.h5, testing.h5
    batch_size : int, optional
        Batch size for DataLoaders. Default 32.
    num_workers : int, optional
        Number of worker processes. Default 4.
    train_transform : callable, optional
        Transform for training data
    val_transform : callable, optional
        Transform for validation/test data
    selected_channels : List[int], optional
        Subset of channels to use

    Returns
    -------
    tuple
        (train_loader, val_loader, test_loader)
    """
    data_dir = Path(data_dir)

    train_dataset = So2SatDataset(
        data_path=data_dir / "training.h5",
        transform=train_transform,
        cache_dir=data_dir,
        selected_channels=selected_channels,
    )

    val_dataset = So2SatDataset(
        data_path=data_dir / "validation.h5",
        transform=val_transform,
        cache_dir=data_dir,
        selected_channels=selected_channels,
    )

    test_dataset = So2SatDataset(
        data_path=data_dir / "testing.h5",
        transform=val_transform,
        cache_dir=data_dir,
        selected_channels=selected_channels,
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader
