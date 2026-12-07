"""Base dataset classes for cell microscopy data."""

import json
import os
import pickle
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torchvision import datasets, transforms
from tqdm import tqdm

from channel_mixer.datasets import transforms as data_transforms


def write_json_atomic(path: str, data, **kwargs) -> None:
    """Write data as JSON to path so that readers never see a partial file.

    The data goes to a process-specific temporary file that is then renamed, which
    matters when several DDP ranks create the same cache file.
    """
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w") as f:
        json.dump(data, f, **kwargs)
    os.replace(tmp_path, path)


class HierarchicalImageFolder(datasets.ImageFolder):
    """ImageFolder with support for hierarchical directory-based labels.

    This class extends torchvision's ImageFolder to support multi-level
    label hierarchies based on the directory structure.

    Parameters
    ----------
    root : str
        Root directory path.
    label_depth : int, optional
        Which level to use for labels. 0 returns all levels combined,
        1 uses top level, 2 uses second level, etc. Counted from the
        image file upwards in the directory tree. Default is 1.
    transform : callable, optional
        Transform to apply to images.
    **kwargs
        Additional arguments passed to ImageFolder.

    Attributes
    ----------
    label_depth : int
        The hierarchy level used for labels.
    label_to_idx : dict
        Mapping from label names to indices.
    classes : list
        List of class names.
    hierarchical_labels : list, optional
        Labels at each hierarchy level (only when label_depth=0).
    hierarchical_classes : list, optional
        Class names at each hierarchy level (only when label_depth=0).
    """

    def __init__(
        self,
        root: str,
        label_depth: int = 1,
        transform: Optional[Callable] = None,
        **kwargs,
    ) -> None:
        self.label_depth = label_depth
        super().__init__(root, transform=transform, **kwargs)

        # Remap the labels based on hierarchy if a hierarchy is present
        try:
            self._remap_labels()
        except ValueError:
            pass

    def _remap_labels(self):
        """Remap labels based on label_depth"""
        # Extract hierarchical info from paths
        hierarchical_samples = []
        for path, _ in self.samples:
            path_obj = Path(path)
            # Get all parent directories (excluding root and filename)
            parents = list(path_obj.relative_to(self.root).parents)[
                :-1
            ]  # [:-1] excludes '.'
            parents.reverse()  # Now ordered from root to file
            hierarchical_samples.append(parents)

        # Create new label mapping based on depth
        if self.label_depth == 0:
            # Return all levels as separate label tuples for multi-task learning
            # Each level gets its own label mapping
            self.hierarchical_labels = []
            self.hierarchical_label_to_idx = []
            self.hierarchical_classes = []

            # Determine number of levels
            max_depth = max(len(sample) for sample in hierarchical_samples)

            # Create label mappings for each level
            for level in range(max_depth):
                level_labels = []
                for sample in hierarchical_samples:
                    if level < len(sample):
                        level_labels.append(str(sample[level]).split("/")[-1])
                    else:
                        level_labels.append("unknown")  # Handle variable depth

                unique_labels = sorted(set(level_labels))
                label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}

                self.hierarchical_label_to_idx.append(label_to_idx)
                self.hierarchical_classes.append(unique_labels)
                self.hierarchical_labels.append(
                    [label_to_idx[label] for label in level_labels]
                )

            # For backward compatibility, use first level as primary
            self.label_to_idx = self.hierarchical_label_to_idx[0]
            self.class_to_idx = self.label_to_idx
            self.classes = self.hierarchical_classes[0]

            # Store targets as a numpy array of shape (n_samples, n_tasks)

            self.targets = np.array(
                self.hierarchical_labels
            ).T  # Transpose to (samples, tasks)

            # Store samples with targets as numpy array (not tuple)
            self.samples = [
                (path, self.targets[i]) for i, (path, _) in enumerate(self.samples)
            ]

        else:
            # Use specific level counting from bottom (image file) upwards
            try:
                # Index from the end: -1 is bottom, -2 is second from bottom, etc.
                new_labels = [
                    str(sample[-self.label_depth]).split("/")[-1]
                    for sample in hierarchical_samples
                ]
            except IndexError:
                raise ValueError(
                    f"label_depth={self.label_depth} exceeds the hierarchy depth in your dataset"
                )

            # Create label to index mapping
            unique_labels = sorted(set(new_labels))
            self.label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
            self.class_to_idx = self.label_to_idx  # Keep this for compatibility
            self.classes = unique_labels

            # Update samples with new labels
            self.samples = [
                (path, self.label_to_idx[label])
                for (path, _), label in zip(self.samples, new_labels)
            ]
            self.targets = [s[1] for s in self.samples]


class CellDataset(HierarchicalImageFolder):
    """Dataset for handling multichannel microscopy data.

    This dataset class handles loading and preprocessing of multichannel image data.

    Parameters
    ----------
    data_path : str
        Path to the image dataset directory
    cache_path : Optional[str], optional
        Path to cache directory. If None, no cache is read or written.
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
    include_labels : bool, optional
        Whether to include labels in the dataset, by default True
    device : str, optional
        Device to use for computations, by default "cpu"
    intensity_normalization_target : Optional[str], optional
        Target for intensity normalization, by default None
    """

    def __init__(
        self,
        data_path: str,
        cache_path: Optional[str] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        selected_channels: Optional[List[int]] = None,
        center_crop: bool = False,
        fraction_for_mean_std: float = 0.1,
        include_labels: bool = True,
        device: str = "cpu",
        intensity_normalization_target: Optional[str] = "image",
        **kwargs,
    ) -> None:
        self.dataset_paths = data_path
        # Only set process_path to None if not already set by subclass
        if not hasattr(self, "process_path"):
            self.process_path = None

        super().__init__(
            root=self.dataset_paths,
            transform=transform,
            target_transform=target_transform,
            **kwargs,
        )

        self.cache_path = cache_path
        self.cache_file = os.path.basename(self.cache_path) if self.cache_path else None
        # Create cache folder if it does not exist
        if self.cache_path:
            os.makedirs(self.cache_path, exist_ok=True)

        self.selected_channels = selected_channels
        self.center_crop = center_crop
        self.include_labels = include_labels
        self.device = device
        self.intensity_normalization_target = intensity_normalization_target
        self.target_transform = target_transform

        if selected_channels is None:
            # If no channels are selected, use all channels in the images
            _sample_img = self._read_data(idx=0)[0]
            # NOTE: Assumes H,W,C layout
            self.selected_channels = list(range(_sample_img.shape[-1]))

        # If not done already, compute normalization factors and sotre them in self
        self._compute_normalization_factors(fraction_for_mean_std)

    def __repr__(self) -> str:
        return (
            f"CellDataset(dataset_paths={self.dataset_paths}, "
            f"cache_path={self.cache_path}, "
            f"selected_channels={self.selected_channels}, "
            f"center_crop={self.center_crop}, "
            f"include_labels={self.include_labels}, "
            f"device={self.device}, "
            f"intensity_normalization_target={self.intensity_normalization_target})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    def _compute_normalization_factors(self, fraction: float = 0.1) -> None:
        """Compute normalization factors for the dataset.

        Parameters
        ----------
        fraction : float, optional
            Fraction of data to use for computing mean and std, by default 0.1
        """
        if self.intensity_normalization_target not in ("image", "channel"):
            raise ValueError(
                "intensity_normalization_target must be 'image' or 'channel', got "
                f"{self.intensity_normalization_target!r}"
            )

        filename = (
            os.path.join(self.cache_path, self.cache_file + "_norm_factors.json")
            if self.cache_path and self.cache_file
            else None
        )
        if filename and os.path.isfile(filename):
            with open(filename, "r") as f:
                norm_factors = json.load(f)

            if "channel_min" in norm_factors:
                self.channel_min_max = {
                    "min": torch.tensor(norm_factors["channel_min"]),
                    "max": torch.tensor(norm_factors["channel_max"]),
                }

            self.normalization_factors = {
                "mean": torch.tensor(norm_factors["mean"]),
                "std": torch.tensor(norm_factors["std"]),
            }

            channel_list = self.selected_channels.copy()
            if len(channel_list) > len(self.channel_min_max["max"]):
                raise ValueError(
                    "Number of selected channels exceeds channels in cached norm_factors. Remove the cache file or recompute without cache."
                )

            try:
                self.channel_min_max["min"] = self.channel_min_max["min"][channel_list]
                self.channel_min_max["max"] = self.channel_min_max["max"][channel_list]
            except IndexError:
                self.channel_min_max["min"] = self.channel_min_max["min"]
                self.channel_min_max["max"] = self.channel_min_max["max"]

            self.normalization_factors["mean"] = self.normalization_factors["mean"][
                channel_list
            ]
            self.normalization_factors["std"] = self.normalization_factors["std"][
                channel_list
            ]

            return

        fst_moment, snd_moment, pixel_count = None, None, 0

        # Shuffle indices to get a better estimate
        shuffled_indices = np.random.permutation(len(self))
        shuffled_indices = shuffled_indices[: int(len(self) * fraction)]

        # Check for all-zero channels, e.g., caused by zero padding (as in CHAMMI)
        # Only the first image is checked: a known limitation, kept because the paper
        # models were trained with it (README: Known limitations kept from the paper).
        image_tensor = self._read_data(idx=0)[0]
        all_zero_channels = (image_tensor == 0).all(dim=(0, 1))
        if torch.any(all_zero_channels):
            zero_channel_indices = torch.where(all_zero_channels)[0].tolist()
        else:
            zero_channel_indices = None
        if self.intensity_normalization_target == "channel":
            first_iter = True
            for idx in tqdm(shuffled_indices, desc="Computing max and min per channel"):
                image_tensor = self._read_data(idx)[0]
                # Remove zero_channel_indices from image_tensor if they exist
                if zero_channel_indices is not None and len(zero_channel_indices) > 0:
                    # Remove (drop) channels by index, keep the rest
                    keep_indices = [
                        i
                        for i in range(image_tensor.shape[-1])
                        if i not in zero_channel_indices
                    ]
                    image_tensor = image_tensor[:, :, keep_indices]
                # Remove the batch dimension if present
                if image_tensor.dim() == 4:
                    image_tensor = image_tensor.squeeze(0)

                # Create spatial mask: exclude pixels where ALL channels are zero (spatial padding)
                spatial_valid = (image_tensor != 0).any(dim=-1)  # (H, W)
                valid_pixels = image_tensor[spatial_valid]  # (N_valid, C)

                if first_iter:
                    if valid_pixels.numel() > 0:
                        channel_max = valid_pixels.max(dim=0)[0]
                        channel_min = valid_pixels.min(dim=0)[0]
                        first_iter = False
                else:
                    if valid_pixels.numel() > 0:
                        channel_max = torch.maximum(
                            channel_max, valid_pixels.max(dim=0)[0]
                        )
                        channel_min = torch.minimum(
                            channel_min, valid_pixels.min(dim=0)[0]
                        )

            self.channel_min_max = {"min": channel_min, "max": channel_max}

            print(f"min and max over channels: {channel_min}, {channel_max}")
        else:
            # Even if we don't use the channelwise normalization, we need defined values to use the variable in the function call to 'utils.normalize_tensor_0_to_1'
            self.channel_min_max = {
                "min": torch.full((len(self.selected_channels),), 0.0),
                "max": torch.full((len(self.selected_channels),), 255.0),
            }

        for idx in tqdm(shuffled_indices, desc="Computing normalization factors"):
            image_tensor = self._read_data(idx)[0]
            # Remove zero_channel_indices from image_tensor if they exist
            if zero_channel_indices is not None and len(zero_channel_indices) > 0:
                # Remove (drop) channels by index, keep the rest
                keep_indices = [
                    i
                    for i in range(image_tensor.shape[-1])
                    if i not in zero_channel_indices
                ]
                image_tensor = image_tensor[:, :, keep_indices]

            # Remove the batch dimension if present
            if image_tensor.dim() == 4:
                image_tensor = image_tensor.squeeze(0)

            image_tensor = image_tensor.float()
            if self.center_crop:
                image = image_tensor.permute(2, 0, 1)
                transform = transforms.CenterCrop(self.center_crop)
                image = transform(image)
                image_tensor = image.permute(1, 2, 0)

            image_tensor = data_transforms.normalize_tensor_0_to_1(
                image_tensor,
                intensity_normalization_target=self.intensity_normalization_target,
                channel_min_max=self.channel_min_max,
            )

            if fst_moment is None:
                fst_moment = torch.zeros(
                    image_tensor.shape[2], device=image_tensor.device
                )
                snd_moment = torch.zeros(
                    image_tensor.shape[2], device=image_tensor.device
                )

            # Create spatial mask: True where ANY channel is non-zero at that location.
            # This excludes padded regions where all channels are zero, while keeping
            # real biological zeros.
            spatial_valid = (image_tensor != 0).any(dim=-1)  # (H, W)

            pixel_count += torch.sum(spatial_valid).item()

            # Apply mask to stats computation - only include non-padded pixels
            masked_image = image_tensor[spatial_valid]  # (N_valid, C)
            stats_sum = torch.sum(masked_image, dim=0)
            fst_moment += stats_sum
            snd_moment += torch.sum(masked_image**2, dim=0)

        mean = fst_moment / pixel_count
        std = torch.sqrt(snd_moment / pixel_count - mean**2)

        # Handle normalization for all-zero channels to avoid division by zero
        # Extend mean, std, min, and max to match the original number of channels, filling in 0/1 for zero_channel_indices
        if zero_channel_indices is not None and len(zero_channel_indices) > 0:
            n_total_channels = len(zero_channel_indices) + mean.shape[0]
            new_mean = torch.zeros(
                n_total_channels, dtype=mean.dtype, device=mean.device
            )
            new_std = torch.ones(n_total_channels, dtype=std.dtype, device=std.device)
            new_min = torch.zeros(
                n_total_channels,
                dtype=self.channel_min_max["min"].dtype,
                device=self.channel_min_max["min"].device,
            )
            new_max = 255 * torch.ones(
                n_total_channels,
                dtype=self.channel_min_max["max"].dtype,
                device=self.channel_min_max["max"].device,
            )

            non_zero_indices = [
                i for i in range(n_total_channels) if i not in zero_channel_indices
            ]
            # Fill computed stats for nonzero indices
            new_mean[non_zero_indices] = mean
            new_std[non_zero_indices] = std
            # Zero channel indices already set to 0/1
            mean = new_mean
            std = new_std
            if self.intensity_normalization_target == "channel":
                new_min[non_zero_indices] = self.channel_min_max["min"]
                new_max[non_zero_indices] = self.channel_min_max["max"]
                self.channel_min_max["min"] = new_min
                self.channel_min_max["max"] = new_max

        if self.cache_path and filename:
            write_json_atomic(
                filename,
                {
                    "mean": mean.tolist(),
                    "std": std.tolist(),
                    "channel_min": self.channel_min_max["min"].tolist(),
                    "channel_max": self.channel_min_max["max"].tolist(),
                },
            )

        self.normalization_factors = {
            "mean": mean,
            "std": std,
        }

    def _read_data(self, idx: int) -> Tuple[np.ndarray, int, str, int]:
        if torch.is_tensor(idx):
            idx = idx.tolist()  # convert tensor to list

        # ImageFolder dataset path
        path, target = self.samples[idx]
        sample = self.loader(path)

        # Convert PIL Image to tensor
        if self.transform:
            sample = self.transform(sample)

        # Extract cell_id from filename
        cell_id = os.path.splitext(os.path.basename(path))[0]

        # Get number of channels from the sample
        if isinstance(sample, torch.Tensor):
            n_channels = sample.shape[-1] if sample.ndim == 3 else 1
        else:
            # PIL Image or numpy array
            n_channels = (
                sample.shape[-1]
                if hasattr(sample, "shape") and len(sample.shape) == 3
                else 3
            )

        return sample, target, cell_id, n_channels

    def _load_or_create_cache(
        self, cache_path: Path, idx: int, max_retries: int = 5, retry_delay: float = 1.0
    ):
        """
        Load cached data with atomic writes and robust error handling.

        This method handles race conditions in multi-worker DataLoaders by:
        1. Using atomic writes (temp file + rename) to prevent partial file reads
        2. Retrying loads with exponential backoff for slow filesystem issues
        3. Falling back to regenerating data if cache is corrupted
        4. Cleaning up corrupted cache files

        Parameters
        ----------
        cache_path : Path
            Path to the cache file
        idx : int
            Dataset index for data regeneration
        max_retries : int
            Maximum number of retry attempts for loading
        retry_delay : float
            Initial delay between retries (doubles each retry)

        Returns
        -------
        loaded_data : tuple
            The loaded or regenerated data tuple
        """
        # Try to load from cache with retries
        for attempt in range(max_retries):
            if cache_path.exists():
                try:
                    # Check if file has non-zero size before loading
                    if cache_path.stat().st_size == 0:
                        raise EOFError("Cache file is empty")

                    loaded_data = torch.load(cache_path, weights_only=False)
                    return loaded_data

                except (
                    EOFError,
                    RuntimeError,
                    pickle.UnpicklingError,
                    PermissionError,
                    OSError,
                ) as e:
                    # File might be incomplete, corrupted, or temporarily inaccessible
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay * (2**attempt))
                        continue
                    else:
                        # All retries exhausted — for transient FS errors, just re-raise
                        if isinstance(e, (PermissionError, OSError)):
                            raise
                        # For data corruption, delete and regenerate
                        try:
                            cache_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                        break
            else:
                break

        # Cache doesn't exist or was corrupted - regenerate data
        loaded_data = self._read_data(idx)

        # Save to cache using atomic write (temp file + rename)
        # This prevents other workers from reading partially written files
        try:
            # Create temp file in same directory for atomic rename
            fd, tmp_path = tempfile.mkstemp(
                suffix=".pt.tmp", dir=cache_path.parent, prefix=f"data_{idx}_"
            )
            os.close(fd)  # Close the file descriptor, we'll use torch.save

            try:
                torch.save(loaded_data, tmp_path)
                # Atomic rename - if this succeeds, the file is complete
                os.replace(tmp_path, cache_path)
            except Exception:
                # Clean up temp file on any error
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                # Don't re-raise - we still have loaded_data to return

        except OSError:
            # Temp file creation failed - just continue without caching
            pass

        return loaded_data

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.process_path is None:
            loaded_data = self._read_data(idx)
        else:
            current_path = self.process_path / f"data_{idx}.pt"
            loaded_data = self._load_or_create_cache(current_path, idx)
        if len(loaded_data) == 4:
            image_tensor, target, cell_id, n_channels = loaded_data
        else:
            image_tensor, target, cell_id = loaded_data
            n_channels = image_tensor.shape[-1]

        # Remove the batch dimension if present
        if image_tensor.dim() == 4:
            image_tensor = image_tensor.squeeze(0)

        if self.center_crop:
            image = image_tensor.permute(2, 0, 1)
            transform = transforms.CenterCrop(self.center_crop)
            image = transform(image)
            image_tensor = image.permute(1, 2, 0)

        image_tensor = data_transforms.normalize_tensor_0_to_1(
            image_tensor,
            intensity_normalization_target=self.intensity_normalization_target,
            channel_min_max=self.channel_min_max,
        )

        if self.selected_channels is None:
            self.selected_channels = list(range(image_tensor.shape[2]))

        # Check for NaN values
        if data_transforms.check_nan(image_tensor):
            return None

        else:
            # Ensure no extra batch dimensions before final processing
            if image_tensor.dim() == 4:
                image_tensor = image_tensor.squeeze(0)
            image = image_tensor.half().permute(2, 0, 1)
            image = image[self.selected_channels]

            if self.transform is not None:
                image = self.transform(image)

            if self.target_transform is not None:
                target = self.target_transform(target)

            outputs = {
                "images": image,
                "idx": idx,
                "cell_id": cell_id,
                "dataset_name": cell_id,  # Same as dataset_id for CHAMMI datasets
                "n_channels": n_channels,
            }

            if self.include_labels:
                # Label can be a single value or a tuple (for multi-task with label_depth=0)
                outputs["label"] = target

            return outputs
