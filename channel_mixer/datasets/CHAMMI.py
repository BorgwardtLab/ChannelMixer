"""CHAMMI dataset loader for cell microscopy analysis."""

# Portions adapted from MorphEm, Copyright (c) 2023 Broad Institute (MIT).
# See licenses/MorphEm-MIT.txt. Modified for ChannelMixer dataset loading.
import os
from copy import deepcopy
from typing import Any, Callable, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import skimage.io
import torch

from channel_mixer.datasets.cell_dataset import CellDataset

########################################################
## Re-arrange channels from tape format to stack tensor
## Taken from here:
## https://github.com/broadinstitute/MorphEm/blob/a5c3f38045d7d0b33404a1225bb1dc181edb4d73/morphem/folded_dataset.py#L23C1-L44C1
########################################################


def check_and_get_matched_split(split: str, metadata: pd.DataFrame) -> str:
    """Check if split is valid and return the matched split name.

    Parameters
    ----------
    split : str
        The split name to validate (case-insensitive).
    metadata : pd.DataFrame
        DataFrame containing a 'train_test_split' column.

    Returns
    -------
    str
        The matched split name from the metadata.

    Raises
    ------
    ValueError
        If the split is not found in the metadata.
    """
    splits = [str(x) for x in metadata.train_test_split.unique()]
    splits_lower = [s.lower() for s in splits]
    if split.lower() not in splits_lower:
        raise ValueError(
            f"Invalid split variable. self.split is {split}, "
            f"but should be one of {splits}."
        )
    matched_split = splits[splits_lower.index(split.lower())]
    return matched_split


def fold_channels(image: np.ndarray, channel_width: int) -> np.ndarray:
    """Fold channels from tape format to stack tensor.

    Parameters
    ----------
    image : np.ndarray
        Input image in tape format with shape (h, w * c).
    channel_width : int
        Width of each channel.

    Returns
    -------
    np.ndarray
        Output image with shape (h, w, c).
    """
    # Expected input image shape: (h, w * c)
    # Output image shape: (h, w, c)
    return np.reshape(image, (image.shape[0], channel_width, -1), order="F")


########################################################
# Dataset class adapted from
# https://github.com/broadinstitute/MorphEm/blob/a5c3f38045d7d0b33404a1225bb1dc181edb4d73/morphem/folded_dataset.py#L50C7-L50C24
########################################################


class ChammiDataset(CellDataset):
    """Dataset for handling CHAMMI multichannel image data.

    This dataset class handles loading and preprocessing of CHAMMI multichannel
    image data with metadata-driven data access. It extends CellDataset to
    support CSV-based metadata and CHAMMI-specific image format handling.

    Based on the CHAMMI benchmark dataset from:

    - GitHub: https://github.com/broadinstitute/MorphEm.git
    - Paper: Chen, Zitong Sam, et al. "CHAMMI: A benchmark for channel-adaptive
      models in microscopy imaging." Advances in Neural Information Processing
      Systems 36 (2023): 19700-19713. https://arxiv.org/pdf/2310.19224

    Parameters
    ----------
    image_path : str
        Path to the image data directory.
    metadata_csv_path : str
        Path to the CSV file containing metadata.
    target_label_name : str, optional
        Name of the column in metadata CSV to use as labels. Default is 'Label'.
    split : str, optional
        Dataset split to use ('train', 'test', etc.). Default is None.
    cache_path : str, optional
        Path to cache directory. Default is None.
    transform : callable, optional
        Transform to apply to images. Default is None.
    target_transform : callable, optional
        Transform to apply to targets. Default is None.
    selected_channels : list of int, optional
        List of selected channel indices. Default is None.
    center_crop : bool, optional
        Whether to apply center cropping. Default is False.
    fraction_for_mean_std : float, optional
        Fraction of data to use for computing mean and std. Default is 0.1.
    include_labels : bool, optional
        Whether to include labels in the dataset. Default is True.
    device : str, optional
        Device to use for computations. Default is "cpu".
    intensity_normalization_target : str, optional
        Target for intensity normalization. Default is None.
    max_channels : int, optional
        Maximum number of channels for padding. Default is 0.
    label_mapper : dict, optional
        Optional mapping from label string to integer id. Default is None.
    **kwargs
        Additional keyword arguments passed to parent class.

    Attributes
    ----------
    image_path : str
        Path to the image data directory.
    split : str or None
        Dataset split name.
    metadata : pd.DataFrame
        Metadata DataFrame.
    label_to_index : dict
        Mapping from label strings to indices.
    index_to_label : dict
        Mapping from indices to label strings.
    classes : list
        List of unique class labels.
    """

    def __init__(
        self,
        image_path: str,
        metadata_csv_path: str,
        target_label_name: str = "Label",
        split: Optional[str] = None,
        cache_path: Optional[str] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        selected_channels: Optional[List[int]] = None,
        center_crop: bool = False,
        fraction_for_mean_std: float = 0.1,
        include_labels: bool = True,
        device: str = "cpu",
        intensity_normalization_target: Optional[str] = "image",
        max_channels: Optional[int] = 0,
        label_mapper: Optional[dict] = None,
        **kwargs,
    ) -> None:
        self.image_path = image_path
        self.split = split
        self.base_path = os.path.dirname(image_path)
        self.dataset_name = image_path.split("/")[-1]
        if self.dataset_name not in ["Allen", "CP", "HPA"]:
            raise ValueError(
                f"image_path needs to point to one of 'HPA', 'CP' or 'Allen', but is {self.image_path}"
            )
        self.dataset_id_map = {"Allen": 0, "CP": 1, "HPA": 2}
        self.dataset_id = torch.tensor(self.dataset_id_map[self.dataset_name])

        self.metadata = pd.read_csv(metadata_csv_path)
        if self.split is not None:
            self.split = check_and_get_matched_split(self.split, self.metadata)
            # filter based on split
            self.metadata = self.metadata[
                self.metadata["train_test_split"] == self.split
            ].reset_index(drop=True)

        self.target_label_name = target_label_name
        self.max_channels = max_channels
        # Build label encoder if labels are available
        self.label_mapper = label_mapper
        self.label_to_index: dict[str, int] = {}
        self.index_to_label: dict[int, str] = {}
        if (
            self.target_label_name is not None
            and self.target_label_name in self.metadata.columns
        ):
            unique_labels = (
                self.metadata[self.target_label_name]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )
            # Keep deterministic ordering
            unique_labels = sorted(unique_labels)
            if self.label_mapper is None:
                self.label_to_index = {lbl: i for i, lbl in enumerate(unique_labels)}
            else:
                self.label_to_index = {
                    lbl: self.label_mapper[lbl] for lbl in unique_labels
                }

            self.index_to_label = {i: lbl for lbl, i in self.label_to_index.items()}
            # Torch vision datasets convention
            self.classes = unique_labels
            self.class_to_idx = self.label_to_index

        # Construct self.samples tuples containing file_path and labels (if any) to be consistent with pytorch ImageFolder class
        self._samples = self._create_samples()
        # Use deepcopy to prevent overwriting of self.samples in the parent class
        self.samples = deepcopy(self._samples)

        super().__init__(
            data_path=image_path,
            cache_path=cache_path,
            transform=transform,
            target_transform=target_transform,
            selected_channels=selected_channels,
            center_crop=center_crop,
            fraction_for_mean_std=fraction_for_mean_std,
            include_labels=include_labels,
            device=device,
            intensity_normalization_target=intensity_normalization_target,
        )
        # Restore self.samples, which the parent ImageFolder class overwrites
        self.samples = deepcopy(self._samples)

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns
        -------
        int
            Number of samples
        """
        return len(self.metadata)

    def _create_samples(self) -> List[Tuple[str, Optional[Any]]]:
        """Create samples list from metadata DataFrame.

        Returns
        -------
        List[Tuple[str, Optional[Any]]]
            List of tuples containing (file_path, label)
        """
        samples = []
        for idx, fname in enumerate(self.metadata["file_path"]):
            if self.target_label_name is None:
                t = (fname, None)
            else:
                t = (fname, self.metadata.loc[idx, self.target_label_name])
            samples.append(t)
        return samples

    def _read_data(self, idx: int) -> Tuple[np.ndarray, Optional[int], str, None]:
        """Read and preprocess image data for a given index.

        Parameters
        ----------
        idx : int
            Index of the sample to read

        Returns
        -------
        Tuple[np.ndarray, Optional[int], str, None]
            Tuple containing:
            - Processed image array with shape (H, W, C)
            - Label index if available, else None
            - Image file path
            - None (placeholder for compatibility)
        """
        img_path = os.path.join(self.base_path, self.metadata.loc[idx, "file_path"])
        channel_width = self.metadata.loc[idx, "channel_width"]
        image = skimage.io.imread(img_path)
        image_np = fold_channels(image, channel_width)

        # Resize to square to handle non-square images (e.g., Allen: 238×374)
        # This ensures consistent aspect ratio handling across train/val/test.
        # The distortion is uniform and learned by the model during training.
        h, w, c = image_np.shape
        if h != w:
            target_size = max(h, w)
            image_np = cv2.resize(
                image_np, (target_size, target_size), interpolation=cv2.INTER_LINEAR
            )

        if self.target_label_name is not None:
            raw_label = self.metadata.loc[idx, self.target_label_name]
            # Convert to string to ensure matching encoder keys
            raw_label = str(raw_label)
            if self.label_to_index:
                labels = self.label_to_index.get(raw_label)
                if labels is None:
                    # Unknown label at inference time; add to mapping
                    new_id = max(self.index_to_label.keys(), default=-1) + 1
                    self.label_to_index[raw_label] = new_id
                    self.index_to_label[new_id] = raw_label
                    labels = new_id
            else:
                # No encoder present; return None to avoid downstream issues
                labels = None
        else:
            labels = None

        # Pad channels to match max_channels
        image_tensor = torch.from_numpy(np.ascontiguousarray(image_np)).float()
        current_channels = image_tensor.shape[-1]
        if current_channels < self.max_channels:
            pad_shape = list(image_tensor.shape[:-1]) + [
                self.max_channels - current_channels
            ]
            pad_tensor = torch.zeros(pad_shape, dtype=image_tensor.dtype)
            image_tensor = torch.cat([image_tensor, pad_tensor], dim=-1)
        # Return cell_id as string (consistent with other datasets) and current_channels
        cell_id = f"{self.dataset_name}_{idx}"
        return image_tensor, labels, cell_id, current_channels
