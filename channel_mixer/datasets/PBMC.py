"""PBMC dataset loader for cell microscopy analysis."""

import os
from typing import Callable, List, Optional, Tuple

import torch
from tifffile import imread

from channel_mixer.datasets.cell_dataset import CellDataset


class PBMCDataset(CellDataset):
    """Dataset for handling multichannel image data from the PBMC dataset.

    This class loads and preprocesses multichannel cell images from the
    PBMC (Peripheral Blood Mononuclear Cells) dataset.

    Parameters
    ----------
    image_path : str
        Path to the image data directory.
    cache_path : str, optional
        Path to cache directory. If None, no cache is read or written.
    transform : callable, optional
        Transform to apply to images.
    target_transform : callable, optional
        Transform to apply to targets.
    selected_channels : list of int, optional
        List of selected channel indices.
    center_crop : bool, optional
        Whether to apply center cropping. Default is False.
    fraction_for_mean_std : float, optional
        Fraction of data to use for computing mean and std. Default is 0.1.
    include_labels : bool, optional
        Whether to include labels in the dataset. Default is True.
    device : str, optional
        Device to use for computations. Default is "cpu".
    intensity_normalization_target : str, optional
        Target for intensity normalization. Default is "image".
    task_label : str, optional
        Task label to use for classification. Can be "cell_type", "treatment",
        or "donor". Default is "cell_type".
    **kwargs
        Additional keyword arguments passed to parent class.

    Attributes
    ----------
    task_dict : dict
        Mapping from task names to label depth indices.
    label_depth : int
        The depth in the label hierarchy to use for classification.
    """

    def __init__(
        self,
        image_path: str,
        cache_path: Optional[str] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        selected_channels: Optional[List[int]] = None,
        center_crop: bool = False,
        fraction_for_mean_std: float = 0.1,
        include_labels: bool = True,
        device: str = "cpu",
        intensity_normalization_target: Optional[str] = "image",
        task_label: str = "cell_type",
        **kwargs,
    ) -> None:
        self.cache_path = cache_path
        self.cache_file = os.path.basename(self.cache_path) if self.cache_path else None
        self.selected_channels = selected_channels
        self.center_crop = center_crop
        self.include_labels = include_labels
        self.device = device
        self.intensity_normalization_target = intensity_normalization_target
        self.task_label = task_label if task_label is not True else "cell_type"
        self.task_dict = {
            "all": 0,
            "cell_type": 1,
            "treatment": 2,
            "donor": 3,
        }
        self.label_depth = (
            self.task_dict[self.task_label]
            if self.include_labels and "test" in image_path.lower()
            else 1
        )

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
            label_depth=self.label_depth,
        )

    def _read_data(self, idx: int) -> Tuple[torch.Tensor, int, str, int]:
        """Read and return image data for a given index.

        Parameters
        ----------
        idx : int
            Index of the sample to read.

        Returns
        -------
        image : torch.Tensor
            Image tensor with shape (H, W, C).
        target : int
            Target label for the sample.
        cell_id : str
            Unique identifier for the cell (string representation of index).
        current_channels : int
            Number of channels in the image (without any padding).
        """
        path, target = self.samples[idx]
        image_np = imread(path)
        image_tensor = torch.tensor(image_np).to(float)
        current_channels = image_tensor.shape[-1]

        return image_tensor, target, f"pbmc_{idx}", current_channels

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns
        -------
        int
            Number of samples.
        """
        return len(self.samples)
