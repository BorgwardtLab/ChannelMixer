"""Channel padding utilities for multi-dataset pretraining.

This module provides wrappers and transforms to ensure consistent channel counts
and image dimensions across datasets with different imaging configurations.
"""

from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class ChannelPaddingTransform:
    """Transform that pads image channels to a target number.

    Can be applied to images in (C, H, W) or (H, W, C) format.

    Parameters
    ----------
    target_channels : int
        Target number of channels after padding.
    pad_value : float, optional
        Value to use for padding. Default is 0.0.
    channel_dim : int, optional
        Dimension of channels (0 for CHW, -1 for HWC). Default is 0.

    Attributes
    ----------
    target_channels : int
        Target number of channels.
    pad_value : float
        Padding value.
    channel_dim : int
        Channel dimension index.
    """

    def __init__(
        self,
        target_channels: int,
        pad_value: float = 0.0,
        channel_dim: int = 0,
    ) -> None:
        self.target_channels = target_channels
        self.pad_value = pad_value
        self.channel_dim = channel_dim

    def __call__(self, image: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """Pad image to target channels.

        Parameters
        ----------
        image : torch.Tensor
            Input image tensor.

        Returns
        -------
        padded_image : torch.Tensor
            Image padded to target number of channels.
        original_channels : int
            Original channel count before padding.
        """
        current_channels = image.shape[self.channel_dim]

        if current_channels >= self.target_channels:
            return image, current_channels

        # Calculate padding shape
        pad_size = self.target_channels - current_channels
        pad_shape = list(image.shape)
        pad_shape[self.channel_dim] = pad_size

        pad_tensor = torch.full(pad_shape, self.pad_value, dtype=image.dtype)
        padded_image = torch.cat([image, pad_tensor], dim=self.channel_dim)

        return padded_image, current_channels

    def __repr__(self) -> str:
        return (
            f"ChannelPaddingTransform(target_channels={self.target_channels}, "
            f"pad_value={self.pad_value}, channel_dim={self.channel_dim})"
        )


class ChannelPaddedDatasetWrapper(Dataset):
    """Wrapper that adds channel padding and resizing to any dataset.

    This wrapper ensures all images have:
    - The same number of channels (via zero-padding)
    - The same image dimensions (via bilinear interpolation)

    This is essential for batching samples from different datasets.

    The wrapper handles the output format of CellDataset.__getitem__, which
    returns a dictionary with 'images' key containing either a tensor (CHW)
    or list of crops.

    Parameters
    ----------
    dataset : Dataset
        The underlying dataset to wrap.
    target_channels : int
        Target number of channels after padding.
    dataset_id : int, optional
        Unique identifier for this dataset (for multi-dataset training).
        Default is 0.
    channel_offset : int, optional
        Channel embedding offset for this dataset. When using separate channel
        embeddings per dataset, this indicates the starting index in the embedding
        table. Default is 0 (shared embedding mode).
    pad_value : float, optional
        Value to use for padding. Default is 0.0.
    target_size : tuple of int, optional
        Target image size (H, W). If None, no resizing is performed.
        Default is (224, 224) for ViT compatibility.

    Attributes
    ----------
    dataset : Dataset
        The wrapped dataset.
    target_channels : int
        Target number of channels.
    dataset_id : int
        Dataset identifier.
    channel_offset : int
        Channel embedding offset for separate embedding mode.
    pad_value : float
        Padding value.
    target_size : tuple of int or None
        Target image dimensions.
    padding_transform : ChannelPaddingTransform
        Transform for channel padding.
    """

    def __init__(
        self,
        dataset: Dataset,
        target_channels: int,
        dataset_id: int = 0,
        channel_offset: int = 0,
        label_offset: int = 0,
        pad_value: float = 0.0,
        target_size: Optional[Tuple[int, int]] = (224, 224),
    ) -> None:
        self.dataset = dataset
        self.target_channels = target_channels
        self.dataset_id = dataset_id
        self.channel_offset = channel_offset
        self.label_offset = label_offset
        self.pad_value = pad_value
        self.target_size = target_size
        # Images from CellDataset.__getitem__ are in CHW format
        self.padding_transform = ChannelPaddingTransform(
            target_channels, pad_value, channel_dim=0
        )

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.dataset)

    def _resize_if_needed(self, image: torch.Tensor) -> torch.Tensor:
        """Resize image to target size if dimensions don't match.

        Parameters
        ----------
        image : torch.Tensor
            Image tensor in CHW format.

        Returns
        -------
        torch.Tensor
            Resized image tensor.
        """
        if self.target_size is None:
            return image

        _, h, w = image.shape
        target_h, target_w = self.target_size

        if h == target_h and w == target_w:
            return image

        # Add batch dimension for interpolate, then remove
        image = image.unsqueeze(0)
        image = F.interpolate(
            image, size=self.target_size, mode="bilinear", align_corners=False
        )
        return image.squeeze(0)

    def _process_image(self, image: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """Resize and pad a single image.

        Parameters
        ----------
        image : torch.Tensor
            Image tensor in CHW format.

        Returns
        -------
        processed_image : torch.Tensor
            Processed image tensor.
        original_channels : int
            Original channel count before padding.
        """
        # First resize to target image size
        image = self._resize_if_needed(image)
        # Then pad channels
        return self.padding_transform(image)

    def _pad_image_or_crops(
        self, images: Union[torch.Tensor, list]
    ) -> Tuple[Union[torch.Tensor, list], int]:
        """Process (resize and pad) image tensor or list of crop tensors.

        Parameters
        ----------
        images : torch.Tensor or list
            Single image (CHW) or list of crops from augmentation.

        Returns
        -------
        Tuple
            Processed images and original channel count
        """
        if isinstance(images, (list, tuple)):
            # Handle list of crops (from augmentation transforms)
            processed_crops = []
            original_channels = None
            for crop in images:
                if isinstance(crop, torch.Tensor):
                    processed, orig_ch = self._process_image(crop)
                    processed_crops.append(processed)
                    if original_channels is None:
                        original_channels = orig_ch
                else:
                    processed_crops.append(crop)
            return processed_crops, original_channels or 0
        elif isinstance(images, torch.Tensor):
            return self._process_image(images)
        else:
            return images, 0

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get item with channel padding and resizing applied.

        Returns
        -------
        Dict[str, Any]
            Dictionary with processed images and updated metadata
        """
        item = self.dataset[idx]

        if item is None:
            return None

        # Handle dictionary output from CellDataset
        if isinstance(item, dict):
            images = item.get("images")
            if images is not None:
                processed_images, original_channels = self._pad_image_or_crops(images)
                item["images"] = processed_images
                # Only set n_channels if not already present (ChammiDataset sets it correctly)
                if "n_channels" not in item:
                    item["n_channels"] = original_channels
            # Add dataset identifier for multi-dataset tracking
            item["dataset_id"] = self.dataset_id
            # Add channel offset for separate embedding mode
            item["channel_offset"] = self.channel_offset
            # Offset labels to global label space for multi-dataset probing
            if self.label_offset and "label" in item and item["label"] is not None:
                label = item["label"]
                if isinstance(label, (int, float)) and label != -1:
                    item["label"] = label + self.label_offset
                elif hasattr(label, "item") and label.item() != -1:
                    item["label"] = label + self.label_offset
            return item
        else:
            # Fallback for non-dict outputs (should not happen with CellDataset)
            return item

    @property
    def normalization_factors(self) -> Dict[str, torch.Tensor]:
        """Access normalization factors from underlying dataset."""
        return self.dataset.normalization_factors

    @property
    def selected_channels(self):
        """Access selected channels from underlying dataset."""
        return self.dataset.selected_channels

    def __repr__(self) -> str:
        return (
            f"ChannelPaddedDatasetWrapper(dataset={self.dataset.__class__.__name__}, "
            f"target_channels={self.target_channels}, dataset_id={self.dataset_id}, "
            f"channel_offset={self.channel_offset}, target_size={self.target_size})"
        )
