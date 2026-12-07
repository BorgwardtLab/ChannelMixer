"""Data transforms and utilities for cell microscopy datasets.

This module provides functions for:
- Tensor normalization to [0,1] range
- Collate functions for DataLoader
- NaN/zero checking utilities
"""

from typing import Any, Dict, List, Union

import numpy as np
import torch


def check_nan(x: Union[np.ndarray, torch.Tensor]) -> bool:
    """Check if any element in the input array is NaN.

    Parameters
    ----------
    x : numpy.ndarray or torch.Tensor
        Input array to check.

    Returns
    -------
    bool
        True if any element is NaN, False otherwise.
    """
    if isinstance(x, torch.Tensor):
        return torch.isnan(x).any().item()
    else:
        return np.isnan(x).any()


def check_zero(x: Union[np.ndarray, torch.Tensor]) -> bool:
    """Check if any element in the input array is zero and print their locations.

    Parameters
    ----------
    x : numpy.ndarray or torch.Tensor
        Input array to check.

    Returns
    -------
    bool
        True if any element is zero, False otherwise.
    """
    if isinstance(x, torch.Tensor):
        x_0 = torch.where(x == 0)
        if len(x_0[0]) > 0:
            print("x_0: {}".format(x_0))
            return True
    else:
        x_0 = np.where(x == 0)
        if len(x_0[0]) > 0:
            print("x_0: {}".format(x_0))
            return True
    return False


def normalize_tensor_0_to_1(
    x: torch.Tensor,
    *,
    intensity_normalization_target: str = "image",
    channel_min_max: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Normalize a tensor to [0,1] range.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor to normalize (H, W, C format).
    intensity_normalization_target : str, optional
        Target for normalization, either "image" or "channel", by default "image".
    channel_min_max : dict
        Dictionary containing min and max values for each channel.

    Returns
    -------
    torch.Tensor
        Normalized tensor with values in [0,1] range.
    """
    if intensity_normalization_target == "image":
        # Flatten spatial dimensions and find min/max across them
        x_flat = x.view(-1, x.shape[-1])  # (H*W, C)
        x_min = x_flat.min(dim=0, keepdim=False)[0]  # (C,)
        x_max = x_flat.max(dim=0, keepdim=False)[0]  # (C,)

        # Detect zero-padded channels BEFORE normalization (they must remain 0 for attention masking)
        zero_pad_mask = (x_max == 0) & (x_min == 0)

        # For zero-padded channels, set fake min/max to avoid division by zero
        # We'll restore them to 0 after normalization
        if zero_pad_mask.any():
            # Use dummy values to prevent NaN during division
            x_max = x_max.clone()
            x_min = x_min.clone()
            x_max[zero_pad_mask] = 1.0
            x_min[zero_pad_mask] = 0.0

        # Reshape to broadcast correctly with original tensor
        x_min = x_min[None, None, :]  # (1, 1, C)
        x_max = x_max[None, None, :]  # (1, 1, C)
    elif intensity_normalization_target == "channel":
        x_min = channel_min_max["min"][None, None, :]
        x_max = channel_min_max["max"][None, None, :]
        # Ensure tensors are on the same device as x
        x_min = x_min.to(x.device)
        x_max = x_max.to(x.device)
    else:
        return x

    diff_min_max = x_max - x_min
    if check_nan(diff_min_max):
        print("diff_min_max is nan")
    if check_nan(x - x_min):
        print("x-x_min is nan:")
    if check_nan(x):
        print("x contains nan before normalization")
    if check_zero(diff_min_max):
        print("diff_min_max has zero")
        print("x_max", x_max)
        print("x_min", x_min)
        print("diff_min_max", diff_min_max)
        print("x", x.shape)
    x = (x - x_min) / (x_max - x_min)

    # Restore zero-padded channels to exactly 0 (critical for attention masking)
    # This handles the "image" normalization path where we detected zero channels
    if intensity_normalization_target == "image" and zero_pad_mask.any():
        for c in torch.where(zero_pad_mask)[0]:
            x[..., c] = 0.0

    if check_nan(x):
        print("x contains nan after normalization")
    return x


def collate_fn(batch: List[Dict[str, Any]], device: str = "cpu") -> Dict[str, Any]:
    """Collate function for DataLoader that handles None values.

    Parameters
    ----------
    batch : list
        List of samples from the dataset.
    device : str, optional
        Device to place the collated batch on, by default "cpu".

    Returns
    -------
    dict
        Collated batch with None values filtered out.
    """
    # Remove None values from the batch
    batch = list(filter(lambda x: x is not None, batch))
    collated_batch = torch.utils.data.dataloader.default_collate(batch)

    return collated_batch
