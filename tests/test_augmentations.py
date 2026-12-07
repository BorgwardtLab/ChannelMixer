"""Tests for augmentation classes.

Run with:
    pytest tests/test_augmentations.py -v
"""

import random

import numpy as np
import pytest
import torch

from channel_mixer.datasets.augmentations import (
    CellAugmentations,
)

# "full" is the shipped preset for cell datasets, "satellite_minimal" for So2Sat
MODES = ["simple", "full", "satellite_minimal"]
GLOBAL_SIZE = 64
LOCAL_SIZE = 32


def _augmentations(mode: str, output: str, n_channels: int) -> CellAugmentations:
    return CellAugmentations(
        predefined_augmentations=mode,
        predefined_output=output,
        mean_for_selected_channels=torch.full((n_channels,), 0.5),
        std_for_selected_channels=torch.full((n_channels,), 0.2),
        image_size=GLOBAL_SIZE,
        local_crop_size=LOCAL_SIZE,
    )


@pytest.mark.parametrize("mode", MODES)
def test_dino_views_have_crop_sizes_and_channels(mode):
    """DINO output: 2 global crops then 8 local crops at their own sizes."""
    aug = _augmentations(mode, "DINO", n_channels=3)
    views = aug(torch.rand(3, 100, 100))

    assert isinstance(views, list)
    assert len(views) == 10
    for view in views[:2]:
        assert view.shape == (3, GLOBAL_SIZE, GLOBAL_SIZE)
    for view in views[2:]:
        assert view.shape == (3, LOCAL_SIZE, LOCAL_SIZE)


@pytest.mark.parametrize("mode", MODES)
def test_supervised_output_is_one_global_crop(mode):
    """Supervised output: one tensor with all channels at the global crop size."""
    aug = _augmentations(mode, "supervised", n_channels=5)
    output = aug(torch.rand(5, 100, 100))

    assert isinstance(output, torch.Tensor)
    assert output.shape == (5, GLOBAL_SIZE, GLOBAL_SIZE)


@pytest.mark.parametrize("mode", MODES)
def test_zero_padded_channels_stay_zero(mode):
    """Channels that are all zero (channel padding) stay zero in every view."""
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    image = torch.rand(5, 100, 100) + 0.1
    image[3:] = 0  # last 2 channels are padding

    views = _augmentations(mode, "DINO", n_channels=5)(image)

    for view in views:
        assert torch.all(view[3:] == 0)
        assert torch.all(view[:3].abs().sum(dim=(1, 2)) > 0)
