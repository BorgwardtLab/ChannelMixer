"""Data augmentation transforms for cell microscopy images."""

import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF


class ZeroPreservingNormalize:
    """Normalize while preserving zero-padded pixels.

    This transform applies channel-wise normalization but restores:
    1. Zero-padded channels (entire channels that are all zeros)
    2. Spatially padded pixels (pixels where ALL channels are zero)

    This ensures that detect_empty_patches() in VisionTransformer can still
    identify padded regions after normalization.

    Parameters
    ----------
    mean : torch.Tensor or array-like
        Channel-wise mean values for normalization
    std : torch.Tensor or array-like
        Channel-wise standard deviation values for normalization
    """

    def __init__(
        self,
        mean: Union[torch.Tensor, np.ndarray, List[float]],
        std: Union[torch.Tensor, np.ndarray, List[float]],
    ):
        self.mean = mean
        self.std = std

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """Apply normalization while preserving zeros.

        Parameters
        ----------
        img : torch.Tensor
            Input image tensor of shape (C, H, W)

        Returns
        -------
        torch.Tensor
            Normalized image with zeros preserved
        """
        # 1. Detect zeros BEFORE normalization
        # Zero-padded channels: entire channel is all zeros
        zero_channels = img.abs().sum(dim=[1, 2]) == 0  # (C,)
        # Spatial padding: pixels where ALL channels are zero
        spatial_zeros = (img == 0).all(dim=0)  # (H, W)

        # 2. Apply standard normalization
        img = TF.normalize(img, self.mean, self.std)

        # 3. Restore zeros
        if zero_channels.any():
            img[zero_channels] = 0.0
        if spatial_zeros.any():
            img[:, spatial_zeros] = 0.0

        return img

    def __repr__(self) -> str:
        return f"ZeroPreservingNormalize(mean={self.mean}, std={self.std})"


class CellAugmentations(torch.nn.Module):
    """Data augmentation module for cell microscopy images.

    This module implements various data augmentation techniques for cell microscopy,
    with simplified API using predefined augmentation and output presets.

    Augmentation probabilities can be overridden via augmentation_kwargs
    (e.g., from Hydra CLI: ``+training.p_noise=0.2``).

    DEFAULT_PROBS defines the default probabilities for each augmentation.
    These are copied to instance attributes in __init__ and can be overridden
    per-instance via augmentation_kwargs.

    Parameters
    ----------
    predefined_augmentations : str
        Augmentation preset: "simple" (crop, flip, rotate, normalize only) or
        "full" (all augmentations including noise, brightness, blur)
    predefined_output : str
        Output preset: "supervised" (1 global crop, no local crops) or
        "DINO" (2 global crops + 8 local crops, returns list)
    mean_for_selected_channels : Optional[np.ndarray], optional
        Mean values for normalization, by default None
    std_for_selected_channels : Optional[np.ndarray], optional
        Standard deviation values for normalization, by default None
    cache_path : Optional[str], optional
        Path to cache directory, by default None
    augmentation_kwargs : Optional[Dict[str, Any]], optional
        Additional kwargs to override any augmentation parameter, by default None
    """

    DEFAULT_PROBS = {
        "p_noise": 0.5,
        "p_brightness": 0.8,
        "p_blur_global1": 1.0,
        "p_blur_global2": 0.1,
        "p_blur_local": 0.5,
    }

    def __init__(
        self,
        predefined_augmentations: str = "full",
        predefined_output: str = "DINO",
        mean_for_selected_channels: Optional[np.ndarray] = None,
        std_for_selected_channels: Optional[np.ndarray] = None,
        cache_path: Optional[str] = None,
        image_size: int = 224,
        global_crop_size: int = None,
        local_crop_size: int = 96,
        augmentation_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()

        # Store crop output sizes
        self.global_crop_size = (
            global_crop_size if global_crop_size is not None else image_size
        )
        self.image_size = self.global_crop_size  # backward-compat alias
        self.local_crop_size = local_crop_size

        # Validate inputs
        if predefined_augmentations not in [
            "simple",
            "full",
            "satellite",
            "satellite_minimal",
        ]:
            raise ValueError(
                f"predefined_augmentations must be 'simple', 'full', 'satellite', or 'satellite_minimal', got {predefined_augmentations}"
            )
        if predefined_output not in ["supervised", "DINO"]:
            raise ValueError(
                f"predefined_output must be 'supervised' or 'DINO', got {predefined_output}"
            )

        # Set defaults based on predefined_augmentations
        if predefined_augmentations == "simple":
            self.do_rotate = True
            self.do_crop = True
            self.do_flip = True
            self.do_normalize = True
            self.do_noise = False
            self.do_brightness = False
            self.do_blur = False
        elif predefined_augmentations == "satellite":
            # Like "full" but without random resized crop.
            # For low-resolution datasets (e.g., So2Sat 32x32) that are upscaled
            # to 224x224 — cropping would lose spatial information from the already
            # small source images. The resize to image_size is handled by the
            # datamodule's base transform (Resize + CenterCrop).
            self.do_rotate = True
            self.do_crop = False  # No random resized crop
            self.do_flip = True
            self.do_normalize = True
            self.do_noise = True
            self.do_brightness = True
            self.do_blur = True
        elif predefined_augmentations == "satellite_minimal":
            # Literature-style minimal augmentation for satellite SSL pretraining.
            # Only rot90, h-flip, v-flip + normalize. Disables crop (preserves
            # geographic content) and all photometric augs (preserves spectral
            # signatures). Reference: standard for Sentinel-1/2 LCZ classification.
            self.do_rotate = True
            self.do_crop = False
            self.do_flip = True
            self.do_normalize = True
            self.do_noise = False
            self.do_brightness = False
            self.do_blur = False
        else:  # "full"
            self.do_rotate = True
            self.do_crop = True
            self.do_flip = True
            self.do_normalize = True
            self.do_noise = True
            self.do_brightness = True
            self.do_blur = True

        # Set defaults based on predefined_output
        if predefined_output == "supervised":
            self.global_crops_number = 1
            self.local_crops_number = 0

            # Default crop scales for supervised
            self.global_crops_scale = (0.8, 1.0)

            # Aspect ratio for RandomResizedCrop for supervised
            self.ratio = (0.9, 1.1)

        else:  # "DINO"
            self.global_crops_number = 2
            self.local_crops_number = 8

            # Default crop scales for DINO
            self.global_crops_scale = (0.4, 1.0)
            self.local_crops_scale = (0.05, 0.4)

            # Aspect ratio for RandomResizedCrop for DINO
            self.ratio = (3.0 / 4.0, 4.0 / 3.0)

        # Augmentation probabilities (overridable via augmentation_kwargs)
        for key, default in self.DEFAULT_PROBS.items():
            setattr(self, key, default)

        # Apply any overrides from augmentation_kwargs
        if augmentation_kwargs:
            for key, value in augmentation_kwargs.items():
                if hasattr(self, key):
                    setattr(self, key, value)
                else:
                    print(f"[CellAugmentations] Warning: unknown kwarg '{key}' ignored")

        # Print configuration
        print(
            f"[CellAugmentations] preset={predefined_augmentations}/{predefined_output}, "
            f"{self.global_crops_number} global + {self.local_crops_number} local crops: "
            f"rotate={self.do_rotate}, crop={self.do_crop}, flip={self.do_flip}, "
            f"noise={self.do_noise}, brightness={self.do_brightness}, "
            f"blur={self.do_blur}, "
            f"normalize={self.do_normalize}"
        )
        print(
            f"[CellAugmentations] probabilities: "
            + ", ".join(f"{k}={getattr(self, k)}" for k in self.DEFAULT_PROBS)
        )

        # Load normalization factors
        if cache_path is not None:
            cache_file = cache_path.split("/")[-1]
            with open(
                os.path.join(cache_path, cache_file + "_norm_factors.json"), "r"
            ) as f:
                norm_factors = json.load(f)
                self.mean_for_selected_channels = torch.tensor(
                    np.array(norm_factors["mean"])
                )
                self.std_for_selected_channels = torch.tensor(
                    np.array(norm_factors["std"])
                )
        else:
            self.mean_for_selected_channels = mean_for_selected_channels
            self.std_for_selected_channels = std_for_selected_channels

    def __repr__(self) -> str:
        """Return detailed string representation of the augmentation configuration."""
        # Collect enabled augmentations
        enabled = []
        disabled = []
        for aug in [
            "rotate",
            "crop",
            "flip",
            "noise",
            "brightness",
            "blur",
            "normalize",
        ]:
            if getattr(self, f"do_{aug}", False):
                enabled.append(aug)
            else:
                disabled.append(aug)

        return (
            f"CellAugmentations(\n"
            f"  output: {self.global_crops_number} global ({self.global_crop_size}px) + "
            f"{self.local_crops_number} local ({self.local_crop_size}px) crops\n"
            f"  enabled: [{', '.join(enabled)}]\n"
            f"  disabled: [{', '.join(disabled)}]\n"
            f")"
        )

    def __str__(self) -> str:
        """Return concise string representation."""
        enabled = [
            aug
            for aug in [
                "rotate",
                "crop",
                "flip",
                "noise",
                "brightness",
                "blur",
                "normalize",
            ]
            if getattr(self, f"do_{aug}", False)
        ]
        return (
            f"CellAugmentations({self.global_crops_number}G+{self.local_crops_number}L @ {self.global_crop_size}px, "
            f"augs=[{', '.join(enabled)}])"
        )

    def rotate(self, img: torch.Tensor, p: float = 1.0) -> torch.Tensor:
        """Rotate the image by 0, 90, 180, or 270 degrees."""
        if not self.do_rotate:
            return img
        if torch.rand(1).item() > p:
            return img
        angle = np.random.choice([0.0, 90.0, 180.0, 270.0])
        dtype = img.dtype
        return TF.rotate(
            img.float(),
            angle,
            interpolation=transforms.InterpolationMode.BILINEAR,
        ).to(dtype)

    def _get_zero_channel_mask(self, img: torch.Tensor) -> torch.Tensor:
        """Detect channels that are all zeros (zero-padded channels).

        Parameters
        ----------
        img : torch.Tensor
            Image tensor of shape (C, H, W)

        Returns
        -------
        torch.Tensor
            Boolean tensor of shape (C,) where True indicates a zero-padded channel
        """
        # A channel is considered zero-padded if all its values are zero
        return img.abs().sum(dim=[1, 2]) == 0

    def get_crop(
        self,
        img: torch.Tensor,
        scale: Tuple[float, float],
        size: int,
    ) -> torch.Tensor:
        """Get a random resized crop of the image.

        When do_crop=False, still resize the image to the target size (without
        random cropping) so the encoder receives consistent input dimensions.
        Required for low-resolution datasets like So2Sat (32x32 -> 224x224).
        """
        if not self.do_crop:
            if img.shape[-1] != size or img.shape[-2] != size:
                return TF.resize(
                    img,
                    [size, size],
                    interpolation=transforms.InterpolationMode.BILINEAR,
                    antialias=True,
                )
            return img

        top, left, height, width = transforms.RandomResizedCrop.get_params(
            img, scale, self.ratio
        )

        return TF.resized_crop(
            img,
            top,
            left,
            height,
            width,
            [size, size],
            interpolation=transforms.InterpolationMode.BILINEAR,
            antialias=True,
        )

    def flip(
        self, img: torch.Tensor, p_horiz: float = 0.5, p_vert: float = 0.5
    ) -> torch.Tensor:
        """Flip the image horizontally and/or vertically."""
        if not self.do_flip:
            return img
        if torch.rand(1).item() > p_horiz:
            img = TF.hflip(img)
        if torch.rand(1).item() > p_vert:
            img = TF.vflip(img)
        return img

    def add_noise(
        self,
        img: torch.Tensor,
        p: float = 0.5,
        std_mul: float = 0.0025,
        std_add: float = 0.001,
    ) -> torch.Tensor:
        """Add multiplicative and additive noise to the image.

        Note: Zero-padded channels are automatically detected and skipped
        to preserve attention masking in channel-adaptive models.
        """
        if not self.do_noise:
            return img
        if torch.rand(1).item() > p:
            return img

        # Detect zero-padded channels before augmentation
        zero_channels = self._get_zero_channel_mask(img)

        for i in range(img.shape[0]):
            # Skip zero-padded channels
            if zero_channels[i]:
                continue

            noise_mul = (std_mul**0.5) * torch.randn(
                img[i].shape[0], img[i].shape[1], dtype=torch.float16, device=img.device
            )
            noise_add = (std_add**0.5) * torch.randn(
                img[i].shape[0], img[i].shape[1], dtype=torch.float16, device=img.device
            )
            img[i] = img[i] * (1.0 + noise_mul) + noise_add
            img[i] = torch.clamp(img[i], min=0.0)
        return img

    def gaussian_blur(self, img: torch.Tensor, p: float) -> torch.Tensor:
        """Apply Gaussian blur to the image.

        Note: Zero-padded channels are automatically detected and skipped
        to preserve attention masking in channel-adaptive models.
        """
        if not self.do_blur:
            return img
        if torch.rand(1).item() > p:
            return img

        # Detect zero-padded channels before augmentation
        zero_channels = self._get_zero_channel_mask(img)

        blur = transforms.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 1.5))
        for i in range(img.shape[0]):
            # Skip zero-padded channels
            if zero_channels[i]:
                continue
            img[i] = blur(torch.unsqueeze(img[i], 0))
        return img

    def adjust_brightness(
        self, img: torch.Tensor, p: float, factor_max: float = 1.25
    ) -> torch.Tensor:
        """Adjust brightness of the image.

        Note: Zero-padded channels are automatically detected and skipped
        to preserve attention masking in channel-adaptive models.
        While brightness is multiplicative (0 * factor = 0), we skip for consistency.
        """
        if not self.do_brightness:
            return img

        factor_max = min(factor_max, 1.75)
        factor_min = 2.0 - factor_max

        # Detect zero-padded channels before augmentation
        zero_channels = self._get_zero_channel_mask(img)

        for i in range(img.shape[0]):
            # Skip zero-padded channels
            if zero_channels[i]:
                continue
            if torch.rand(1).item() < p:
                img[i] = img[i] * random.uniform(factor_min, factor_max)
        return img

    def normalize(self, img: torch.Tensor) -> torch.Tensor:
        """Normalize the image using channel-wise mean and std.

        Uses ZeroPreservingNormalize to ensure zero-padded channels and
        spatially padded pixels remain zero after normalization.
        """
        if not self.do_normalize:
            return img

        normalizer = ZeroPreservingNormalize(
            self.mean_for_selected_channels,
            self.std_for_selected_channels,
        )
        return normalizer(img)

    def forward(self, img: torch.Tensor) -> Union[torch.Tensor, List[torch.Tensor]]:
        """Apply augmentations and return cropped images.

        Returns a single tensor for supervised mode, or a list for DINO mode.
        """
        crops = []

        # Global crops
        for i in range(self.global_crops_number):
            img1 = self.rotate(img)
            img1 = self.get_crop(img1, self.global_crops_scale, self.global_crop_size)
            img1 = self.flip(img1)
            img1 = self.add_noise(img1, self.p_noise)
            img1 = self.adjust_brightness(img1, self.p_brightness)
            if i == 0:
                img1 = self.gaussian_blur(img1, self.p_blur_global1)
            else:
                img1 = self.gaussian_blur(img1, self.p_blur_global2)
            img1 = self.normalize(img1)
            crops.append(img1)

        # Local crops
        for i in range(self.local_crops_number):
            img1 = self.rotate(img)
            img1 = self.get_crop(img1, self.local_crops_scale, self.local_crop_size)
            img1 = self.flip(img1)
            img1 = self.add_noise(img1, self.p_noise)
            img1 = self.adjust_brightness(img1, self.p_brightness)
            img1 = self.gaussian_blur(img1, self.p_blur_local)
            img1 = self.normalize(img1)
            crops.append(img1)

        if len(crops) == 1:
            return crops[0]
        return crops
