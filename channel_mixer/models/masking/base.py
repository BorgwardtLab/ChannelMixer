"""Abstract base class for masking strategies."""

from abc import ABC, abstractmethod

import torch


class MaskingStrategy(ABC):
    """Abstract base class for channel masking strategies.

    All masking strategies should inherit from this class and implement
    the `generate_mask` method. The returned mask has a consistent format:

    - Shape: (B, num_patches, num_channels)
    - Dtype: torch.bool
    - Semantics: True = visible (attend), False = masked (drop)

    The mask respects:
    1. Padded channels (channel_has_data=False) are always masked
    2. At least one real channel is visible per patch (guaranteed)

    Subclasses:
    - ChannelDropoutMasking: Per-patch independent Bernoulli dropout
    - DCPMasking: Dynamic Channel-Patch masking (ChaMAEViT Algorithm 1)
    """

    @abstractmethod
    def generate_mask(
        self,
        batch_size: int,
        num_patches: int,
        num_channels: int,
        channel_has_data: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Generate visibility mask for channels.

        Parameters
        ----------
        batch_size : int
            Number of samples in batch (B)
        num_patches : int
            Number of patches per image (N)
        num_channels : int
            Number of channels (C), including padding channels
        channel_has_data : torch.Tensor
            Boolean tensor of shape (B, C) indicating which channels have
            real data. Padded channels have False and must always be masked.
        device : torch.device
            Device to create the mask tensor on

        Returns
        -------
        torch.Tensor
            Boolean mask of shape (B, num_patches, num_channels)
            where True = visible (attend), False = masked (drop).

        Notes
        -----
        The implementation must guarantee:
        1. Padded channels (channel_has_data[b, c] == False) are always False in mask
        2. At least one real channel is True per patch (visibility guarantee)
        """
        pass

    def _ensure_at_least_one_visible(
        self,
        mask: torch.Tensor,
        channel_has_data: torch.Tensor,
    ) -> torch.Tensor:
        """Ensure at least one real channel is visible per patch.

        If all channels for a patch are masked, randomly select one real
        channel to make visible.

        Parameters
        ----------
        mask : torch.Tensor
            Boolean mask of shape (B, num_patches, num_channels)
        channel_has_data : torch.Tensor
            Boolean tensor of shape (B, num_channels)

        Returns
        -------
        torch.Tensor
            Modified mask with at least one visible channel per patch
        """
        B, N, C = mask.shape
        device = mask.device

        # Find patches where all channels are masked
        all_masked = ~mask.any(dim=-1)  # (B, N)

        if not all_masked.any():
            return mask

        # Get indices of problematic (batch, patch) pairs
        batch_idx, patch_idx = torch.where(all_masked)

        # For each problematic patch, randomly select one real channel
        for b, p in zip(batch_idx, patch_idx):
            real_channels = torch.where(channel_has_data[b])[0]
            if len(real_channels) > 0:
                random_idx = torch.randint(0, len(real_channels), (1,), device=device)
                mask[b, p, real_channels[random_idx]] = True

        return mask

    def _apply_padding_mask(
        self,
        mask: torch.Tensor,
        channel_has_data: torch.Tensor,
    ) -> torch.Tensor:
        """Apply padding mask to ensure padded channels are never visible.

        Parameters
        ----------
        mask : torch.Tensor
            Boolean mask of shape (B, num_patches, num_channels)
        channel_has_data : torch.Tensor
            Boolean tensor of shape (B, num_channels)

        Returns
        -------
        torch.Tensor
            Mask with padded channels forced to False
        """
        # Expand channel_has_data from (B, C) to (B, 1, C) for broadcasting
        padding_mask = channel_has_data.unsqueeze(1)  # (B, 1, C)
        return mask & padding_mask
