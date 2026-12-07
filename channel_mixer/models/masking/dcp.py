"""Dynamic Channel-Patch (DCP) masking from ChaMAEViT.

Implementation of Algorithm 1 from the ChaMAEViT paper:
"ChaMAEViT: Channel-Aware Masked Autoencoder Vision Transformer for 
Fluorescence Microscopy Images"

The DCP algorithm has three modes, selected probabilistically for each sample:
1. Patch mode (p_patch): Mask r_p fraction of patches per channel independently  
2. Channel mode (p_channel): Mask k entire channels where k ~ U{0, ..., c-1}
3. Combined mode (1 - p_patch - p_channel): OR of both patch and channel masks

The mask generation is vectorized. Only the repair of patches whose channels are
all masked (MaskingStrategy._ensure_at_least_one_visible) loops over those patches.
"""

from typing import Optional

import torch

from channel_mixer.models.masking.base import MaskingStrategy


class DCPMasking(MaskingStrategy):
    """Dynamic Channel-Patch masking from ChaMAEViT Algorithm 1.

    This masking strategy trains the model to handle:
    - Missing patches within channels (spatial reconstruction)
    - Missing entire channels (channel reconstruction)
    - Both simultaneously (combined challenge)

    Parameters
    ----------
    patch_ratio : float, default=0.5
        Fraction of patches to mask per channel when in patch mode (r_p).
        Each channel gets the same number of masked patches, but different
        random positions.
    p_patch : float, default=0.5
        Probability of using patch masking mode only.
    p_channel : float, default=0.5
        Probability of using channel masking mode only.
        Note: p_patch + p_channel <= 1. The remaining probability
        (1 - p_patch - p_channel) triggers combined mode.
    channel_dropout_prob : float or None, default=None
        If set, channel mode uses independent Bernoulli dropout (each channel
        dropped with this probability) instead of the original ChaMAEViT
        uniform k ~ U{0, ..., C-1} scheme. If None, uses the original scheme.

    Examples
    --------
    >>> masking = DCPMasking(patch_ratio=0.5, p_patch=0.5, p_channel=0.5)
    >>> mask = masking.generate_mask(
    ...     batch_size=4,
    ...     num_patches=196,
    ...     num_channels=5,
    ...     channel_has_data=torch.ones(4, 5, dtype=torch.bool),
    ...     device=torch.device('cuda'),
    ... )
    >>> mask.shape
    torch.Size([4, 196, 5])

    Notes
    -----
    With p_patch=0.5 and p_channel=0.5 (alternate mode):
    - 50% chance: patch mode only
    - 50% chance: channel mode only
    - 0% chance: combined mode

    This is the recommended setting as it alternates between teaching
    spatial and channel reconstruction independently.
    """

    def __init__(
        self,
        patch_ratio: float = 0.5,
        p_patch: float = 0.5,
        p_channel: float = 0.5,
        channel_dropout_prob: Optional[float] = None,
    ):
        if not 0 <= patch_ratio <= 1:
            raise ValueError(f"patch_ratio must be in [0, 1], got {patch_ratio}")
        if not 0 <= p_patch <= 1:
            raise ValueError(f"p_patch must be in [0, 1], got {p_patch}")
        if not 0 <= p_channel <= 1:
            raise ValueError(f"p_channel must be in [0, 1], got {p_channel}")
        if p_patch + p_channel > 1:
            raise ValueError(
                f"p_patch + p_channel must be <= 1, got {p_patch + p_channel}"
            )
        if channel_dropout_prob is not None and not 0 <= channel_dropout_prob < 1:
            raise ValueError(
                f"channel_dropout_prob must be in [0, 1), got {channel_dropout_prob}"
            )

        self.patch_ratio = patch_ratio
        self.p_patch = p_patch
        self.p_channel = p_channel
        self.channel_dropout_prob = channel_dropout_prob

    def generate_mask(
        self,
        batch_size: int,
        num_patches: int,
        num_channels: int,
        channel_has_data: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Generate DCP mask for the batch (fully vectorized).

        Each sample in the batch independently selects a mode and generates
        its own mask. This is important for batch diversity during training.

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
            real data.
        device : torch.device
            Device to create the mask tensor on

        Returns
        -------
        torch.Tensor
            Boolean mask of shape (B, N, C) where True=visible, False=masked.
        """
        B, N, C = batch_size, num_patches, num_channels

        # Count real channels per sample: (B,)
        num_real_per_sample = channel_has_data.sum(dim=1)

        # Handle edge case: samples with no real channels get all-False mask
        # We'll handle this at the end by masking with channel_has_data

        # =====================================================================
        # PATCH MASK: For each (batch, channel), mask patch_ratio fraction
        # =====================================================================
        # Strategy: Generate random values (B, N, C), rank within each (b, c),
        # mask the lowest-ranked patches up to num_masked

        num_masked_patches = int(N * self.patch_ratio)

        if num_masked_patches > 0:
            # Random values for ranking: (B, N, C)
            patch_rand = torch.rand(B, N, C, device=device)
            # Rank patches within each (batch, channel): argsort gives indices
            # We want: True if rank >= num_masked (i.e., NOT in bottom num_masked)
            patch_ranks = patch_rand.argsort(dim=1).argsort(dim=1)  # (B, N, C)
            p_mask = patch_ranks >= num_masked_patches  # (B, N, C)
        else:
            # No patches to mask
            p_mask = torch.ones(B, N, C, dtype=torch.bool, device=device)

        # =====================================================================
        # CHANNEL MASK: Mask entire channels per sample
        # =====================================================================
        # Two schemes:
        # 1. Bernoulli dropout (channel_dropout_prob is not None): each channel
        #    independently dropped with probability channel_dropout_prob
        # 2. Original ChaMAEViT: sample k ~ U{0, ..., c-1} channels to mask

        # Maximum real channels in batch (for safe randint upper bound)
        max_real = num_real_per_sample.max().item()

        if max_real > 1:
            if self.channel_dropout_prob is not None:
                # Bernoulli dropout: each channel independently kept with prob
                # (1 - channel_dropout_prob), vectorized across the batch
                c_mask_2d = (
                    torch.rand(B, C, device=device) > self.channel_dropout_prob
                )  # (B, C)
            else:
                # Original ChaMAEViT: sample k ~ U{0, ..., max_real-1}
                # per sample, then mask the k lowest-ranked channels
                k_per_sample = torch.randint(0, max_real, (B,), device=device)
                # Clamp to valid range per sample: k < num_real (keep at least 1 visible)
                k_per_sample = torch.minimum(k_per_sample, num_real_per_sample - 1)
                k_per_sample = torch.clamp(
                    k_per_sample, min=0
                )  # Handle 0 real channels

                # Random values for ranking channels: (B, C)
                chan_rand = torch.rand(B, C, device=device)
                # Rank channels per sample
                chan_ranks = chan_rand.argsort(dim=1).argsort(dim=1)  # (B, C)
                # c_mask: True = visible, so visible if rank >= k
                c_mask_2d = chan_ranks >= k_per_sample.unsqueeze(1)  # (B, C)

            # Expand to (B, N, C)
            c_mask = c_mask_2d.unsqueeze(1).expand(-1, N, -1)
        else:
            # Only 1 or 0 real channels - can't mask any
            c_mask = torch.ones(B, N, C, dtype=torch.bool, device=device)

        # =====================================================================
        # MODE SELECTION: Per-sample choice of patch/channel/combined
        # =====================================================================
        # s < p_patch          -> patch mode only
        # p_patch <= s < p_patch + p_channel -> channel mode only
        # s >= p_patch + p_channel           -> combined mode

        s = torch.rand(B, device=device)  # (B,)

        use_patch_only = s < self.p_patch  # (B,)
        use_channel_only = (s >= self.p_patch) & (
            s < self.p_patch + self.p_channel
        )  # (B,)
        use_combined = s >= (self.p_patch + self.p_channel)  # (B,)

        # Expand conditions to (B, N, C) for broadcasting
        use_patch_only = use_patch_only.view(B, 1, 1).expand(-1, N, C)
        use_channel_only = use_channel_only.view(B, 1, 1).expand(-1, N, C)
        use_combined = use_combined.view(B, 1, 1).expand(-1, N, C)

        # Combine masks based on mode
        # Combined mode: AND of both masks (visible only if visible in both)
        combined_mask = p_mask & c_mask

        # Select per-sample: patch_only -> p_mask, channel_only -> c_mask, else -> combined
        mask = torch.where(
            use_patch_only, p_mask, torch.where(use_channel_only, c_mask, combined_mask)
        )

        # =====================================================================
        # APPLY CHANNEL VALIDITY: Padded channels always masked
        # =====================================================================
        # channel_has_data: (B, C) -> expand to (B, N, C)
        channel_valid = channel_has_data.unsqueeze(1).expand(-1, N, -1)
        mask = mask & channel_valid

        # Final safety: ensure at least one channel visible per patch
        mask = self._ensure_at_least_one_visible(mask, channel_has_data)

        return mask

    def __repr__(self) -> str:
        return (
            f"DCPMasking(patch_ratio={self.patch_ratio}, "
            f"p_patch={self.p_patch}, p_channel={self.p_channel}, "
            f"channel_dropout_prob={self.channel_dropout_prob})"
        )
