"""Per-patch independent Bernoulli channel dropout.

Each (patch, channel) position is independently dropped with probability p.

Best suited for pretraining where we want diverse, random masking patterns
that encourage robust feature learning across all spatial positions.
"""


import torch

from channel_mixer.models.masking.base import MaskingStrategy


class ChannelDropoutMasking(MaskingStrategy):
    """Per-patch independent Bernoulli channel dropout.

    For each patch, each channel is independently dropped with probability p.
    At least one channel is always kept per patch to ensure valid inputs.

    This strategy produces scattered, unstructured masking patterns that
    differ from DCP's structured patch/channel modes.

    Parameters
    ----------
    dropout_prob : float, default=0.3
        Probability of dropping each channel at each patch position.
        Higher values = more aggressive masking.

    Attributes
    ----------
    dropout_prob : float
        Stored dropout probability

    Examples
    --------
    >>> masking = ChannelDropoutMasking(dropout_prob=0.3)
    >>> mask = masking.generate_mask(
    ...     batch_size=4,
    ...     num_patches=196,
    ...     num_channels=5,
    ...     channel_has_data=torch.ones(4, 5, dtype=torch.bool),
    ...     device=torch.device('cuda'),
    ... )
    >>> mask.shape
    torch.Size([4, 196, 5])
    >>> mask.dtype
    torch.bool

    Notes
    -----
    Key differences from DCP:
    - Each (patch, channel) is independently sampled (no structure)
    - No whole-channel or whole-patch masking modes
    - Produces random scatter patterns
    - Number of masked positions varies (binomial distribution)
    """

    def __init__(self, dropout_prob: float = 0.3):
        if not 0 <= dropout_prob < 1:
            raise ValueError(f"dropout_prob must be in [0, 1), got {dropout_prob}")
        self.dropout_prob = dropout_prob

    def generate_mask(
        self,
        batch_size: int,
        num_patches: int,
        num_channels: int,
        channel_has_data: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Generate per-patch Bernoulli dropout mask.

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
        # Generate independent dropout mask for each (batch, patch, channel)
        # Shape: (B, num_patches, num_channels)
        # True = keep/visible, False = drop/masked
        keep_mask = (
            torch.rand(batch_size, num_patches, num_channels, device=device)
            > self.dropout_prob
        )

        # Apply padding mask: padded channels are always masked
        keep_mask = self._apply_padding_mask(keep_mask, channel_has_data)

        # Ensure at least one real channel is visible per patch
        keep_mask = self._ensure_at_least_one_visible(keep_mask, channel_has_data)

        return keep_mask

    def __repr__(self) -> str:
        return f"ChannelDropoutMasking(dropout_prob={self.dropout_prob})"


class PerSampleChannelDropoutMasking(MaskingStrategy):
    """Per-sample channel dropout (entire channels dropped uniformly).

    This variant drops entire channels for the whole image, rather than
    per-patch.

    Parameters
    ----------
    dropout_prob : float, default=0.3
        Probability of dropping each channel for the entire image.

    Examples
    --------
    >>> masking = PerSampleChannelDropoutMasking(dropout_prob=0.3)
    >>> mask = masking.generate_mask(
    ...     batch_size=4,
    ...     num_patches=196,
    ...     num_channels=5,
    ...     channel_has_data=torch.ones(4, 5, dtype=torch.bool),
    ...     device=torch.device('cuda'),
    ... )
    >>> # All patches within a sample have the same mask per channel
    >>> (mask[0, 0] == mask[0, 100]).all()
    True
    """

    def __init__(self, dropout_prob: float = 0.3):
        if not 0 <= dropout_prob < 1:
            raise ValueError(f"dropout_prob must be in [0, 1), got {dropout_prob}")
        self.dropout_prob = dropout_prob

    def generate_mask(
        self,
        batch_size: int,
        num_patches: int,
        num_channels: int,
        channel_has_data: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Generate per-sample channel dropout mask.

        Each channel is either fully visible or fully masked for the entire
        image (all patches share the same channel mask).

        Returns
        -------
        torch.Tensor
            Boolean mask of shape (B, N, C) where all patches in a sample
            have the same channel mask pattern.
        """
        B, N, C = batch_size, num_patches, num_channels

        # Generate per-sample mask: (B, C)
        sample_keep_mask = torch.rand(B, C, device=device) > self.dropout_prob

        # Apply padding mask
        sample_keep_mask = sample_keep_mask & channel_has_data

        # Expand to (B, N, C) - broadcast across patches
        keep_mask = sample_keep_mask.unsqueeze(1).expand(-1, N, -1).clone()

        # Ensure at least one channel is visible per sample
        # (For per-sample dropout, we check per sample, not per patch)
        all_dropped_samples = ~sample_keep_mask.any(dim=-1)  # (B,)

        if all_dropped_samples.any():
            for b in torch.where(all_dropped_samples)[0]:
                real_channels = torch.where(channel_has_data[b])[0]
                if len(real_channels) > 0:
                    random_idx = torch.randint(
                        0, len(real_channels), (1,), device=device
                    )
                    keep_mask[b, :, real_channels[random_idx]] = True

        return keep_mask

    def __repr__(self) -> str:
        return f"PerSampleChannelDropoutMasking(dropout_prob={self.dropout_prob})"


class UniformDropoutMasking(MaskingStrategy):
    """Per-patch Bernoulli dropout with per-sample uniform-random dropout probability.

    For each sample, dropout_prob is sampled from U(0, max_dropout).
    Then each (patch, channel) position is independently dropped with that
    sample-specific probability. This exposes the model to a range of
    masking strengths within each batch.

    Parameters
    ----------
    max_dropout : float, default=0.5
        Upper bound of the uniform distribution for dropout probability.
        Each sample gets dropout_prob ~ U(0, max_dropout).
    """

    def __init__(self, max_dropout: float = 0.5):
        if not 0 < max_dropout < 1:
            raise ValueError(f"max_dropout must be in (0, 1), got {max_dropout}")
        self.max_dropout = max_dropout

    def generate_mask(
        self,
        batch_size: int,
        num_patches: int,
        num_channels: int,
        channel_has_data: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        B, N, C = batch_size, num_patches, num_channels

        # Sample dropout probability per sample: U(0, max_dropout)
        per_sample_prob = torch.rand(B, device=device) * self.max_dropout  # (B,)

        # Expand to (B, N, C) for element-wise comparison
        thresholds = per_sample_prob.view(B, 1, 1).expand(B, N, C)
        keep_mask = torch.rand(B, N, C, device=device) > thresholds

        keep_mask = self._apply_padding_mask(keep_mask, channel_has_data)
        keep_mask = self._ensure_at_least_one_visible(keep_mask, channel_has_data)

        return keep_mask

    def __repr__(self) -> str:
        return f"UniformDropoutMasking(max_dropout={self.max_dropout})"
