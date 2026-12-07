"""Masking strategies for channel-adaptive vision transformers.

This module provides pluggable masking strategies for training:
- ChannelDropoutMasking: Per-patch Bernoulli dropout with a fixed probability
- UniformDropoutMasking: Per-patch Bernoulli dropout with a per-sample probability
  drawn from U(0, max_dropout) (used by the paper's tokenizer pretraining)
- DCPMasking: Dynamic Channel-Patch masking from ChaMAEViT (used by the paper's
  supervised ChannelMixer and rolled-out runs)
- PerSampleChannelDropoutMasking: Entire channel dropped per sample

Example usage:
    from channel_mixer.models.masking import DCPMasking, ChannelDropoutMasking

    # For supervised learning (DCP)
    masking = DCPMasking(patch_ratio=0.5, p_patch=0.5, p_channel=0.5)

    # For pretraining (channel dropout)
    masking = ChannelDropoutMasking(dropout_prob=0.3)

    # Generate mask
    mask = masking.generate_mask(
        batch_size=32,
        num_patches=196,
        num_channels=5,
        channel_has_data=channel_has_data,  # (B, C) bool tensor
        device=torch.device('cuda'),
    )
    # mask shape: (B, num_patches, num_channels), True=visible, False=masked

Example with Hydra config (using _target_ syntax):
    # In your YAML config:
    # masking:
    #   _target_: channel_mixer.models.masking.DCPMasking
    #   patch_ratio: 0.5
    #   p_patch: 0.5
    #   p_channel: 0.5

    # In code (automatic via hydra.utils.instantiate):
    from hydra.utils import instantiate
    strategy = instantiate(cfg.masking)
"""

from channel_mixer.models.masking.base import MaskingStrategy
from channel_mixer.models.masking.channel_dropout import (
    ChannelDropoutMasking,
    PerSampleChannelDropoutMasking,
    UniformDropoutMasking,
)
from channel_mixer.models.masking.dcp import DCPMasking

__all__ = [
    "MaskingStrategy",
    "ChannelDropoutMasking",
    "PerSampleChannelDropoutMasking",
    "DCPMasking",
    "UniformDropoutMasking",
]
