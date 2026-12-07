"""Baseline models for comparison with Channel Mixer."""

from channel_mixer.models.baselines.ChannelViT import (
    ChannelViT,
    channelvit_small,
    channelvit_base,
)
from channel_mixer.models.baselines.DiChaViT import (
    DiChaViT,
    dichavit_small,
    dichavit_base,
)
from channel_mixer.models.baselines.ChaMAEViT import (
    ChAMAEViT,
    chamaevit_small,
    chamaevit_base,
)

__all__ = [
    "ChannelViT",
    "channelvit_small",
    "channelvit_base",
    "DiChaViT",
    "dichavit_small",
    "dichavit_base",
    "ChAMAEViT",
    "chamaevit_small",
    "chamaevit_base",
]
