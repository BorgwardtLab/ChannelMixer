"""CPU installation check: python -m channel_mixer.repro.smoke."""

import torch
from hydra import compose, initialize_config_dir

from channel_mixer.models.vision_transformer import ChannelMixingTokenizer
from channel_mixer.repro.registry import CONF_DIR


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    with initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = compose("config", overrides=["paths=example"])
    assert cfg.model.patch_size > 0, "Invalid model config"

    tokenizer = ChannelMixingTokenizer(
        img_size=32,
        patch_size=8,
        in_chans=5,
        embed_dim=24,
        num_heads=4,
        tokenizer_depth=1,
        channel_embed_mode="none",
    ).cpu()
    for channels in (3, 5):
        tokenizer.zero_grad(set_to_none=True)
        tokens = tokenizer(torch.randn(2, channels, 32, 32))
        assert tokens.shape == (2, 16, 24), tokens.shape
        assert torch.isfinite(tokens).all(), "Non-finite tokenizer output"
        tokens.square().mean().backward()
        gradients = [p.grad for p in tokenizer.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        assert any(torch.count_nonzero(g) > 0 for g in gradients), "Zero gradients"
        print(f"CPU: {channels} channels -> {tuple(tokens.shape)} tokens; backward OK")
    print("Installation smoke check passed (config, forward, backward).")


if __name__ == "__main__":
    main()
