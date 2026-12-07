"""Unit tests for masking strategies.

Tests cover:
1. Invariants shared by all strategies (shape, dtype, padding, visibility)
2. DCP mode selection probabilities and patch/channel mask structure
3. Channel dropout probability distributions
4. Integration with the tokenizers
"""

import pytest
import torch

from channel_mixer.models.masking import (
    ChannelDropoutMasking,
    DCPMasking,
    PerSampleChannelDropoutMasking,
    UniformDropoutMasking,
)
from channel_mixer.models.vision_transformer import (
    ChannelMixingTokenizer,
    RolledOutTokenizer,
)

# Aggressive settings so that the at-least-one-visible fallback is exercised.
STRATEGIES = {
    "channel_dropout": lambda: ChannelDropoutMasking(dropout_prob=0.9),
    "per_sample_channel_dropout": lambda: PerSampleChannelDropoutMasking(
        dropout_prob=0.9
    ),
    "uniform_dropout": lambda: UniformDropoutMasking(max_dropout=0.9),
    "dcp": lambda: DCPMasking(patch_ratio=0.9, p_patch=0.4, p_channel=0.3),
}


class TestMaskingInvariants:
    """Guarantees every masking strategy gives (see MaskingStrategy.generate_mask)."""

    @pytest.mark.parametrize("num_patches", [1, 49])
    @pytest.mark.parametrize("name", STRATEGIES)
    def test_padding_and_visibility(self, name, num_patches):
        """Padded channels are never visible and every patch keeps a real channel."""
        torch.manual_seed(0)
        channel_has_data = torch.tensor(
            [
                [True, True, True, True, True],
                [True, True, True, False, False],
                [True, True, False, False, False],
                [True, True, True, True, False],
                [True, False, False, False, False],
            ]
        ).repeat(8, 1)
        B, C = channel_has_data.shape

        mask = STRATEGIES[name]().generate_mask(
            batch_size=B,
            num_patches=num_patches,
            num_channels=C,
            channel_has_data=channel_has_data,
            device=torch.device("cpu"),
        )

        assert mask.shape == (B, num_patches, C)
        assert mask.dtype == torch.bool
        assert not (mask & ~channel_has_data.unsqueeze(1)).any()
        assert mask.any(dim=-1).all()
        # A sample with a single real channel must always show that channel.
        assert mask[4::5, :, 0].all()

    @pytest.mark.parametrize("name", STRATEGIES)
    def test_all_padded_sample_is_fully_masked(self, name):
        torch.manual_seed(0)
        channel_has_data = torch.tensor(
            [[True, True, True, True, True], [False, False, False, False, False]]
        )

        mask = STRATEGIES[name]().generate_mask(
            batch_size=2,
            num_patches=49,
            num_channels=5,
            channel_has_data=channel_has_data,
            device=torch.device("cpu"),
        )

        assert not mask[1].any()
        assert mask[0].any(dim=-1).all()


class TestChannelDropoutMasking:
    """Tests for per-patch Bernoulli channel dropout."""

    def test_dropout_probability_approximate(self):
        """Verify empirical dropout rate is close to specified probability."""
        torch.manual_seed(0)
        dropout_prob = 0.3
        masking = ChannelDropoutMasking(dropout_prob=dropout_prob)
        B, N, C = 100, 196, 5
        channel_has_data = torch.ones(B, C, dtype=torch.bool)

        mask = masking.generate_mask(
            batch_size=B,
            num_patches=N,
            num_channels=C,
            channel_has_data=channel_has_data,
            device=torch.device("cpu"),
        )

        # Tolerance covers the small extra keep rate of the at-least-one guarantee.
        keep_rate = mask.float().mean().item()
        assert abs(keep_rate - (1 - dropout_prob)) < 0.05

    def test_dropout_zero_keeps_all(self):
        """Verify dropout_prob=0 keeps all channels."""
        masking = ChannelDropoutMasking(dropout_prob=0.0)
        B, N, C = 4, 49, 5
        channel_has_data = torch.ones(B, C, dtype=torch.bool)

        mask = masking.generate_mask(
            batch_size=B,
            num_patches=N,
            num_channels=C,
            channel_has_data=channel_has_data,
            device=torch.device("cpu"),
        )

        assert mask.all(), "With dropout=0, all channels should be visible"


class TestUniformDropoutMasking:
    """Tests for per-patch dropout with a per-sample rate drawn from U(0, max_dropout)."""

    def test_per_sample_dropout_rates_follow_the_uniform_distribution(self):
        torch.manual_seed(0)
        max_dropout = 0.5
        masking = UniformDropoutMasking(max_dropout=max_dropout)
        B, N, C = 400, 196, 5
        channel_has_data = torch.ones(B, C, dtype=torch.bool)

        mask = masking.generate_mask(
            batch_size=B,
            num_patches=N,
            num_channels=C,
            channel_has_data=channel_has_data,
            device=torch.device("cpu"),
        )

        drop_rates = 1 - mask.float().mean(dim=(1, 2))  # (B,)
        # U(0, max_dropout) has mean max_dropout / 2 and std max_dropout / sqrt(12).
        assert abs(drop_rates.mean().item() - max_dropout / 2) < 0.02
        assert abs(drop_rates.std().item() - max_dropout / 12**0.5) < 0.02
        # Binomial noise per sample is ~0.016 (N * C = 980 draws).
        assert drop_rates.max().item() < max_dropout + 0.05
        assert drop_rates.min().item() < 0.02

    @pytest.mark.parametrize("max_dropout", [0.0, 1.0, -0.1])
    def test_invalid_max_dropout_rejected(self, max_dropout):
        with pytest.raises(ValueError, match="max_dropout"):
            UniformDropoutMasking(max_dropout=max_dropout)


class TestDCPMasking:
    """Tests for DCP masking algorithm."""

    def test_patch_mode_structure(self):
        """Verify patch mode masks fixed number of patches per channel."""
        # Force patch mode only
        masking = DCPMasking(patch_ratio=0.5, p_patch=1.0, p_channel=0.0)
        B, N, C = 1, 100, 3
        channel_has_data = torch.ones(B, C, dtype=torch.bool)

        torch.manual_seed(42)
        mask = masking.generate_mask(
            batch_size=B,
            num_patches=N,
            num_channels=C,
            channel_has_data=channel_has_data,
            device=torch.device("cpu"),
        )

        # Each channel should have ~50% visible (after at-least-one adjustment)
        # Note: _ensure_at_least_one_visible adds extra visible tokens when all channels
        # are masked at a patch. With patch_ratio=0.5 and C=3:
        #   P(all masked) = 0.5^3 = 0.125 → ~12.5 patches need fixing
        #   Extra visible per channel ≈ 12.5/3 ≈ 4.2
        # So expected visible ≈ 50 + 4 = 54, with some variance
        expected_visible = int(N * (1 - 0.5))  # 50 patches base
        for c in range(C):
            visible = mask[0, :, c].sum().item()
            # Allow tolerance for at-least-one guarantee (~4-6 extra) plus variance
            assert (
                abs(visible - expected_visible) <= 10
            ), f"Channel {c} has {visible} visible, expected ~{expected_visible}"

    def test_channel_mode_structure(self):
        """Channel mode keeps or masks every channel as a whole, keeping at least one."""
        torch.manual_seed(0)
        masking = DCPMasking(patch_ratio=0.5, p_patch=0.0, p_channel=1.0)
        B, N, C = 100, 49, 5
        channel_has_data = torch.ones(B, C, dtype=torch.bool)

        mask = masking.generate_mask(
            batch_size=B,
            num_patches=N,
            num_channels=C,
            channel_has_data=channel_has_data,
            device=torch.device("cpu"),
        )

        # Every channel is identical across all patches of a sample.
        assert (mask == mask[:, :1]).all()
        visible_channels = mask[:, 0].sum(dim=-1)  # (B,)
        assert (visible_channels >= 1).all()
        # k ~ U{0, ..., C-1} masked channels: both no and maximal masking occur.
        assert (visible_channels == C).any()
        assert (visible_channels == 1).any()

    def test_mode_selection_probabilities(self):
        """Verify modes are selected with approximately correct frequencies."""
        # p_patch=0.5, p_channel=0.5 → 50% each, 0% combined
        masking = DCPMasking(patch_ratio=0.5, p_patch=0.5, p_channel=0.5)
        B, N, C = 1, 100, 5
        channel_has_data = torch.ones(B, C, dtype=torch.bool)

        patch_mode_count = 0
        channel_mode_count = 0
        num_trials = 500

        for seed in range(num_trials):
            torch.manual_seed(seed)
            mask = masking.generate_mask(
                batch_size=B,
                num_patches=N,
                num_channels=C,
                channel_has_data=channel_has_data,
                device=torch.device("cpu"),
            )

            # Heuristic: if any channel is mostly uniform (>95% same value),
            # likely channel mode was selected
            is_channel_mode = False
            for c in range(C):
                visible_ratio = mask[0, :, c].float().mean()
                if visible_ratio < 0.1 or visible_ratio > 0.99:
                    is_channel_mode = True
                    break

            if is_channel_mode:
                channel_mode_count += 1
            else:
                patch_mode_count += 1

        # Should be roughly 50/50 (allow 10% tolerance)
        patch_ratio = patch_mode_count / num_trials
        assert (
            0.35 < patch_ratio < 0.65
        ), f"Patch mode ratio {patch_ratio:.2f} outside expected range [0.35, 0.65]"

    def test_combined_mode_structure(self):
        """Verify combined mode has both patch and channel masking."""
        # Force combined mode only
        masking = DCPMasking(patch_ratio=0.5, p_patch=0.0, p_channel=0.0)
        B, N, C = 1, 100, 5
        channel_has_data = torch.ones(B, C, dtype=torch.bool)

        # Look for combined effect: some channels fully masked, others partially
        found_combined = False
        for seed in range(200):
            torch.manual_seed(seed)
            mask = masking.generate_mask(
                batch_size=B,
                num_patches=N,
                num_channels=C,
                channel_has_data=channel_has_data,
                device=torch.device("cpu"),
            )

            # Count visible patches per channel
            visible_per_channel = mask[0].sum(dim=0)  # (C,)

            # Combined mode should have some channels with 0 visible (channel mask)
            # and some with ~50 visible (patch mask)
            has_full_mask = (visible_per_channel <= 1).any()
            has_partial_mask = (
                (visible_per_channel > 1) & (visible_per_channel < N)
            ).any()

            if has_full_mask and has_partial_mask:
                found_combined = True
                break

        assert (
            found_combined
        ), "Never found combined mode pattern (full + partial channel masking)"

    def test_invalid_probabilities_rejected(self):
        """Verify invalid probability combinations are rejected."""
        with pytest.raises(ValueError):
            DCPMasking(patch_ratio=0.5, p_patch=0.7, p_channel=0.5)  # Sum > 1

        with pytest.raises(ValueError):
            DCPMasking(patch_ratio=-0.1, p_patch=0.5, p_channel=0.5)  # Negative

        with pytest.raises(ValueError):
            DCPMasking(patch_ratio=1.5, p_patch=0.5, p_channel=0.5)  # > 1


class TestPerSampleChannelDropoutMasking:
    """Tests for per-sample channel dropout."""

    def test_uniform_across_patches(self):
        """Verify each sample has the same channel mask at every patch."""
        torch.manual_seed(0)
        masking = PerSampleChannelDropoutMasking(dropout_prob=0.3)
        B, N, C = 16, 49, 5
        channel_has_data = torch.ones(B, C, dtype=torch.bool)

        mask = masking.generate_mask(
            batch_size=B,
            num_patches=N,
            num_channels=C,
            channel_has_data=channel_has_data,
            device=torch.device("cpu"),
        )

        assert (mask == mask[:, :1]).all()
        assert not mask.all(), "Expected some channels to be dropped"


# =============================================================================
# Integration Tests with the tokenizers
# =============================================================================


class TestChannelMixingTokenizerIntegration:
    """Integration tests for masking strategies with ChannelMixingTokenizer."""

    @pytest.fixture
    def tokenizer_config(self):
        """Common configuration for tokenizer tests."""
        return {
            "img_size": 64,
            "patch_size": 16,
            "in_chans": 4,
            "embed_dim": 64,
            "tokenizer_depth": 1,
            "num_heads": 4,
        }

    @pytest.mark.parametrize("name", STRATEGIES)
    def test_tokenizer_with_masking_strategy(self, tokenizer_config, name):
        """Verify the tokenizer trains with each masking strategy."""
        torch.manual_seed(0)
        tokenizer = ChannelMixingTokenizer(
            masking_strategy=STRATEGIES[name](),
            **tokenizer_config,
        )

        B, C, H, W = 2, 4, 64, 64
        x = torch.randn(B, C, H, W)

        tokenizer.train()
        output = tokenizer(x)

        num_patches = (H // 16) * (W // 16)
        assert output.shape == (B, num_patches, 64)
        assert torch.isfinite(output).all()

    def test_no_masking_during_eval(self, tokenizer_config):
        """Verify masking is not applied during evaluation."""

        # Use aggressive masking to detect if it's applied
        masking = DCPMasking(patch_ratio=0.9, p_patch=1.0, p_channel=0.0)
        tokenizer = ChannelMixingTokenizer(
            masking_strategy=masking,
            **tokenizer_config,
        )

        B, C, H, W = 2, 4, 64, 64
        x = torch.randn(B, C, H, W)

        # Get output in eval mode
        tokenizer.eval()
        torch.manual_seed(42)
        output_eval = tokenizer(x)

        # Run multiple times - should be identical in eval (deterministic)
        torch.manual_seed(123)  # Different seed
        output_eval2 = tokenizer(x)

        # Outputs should be identical in eval mode (no masking)
        assert torch.allclose(output_eval, output_eval2, atol=1e-6)

    def test_training_mode_applies_masking(self, tokenizer_config):
        """Verify masking is applied during training (outputs differ per run)."""

        # Use moderate dropout
        masking = ChannelDropoutMasking(dropout_prob=0.5)
        tokenizer = ChannelMixingTokenizer(
            masking_strategy=masking,
            **tokenizer_config,
        )

        B, C, H, W = 2, 4, 64, 64
        x = torch.randn(B, C, H, W)

        tokenizer.train()

        # Run with different seeds
        torch.manual_seed(42)
        output1 = tokenizer(x)

        torch.manual_seed(123)
        output2 = tokenizer(x)

        # Outputs should differ due to different masking
        # (This could theoretically fail if random masks happen to be identical,
        # but probability is negligible with 0.5 dropout)
        assert not torch.allclose(output1, output2, atol=1e-6)

    def test_tokenizer_with_padded_channels(self, tokenizer_config):
        """Verify masking works correctly with padded (missing) channels."""

        masking = DCPMasking(patch_ratio=0.5, p_patch=0.5, p_channel=0.5)
        tokenizer = ChannelMixingTokenizer(
            masking_strategy=masking,
            **tokenizer_config,
        )

        B, C, H, W = 2, 4, 64, 64
        x = torch.randn(B, C, H, W)

        # Sample 0: only 3 real channels, sample 1: only 2 real channels
        n_real_channels = torch.tensor([3, 2])

        tokenizer.train()
        output = tokenizer(x, n_real_channels=n_real_channels)

        num_patches = (H // 16) * (W // 16)
        assert output.shape == (B, num_patches, 64)

    def test_tokenizer_with_memory_tokens_and_masking(self):
        """Verify masking integrates correctly with memory tokens."""

        masking = DCPMasking(patch_ratio=0.5, p_patch=0.5, p_channel=0.5)
        tokenizer = ChannelMixingTokenizer(
            img_size=64,
            patch_size=16,
            in_chans=4,
            embed_dim=64,
            tokenizer_depth=1,
            num_heads=4,
            num_memory_tokens=3,  # Add memory tokens
            masking_strategy=masking,
        )

        B, C, H, W = 2, 4, 64, 64
        x = torch.randn(B, C, H, W)

        tokenizer.train()
        output = tokenizer(x)

        num_patches = (H // 16) * (W // 16)
        # Output shape shouldn't change - memory tokens are internal
        assert output.shape == (B, num_patches, 64)


class TestConvertStrategyMaskToAttnMask:
    """Test the _convert_strategy_mask_to_attn_mask helper method."""

    def test_output_shape(self):
        """Verify output shape is (B*N, 1, 1, C+1)."""
        tokenizer = ChannelMixingTokenizer(
            img_size=64,
            patch_size=16,
            in_chans=4,
            embed_dim=64,
            tokenizer_depth=1,
            num_heads=4,
        )

        B, N, C = 2, 16, 4
        strategy_mask = torch.ones(B, N, C, dtype=torch.bool)

        attn_mask = tokenizer._convert_strategy_mask_to_attn_mask(strategy_mask, B, N)

        assert attn_mask.shape == (B * N, 1, 1, C + 1)
        assert attn_mask.dtype == torch.bool

    @pytest.mark.parametrize("num_cmt", [1, 2])
    def test_strategy_mask_preserved(self, num_cmt):
        """The CMT prefix is always visible and the channel slice equals the strategy mask."""
        tokenizer = ChannelMixingTokenizer(
            img_size=64,
            patch_size=16,
            in_chans=3,
            embed_dim=64,
            tokenizer_depth=1,
            num_heads=4,
            num_cmt=num_cmt,
        )

        torch.manual_seed(0)
        B, N, C = 2, 4, 3
        strategy_mask = torch.rand(B, N, C) > 0.5
        strategy_mask[0, 0] = False  # A fully masked patch keeps its CMTs visible
        assert strategy_mask.any() and not strategy_mask.all()

        attn_mask = tokenizer._convert_strategy_mask_to_attn_mask(strategy_mask, B, N)
        attn_mask = attn_mask.reshape(B, N, num_cmt + C)

        assert attn_mask[..., :num_cmt].all()
        torch.testing.assert_close(attn_mask[..., num_cmt:], strategy_mask)


class TestTokenizerWithMaskingConfig:
    """Test tokenizer instantiation with masking dict config (Hydra-style)."""

    @pytest.fixture
    def tokenizer_config(self):
        return {
            "img_size": 64,
            "patch_size": 16,
            "in_chans": 4,
            "embed_dim": 64,
            "tokenizer_depth": 1,
            "num_heads": 4,
        }

    def test_tokenizer_with_dcp_config_dict(self, tokenizer_config):
        """Test creating tokenizer with DCP masking via Hydra _target_ config."""

        # p_patch + p_channel must be <= 1
        masking_config = {
            "_target_": "channel_mixer.models.masking.DCPMasking",
            "patch_ratio": 0.3,
            "p_patch": 0.4,
            "p_channel": 0.3,
        }

        tokenizer = ChannelMixingTokenizer(
            masking=masking_config,
            **tokenizer_config,
        )

        assert tokenizer.masking_strategy is not None
        assert isinstance(tokenizer.masking_strategy, DCPMasking)
        assert tokenizer.masking_strategy.patch_ratio == 0.3
        assert tokenizer.masking_strategy.p_patch == 0.4
        assert tokenizer.masking_strategy.p_channel == 0.3

    def test_tokenizer_with_channel_dropout_config_dict(self, tokenizer_config):
        """Test creating tokenizer with ChannelDropout masking via Hydra _target_ config."""

        masking_config = {
            "_target_": "channel_mixer.models.masking.ChannelDropoutMasking",
            "dropout_prob": 0.4,
        }

        tokenizer = ChannelMixingTokenizer(
            masking=masking_config,
            **tokenizer_config,
        )

        assert tokenizer.masking_strategy is not None
        assert isinstance(tokenizer.masking_strategy, ChannelDropoutMasking)
        assert tokenizer.masking_strategy.dropout_prob == 0.4

    def test_tokenizer_with_null_masking(self, tokenizer_config):
        """Test creating tokenizer with null masking (disabled)."""

        tokenizer = ChannelMixingTokenizer(
            masking=None,
            **tokenizer_config,
        )

        assert tokenizer.masking_strategy is None

    def test_tokenizer_strategy_takes_precedence_over_config(self, tokenizer_config):
        """Test that masking_strategy parameter takes precedence over masking dict."""

        # Create strategy with specific params
        strategy = DCPMasking(patch_ratio=0.8)
        # Config specifies different strategy type (should be ignored)
        masking_config = {
            "_target_": "channel_mixer.models.masking.ChannelDropoutMasking",
            "dropout_prob": 0.5,
        }

        tokenizer = ChannelMixingTokenizer(
            masking_strategy=strategy,
            masking=masking_config,  # Should be ignored
            **tokenizer_config,
        )

        # Strategy should be the explicitly passed one
        assert isinstance(tokenizer.masking_strategy, DCPMasking)
        assert tokenizer.masking_strategy.patch_ratio == 0.8

    def test_rolled_out_tokenizer_with_masking_config(self, tokenizer_config):
        """Test RolledOutTokenizer accepts the Hydra _target_ DCP config it is run with."""
        masking_config = {
            "_target_": "channel_mixer.models.masking.DCPMasking",
            "patch_ratio": 0.3,
            "p_patch": 0.4,
            "p_channel": 0.3,
        }

        tokenizer = RolledOutTokenizer(
            masking=masking_config,
            **tokenizer_config,
        )

        assert isinstance(tokenizer.masking_strategy, DCPMasking)
        assert tokenizer.masking_strategy.patch_ratio == 0.3
        assert tokenizer.masking_strategy.p_patch == 0.4
        assert tokenizer.masking_strategy.p_channel == 0.3
