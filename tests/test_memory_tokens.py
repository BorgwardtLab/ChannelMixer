"""Tests for backbone register tokens and tokenizer memory tokens.

Run with:
    pytest tests/test_memory_tokens.py

These tests verify the memory token implementation in the Vision Transformer:
- Backbone register token initialization
- Sequence layout [CLS, reg_0..M-1, patches]
- DINOv2-style positional embedding handling
- Attention masking (memory tokens always valid)
- Backward compatibility when num_memory_tokens=0
- Tokenizer memory tokens in ChannelMixingTokenizer
"""

import pytest
import torch

from channel_mixer.models.vision_transformer import ChannelMixingTokenizer, vit_tiny

IMAGE_SIZE = 32
PATCH_SIZE = 16
NUM_PATCHES = (IMAGE_SIZE // PATCH_SIZE) ** 2

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def sample_images():
    generator = torch.Generator().manual_seed(0)
    return torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE, generator=generator)


def _vit(**kwargs):
    return vit_tiny(img_size=[IMAGE_SIZE], patch_size=PATCH_SIZE, **kwargs)


def _channel_mixer_vit(in_chans=3, vit_memory_tokens=0, **tokenizer_kwargs):
    return _vit(
        in_chans=in_chans,
        num_memory_tokens=vit_memory_tokens,
        tokenizer_type="channel_mixer",
        tokenizer_kwargs={
            "channel_embed_mode": "learned",
            "use_ada_norm": False,
            "tokenizer_depth": 1,
            **tokenizer_kwargs,
        },
    )


def _channel_mixer_tokenizer(**kwargs):
    return ChannelMixingTokenizer(
        img_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        embed_dim=32,
        num_heads=4,
        channel_embed_mode="learned",
        tokenizer_depth=2,
        **kwargs,
    )


def _cls_objective(cls_output):
    """A fixed random projection of the CLS output: unlike output.sum(), it does not
    vanish after the final LayerNorm."""
    generator = torch.Generator().manual_seed(1)
    projection = torch.randn(cls_output.shape[-1], generator=generator)
    return (cls_output @ projection).sum()


# =============================================================================
# VisionTransformer Memory Token Tests
# =============================================================================


class TestVisionTransformerMemoryTokens:
    """Tests for memory tokens in VisionTransformer."""

    @pytest.mark.parametrize("kwargs", [{}, {"num_memory_tokens": 0}])
    def test_no_memory_tokens_default(self, sample_images, kwargs):
        """Without register tokens the sequence is [CLS, patches] (also the default)."""
        model = _vit(in_chans=3, **kwargs)
        assert model.num_memory_tokens == 0
        assert model.num_extra_tokens == 1  # Just CLS
        assert model.memory_tokens is None

        with torch.no_grad():
            output, _ = model(sample_images, return_all_embeddings=True)

        assert output.shape == (2, 1 + NUM_PATCHES, model.embed_dim)

    def test_memory_token_initialization(self):
        """Test that memory tokens are created with correct shape."""
        num_memory_tokens = 4
        model = _vit(in_chans=3, num_memory_tokens=num_memory_tokens)

        assert model.num_memory_tokens == num_memory_tokens
        assert model.num_extra_tokens == 1 + num_memory_tokens
        assert model.memory_tokens.shape == (1, num_memory_tokens, model.embed_dim)

    def test_memory_token_register_init(self):
        """Test that backbone memory/register tokens use DINOv2-style near-zero init."""
        model = _vit(in_chans=3, num_memory_tokens=4)

        assert model.memory_tokens.abs().max() < 1e-4
        assert model.memory_tokens.std() < 1e-5

    def test_pos_embed_size_with_memory_tokens(self):
        """Test that backbone register tokens do not receive positional embeddings."""
        model = _vit(in_chans=3, num_memory_tokens=4)

        # pos_embed should be [1, CLS + n_patches, embed_dim], excluding registers.
        assert model.pos_embed.shape == (1, 1 + NUM_PATCHES, model.embed_dim)

    def test_sequence_layout_cls_memory_patches(self, sample_images):
        """The sequence is [CLS, reg_0..M-1, patches]; registers get no pos embedding."""
        num_memory_tokens = 4
        model = _vit(in_chans=3, num_memory_tokens=num_memory_tokens).eval()
        with torch.no_grad():
            model.cls_token.fill_(1.0)
            model.memory_tokens.fill_(2.0)
            model.patch_embed.proj.weight.zero_()
            model.patch_embed.proj.bias.fill_(3.0)
            model.pos_embed.normal_()

            tokens = model.prepare_tokens(sample_images)
            all_embeddings, _ = model(sample_images, return_all_embeddings=True)
            cls_output = model(sample_images)

        pos_embed = model.pos_embed.expand(2, -1, -1)
        torch.testing.assert_close(tokens[:, :1], 1.0 + pos_embed[:, :1])
        torch.testing.assert_close(
            tokens[:, 1 : 1 + num_memory_tokens],
            torch.full((2, num_memory_tokens, model.embed_dim), 2.0),
        )
        torch.testing.assert_close(
            tokens[:, 1 + num_memory_tokens :], 3.0 + pos_embed[:, 1:]
        )
        assert all_embeddings.shape == (
            2,
            1 + num_memory_tokens + NUM_PATCHES,
            model.embed_dim,
        )
        torch.testing.assert_close(cls_output, all_embeddings[:, 0])

    def test_memory_tokens_affect_cls_token(self, sample_images):
        """Changing only the register values changes the CLS output via attention."""
        torch.manual_seed(0)
        model = _vit(in_chans=3, num_memory_tokens=4).eval()

        with torch.no_grad():
            output_before = model(sample_images)
            model.memory_tokens.normal_()
            output_after = model(sample_images)

        assert not torch.allclose(output_before, output_after)

    def test_detect_empty_patches_extra_tokens_always_valid(self, sample_images):
        """CLS/register entries are always valid; only empty patches are invalid."""
        num_memory_tokens = 4
        model = _vit(in_chans=3, num_memory_tokens=num_memory_tokens)
        sample_images[:, :, :PATCH_SIZE, :PATCH_SIZE] = 0  # first patch is empty

        valid_mask = model.detect_empty_patches(sample_images)

        expected = torch.ones(2, 1 + num_memory_tokens + NUM_PATCHES, dtype=torch.bool)
        expected[:, 1 + num_memory_tokens] = False
        torch.testing.assert_close(valid_mask, expected)

    def test_channel_mixer_variable_channels_with_memory(self):
        """Register tokens are inserted with a channel mixer tokenizer and padding."""
        num_memory_tokens = 4
        model = _channel_mixer_vit(in_chans=6, vit_memory_tokens=num_memory_tokens)
        images = torch.randn(3, 6, IMAGE_SIZE, IMAGE_SIZE)

        with torch.no_grad():
            output, _ = model(
                images,
                n_real_channels=torch.tensor([1, 4, 6]),
                return_all_embeddings=True,
            )

        assert output.shape == (3, 1 + num_memory_tokens + NUM_PATCHES, model.embed_dim)
        assert torch.isfinite(output).all()

    def test_interpolate_pos_encoding_different_resolution(self):
        """Test that position embedding interpolation works with memory tokens."""
        num_memory_tokens = 4
        model = _vit(in_chans=3, num_memory_tokens=num_memory_tokens)
        larger_images = torch.randn(2, 3, 48, 48)

        with torch.no_grad():
            output, _ = model(larger_images, return_all_embeddings=True)

        expected_patches = (48 // PATCH_SIZE) ** 2
        assert output.shape == (
            2,
            1 + num_memory_tokens + expected_patches,
            model.embed_dim,
        )

    def test_gradients_flow_to_memory_tokens(self, sample_images):
        torch.manual_seed(0)
        model = _vit(in_chans=3, num_memory_tokens=4)

        _cls_objective(model(sample_images)).backward()

        gradient = model.memory_tokens.grad
        assert gradient is not None
        assert torch.isfinite(gradient).all()
        assert gradient.abs().sum() > 0


# =============================================================================
# ChannelMixingTokenizer Memory Token Tests
# =============================================================================


class TestChannelMixingTokenizerMemoryTokens:
    """Tests for memory tokens in ChannelMixingTokenizer."""

    def test_no_memory_tokens_default(self):
        """Test that num_memory_tokens defaults to 0 in tokenizer."""
        model = _channel_mixer_vit()
        assert model.patch_embed.num_memory_tokens == 0
        assert model.patch_embed.memory_tokens is None

    def test_identical_behavior_with_zero_memory_tokens(self, sample_images):
        """Explicit num_memory_tokens=0 matches the default numerically."""
        model_default = _channel_mixer_vit().eval()
        model_explicit = _channel_mixer_vit(num_memory_tokens=0).eval()
        model_explicit.load_state_dict(model_default.state_dict())

        with torch.no_grad():
            output_default = model_default(sample_images)
            output_explicit = model_explicit(sample_images)

        torch.testing.assert_close(output_explicit, output_default, rtol=0, atol=0)

    def test_memory_token_initialization(self):
        """Test that memory tokens are created with correct shape in tokenizer."""
        num_mem_tokens = 4
        tokenizer = _channel_mixer_vit(num_memory_tokens=num_mem_tokens).patch_embed

        assert tokenizer.num_memory_tokens == num_mem_tokens
        # Shape: (1, 1, M, D) - expandable to (B, num_patches, M, D)
        assert tokenizer.memory_tokens.shape == (
            1,
            1,
            num_mem_tokens,
            tokenizer.embed_dim,
        )
        assert not hasattr(tokenizer, "memory_pos_embed")

    def test_memory_token_register_like_init(self):
        """Test that tokenizer memory tokens use register-like near-zero init."""
        tokenizer = _channel_mixer_vit(num_memory_tokens=4).patch_embed

        # Register-like near-zero initialization, matching backbone registers.
        assert tokenizer.memory_tokens.abs().max() < 1e-4
        assert tokenizer.memory_tokens.std() < 1e-5

    @pytest.mark.parametrize("use_ada_norm", [False, True])
    def test_memory_tokens_are_internal_and_attended(self, sample_images, use_ada_norm):
        """Memory tokens are not emitted, but their values change the patch tokens."""
        torch.manual_seed(0)
        tokenizer = _channel_mixer_tokenizer(
            in_chans=3, num_memory_tokens=4, use_ada_norm=use_ada_norm
        ).eval()

        with torch.no_grad():
            output_before = tokenizer(sample_images)
            tokenizer.memory_tokens.normal_()
            output_after = tokenizer(sample_images)

        assert output_before.shape == (2, NUM_PATCHES, 32)
        assert not torch.allclose(output_before, output_after)

    @pytest.mark.parametrize("use_ada_norm", [False, True])
    def test_padded_batch_matches_unpadded_samples(self, use_ada_norm):
        """With memory tokens, padded channels are still masked out exactly: each
        padded sample gives the same tokens as the sample without its padding."""
        torch.manual_seed(0)
        tokenizer = _channel_mixer_tokenizer(
            in_chans=6, num_memory_tokens=2, use_ada_norm=use_ada_norm
        ).eval()
        with torch.no_grad():
            tokenizer.memory_tokens.normal_()
        # Padded channels hold random values, so only the mask can hide them.
        images = torch.randn(3, 6, IMAGE_SIZE, IMAGE_SIZE)
        n_real_channels = torch.tensor([2, 4, 6])

        with torch.no_grad():
            batched = tokenizer(images, n_real_channels=n_real_channels)
            for sample, n_real in enumerate(n_real_channels.tolist()):
                single = tokenizer(images[sample : sample + 1, :n_real])
                torch.testing.assert_close(
                    batched[sample : sample + 1], single, rtol=1e-5, atol=1e-5
                )

    def test_combined_vit_and_tokenizer_memory_tokens(self, sample_images):
        """Only the backbone registers appear in the backbone sequence."""
        vit_mem_tokens = 4
        model = _channel_mixer_vit(
            vit_memory_tokens=vit_mem_tokens, num_memory_tokens=2
        )
        assert model.num_memory_tokens == vit_mem_tokens
        assert model.patch_embed.num_memory_tokens == 2

        with torch.no_grad():
            output, _ = model(sample_images, return_all_embeddings=True)

        assert output.shape == (2, 1 + vit_mem_tokens + NUM_PATCHES, model.embed_dim)

    def test_gradients_flow_to_tokenizer_memory_tokens(self, sample_images):
        torch.manual_seed(0)
        model = _channel_mixer_vit(num_memory_tokens=4)

        _cls_objective(model(sample_images)).backward()

        gradient = model.patch_embed.memory_tokens.grad
        assert gradient is not None
        assert torch.isfinite(gradient).all()
        assert gradient.abs().sum() > 0
