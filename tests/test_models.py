"""Tests for model classes.

Run with:
    pytest tests/test_models.py

These tests instantiate models and run forward passes with dummy data.
No data path is required.
"""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from channel_mixer.models import model_utils, tokenizer_utils
from channel_mixer.models.channel_mixing_autoencoder import ChannelMixingAutoEncoder
from channel_mixer.models.DINO import DINO
from channel_mixer.models.masking import ChannelDropoutMasking
from channel_mixer.models.SupervisedViT import SupervisedViT
from channel_mixer.models.vision_transformer import (
    AdaLayerNormZero,
    Block,
    ChannelMixingTokenizer,
    PatchEmbedSharedPerChannel,
    RolledOutTokenizer,
    VisionTransformer,
    create_channel_mask_from_count,
    vit_small,
    vit_tiny,
)

# =============================================================================
# Shared patch embedding tests
# =============================================================================


class TestPatchEmbedSharedPerChannel:
    def test_conv3d_matches_per_channel_conv2d_forward_and_gradients(self):
        torch.manual_seed(0)
        patch_embed = PatchEmbedSharedPerChannel(
            img_size=32, patch_size=8, in_chans=5, embed_dim=24
        )
        x_3d = torch.randn(2, 5, 32, 32, requires_grad=True)
        x_2d = x_3d.detach().clone().requires_grad_(True)

        output_3d = patch_embed(x_3d)

        batch_size, num_channels, height, width = x_2d.shape
        output_2d = torch.nn.functional.conv2d(
            x_2d.reshape(batch_size * num_channels, 1, height, width),
            patch_embed.proj.weight,
            patch_embed.proj.bias,
            stride=patch_embed.patch_size,
        )
        output_2d = output_2d.reshape(
            batch_size, num_channels, patch_embed.embed_dim, -1
        ).transpose(2, 3)

        torch.testing.assert_close(output_3d, output_2d)

        output_gradient = torch.randn_like(output_3d)
        gradients_3d = torch.autograd.grad(
            (output_3d * output_gradient).sum(),
            (x_3d, patch_embed.proj.weight, patch_embed.proj.bias),
            retain_graph=True,
        )
        gradients_2d = torch.autograd.grad(
            (output_2d * output_gradient).sum(),
            (x_2d, patch_embed.proj.weight, patch_embed.proj.bias),
        )
        for gradient_3d, gradient_2d in zip(gradients_3d, gradients_2d):
            torch.testing.assert_close(gradient_3d, gradient_2d)


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def default_config():
    """Minimal config for model instantiation."""
    return {
        "arch": "vit_tiny",
        "patch_size": 16,
        "image_size": 224,
        "out_dim": 1024,
        "norm_last_layer": True,
        "momentum_teacher": 0.996,
        "use_bn_in_head": False,
        "warmup_teacher_temp": 0.04,
        "teacher_temp": 0.07,
        "student_temp": 0.1,
        "warmup_teacher_temp_epochs": 5,
        "freeze_last_layer": 1,
        "centering": "sinkhorn_knopp",
        "do_ibot": False,
        "do_koleo": False,
        "dino_loss_weight": 1.0,
        "koleo_weight": 0.003,
        "tokenizer_type": "standard",
        "tokenizer_kwargs": {},
        "weight_decay": 1e-6,
        "weight_decay_end": 0.04,
        "clip_grad": 3.0,
        "lr": 0.001,
        "warmup_epochs": 5,
        "min_lr": 1e-6,
        "drop_path_rate": 0.1,
        "epochs": 10,
        "batch_size_per_gpu": 4,
    }


@pytest.fixture
def channel_mixer_config(default_config):
    """Config for models using ChannelMixingTokenizer."""
    config = default_config.copy()
    config["tokenizer_type"] = "channel_mixer"
    config["tokenizer_kwargs"] = {
        "channel_embed_mode": "learned",
        "use_ada_norm": True,
        "channel_embed_scale": 0.02,
        "tokenizer_depth": 2,
        "mlp_ratio": 4,
        "shared_patch_embed": True,
        "decoder_embed_dim": 192,
        "decoder_depth": 2,
        "decoder_num_heads": 3,
        "decoder_mlp_ratio": 4,
    }
    return config


@pytest.fixture
def mock_datamodule():
    """Create a mock datamodule for model instantiation."""
    mock = MagicMock()

    # Mock base_dataset with selected_channels
    mock.base_dataset = MagicMock()
    mock.base_dataset.selected_channels = list(range(4))  # 4 channels

    # Mock max_channels (used by some models)
    mock.max_channels = None

    # Prevent MagicMock auto-attributes from tripping image_size consistency checks
    mock.config.image_size = 224

    # Create a simple mock dataset class with proper __getitem__
    class MockDataset:
        def __getitem__(self, idx):
            return {"images": torch.randn(4, 224, 224)}

        def __len__(self):
            return 10

    # Mock train_dataset directly (used by SupervisedViT to get n_channels)
    mock.train_dataset = MockDataset()

    # Mock batch_size (used by get_n_batches_per_epoch)
    mock.batch_size = 4

    # Mock train_dataloader for backward compatibility
    def mock_train_dataloader():
        mock_dataloader = MagicMock()
        mock_dataloader.dataset = MockDataset()
        mock_dataloader.__len__ = lambda self: 10
        return mock_dataloader

    mock.train_dataloader = mock_train_dataloader

    return mock


@pytest.fixture
def dummy_batch():
    """Create a dummy batch for forward pass."""
    return {
        "images": torch.randn(2, 4, 224, 224),  # (B, C, H, W)
        "label": torch.tensor([0, 1]),
    }


# =============================================================================
# Vision Transformer Tests
# =============================================================================


class TestVisionTransformer:
    """Tests for base Vision Transformer models."""

    @pytest.mark.parametrize("arch, embed_dim", [(vit_tiny, 192), (vit_small, 384)])
    def test_forward(self, arch, embed_dim):
        """Test forward pass through vit_tiny / vit_small."""
        model = arch(patch_size=16, in_chans=4, img_size=[32])
        assert model.embed_dim == embed_dim
        x = torch.randn(2, 4, 32, 32)
        with torch.no_grad():
            output = model(x)
        assert output.shape == (2, embed_dim)  # (B, embed_dim)


class TestChannelMixingTokenizer:
    """Tests for ChannelMixingTokenizer."""

    def test_forward(self):
        """Test forward pass through ChannelMixingTokenizer."""
        tokenizer = ChannelMixingTokenizer(
            img_size=32,
            patch_size=16,
            in_chans=4,
            embed_dim=192,
            channel_embed_mode="learned",
            tokenizer_depth=2,
        )
        x = torch.randn(2, 4, 32, 32)
        with torch.no_grad():
            output = tokenizer(x)
        # Output should be patch embeddings
        n_patches = (32 // 16) ** 2
        assert output.shape == (2, n_patches, 192)

    def test_multiple_cmt_forward_blocks_inter_cmt_attention(self):
        tokenizer = ChannelMixingTokenizer(
            img_size=32,
            patch_size=16,
            in_chans=4,
            embed_dim=32,
            channel_embed_mode="learned",
            tokenizer_depth=1,
            num_heads=4,
            num_cmt=2,
            cmt_readout="flatten",
        )
        x = torch.randn(2, 4, 32, 32)
        attention = tokenizer.tokenizer_blocks[0].attn
        attention.forward = MagicMock(wraps=attention.forward)

        output = tokenizer(x)

        assert output.shape == (2, 2 * (32 // 16) ** 2, 32)
        mask = attention.forward.call_args.kwargs["mask"]
        assert mask.shape == (2 * (32 // 16) ** 2, 1, 6, 6)
        expected_cmt_block = torch.eye(2, dtype=torch.bool).expand(
            mask.shape[0], 1, -1, -1
        )
        torch.testing.assert_close(mask[:, :, :2, :2], expected_cmt_block)
        assert mask[:, :, :2, 2:].all()
        assert mask[:, :, 2:, :].all()
        output.sum().backward()
        assert tokenizer.channel_cls_token.grad is not None
        assert torch.isfinite(tokenizer.channel_cls_token.grad).all()

    def test_multiple_cmts_share_patch_positional_embedding(self):
        num_cmt = 2
        model = VisionTransformer(
            img_size=[32],
            patch_size=16,
            in_chans=3,
            embed_dim=16,
            depth=0,
            num_heads=4,
            tokenizer_type="channel_mixer",
            tokenizer_kwargs={
                "channel_embed_mode": "learned",
                "tokenizer_depth": 0,
                "num_heads": 4,
                "num_cmt": num_cmt,
                "cmt_readout": "flatten",
            },
        ).eval()
        x = torch.randn(1, 3, 32, 32)

        with torch.no_grad():
            model.pos_embed.copy_(
                torch.arange(model.pos_embed.numel()).reshape_as(model.pos_embed)
            )
            patch_tokens = model.patch_embed(x)
            prepared_tokens = model.prepare_tokens(x)

        base_tokens = torch.cat(
            (model.cls_token.expand(x.shape[0], -1, -1), patch_tokens), dim=1
        )
        added_pos_embed = prepared_tokens - base_tokens
        expected_patch_pos_embed = model.pos_embed[:, 1:].repeat_interleave(
            num_cmt, dim=1
        )

        torch.testing.assert_close(added_pos_embed[:, :1], model.pos_embed[:, :1])
        torch.testing.assert_close(added_pos_embed[:, 1:], expected_patch_pos_embed)
        assert not torch.equal(
            expected_patch_pos_embed[:, num_cmt - 1],
            expected_patch_pos_embed[:, num_cmt],
        )

    def test_multiple_cmts_receive_distinct_adaln_conditioning(self):
        num_cmt = 2
        tokenizer = ChannelMixingTokenizer(
            img_size=32,
            patch_size=16,
            in_chans=3,
            embed_dim=16,
            channel_embed_mode="learned",
            tokenizer_depth=1,
            num_heads=4,
            use_ada_norm=True,
            num_cmt=num_cmt,
            cmt_readout="flatten",
        ).eval()
        x = torch.randn(2, 3, 32, 32)
        captured_conditioning = []

        def capture_conditioning(module, inputs):
            captured_conditioning.append(inputs[0].detach().clone())

        hook = tokenizer.tokenizer_blocks[0].adaLN_modulation.register_forward_pre_hook(
            capture_conditioning
        )
        with torch.no_grad():
            tokenizer.pos_channel_embed.copy_(
                torch.arange(tokenizer.pos_channel_embed.numel()).reshape_as(
                    tokenizer.pos_channel_embed
                )
            )
            tokenizer(x)
        hook.remove()

        expected = (
            tokenizer.pos_channel_embed[0, :, 0, :]
            .unsqueeze(0)
            .expand(x.shape[0], -1, -1)
        )
        assert len(captured_conditioning) == 1
        torch.testing.assert_close(captured_conditioning[0], expected)
        assert not torch.equal(
            captured_conditioning[0][0, 0], captured_conditioning[0][0, 1]
        )

    def test_eval_masks_channels_that_are_all_zero(self):
        tokenizer = ChannelMixingTokenizer(
            img_size=32,
            patch_size=16,
            in_chans=4,
            embed_dim=32,
            channel_embed_mode="learned",
            tokenizer_depth=1,
            num_heads=4,
        )
        tokenizer.eval()
        tokenizer._generate_zero_channel_mask = MagicMock(
            wraps=tokenizer._generate_zero_channel_mask
        )

        x = torch.randn(2, 4, 32, 32)
        x[:, 1] = 0

        with torch.no_grad():
            tokenizer(x)

        channel_has_data = tokenizer._generate_zero_channel_mask.call_args.kwargs[
            "channel_has_data"
        ]
        assert channel_has_data.tolist() == [
            [True, False, True, True],
            [True, False, True, True],
        ]

    def test_eval_combines_zero_channels_with_explicit_padding(self):
        tokenizer = ChannelMixingTokenizer(
            img_size=32,
            patch_size=16,
            in_chans=4,
            embed_dim=32,
            channel_embed_mode="learned",
            tokenizer_depth=1,
            num_heads=4,
        )
        tokenizer.eval()
        tokenizer._generate_zero_channel_mask = MagicMock(
            wraps=tokenizer._generate_zero_channel_mask
        )

        x = torch.randn(2, 4, 32, 32)
        x[:, 1] = 0

        with torch.no_grad():
            tokenizer(x, n_real_channels=torch.tensor([3, 4]))

        channel_has_data = tokenizer._generate_zero_channel_mask.call_args.kwargs[
            "channel_has_data"
        ]
        assert channel_has_data.tolist() == [
            [True, False, True, False],
            [True, False, True, True],
        ]

    def test_dense_eval_keeps_mask_free_attention_path(self):
        tokenizer = ChannelMixingTokenizer(
            img_size=32,
            patch_size=16,
            in_chans=4,
            embed_dim=32,
            channel_embed_mode="learned",
            tokenizer_depth=1,
            num_heads=4,
        )
        tokenizer.eval()
        tokenizer._generate_zero_channel_mask = MagicMock(
            wraps=tokenizer._generate_zero_channel_mask
        )

        with torch.no_grad():
            tokenizer(torch.randn(2, 4, 32, 32))

        tokenizer._generate_zero_channel_mask.assert_not_called()

    def test_training_does_not_detect_zero_channels(self, monkeypatch):
        count_nonzero = MagicMock(wraps=torch.count_nonzero)
        monkeypatch.setattr(torch, "count_nonzero", count_nonzero)
        tokenizer = ChannelMixingTokenizer(
            img_size=32,
            patch_size=16,
            in_chans=4,
            embed_dim=32,
            channel_embed_mode="learned",
            tokenizer_depth=1,
            num_heads=4,
        )
        tokenizer.train()
        tokenizer.prepare_tokens = MagicMock(wraps=tokenizer.prepare_tokens)
        tokenizer._generate_zero_channel_mask = MagicMock(
            wraps=tokenizer._generate_zero_channel_mask
        )

        x = torch.randn(2, 4, 32, 32)
        x[:, 1] = 0
        tokenizer(x)

        channel_has_data = tokenizer.prepare_tokens.call_args.kwargs["channel_has_data"]
        assert channel_has_data.all()
        count_nonzero.assert_not_called()
        tokenizer._generate_zero_channel_mask.assert_not_called()


# =============================================================================
# DINO Model Tests
# =============================================================================


class TestDINO:
    """Tests for DINO model."""

    def test_forward(self, mock_datamodule, default_config, dummy_batch):
        """Test forward pass through DINO."""
        model = DINO(
            datamodule=mock_datamodule,
            config=SimpleNamespace(**default_config),
            pretrain=False,
        )
        model.eval()
        with torch.no_grad():
            output = model(dummy_batch)
        # Output should be CLS token embeddings
        assert output.shape[0] == 2  # Batch size
        assert output.shape[1] == model.embed_dim

    def test_ibot_patch_tokens_exclude_memory_tokens(self):
        """Test that iBOT patch targets exclude CLS and memory/register tokens."""
        model = DINO.__new__(DINO)
        model.num_memory_tokens = 2
        all_tokens = torch.arange(2 * 7 * 3).reshape(2, 7, 3)

        patch_tokens = model._get_ibot_patch_tokens(all_tokens)

        assert patch_tokens.shape == (2, 4, 3)
        torch.testing.assert_close(patch_tokens, all_tokens[:, 3:])

    def test_ibot_patch_tokens_require_spatial_tokens(self):
        """Test that iBOT fails clearly when only extra tokens are present."""
        model = DINO.__new__(DINO)
        model.num_memory_tokens = 2
        all_tokens = torch.randn(2, 3, 3)

        with pytest.raises(ValueError, match="iBOT requires patch tokens"):
            model._get_ibot_patch_tokens(all_tokens)


class TestDINOWithChannelMixer:
    """Tests for DINO with ChannelMixingTokenizer."""

    def test_forward(self, mock_datamodule, channel_mixer_config, dummy_batch):
        """Test forward pass through DINO with channel mixer."""
        model = DINO(
            datamodule=mock_datamodule,
            config=SimpleNamespace(**channel_mixer_config),
            pretrain=False,
        )
        model.eval()
        with torch.no_grad():
            output = model(dummy_batch)
        assert output.shape[0] == 2


# =============================================================================
# Checkpoint Loading Tests
# =============================================================================


class TestLoadPretrainedWeights:
    """Tests for model_utils.load_pretrained_weights."""

    @pytest.fixture
    def dino_checkpoint(self, tmp_path, mock_datamodule, default_config):
        model = DINO(
            datamodule=mock_datamodule,
            config=SimpleNamespace(**default_config),
            pretrain=True,
        )
        path = tmp_path / "dino.ckpt"
        torch.save({"state_dict": model.state_dict()}, path)
        return str(path), model.state_dict()

    def test_missing_file_raises(self, tmp_path, mock_datamodule, default_config):
        model = SupervisedViT(
            datamodule=mock_datamodule,
            config=SimpleNamespace(**default_config),
            num_classes=3,
        )
        with pytest.raises(FileNotFoundError, match="no_such.ckpt"):
            model_utils.load_pretrained_weights(model, str(tmp_path / "no_such.ckpt"))

    def test_dino_checkpoint_loads_into_inference_model(
        self, dino_checkpoint, mock_datamodule, default_config
    ):
        path, trained = dino_checkpoint
        model = DINO(
            datamodule=mock_datamodule,
            config=SimpleNamespace(**default_config),
            pretrain=False,
        )
        model_utils.load_pretrained_weights(model, path)
        loaded = model.state_dict()
        assert loaded
        for key, value in loaded.items():
            source = key.replace("student.", "student.backbone.", 1)
            torch.testing.assert_close(value, trained[source])

    def test_dino_checkpoint_loads_backbone_into_supervised_model(
        self, dino_checkpoint, mock_datamodule, default_config
    ):
        path, trained = dino_checkpoint
        model = SupervisedViT(
            datamodule=mock_datamodule,
            config=SimpleNamespace(**default_config),
            num_classes=3,
        )
        model_utils.load_pretrained_weights(model, path)
        backbone = {
            k: v for k, v in model.state_dict().items() if k.startswith("backbone.")
        }
        assert backbone
        for key, value in backbone.items():
            torch.testing.assert_close(value, trained[f"student.{key}"])

    def test_checkpoint_without_the_backbone_weights_is_refused(
        self, dino_checkpoint, mock_datamodule, channel_mixer_config
    ):
        # A standard-tokenizer checkpoint has no weights for the ChannelMixer tokenizer.
        path, _ = dino_checkpoint
        model = SupervisedViT(
            datamodule=mock_datamodule,
            config=SimpleNamespace(**channel_mixer_config),
            num_classes=3,
        )
        with pytest.raises(RuntimeError, match="does not match the checkpoint"):
            model_utils.load_pretrained_weights(model, path)


class TestIsMainProcess:
    """Tests for model_utils.is_main_process outside a distributed run."""

    def test_single_process_is_main(self, monkeypatch):
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        monkeypatch.delenv("RANK", raising=False)
        assert model_utils.is_main_process()

    @pytest.mark.parametrize("variable", ["LOCAL_RANK", "RANK"])
    def test_non_zero_rank_is_not_main(self, monkeypatch, variable):
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        monkeypatch.delenv("RANK", raising=False)
        monkeypatch.setenv(variable, "1")
        assert not model_utils.is_main_process()
        monkeypatch.setenv(variable, "0")
        assert model_utils.is_main_process()


# =============================================================================
# SupervisedViT Tests
# =============================================================================


class TestSupervisedViT:
    """Tests for SupervisedViT model."""

    def test_forward(self, mock_datamodule, default_config, dummy_batch):
        """Test forward pass through SupervisedViT."""
        model = SupervisedViT(
            datamodule=mock_datamodule,
            config=SimpleNamespace(**default_config),
            num_classes=10,
        )
        model.eval()
        with torch.no_grad():
            output = model(dummy_batch)
        # Output should be class logits
        assert output.shape == (2, 10)

    @pytest.mark.parametrize("pos_embed_image_size, n_pos", [(None, 1 + 2 * 2), (224, 1 + 14 * 14)])
    def test_pos_embed_image_size(
        self, mock_datamodule, default_config, dummy_batch, pos_embed_image_size, n_pos
    ):
        """pos_embed follows image_size unless pos_embed_image_size asks for another grid."""
        config = default_config.copy()
        config["image_size"] = 32
        config["pos_embed_image_size"] = pos_embed_image_size
        mock_datamodule.config.image_size = 32
        model = SupervisedViT(
            datamodule=mock_datamodule,
            config=SimpleNamespace(**config),
            num_classes=10,
        )
        assert model.backbone.pos_embed.shape[1] == n_pos
        batch = {**dummy_batch, "images": dummy_batch["images"][:, :, :32, :32]}
        model.eval()
        with torch.no_grad():
            assert model(batch).shape == (2, 10)

    def test_reconstruction_repeats_cls_without_patch_position(
        self, mock_datamodule, default_config
    ):
        """Test that the single-CLS reconstruction receives the same CLS at every patch."""
        config = default_config.copy()
        config["image_size"] = 32
        mock_datamodule.config.image_size = 32
        model = SupervisedViT(
            datamodule=mock_datamodule,
            config=SimpleNamespace(**config),
            num_classes=10,
            use_reconstruction_loss=True,
        )

        class RecordingDecoder(torch.nn.Module):
            def __init__(self, n_channels, patch_size):
                super().__init__()
                self.n_channels = n_channels
                self.patch_dim = patch_size**2
                self.tokens = None

            def forward(self, tokens):
                self.tokens = tokens
                values = tokens.mean(dim=-1, keepdim=True).unsqueeze(2)
                return values.expand(-1, -1, self.n_channels, self.patch_dim)

        decoder = RecordingDecoder(model.n_channels, config["patch_size"])
        model.decoder = decoder
        cls_token = torch.randn(2, model.embed_dim, requires_grad=True)
        images = torch.randn(2, model.n_channels, 32, 32)

        loss = model.compute_reconstruction_loss(cls_token, images)

        expected_tokens = cls_token.unsqueeze(1).expand(-1, 4, -1)
        torch.testing.assert_close(decoder.tokens, expected_tokens)
        torch.testing.assert_close(decoder.tokens[:, 0], decoder.tokens[:, 1])

        loss.backward()
        assert cls_token.grad is not None
        assert torch.count_nonzero(cls_token.grad) > 0

    def test_tokenizer_reconstruction_uses_pre_positional_cmt_output(
        self, mock_datamodule, channel_mixer_config
    ):
        config = channel_mixer_config.copy()
        config["image_size"] = 32
        mock_datamodule.config.image_size = 32
        model = SupervisedViT(
            datamodule=mock_datamodule,
            config=SimpleNamespace(**config),
            num_classes=10,
            use_tokenizer_reconstruction_loss=True,
        ).eval()
        images = torch.randn(2, model.n_channels, 32, 32)

        with torch.no_grad():
            logits, tokenizer_tokens = model(images, return_tokenizer_output=True)
            expected_tokens = model.backbone.patch_embed(images)

        assert logits.shape == (2, 10)
        assert tokenizer_tokens.shape == (2, 4, model.embed_dim)
        torch.testing.assert_close(tokenizer_tokens, expected_tokens)

    def test_tokenizer_reconstruction_matches_pretraining_loss_and_backpropagates(
        self, mock_datamodule, channel_mixer_config
    ):
        config = channel_mixer_config.copy()
        config["image_size"] = 32
        mock_datamodule.config.image_size = 32
        model = SupervisedViT(
            datamodule=mock_datamodule,
            config=SimpleNamespace(**config),
            num_classes=10,
            use_tokenizer_reconstruction_loss=True,
        ).eval()
        images = torch.randn(2, model.n_channels, 32, 32)
        _, tokenizer_tokens = model(images, return_tokenizer_output=True)

        pred = model.tokenizer_decoder(tokenizer_tokens)
        loss = model.compute_tokenizer_reconstruction_loss(tokenizer_tokens, images)
        target = model.patchify(images)
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, keepdim=True)
        target = (target - mean) / (var + 1.0e-6) ** 0.5
        pred_flat = pred.permute(0, 1, 3, 2).reshape_as(target)
        expected_loss = ((pred_flat - target) ** 2).mean()

        torch.testing.assert_close(loss, expected_loss)
        loss.backward()
        assert any(
            parameter.grad is not None
            for parameter in model.backbone.patch_embed.parameters()
        )
        assert any(
            parameter.grad is not None
            for parameter in model.tokenizer_decoder.parameters()
        )

    def test_loads_pretrained_tokenizer_decoder_strictly(
        self, mock_datamodule, channel_mixer_config, tmp_path
    ):
        config = channel_mixer_config.copy()
        config["image_size"] = 32
        mock_datamodule.config.image_size = 32
        model = SupervisedViT(
            datamodule=mock_datamodule,
            config=SimpleNamespace(**config),
            num_classes=10,
            use_tokenizer_reconstruction_loss=True,
        )
        expected = {
            key: torch.randn_like(value)
            for key, value in model.tokenizer_decoder.state_dict().items()
        }
        checkpoint_path = tmp_path / "autoencoder.ckpt"
        torch.save(
            {
                "state_dict": {
                    f"decoder.{key}": value for key, value in expected.items()
                }
            },
            checkpoint_path,
        )

        tokenizer_utils.load_pretrained_channel_mixer_decoder_weights(
            model, str(checkpoint_path), verbose=False
        )

        for key, value in model.tokenizer_decoder.state_dict().items():
            torch.testing.assert_close(value, expected[key])

    def test_slices_pretrained_decoder_channel_embeddings(
        self, mock_datamodule, channel_mixer_config, tmp_path
    ):
        config = channel_mixer_config.copy()
        config["image_size"] = 32
        mock_datamodule.config.image_size = 32
        model = SupervisedViT(
            datamodule=mock_datamodule,
            config=SimpleNamespace(**config),
            num_classes=10,
            use_tokenizer_reconstruction_loss=True,
        )
        decoder_state = {
            key: value.clone()
            for key, value in model.tokenizer_decoder.state_dict().items()
        }
        target_channels = decoder_state["decoder_pos_embed"].shape[1]
        decoder_state["decoder_pos_embed"] = torch.randn(
            1,
            target_channels + 3,
            decoder_state["decoder_pos_embed"].shape[2],
        )
        checkpoint_path = tmp_path / "autoencoder.ckpt"
        torch.save(
            {
                "state_dict": {
                    f"decoder.{key}": value for key, value in decoder_state.items()
                }
            },
            checkpoint_path,
        )

        tokenizer_utils.load_pretrained_channel_mixer_decoder_weights(
            model, str(checkpoint_path), verbose=False
        )

        torch.testing.assert_close(
            model.tokenizer_decoder.decoder_pos_embed,
            decoder_state["decoder_pos_embed"][:, :target_channels],
        )

    def test_rejects_other_pretrained_decoder_shape_mismatches(
        self, mock_datamodule, channel_mixer_config, tmp_path
    ):
        config = channel_mixer_config.copy()
        config["image_size"] = 32
        mock_datamodule.config.image_size = 32
        model = SupervisedViT(
            datamodule=mock_datamodule,
            config=SimpleNamespace(**config),
            num_classes=10,
            use_tokenizer_reconstruction_loss=True,
        )
        decoder_state = {
            key: value.clone()
            for key, value in model.tokenizer_decoder.state_dict().items()
        }
        decoder_state["decoder_pred.bias"] = torch.randn(
            decoder_state["decoder_pred.bias"].shape[0] + 1
        )
        checkpoint_path = tmp_path / "autoencoder.ckpt"
        torch.save(
            {
                "state_dict": {
                    f"decoder.{key}": value for key, value in decoder_state.items()
                }
            },
            checkpoint_path,
        )

        with pytest.raises(
            ValueError, match="Shape mismatch for tokenizer_decoder.decoder_pred.bias"
        ):
            tokenizer_utils.load_pretrained_channel_mixer_decoder_weights(
                model, str(checkpoint_path), verbose=False
            )

    def test_tokenizer_reconstruction_rejects_unsupported_tokenizers(
        self, mock_datamodule, default_config
    ):
        with pytest.raises(ValueError, match="tokenizer_type='channel_mixer'"):
            SupervisedViT(
                datamodule=mock_datamodule,
                config=SimpleNamespace(**default_config),
                num_classes=10,
                use_tokenizer_reconstruction_loss=True,
            )

    def test_tokenizer_reconstruction_rejects_multiple_flattened_cmts(
        self, mock_datamodule, channel_mixer_config
    ):
        config = channel_mixer_config.copy()
        config["tokenizer_kwargs"] = config["tokenizer_kwargs"].copy()
        config["tokenizer_kwargs"].update(num_cmt=2, cmt_readout="flatten")

        with pytest.raises(ValueError, match="exactly one tokenizer output per patch"):
            SupervisedViT(
                datamodule=mock_datamodule,
                config=SimpleNamespace(**config),
                num_classes=10,
                use_tokenizer_reconstruction_loss=True,
            )


class TestSupervisedViTWithProxies:
    """Tests for SupervisedViT with proxy loss."""

    def test_instantiation(self, mock_datamodule, default_config):
        """Test that SupervisedViT with proxies instantiates correctly."""
        model = SupervisedViT(
            datamodule=mock_datamodule,
            config=SimpleNamespace(**default_config),
            num_classes=10,
            use_proxies=True,
        )
        assert model is not None
        assert model.proxies is not None
        assert model.proxies.shape == (10, model.embed_dim)


# =============================================================================
# ChannelMixingAutoEncoder Tests
# =============================================================================


class TestChannelMixingAutoEncoder:
    """Tests for ChannelMixingAutoEncoder model."""

    def test_forward(self, mock_datamodule, channel_mixer_config):
        """Test forward pass through ChannelMixingAutoEncoder."""
        model = ChannelMixingAutoEncoder(
            datamodule=mock_datamodule,
            config=SimpleNamespace(**channel_mixer_config),
        )
        model.eval()

        # Input should be a list of image tensors (for multi-crop wrapper)
        x = [torch.randn(2, 4, 224, 224)]

        with torch.no_grad():
            output = model(x)

        # Output is a list of reconstructions
        assert isinstance(output, list)
        assert len(output) > 0


# =============================================================================
# Model Utils Tests
# =============================================================================


class TestModelUtils:
    """Tests for model utility functions."""

    def test_load_model_config_from_dict(self, default_config):
        """Test loading config from dictionary."""
        config = model_utils.load_model_config(SimpleNamespace(**default_config))
        assert config.arch == "vit_tiny"
        assert config.patch_size == 16

    def test_get_idx_crops(self):
        """Test get_idx_crops function."""
        # List of tensors with same size
        x = [torch.randn(2, 4, 224, 224), torch.randn(2, 4, 224, 224)]
        idx = model_utils.get_idx_crops(x)
        assert idx.tolist() == [2]

        # List with different sizes
        x = [torch.randn(2, 4, 224, 224), torch.randn(2, 4, 96, 96)]
        idx = model_utils.get_idx_crops(x)
        assert idx.tolist() == [1, 2]

    def test_get_params_groups(self):
        """Test get_params_groups function."""
        model = vit_tiny(patch_size=16, in_chans=4)
        groups = model_utils.get_params_groups(model)
        assert len(groups) == 2
        assert "params" in groups[0]
        assert "params" in groups[1]
        assert groups[1]["weight_decay"] == 0.0


# =============================================================================
# Empty Patch Exclusion Tests
# =============================================================================


class TestEmptyPatchExclusion:
    """Tests for empty patch exclusion feature.

    This feature detects and excludes patches where all channels are zero,
    saving compute and excluding uninformative regions from representations.
    """

    def test_detect_empty_patches_standard_tokenizer(self):
        """Test empty patch detection with standard tokenizer."""
        model = vit_small(
            patch_size=16,
            in_chans=5,
            img_size=[224],
            tokenizer_type="standard",
        )
        model.eval()

        # Create input with some empty patches
        x = torch.randn(2, 5, 224, 224)
        # Set bottom-right quadrant to zero (all channels)
        x[:, :, 112:, 112:] = 0

        # Detect empty patches
        empty_mask = model.detect_empty_patches(x)

        # Check shape: (B, num_patches + 1) for CLS token
        assert empty_mask.shape == (2, 197)  # 196 patches + 1 CLS

        # Bottom-right quadrant is 7x7 = 49 patches (since 112/16 = 7)
        # So valid patches = 196 - 49 = 147 + 1 CLS = 148
        assert empty_mask.sum(dim=1).tolist() == [148, 148]

    def test_detect_empty_patches_channel_mixer(self):
        """Test empty patch detection with channel mixer tokenizer."""
        model = vit_small(
            patch_size=16,
            in_chans=5,
            img_size=[224],
            tokenizer_type="channel_mixer",
            tokenizer_kwargs={
                "tokenizer_depth": 3,
                "mlp_ratio": 1,
                "channel_embed_mode": "learned",
                "shared_patch_embed": True,
                "use_ada_norm": False,
            },
        )
        model.eval()

        x = torch.randn(2, 5, 224, 224)
        x[:, :, 112:, 112:] = 0

        empty_mask = model.detect_empty_patches(x)
        assert empty_mask.shape == (2, 197)
        assert empty_mask.sum(dim=1).tolist() == [148, 148]

    @pytest.mark.parametrize(
        "tokenizer_type, tokenizer_kwargs",
        [
            ("standard", {}),
            (
                "channel_mixer",
                {
                    "tokenizer_depth": 1,
                    "mlp_ratio": 1,
                    "channel_embed_mode": "learned",
                    "use_ada_norm": False,
                },
            ),
        ],
    )
    def test_forward_with_empty_patch_exclusion(self, tokenizer_type, tokenizer_kwargs):
        """Excluding the empty patches changes the CLS output."""
        model = vit_small(
            patch_size=16,
            in_chans=5,
            img_size=[64],
            tokenizer_type=tokenizer_type,
            tokenizer_kwargs=tokenizer_kwargs,
        )
        model.eval()

        x = torch.randn(2, 5, 64, 64)
        x[:, :, 32:, 32:] = 0

        with torch.no_grad():
            out_with = model(x, exclude_empty_patches=True)
            out_without = model(x, exclude_empty_patches=False)

        assert out_with.shape == (2, 384)
        assert out_without.shape == (2, 384)
        # Outputs should differ since different patches are processed
        assert not torch.allclose(out_with, out_without)

    def test_no_empty_patches(self):
        """Test forward pass when no patches are empty."""
        model = vit_small(
            patch_size=16,
            in_chans=5,
            img_size=[224],
            tokenizer_type="standard",
        )
        model.eval()

        # All patches have data
        x = torch.randn(2, 5, 224, 224)

        empty_mask = model.detect_empty_patches(x)

        # All patches should be valid
        assert empty_mask.all()
        assert empty_mask.sum(dim=1).tolist() == [197, 197]

        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 384)

    def test_mostly_empty_image(self):
        """Test forward pass when most patches are empty."""
        model = vit_small(
            patch_size=16,
            in_chans=5,
            img_size=[224],
            tokenizer_type="standard",
        )
        model.eval()

        # Start with all zeros
        x = torch.zeros(2, 5, 224, 224)
        # Add data only in top-left corner (2x2 patches)
        x[:, :, :32, :32] = torch.randn(2, 5, 32, 32)

        empty_mask = model.detect_empty_patches(x)

        # Only 4 patches + 1 CLS should be valid
        assert empty_mask.sum(dim=1).tolist() == [5, 5]

        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 384)


# =============================================================================
# Padding Channel Handling Tests
# =============================================================================


class TestCreateChannelMaskFromCount:
    """Tests for the create_channel_mask_from_count helper function."""

    @pytest.mark.parametrize(
        "n_real_channels, total_channels, expected",
        [
            (
                [2, 3, 4],
                5,
                [
                    [True, True, False, False, False],
                    [True, True, True, False, False],
                    [True, True, True, True, False],
                ],
            ),
            ([4, 4], 4, [[True] * 4, [True] * 4]),
            (
                [0, 1, 2],
                3,
                [[False, False, False], [True, False, False], [True, True, False]],
            ),
            ([3], 6, [[True, True, True, False, False, False]]),
        ],
    )
    def test_mask_from_count(self, n_real_channels, total_channels, expected):
        mask = create_channel_mask_from_count(
            torch.tensor(n_real_channels), total_channels, "cpu"
        )
        assert mask.dtype == torch.bool
        assert mask.tolist() == expected


class TestChannelMixingTokenizerPadding:
    """Tests for padding channel handling in ChannelMixingTokenizer."""

    def test_padded_channels_get_no_embeddings(self):
        """Channel embeddings are added to real channels only, never to padding."""
        torch.manual_seed(0)
        tokenizer = ChannelMixingTokenizer(
            img_size=32,
            patch_size=16,
            in_chans=4,
            embed_dim=32,
            num_heads=4,
            channel_embed_mode="learned",
            tokenizer_depth=1,
        )
        tokenizer.eval()

        x = torch.randn(2, 4, 32, 32)
        channel_has_data = create_channel_mask_from_count(
            torch.tensor([2, 3]), 4, "cpu"
        )

        with torch.no_grad():
            prepared = tokenizer.prepare_tokens(x, channel_has_data=channel_has_data)
            channel_tokens = tokenizer.patch_embed(x).transpose(1, 2)

        # prepared: (B, num_patches, 1 + C, D); index 0 is the CMT.
        channel_embeds = tokenizer.pos_channel_embed[0, 1:5, 0]  # (C, D)
        added = prepared[:, :, 1:] - channel_tokens
        expected = channel_embeds.expand(2, 4, -1, -1).clone()
        expected[0, :, 2:] = 0
        expected[1, :, 3:] = 0
        assert channel_embeds.abs().min() > 0
        torch.testing.assert_close(added, expected)

    def test_masking_only_affects_real_channels(self):
        """The masking strategy sees the padding and padded channels stay masked."""
        torch.manual_seed(0)
        masking = ChannelDropoutMasking(dropout_prob=0.5)
        tokenizer = ChannelMixingTokenizer(
            img_size=32,
            patch_size=16,
            in_chans=5,
            embed_dim=32,
            num_heads=4,
            channel_embed_mode="learned",
            tokenizer_depth=1,
            masking_strategy=masking,
        )
        tokenizer.train()  # Masking only active in training mode
        generated_masks = []
        generate_mask = masking.generate_mask

        def record_generated_mask(**kwargs):
            generated_masks.append(generate_mask(**kwargs))
            return generated_masks[-1]

        masking.generate_mask = record_generated_mask
        attention = tokenizer.tokenizer_blocks[0].attn
        attention.forward = MagicMock(wraps=attention.forward)

        tokenizer(torch.randn(2, 5, 32, 32), n_real_channels=torch.tensor([3, 2]))

        # (B * num_patches, 1, 1, 1 + C) -> (B, num_patches, 1 + C)
        attn_mask = attention.forward.call_args.kwargs["mask"].reshape(2, 4, 6)
        assert attn_mask[..., 0].all()
        torch.testing.assert_close(attn_mask[..., 1:], generated_masks[0])
        assert not attn_mask[0, :, 4:].any()
        assert not attn_mask[1, :, 3:].any()
        assert attn_mask[..., 1:].any(dim=-1).all()
        assert not attn_mask[0, :, 1:4].all(), "Expected some real channels dropped"


class TestRolledOutTokenizerPadding:
    """Tests for padding channel handling in RolledOutTokenizer."""

    def test_forward_with_n_real_channels(self):
        """Test forward pass with explicit n_real_channels parameter."""
        tokenizer = RolledOutTokenizer(
            img_size=224,
            patch_size=16,
            in_chans=6,
            embed_dim=192,
            channel_embed_mode="learned",
        )
        tokenizer.eval()

        # Create input with 6 channels
        x = torch.randn(2, 6, 224, 224)
        # Make last 2 channels zeros (padding)
        x[:, 4:] = 0

        n_real_channels = torch.tensor([4, 4])

        with torch.no_grad():
            output = tokenizer(x, n_real_channels=n_real_channels)

        n_patches = (224 // 16) ** 2
        # RolledOutTokenizer outputs: (B, num_patches * C + 1, embed_dim)
        expected_len = n_patches * 6 + 1  # +1 for CLS token
        assert output.shape == (2, expected_len, 192)

    def test_padded_tokens_are_zeroed(self):
        """Test that tokens for padded channels are zeroed out."""
        tokenizer = RolledOutTokenizer(
            img_size=224,
            patch_size=16,
            in_chans=4,
            embed_dim=192,
            channel_embed_mode="learned",
        )
        tokenizer.eval()

        # Create input with last 2 channels as padding
        x = torch.randn(2, 4, 224, 224)
        x[:, 2:] = 0

        n_real_channels = torch.tensor([2, 2])

        with torch.no_grad():
            output = tokenizer(x, n_real_channels=n_real_channels)

        n_patches = (224 // 16) ** 2
        n_channels = 4

        # The output structure is: [CLS, ch0_patch0, ch0_patch1, ..., ch0_patchN, ch1_patch0, ...]
        # i.e., channels are grouped first, then patches within each channel
        # Tokens for channels 2 and 3 should be zeroed
        for ch in [2, 3]:  # Padded channels
            for patch_idx in range(n_patches):
                # Token index: 1 (CLS) + ch * n_patches + patch_idx
                token_idx = 1 + ch * n_patches + patch_idx
                # These tokens should be approximately zero
                assert (
                    output[:, token_idx].abs().max() < 1e-6
                ), f"Token at ch={ch}, patch={patch_idx} (idx={token_idx}) is not zero"


class TestVisionTransformerPadding:
    """Tests for padding channel handling in VisionTransformer."""

    def test_forward_with_n_real_channels_rolled_out(self):
        """Test VisionTransformer forward with n_real_channels and rolled_out tokenizer."""
        model = vit_small(
            patch_size=16,
            in_chans=6,
            img_size=[64],
            tokenizer_type="rolled_out",
            tokenizer_kwargs={
                "channel_embed_mode": "learned",
            },
        )
        model.eval()

        x = torch.randn(2, 6, 64, 64)
        x[:, 4:] = 0
        x[:, :, 32:, 32:] = 0  # empty patches are excluded for every channel

        n_real_channels = torch.tensor([4, 4])

        with torch.no_grad():
            output = model(x, n_real_channels=n_real_channels)

        assert output.shape == (2, 384)
        assert torch.isfinite(output).all()

    def test_different_n_real_channels_per_sample(self):
        """Test batch with different number of real channels per sample."""
        model = vit_small(
            patch_size=16,
            in_chans=6,
            img_size=[224],
            tokenizer_type="channel_mixer",
            tokenizer_kwargs={
                "tokenizer_depth": 2,
                "mlp_ratio": 1,
                "channel_embed_mode": "learned",
                "shared_patch_embed": True,
                "use_ada_norm": False,
            },
        )
        model.eval()

        x = torch.randn(3, 6, 224, 224)
        # Sample 0: 3 real channels
        x[0, 3:] = 0
        # Sample 1: 4 real channels
        x[1, 4:] = 0
        # Sample 2: 6 real channels (no padding)

        n_real_channels = torch.tensor([3, 4, 6])

        with torch.no_grad():
            output = model(x, n_real_channels=n_real_channels)

        assert output.shape == (3, 384)

    def test_attention_flow_with_n_real_channels(self):
        """Test get_channel_attention_flow with n_real_channels."""
        model = vit_small(
            patch_size=16,
            in_chans=5,
            img_size=[224],
            tokenizer_type="channel_mixer",
            tokenizer_kwargs={
                "tokenizer_depth": 2,
                "mlp_ratio": 1,
                "channel_embed_mode": "learned",
                "shared_patch_embed": True,
            },
        )
        model.eval()

        x = torch.randn(2, 5, 224, 224)
        x[:, 3:] = 0  # Last 2 channels are padding

        n_real_channels = torch.tensor([3, 3])

        with torch.no_grad():
            result = model.get_channel_attention_flow(
                x, n_real_channels=n_real_channels
            )

        assert "channel_attention" in result
        assert "channel_has_data" in result

        # channel_has_data should reflect that last 2 channels are padding
        assert result["channel_has_data"].shape == (2, 5)
        assert result["channel_has_data"][:, :3].all()  # First 3 are real
        assert not result["channel_has_data"][:, 3:].any()  # Last 2 are padding


class TestAdaLNInitialization:
    """Tests for the AdaLN modulation initialization of the tokenizer blocks."""

    @pytest.mark.parametrize("gate_bias", [0.0, 1.0])
    def test_vit_weight_init_keeps_the_adaln_zero_initialization(self, gate_bias):
        """With adaln_zero_init=True the ViT's linear-layer initialization must not replace
        the tokenizer's AdaLN-Zero initialization: zero weights, zero shift/scale bias,
        configured gates."""
        model = vit_tiny(
            img_size=[32],
            patch_size=16,
            in_chans=3,
            tokenizer_type="channel_mixer",
            tokenizer_kwargs={
                "tokenizer_depth": 2,
                "channel_embed_mode": "learned",
                "use_ada_norm": True,
                "adaln_init_gate_bias": gate_bias,
                "adaln_zero_init": True,
            },
        )
        blocks = model.patch_embed.tokenizer_blocks
        assert len(blocks) == 2
        for block in blocks:
            linear = block.adaLN_modulation.adaLN_modulation[1]
            assert torch.count_nonzero(linear.weight) == 0
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                linear.bias.detach().chunk(6)
            )
            for value in (shift_msa, scale_msa, shift_mlp, scale_mlp):
                assert torch.count_nonzero(value) == 0
            for gate in (gate_msa, gate_mlp):
                torch.testing.assert_close(gate, torch.full_like(gate, gate_bias))

    @pytest.mark.parametrize("gate_bias", [0.0, 1.0])
    def test_vit_weight_init_matches_the_paper_runs_by_default(self, gate_bias):
        """By default the ViT's linear-layer initialization replaces the AdaLN-Zero
        initialization, as in the paper runs: weights with std 0.02, zero bias
        (the configured gate bias included)."""
        torch.manual_seed(0)
        model = vit_tiny(
            img_size=[32],
            patch_size=16,
            in_chans=3,
            tokenizer_type="channel_mixer",
            tokenizer_kwargs={
                "tokenizer_depth": 2,
                "channel_embed_mode": "learned",
                "use_ada_norm": True,
                "adaln_init_gate_bias": gate_bias,
            },
        )
        for block in model.patch_embed.tokenizer_blocks:
            linear = block.adaLN_modulation.adaLN_modulation[1]
            assert abs(linear.weight.std().item() - 0.02) < 0.002
            assert torch.count_nonzero(linear.bias) == 0

    def test_zeroed_embedding_preserves_open_gate_initialization(self):
        """Test the default open-gate initialization for zero channel embeddings.

        When channel embedding is zero, adaLN should produce:
        - scale ≈ 0 (so 1 + scale ≈ 1)
        - shift ≈ 0
        - gate ≈ 1 so pretrained attention and MLP outputs remain active
        """
        adaln = AdaLayerNormZero(dim=192, num_outputs=6)

        zero_embed = torch.zeros(1, 192)
        modulation = adaln(zero_embed)
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = modulation.chunk(6, dim=-1)

        for value in (shift_msa, scale_msa, shift_mlp, scale_mlp):
            torch.testing.assert_close(value, torch.zeros_like(value))
        for value in (gate_msa, gate_mlp):
            torch.testing.assert_close(value, torch.ones_like(value))


class TestPerSampleAdaLNMasking:
    """Tests for per-sample adaLN masking in ChannelMixingTokenizer."""

    def test_mixed_batch_correct_masking(self):
        """In a mixed batch every sample gives the tokens it gives on its own, without
        its padded channels: padding is masked per sample in attention and AdaLN."""
        torch.manual_seed(0)
        tokenizer = ChannelMixingTokenizer(
            img_size=32,
            patch_size=16,
            in_chans=5,
            embed_dim=32,
            num_heads=4,
            channel_embed_mode="learned",
            tokenizer_depth=2,
            use_ada_norm=True,
        )
        tokenizer.eval()

        # Batch simulating CHAMMI mix: Allen (3ch), HPA (4ch), CP (5ch). Padded
        # channels hold random values, so only the mask can hide them.
        x = torch.randn(3, 5, 32, 32)
        n_real_channels = torch.tensor([3, 4, 5])

        with torch.no_grad():
            output = tokenizer(x, n_real_channels=n_real_channels)
            for sample, n_real in enumerate(n_real_channels.tolist()):
                single = tokenizer(x[sample : sample + 1, :n_real])
                torch.testing.assert_close(
                    output[sample : sample + 1], single, rtol=1e-5, atol=1e-5
                )

    def test_backward_compatibility_2d_channel_embeds(self):
        """Test that Block still works with 2D channel_embeds for backward compatibility."""
        block = Block(
            dim=192,
            num_heads=3,
            mlp_ratio=4.0,
            use_ada_norm=True,
            num_channels=5,
        )

        # Simulate 2D channel_embeds
        x = torch.randn(4, 6, 192)  # (B, nc+1, D)
        channel_embeds_2d = torch.randn(6, 192)  # (nc+1, D) - 2D

        with torch.no_grad():
            output = block(x, channel_embeds=channel_embeds_2d)

        assert output.shape == x.shape

    def test_compact_patch_conditioning_matches_expanded_outputs_and_gradients(self):
        """Compact conditioning must match the patch-expanded calculation."""
        torch.manual_seed(0)
        batch_size, num_patches, num_tokens, dim = 2, 3, 5, 16
        compact_block = Block(
            dim=dim,
            num_heads=4,
            mlp_ratio=4.0,
            qkv_bias=True,
            use_ada_norm=True,
            drop_path=0.0,
        ).double()
        expanded_block = deepcopy(compact_block)

        compact_x = torch.randn(
            batch_size,
            num_patches,
            num_tokens,
            dim,
            dtype=torch.double,
            requires_grad=True,
        )
        expanded_x = (
            compact_x.detach()
            .clone()
            .reshape(batch_size * num_patches, num_tokens, dim)
            .requires_grad_(True)
        )
        compact_conditioning = torch.randn(
            batch_size,
            num_tokens,
            dim,
            dtype=torch.double,
            requires_grad=True,
        )
        reference_conditioning = (
            compact_conditioning.detach().clone().requires_grad_(True)
        )
        expanded_conditioning = (
            reference_conditioning.unsqueeze(1)
            .expand(-1, num_patches, -1, -1)
            .reshape(batch_size * num_patches, num_tokens, dim)
        )

        compact_output = compact_block(compact_x, channel_embeds=compact_conditioning)
        expanded_output = expanded_block(expanded_x, channel_embeds=expanded_conditioning)
        torch.testing.assert_close(
            compact_output.reshape_as(expanded_output),
            expanded_output,
            rtol=0.0,
            atol=0.0,
        )

        output_gradient = torch.randn_like(compact_output)
        compact_output.backward(output_gradient)
        expanded_output.backward(output_gradient.reshape_as(expanded_output))

        torch.testing.assert_close(
            compact_x.grad.reshape_as(expanded_x.grad),
            expanded_x.grad,
            rtol=1e-12,
            atol=1e-12,
        )
        torch.testing.assert_close(
            compact_conditioning.grad,
            reference_conditioning.grad,
            rtol=1e-12,
            atol=1e-12,
        )
        for (compact_name, compact_parameter), (
            expanded_name,
            expanded_parameter,
        ) in zip(compact_block.named_parameters(), expanded_block.named_parameters()):
            assert compact_name == expanded_name
            torch.testing.assert_close(
                compact_parameter.grad,
                expanded_parameter.grad,
                rtol=1e-12,
                atol=1e-12,
                msg=lambda message: f"{compact_name}: {message}",
            )


# =============================================================================
# Separate Channel Embeddings Tests
# =============================================================================


class TestSeparateChannelEmbeddings:
    """Tests for separate channel embeddings feature.

    This feature allows each dataset to have distinct channel embeddings when
    training on multiple datasets with different numbers of channels. For example,
    with CHAMMI (HPA=4ch, Allen=3ch, CP=5ch), instead of sharing 5 embeddings,
    we can have 12 separate embeddings (4+3+5) where each dataset's channels
    get unique embeddings via channel_offset.
    """

    def test_channel_mixing_tokenizer_num_channel_embeds(self):
        """Test ChannelMixingTokenizer with num_channel_embeds > in_chans."""
        # Scenario: max_channels=5, but total embeddings needed=12 for separate mode
        tokenizer = ChannelMixingTokenizer(
            img_size=224,
            patch_size=16,
            in_chans=5,  # max_channels
            embed_dim=192,
            channel_embed_mode="learned",
            tokenizer_depth=2,
            num_channel_embeds=12,  # total channels across datasets
        )

        # pos_channel_embed should have 13 embeddings (12 data + 1 CLS)
        assert tokenizer.pos_channel_embed.shape == (1, 13, 1, 192)
        assert tokenizer.num_channel_embeds == 12

    def test_rolled_out_tokenizer_num_channel_embeds(self):
        """Test RolledOutTokenizer with num_channel_embeds > in_chans."""
        tokenizer = RolledOutTokenizer(
            img_size=224,
            patch_size=16,
            in_chans=5,
            embed_dim=192,
            channel_embed_mode="learned",
            num_channel_embeds=12,
        )

        # channel_embed should have 12 embeddings
        assert tokenizer.channel_embed.shape == (1, 12, 192)
        assert tokenizer.num_channel_embeds == 12

    def test_channel_mixing_tokenizer_with_offset(self):
        """Test ChannelMixingTokenizer forward with per-sample channel_offset."""
        tokenizer = ChannelMixingTokenizer(
            img_size=224,
            patch_size=16,
            in_chans=5,
            embed_dim=192,
            channel_embed_mode="learned",
            tokenizer_depth=2,
            num_channel_embeds=12,
        )

        # Batch of 3 samples from different datasets
        x = torch.randn(3, 5, 224, 224)
        # HPA has 4 channels, offset=0; Allen has 3 channels, offset=4; CP has 5 channels, offset=7
        channel_offset = torch.tensor([0, 4, 7])  # HPA, Allen, CP
        n_real_channels = torch.tensor([4, 3, 5])

        with torch.no_grad():
            output = tokenizer(
                x, n_real_channels=n_real_channels, channel_offset=channel_offset
            )

        # Output shape: (B, num_patches, embed_dim)
        num_patches = (224 // 16) ** 2
        assert output.shape == (3, num_patches, 192)
        assert not torch.isnan(output).any()

    def test_rolled_out_tokenizer_with_offset(self):
        """Test RolledOutTokenizer forward with per-sample channel_offset."""
        tokenizer = RolledOutTokenizer(
            img_size=224,
            patch_size=16,
            in_chans=5,
            embed_dim=192,
            channel_embed_mode="learned",
            num_channel_embeds=12,
        )

        x = torch.randn(3, 5, 224, 224)
        channel_offset = torch.tensor([0, 4, 7])
        n_real_channels = torch.tensor([4, 3, 5])

        with torch.no_grad():
            output = tokenizer(
                x, n_real_channels=n_real_channels, channel_offset=channel_offset
            )

        # Output shape: (B, num_patches * channels + 1, embed_dim) for rolled out
        num_patches = (224 // 16) ** 2
        assert output.shape == (3, num_patches * 5 + 1, 192)  # +1 for CLS
        assert not torch.isnan(output).any()

    def test_tokenizer_backward_compatibility(self):
        """Test that tokenizers work without num_channel_embeds (backward compat)."""
        # ChannelMixingTokenizer
        tokenizer1 = ChannelMixingTokenizer(
            img_size=224,
            patch_size=16,
            in_chans=5,
            embed_dim=192,
            channel_embed_mode="learned",
            tokenizer_depth=2,
            # num_channel_embeds not specified
        )
        assert tokenizer1.num_channel_embeds == 5  # defaults to in_chans
        assert tokenizer1.pos_channel_embed.shape == (1, 6, 1, 192)  # 5 + CLS

        # RolledOutTokenizer
        tokenizer2 = RolledOutTokenizer(
            img_size=224,
            patch_size=16,
            in_chans=5,
            embed_dim=192,
            channel_embed_mode="learned",
        )
        assert tokenizer2.num_channel_embeds == 5
        assert tokenizer2.channel_embed.shape == (1, 5, 192)

    def test_different_offsets_produce_different_embeddings(self):
        """Test that different channel_offsets select different embeddings."""
        tokenizer = ChannelMixingTokenizer(
            img_size=224,
            patch_size=16,
            in_chans=3,
            embed_dim=192,
            channel_embed_mode="learned",
            tokenizer_depth=2,
            num_channel_embeds=9,  # 3 datasets x 3 channels each
        )
        tokenizer.eval()  # Ensure deterministic behavior (no dropout)

        # Same input, different offsets
        x = torch.randn(2, 3, 224, 224)
        x[1] = x[0]  # Make second sample identical

        with torch.no_grad():
            # Same offset -> same output
            out_same = tokenizer(
                x,
                n_real_channels=torch.tensor([3, 3]),
                channel_offset=torch.tensor([0, 0]),
            )
            # Different offset -> different output
            out_diff = tokenizer(
                x,
                n_real_channels=torch.tensor([3, 3]),
                channel_offset=torch.tensor([0, 3]),
            )

        # With same offset, outputs should be identical for identical inputs
        assert torch.allclose(out_same[0], out_same[1], rtol=1e-4)
        # With different offset, outputs should differ
        assert not torch.allclose(out_diff[0], out_diff[1], rtol=1e-4)

    def test_vision_transformer_passes_channel_offset_to_tokenizer(self):
        """VisionTransformer forwards channel_offset to the tokenizer."""
        torch.manual_seed(0)
        model = vit_tiny(
            patch_size=16,
            in_chans=5,
            img_size=[32],
            tokenizer_type="channel_mixer",
            tokenizer_kwargs={
                "tokenizer_depth": 1,
                "channel_embed_mode": "learned",
                "num_channel_embeds": 12,
            },
        )
        model.eval()

        x = torch.randn(2, 5, 32, 32)
        channel_offset = torch.tensor([0, 7])
        n_real_channels = torch.tensor([4, 5])

        with torch.no_grad():
            _, tokenizer_output = model(
                x,
                n_real_channels=n_real_channels,
                channel_offset=channel_offset,
                return_tokenizer_output=True,
            )
            expected = model.patch_embed(
                x, n_real_channels=n_real_channels, channel_offset=channel_offset
            )
            without_offset = model.patch_embed(x, n_real_channels=n_real_channels)

        torch.testing.assert_close(tokenizer_output, expected)
        assert not torch.allclose(tokenizer_output[1], without_offset[1])

    def test_build_embedding_indices(self):
        """Test _build_embedding_indices helper method."""
        tokenizer = ChannelMixingTokenizer(
            img_size=224,
            patch_size=16,
            in_chans=5,
            embed_dim=192,
            channel_embed_mode="learned",
            tokenizer_depth=2,
            num_channel_embeds=12,
        )

        channel_offset = torch.tensor([0, 4, 7])
        num_channels = 5

        indices = tokenizer._build_embedding_indices(channel_offset, num_channels)

        # Expected indices:
        # Sample 0 (offset=0): [1, 2, 3, 4, 5] (0 is CLS)
        # Sample 1 (offset=4): [5, 6, 7, 8, 9]
        # Sample 2 (offset=7): [8, 9, 10, 11, 12]
        expected = torch.tensor(
            [
                [1, 2, 3, 4, 5],
                [5, 6, 7, 8, 9],
                [8, 9, 10, 11, 12],
            ]
        )
        assert torch.equal(indices, expected)
