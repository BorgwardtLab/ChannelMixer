"""Test numerical equivalence of cached vs direct CLS tokens for KoLeo loss.

This verifies that the CLS tokens cached in MultiCropWrapper.forward() are
identical to those obtained via direct backbone forward passes. Run with:

    pytest tests/test_koleo_cache_equivalence.py -v

No GPU required (runs on CPU with small models).
"""

import torch
from types import SimpleNamespace
from unittest.mock import MagicMock

from channel_mixer.models.DINO import DINO


def _make_mock_datamodule():
    mock = MagicMock()
    mock.base_dataset = MagicMock()
    mock.base_dataset.selected_channels = list(range(4))
    mock.max_channels = None

    class MockDataset:
        def __getitem__(self, idx):
            return {"images": torch.randn(4, 224, 224)}

        def __len__(self):
            return 10

    mock.train_dataset = MockDataset()
    mock.batch_size = 4
    mock_dataloader = MagicMock()
    mock_dataloader.dataset = MockDataset()
    mock_dataloader.__len__ = lambda self: 10
    mock.train_dataloader = lambda: mock_dataloader
    return mock


def _make_config(**overrides):
    config = {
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
        "do_koleo": True,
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
    config.update(overrides)
    return config


def _make_channel_mixer_config(**overrides):
    config = _make_config()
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
    config.update(overrides)
    return config


def _run_equivalence_check(config_dict, use_n_real_channels=False):
    """Core equivalence check: cached CLS tokens == direct backbone CLS tokens.

    Running `self.student.backbone(x=batch["images"][i])` for i in range(2) processes
    each global crop individually; MultiCropWrapper caches the CLS tokens of both
    global crops processed together. For ViT (sample-independent forward pass), these
    are identical.

    For local crops processed in larger concatenated batches, tiny float
    differences (<1e-5) can occur due to matmul accumulation order, so we
    use allclose for those.
    """
    mock_dm = _make_mock_datamodule()
    model = DINO(
        datamodule=mock_dm,
        config=SimpleNamespace(**config_dict),
        pretrain=True,
    )
    model.eval()

    B = 2
    C = 4
    # 2 global crops (224x224) + 4 local crops (96x96)
    global_crops = [torch.randn(B, C, 224, 224) for _ in range(2)]
    local_crops = [torch.randn(B, C, 96, 96) for _ in range(4)]
    all_crops = global_crops + local_crops

    # Prepare channel info
    n_real_channels = torch.tensor([3, 4]) if use_n_real_channels else None
    channel_offset = None

    # Run MultiCropWrapper forward pass (populates _cached_cls_tokens)
    with torch.no_grad():
        _ = model.student(
            all_crops,
            n_real_channels=n_real_channels,
            channel_offset=channel_offset,
        )

    # The cached CLS tokens should exist and have one entry per crop
    cached = model.student._cached_cls_tokens
    assert len(cached) == len(
        all_crops
    ), f"Expected {len(all_crops)} cached CLS tokens, got {len(cached)}"

    # Each cached entry should have shape (B, embed_dim)
    for i, c in enumerate(cached):
        assert c.shape == (
            B,
            model.embed_dim,
        ), f"Crop {i}: expected shape ({B}, {model.embed_dim}), got {c.shape}"

    # Verify global crops (used by KoLeo) are bitwise identical to direct
    # backbone calls. This must hold exactly because both global crops share
    # the same resolution and are processed in a single concatenated batch.
    backbone_kwargs = {}
    if n_real_channels is not None:
        backbone_kwargs["n_real_channels"] = n_real_channels

    with torch.no_grad():
        for i in range(2):
            direct_cls = model.student.backbone(
                x=all_crops[i],
                return_all_embeddings=False,
                **backbone_kwargs,
            )
            if isinstance(direct_cls, tuple):
                direct_cls = direct_cls[0]
            assert torch.equal(cached[i], direct_cls), (
                f"Global crop {i}: cached CLS tokens differ from direct backbone.\n"
                f"Max abs diff: {(cached[i] - direct_cls).abs().max().item()}"
            )

    # For local crops, allow tiny float differences from different batch sizes
    # in matmul (4 crops concatenated vs 1 at a time)
    with torch.no_grad():
        for i in range(2, len(all_crops)):
            direct_cls = model.student.backbone(
                x=all_crops[i],
                return_all_embeddings=False,
                **backbone_kwargs,
            )
            if isinstance(direct_cls, tuple):
                direct_cls = direct_cls[0]
            assert torch.allclose(cached[i], direct_cls, atol=1e-5), (
                f"Local crop {i}: cached and direct CLS tokens differ too much.\n"
                f"Max abs diff: {(cached[i] - direct_cls).abs().max().item()}"
            )


class TestKoLeoCacheEquivalence:
    """Verify cached CLS tokens match direct backbone output."""

    def test_standard_tokenizer(self):
        """Standard ViT tokenizer: cached global crop CLS == direct."""
        _run_equivalence_check(_make_config())

    def test_channel_mixer_tokenizer(self):
        """Channel Mixer tokenizer: cached global crop CLS == direct."""
        _run_equivalence_check(_make_channel_mixer_config())

    def test_channel_mixer_with_n_real_channels(self):
        """Channel Mixer with variable channel counts: cached == direct."""
        _run_equivalence_check(_make_channel_mixer_config(), use_n_real_channels=True)

    def test_cache_reset_on_each_forward(self):
        """Verify cache is reset on each forward call (no stale data)."""
        config = _make_config()
        mock_dm = _make_mock_datamodule()
        model = DINO(
            datamodule=mock_dm,
            config=SimpleNamespace(**config),
            pretrain=True,
        )
        model.eval()

        B = 2
        C = 4
        crops_1 = [torch.randn(B, C, 224, 224) for _ in range(2)]
        crops_2 = [torch.randn(B, C, 224, 224) for _ in range(2)]

        with torch.no_grad():
            _ = model.student(crops_1)
            cached_1 = [t.clone() for t in model.student._cached_cls_tokens]

            _ = model.student(crops_2)
            cached_2 = model.student._cached_cls_tokens

        # The caches should be different (different inputs)
        assert not torch.equal(
            cached_1[0], cached_2[0]
        ), "Cache was not reset between forward passes"

    def test_koleo_cache_preserves_student_gradients(self):
        """KoLeo must backpropagate through cached CLS tokens into the student."""
        config = _make_config()
        mock_dm = _make_mock_datamodule()
        model = DINO(
            datamodule=mock_dm,
            config=SimpleNamespace(**config),
            pretrain=True,
        )
        model.train()

        B = 4
        C = 4
        crops = [torch.randn(B, C, 224, 224) for _ in range(2)]

        model.student.zero_grad(set_to_none=True)
        _ = model.student(crops)

        cached = model.student._cached_cls_tokens
        assert len(cached) == len(crops)
        for i, cached_cls in enumerate(cached):
            assert (
                cached_cls.requires_grad
            ), f"Cached CLS token {i} is detached; KoLeo would be logging-only"

        koleo_loss = sum(model.koleo_loss(cached_cls) for cached_cls in cached[:2])
        koleo_loss.backward()

        grad_norm = sum(
            p.grad.detach().abs().sum().item()
            for p in model.student.backbone.parameters()
            if p.grad is not None
        )
        assert grad_norm > 0, "KoLeo loss did not produce student backbone gradients"
