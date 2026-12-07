"""Optimizer-step behaviour of the three training modules: gradient clipping, last-layer
freeze, weight decay and the number of backbone passes.

CPU only, no data access. Each test trains for two steps; the gradients read after the
optimizer update are the gradients the update used.
"""

from types import SimpleNamespace

import lightning as L
import pytest
import torch
from torch.utils.data import DataLoader

from channel_mixer.models.channel_mixing_autoencoder import ChannelMixingAutoEncoder
from channel_mixer.models.DINO import DINO
from channel_mixer.models.SupervisedViT import SupervisedViT

IMAGE_SIZE = 32
N_CHANNELS = 4
CLIP = 1e-4  # far below the gradient norms of an untrained model

CONFIG = {
    "arch": "vit_tiny",
    "patch_size": 16,
    "image_size": IMAGE_SIZE,
    "out_dim": 64,
    "norm_last_layer": True,
    "momentum_teacher": 0.996,
    "use_bn_in_head": False,
    "warmup_teacher_temp": 0.04,
    "teacher_temp": 0.07,
    "student_temp": 0.1,
    "warmup_teacher_temp_epochs": 1,
    "freeze_last_layer": 1,
    "centering": "sinkhorn_knopp",
    "do_ibot": False,
    "do_koleo": False,
    "dino_loss_weight": 1.0,
    "local_crops_number": 0,
    "tokenizer_type": "standard",
    "tokenizer_kwargs": {},
    "weight_decay": 0.04,
    "weight_decay_end": 0.4,
    "clip_grad": CLIP,
    "lr": 0.001,
    "warmup_epochs": 1,
    "min_lr": 1e-6,
    "drop_path_rate": 0.0,
    "epochs": 2,
    "batch_size_per_gpu": 2,
}
AUTOENCODER_TOKENIZER = {
    "channel_embed_mode": "learned",
    "use_ada_norm": True,
    "tokenizer_depth": 1,
    "mlp_ratio": 4,
    "shared_patch_embed": True,
    "decoder_embed_dim": 48,
    "decoder_depth": 1,
    "decoder_num_heads": 3,
    "decoder_mlp_ratio": 4,
}


class Datamodule(L.LightningDataModule):
    def __init__(self, n_crops):
        super().__init__()
        self.train_dataset = [
            {
                "images": [
                    torch.randn(N_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
                    for _ in range(n_crops)
                ]
            }
            for _ in range(4)
        ]
        self.batch_size = 2
        self.base_dataset = SimpleNamespace(selected_channels=list(range(N_CHANNELS)))
        self.max_channels = None
        self.config = SimpleNamespace(image_size=IMAGE_SIZE)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size)


class GradientNorms(L.Callback):
    """Per-parameter gradient norms left behind by each optimizer update."""

    def __init__(self):
        self.steps = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.steps.append(
            {
                name: None if p.grad is None else p.grad.norm().item()
                for name, p in pl_module.named_parameters()
                if p.requires_grad
            }
        )


def _train(model, datamodule, tmp_path):
    norms = GradientNorms()
    trainer = L.Trainer(
        max_steps=2,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_val_batches=0,
        callbacks=[norms],
        default_root_dir=tmp_path,
    )
    trainer.fit(model, datamodule=datamodule)
    assert len(norms.steps) == 2
    return norms.steps, trainer


def _autoencoder(datamodule, **overrides):
    config = {**CONFIG, "tokenizer_type": "channel_mixer", **overrides}
    config["tokenizer_kwargs"] = AUTOENCODER_TOKENIZER
    return ChannelMixingAutoEncoder(
        datamodule=datamodule, config=SimpleNamespace(**config)
    )


def _dino(datamodule, **overrides):
    return DINO(
        datamodule=datamodule,
        config=SimpleNamespace(**{**CONFIG, **overrides}),
        pretrain=True,
    )


def _used(step):
    return [norm for norm in step.values() if norm is not None]


@pytest.mark.parametrize("build, n_crops", [(_autoencoder, 1), (_dino, 2)])
def test_update_uses_clipped_gradients(build, n_crops, tmp_path):
    datamodule = Datamodule(n_crops)
    steps, trainer = _train(build(datamodule), datamodule, tmp_path)
    for step in steps:
        assert max(_used(step)) > 0
        assert max(_used(step)) <= CLIP * 1.001
    # The logged value is the largest norm before clipping.
    assert trainer.callback_metrics["grad_norm_max"] > CLIP


@pytest.mark.parametrize("build, n_crops", [(_autoencoder, 1), (_dino, 2)])
def test_no_clipping_when_switched_off(build, n_crops, tmp_path):
    datamodule = Datamodule(n_crops)
    steps, trainer = _train(
        build(datamodule, clip_grad=None, freeze_last_layer=0), datamodule, tmp_path
    )
    for step in steps:
        assert max(_used(step)) > CLIP
    assert "grad_norm_max" not in trainer.callback_metrics


@pytest.mark.parametrize("freeze_last_layer, frozen", [(1, True), (0, False)])
def test_dino_last_layer_gets_no_update_while_frozen(
    freeze_last_layer, frozen, tmp_path
):
    datamodule = Datamodule(n_crops=2)
    model = _dino(datamodule, freeze_last_layer=freeze_last_layer)
    steps, _ = _train(model, datamodule, tmp_path)
    for step in steps:  # both steps are in epoch 0
        last_layer = [norm for name, norm in step.items() if "last_layer" in name]
        assert last_layer
        assert all((norm is None) == frozen for norm in last_layer)
        assert all(norm is not None for name, norm in step.items() if "blocks" in name)


@pytest.mark.parametrize("build, n_crops", [(_autoencoder, 1), (_dino, 2)])
def test_weight_decay_schedule_leaves_biases_and_norms_undecayed(
    build, n_crops, tmp_path
):
    datamodule = Datamodule(n_crops)
    model = build(datamodule)
    _, trainer = _train(model, datamodule, tmp_path)
    decay_of = {
        id(p): group["weight_decay"]
        for group in trainer.optimizers[0].param_groups
        for p in group["params"]
    }
    decayed = {
        decay_of[id(p)] for p in model.parameters() if p.ndim > 1 and id(p) in decay_of
    }
    undecayed = {
        decay_of[id(p)] for p in model.parameters() if p.ndim == 1 and id(p) in decay_of
    }
    assert undecayed == {0.0}
    assert len(decayed) == 1 and decayed.pop() >= CONFIG["weight_decay"]


def test_supervised_step_runs_the_backbone_once(tmp_path):
    """Without a reconstruction loss, a second backbone pass would only cost time."""
    datamodule = Datamodule(n_crops=1)
    datamodule.train_dataset = [
        {"images": torch.randn(N_CHANNELS, IMAGE_SIZE, IMAGE_SIZE), "label": i % 2}
        for i in range(4)
    ]
    model = SupervisedViT(
        datamodule=datamodule, config=SimpleNamespace(**CONFIG), num_classes=2
    )
    calls = []
    model.backbone.register_forward_hook(lambda *args: calls.append(1))
    _train(model, datamodule, tmp_path)
    assert len(calls) == 2  # one per training step
