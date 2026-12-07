"""Checkpoint resumption of channel_mixer/scripts/05_train_supervised.py. CPU only, no data access."""

import importlib.util
from pathlib import Path

import pytest
from omegaconf import OmegaConf

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "channel_mixer"
    / "scripts"
    / "05_train_supervised.py"
)
spec = importlib.util.spec_from_file_location("train_supervised", SCRIPT)
train_supervised = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_supervised)


def _resolve(checkpoint_path, output_path):
    cfg = OmegaConf.create({"training": {"checkpoint_path": checkpoint_path}})
    return train_supervised._resolve_resume_checkpoint(cfg, str(output_path))


def test_missing_resume_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="no_such.ckpt"):
        _resolve(str(tmp_path / "no_such.ckpt"), tmp_path)


def test_existing_resume_checkpoint_is_used(tmp_path):
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.touch()
    assert _resolve(str(checkpoint), tmp_path) == str(checkpoint)


def test_auto_resumes_from_last_checkpoint_if_there_is_one(tmp_path):
    assert _resolve("auto", tmp_path) is None
    last = tmp_path / "checkpoints" / "last.ckpt"
    last.parent.mkdir()
    last.touch()
    assert _resolve("auto", tmp_path) == str(last)


def test_no_resume_checkpoint_by_default(tmp_path):
    assert _resolve(None, tmp_path) is None
