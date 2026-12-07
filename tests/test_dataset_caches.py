"""Cache and loader handling of the datasets and datamodules. CPU only, no data access."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import TensorDataset

from channel_mixer.datasets.cell_datamodules import CellDatamodule, MultiDatasetDatamodule
from channel_mixer.datasets.cell_dataset import CellDataset, write_json_atomic


def test_write_json_atomic_writes_the_file_and_leaves_no_temporary_file(tmp_path):
    path = tmp_path / "cache.json"
    write_json_atomic(str(path), {"mean": [0.5], "std": [0.1]})
    assert json.loads(path.read_text()) == {"mean": [0.5], "std": [0.1]}
    write_json_atomic(str(path), {"mean": [0.6]}, indent=2)
    assert json.loads(path.read_text()) == {"mean": [0.6]}
    assert [p.name for p in tmp_path.iterdir()] == ["cache.json"]


def test_unknown_normalization_target_raises():
    dataset = SimpleNamespace(intensity_normalization_target="dataset")
    with pytest.raises(ValueError, match="'image' or 'channel'"):
        CellDataset._compute_normalization_factors(dataset)


def test_unreadable_split_cache_raises(tmp_path):
    """A corrupt split cache must not be replaced silently by a new random split."""
    splits_path = tmp_path / "splits.json"
    splits_path.write_text("{not json")
    datamodule = SimpleNamespace(
        splits_path=str(splits_path), verbose=False, base_dataset=list(range(10))
    )
    with pytest.raises(RuntimeError, match="Cannot read the split cache"):
        CellDatamodule._split(datamodule)


@pytest.mark.parametrize("datamodule_class", [CellDatamodule, MultiDatasetDatamodule])
@pytest.mark.parametrize("num_workers", [0, 2])
def test_train_dataloader_can_be_built_with_and_without_workers(
    datamodule_class, num_workers
):
    datamodule = SimpleNamespace(
        train_dataset=TensorDataset(torch.zeros(8, 1)),
        batch_size=4,
        device="cpu",
        num_workers=num_workers,
        train_loader_prefetch_factor=4,
    )
    loader = datamodule_class.train_dataloader(datamodule)
    assert loader.num_workers == num_workers
    assert loader.persistent_workers == (num_workers > 0)
    assert loader.prefetch_factor == (4 if num_workers > 0 else None)
