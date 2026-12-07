"""Tests for So2Sat dataset integration.

Run with:
    pytest tests/test_so2sat.py -v

These tests use mock h5 files to test the So2Sat dataset without requiring
the actual So2Sat LCZ42 data.
"""

import json
import pickle
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from channel_mixer.datasets import CellDatamodule
from channel_mixer.datasets.So2Sat import So2SatDataset

SPLIT_SIZES = {"training": 40, "validation": 10, "testing": 10}
# The validation and test data are shifted, so their own statistics differ from
# the training statistics.
SPLIT_SHIFTS = {"training": 0.0, "validation": 0.3, "testing": -0.3}


# =============================================================================
# Fixtures and helpers
# =============================================================================


@pytest.fixture(scope="module")
def so2sat_h5_dir(tmp_path_factory):
    """Directory with mock training.h5, validation.h5 and testing.h5.

    Every split holds sen1 (N, 32, 32, 8), sen2 (N, 32, 32, 10) and one-hot labels
    (N, 17) with label i % 17 for sample i. Each channel has its own value range.
    The directory is shared by the module and must stay read-only: tests write
    caches to their own tmp_path.
    """
    h5_dir = tmp_path_factory.mktemp("h5")
    rng = np.random.default_rng(42)
    for split, n in SPLIT_SIZES.items():
        shift = SPLIT_SHIFTS[split]
        # Channel c spans [10 * c, 10 * c + 1) plus the split shift
        data = rng.random((n, 32, 32, 18), dtype=np.float32)
        data = data + 10 * np.arange(18, dtype=np.float32) + shift
        labels = np.zeros((n, 17), dtype=np.uint8)
        labels[np.arange(n), np.arange(n) % 17] = 1
        with h5py.File(h5_dir / f"{split}.h5", "w") as f:
            f.create_dataset("sen1", data=data[..., :8])
            f.create_dataset("sen2", data=data[..., 8:])
            f.create_dataset("label", data=labels)
    return h5_dir


def _raw_images(h5_path: Path) -> np.ndarray:
    """All images of an h5 file as (N, 32, 32, 18) float32."""
    with h5py.File(h5_path, "r") as f:
        return np.concatenate([f["sen1"][:], f["sen2"][:]], axis=-1).astype(np.float32)


def _channel_min_max(images: np.ndarray):
    """The 1st/99th percentile per channel that So2SatDataset uses as min/max."""
    flat = images.reshape(-1, images.shape[-1])
    return (
        np.percentile(flat, 1, axis=0).astype(np.float32),
        np.percentile(flat, 99, axis=0).astype(np.float32),
    )


def _normalize(images: np.ndarray, channel_min, channel_max) -> np.ndarray:
    """Channel-wise [0, 1] scaling with clipping, as (N, C, H, W)."""
    scaled = np.clip((images - channel_min) / (channel_max - channel_min), 0, 1)
    return scaled.transpose(0, 3, 1, 2)


# =============================================================================
# Initialization
# =============================================================================


class TestSo2SatDatasetInit:
    """Tests for So2SatDataset initialization."""

    def test_init_file_not_found(self, tmp_path):
        """Test initialization raises FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            So2SatDataset(data_path=tmp_path / "training.h5", cache_dir=tmp_path)

    def test_init_invalid_channel(self, so2sat_h5_dir, tmp_path):
        """Test initialization raises ValueError for invalid channel index."""
        with pytest.raises(ValueError, match="out of range"):
            So2SatDataset(
                data_path=so2sat_h5_dir / "training.h5",
                cache_dir=tmp_path,
                selected_channels=[0, 1, 20],  # 20 is out of range
            )


# =============================================================================
# __getitem__
# =============================================================================


class TestSo2SatGetItem:
    """Tests for the samples returned by So2SatDataset.__getitem__."""

    def test_samples_have_known_labels_and_normalized_channels(
        self, so2sat_h5_dir, tmp_path
    ):
        """Samples carry the stored labels and channel-wise normalized images."""
        h5_path = so2sat_h5_dir / "training.h5"
        dataset = So2SatDataset(data_path=h5_path, cache_dir=tmp_path)
        raw = _raw_images(h5_path)
        expected = _normalize(raw, *_channel_min_max(raw))

        assert len(dataset) == SPLIT_SIZES["training"]
        for idx in [0, 18, len(dataset) - 1]:
            sample = dataset[idx]
            assert sample["idx"] == idx
            assert sample["label"] == idx % 17
            assert sample["cell_id"] == f"so2sat_training_{idx}"
            assert sample["dataset_name"] == "so2sat"
            assert sample["n_channels"] == 18
            assert sample["images"].dtype == torch.float16
            assert sample["images"].shape == (18, 32, 32)
            np.testing.assert_allclose(
                sample["images"].float().numpy(), expected[idx], atol=1e-3
            )

    def test_channel_selection_matches_full_output(self, so2sat_h5_dir, tmp_path):
        """Selected channels equal the full output at the requested indices."""
        h5_path = so2sat_h5_dir / "training.h5"
        selection = [17, 3, 8, 0]
        full = So2SatDataset(data_path=h5_path, cache_dir=tmp_path)
        selected = So2SatDataset(
            data_path=h5_path, cache_dir=tmp_path, selected_channels=selection
        )
        for idx in [0, 5]:
            sample = selected[idx]
            assert sample["n_channels"] == len(selection)
            assert torch.equal(sample["images"], full[idx]["images"][selection])

    def test_no_labels(self, so2sat_h5_dir, tmp_path):
        """Test __getitem__ without labels."""
        dataset = So2SatDataset(
            data_path=so2sat_h5_dir / "training.h5",
            cache_dir=tmp_path,
            include_labels=False,
        )
        assert "label" not in dataset[0]


# =============================================================================
# Normalization statistics
# =============================================================================


class TestSo2SatNormalization:
    """Tests for So2SatDataset normalization statistics and their cache."""

    def test_statistics_match_training_data(self, so2sat_h5_dir, tmp_path):
        """min/max are the 1st/99th percentiles, mean/std those of the scaled data."""
        h5_path = so2sat_h5_dir / "training.h5"
        selection = [2, 11]
        dataset = So2SatDataset(
            data_path=h5_path, cache_dir=tmp_path, selected_channels=selection
        )
        raw = _raw_images(h5_path)
        channel_min, channel_max = _channel_min_max(raw)
        scaled = _normalize(raw, channel_min, channel_max)

        min_max = dataset.channel_min_max
        np.testing.assert_allclose(min_max["min"].numpy(), channel_min[selection])
        np.testing.assert_allclose(min_max["max"].numpy(), channel_max[selection])
        factors = dataset.normalization_factors
        np.testing.assert_allclose(
            factors["mean"], scaled.mean(axis=(0, 2, 3))[selection], rtol=1e-4
        )
        np.testing.assert_allclose(
            factors["std"], scaled.std(axis=(0, 2, 3))[selection], rtol=1e-4
        )

    def test_normalization_factors_cached(self, so2sat_h5_dir, tmp_path):
        """Test that normalization factors are cached to disk."""
        dataset = So2SatDataset(
            data_path=so2sat_h5_dir / "training.h5", cache_dir=tmp_path
        )
        # Access normalization factors to trigger computation
        _ = dataset.normalization_factors

        cache_path = tmp_path / "so2sat_training_stats.json"
        assert cache_path.exists()
        with open(cache_path) as f:
            cached = json.load(f)
        assert {"mean_normalized", "std_normalized", "min", "max"} <= set(cached)
        assert not list(tmp_path.glob("*.tmp.*"))

    def test_unreadable_stats_cache_raises(self, so2sat_h5_dir, tmp_path):
        """A corrupt cache must not be replaced silently by new statistics."""
        (tmp_path / "so2sat_validation_stats.json").write_text("{not json")
        dataset = So2SatDataset(
            data_path=so2sat_h5_dir / "validation.h5", cache_dir=tmp_path
        )
        with pytest.raises(ValueError, match="Cannot read the normalization cache"):
            _ = dataset.normalization_factors


# =============================================================================
# Pickling and DataLoader (multiprocessing)
# =============================================================================


class TestSo2SatPickling:
    """Tests for So2SatDataset pickling (required for multiprocessing)."""

    def test_getstate_removes_h5_references(self, so2sat_h5_dir, tmp_path):
        """Test that __getstate__ removes h5 file references."""
        dataset = So2SatDataset(
            data_path=so2sat_h5_dir / "training.h5", cache_dir=tmp_path
        )
        state = dataset.__getstate__()
        assert state["_h5_file"] is None
        assert state["_sen1"] is None
        assert state["_sen2"] is None
        assert state["_labels_onehot"] is None

    def test_pickle_roundtrip(self, so2sat_h5_dir, tmp_path):
        """An unpickled dataset reopens the file and returns the same samples."""
        dataset = So2SatDataset(
            data_path=so2sat_h5_dir / "training.h5", cache_dir=tmp_path
        )
        original = dataset[3]
        unpickled = pickle.loads(pickle.dumps(dataset))
        sample = unpickled[3]
        assert torch.equal(sample["images"], original["images"])
        assert sample["label"] == original["label"]


class TestSo2SatDataLoader:
    """Tests for So2SatDataset with DataLoader."""

    def test_multi_worker_dataloader(self, so2sat_h5_dir, tmp_path):
        """Test dataset works with multi-worker DataLoader."""
        dataset = So2SatDataset(
            data_path=so2sat_h5_dir / "training.h5", cache_dir=tmp_path
        )
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=4, shuffle=False, num_workers=2
        )
        batch = next(iter(loader))
        assert batch["images"].shape == (4, 18, 32, 32)
        assert batch["label"].tolist() == [0, 1, 2, 3]


# =============================================================================
# CellDatamodule
# =============================================================================


class TestSo2SatDatamodule:
    """Tests for the So2Sat branch of CellDatamodule."""

    def test_val_and_test_use_training_normalization(self, so2sat_h5_dir, tmp_path):
        """Validation and test images are scaled with the training statistics."""
        # CellDatamodule selects So2Sat by "so2sat" in the path and writes its
        # statistics cache next to the h5 files, so link them into tmp_path.
        data_dir = tmp_path / "so2sat"
        data_dir.mkdir()
        for split in SPLIT_SIZES:
            (data_dir / f"{split}.h5").symlink_to(so2sat_h5_dir / f"{split}.h5")

        datamodule = CellDatamodule(
            image_path=str(data_dir),
            config={"augmentation_mode": "satellite_minimal", "image_size": 32},
            batch_size=4,
            num_workers=0,
        )

        train_min, train_max = _channel_min_max(_raw_images(data_dir / "training.h5"))
        train_mean = datamodule.base_dataset.normalization_factors["mean"]
        eval_datasets = {
            "validation": datamodule.val_dataset.subset,
            "testing": datamodule.test_dataset.subset,
        }
        for split, dataset in eval_datasets.items():
            assert dataset.data_path.stem == split
            raw = _raw_images(data_dir / f"{split}.h5")
            own_min, _ = _channel_min_max(raw)
            # Otherwise the test could not tell the statistics apart
            assert np.abs(own_min - train_min).min() > 0.1
            expected = _normalize(raw, train_min, train_max)
            for idx in [0, len(dataset) - 1]:
                np.testing.assert_allclose(
                    dataset[idx]["images"].float().numpy(), expected[idx], atol=1e-3
                )
        for transform in [datamodule.val_transform, datamodule.test_transform]:
            np.testing.assert_array_equal(transform.transforms[-1].mean, train_mean)
