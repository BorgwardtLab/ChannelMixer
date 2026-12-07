"""Tests for dataset classes and datamodules.

Tests that need the datasets are skipped when the data is not found. To run them,
pass your paths config (channel_mixer/conf/paths/<name>.yaml):
    tests/run_tests.sh <name>
or
    pytest tests/test_datasets.py --paths-config <name>

Single dataset locations can also be given with --data-path, --chammi-path,
--pbmc-path and --bsccm-path (see tests/conftest.py).
"""

import os

import numpy as np
import pandas as pd
import pytest
import skimage.io
import torch

from channel_mixer.datasets import (
    ChammiDataset,
    PBMCDataset,
    BsccmDataset,
    CellDatamodule,
    MultiDatasetDatamodule,
)
from channel_mixer.datasets.cell_datamodules import DATASET_REGISTRY
from channel_mixer.datasets.CHAMMI import fold_channels

# =============================================================================
# _read_data Return Format Tests
# =============================================================================


def validate_read_data_return(result, dataset_name: str):
    """Validate that _read_data returns the expected 4-tuple format.

    Expected format: (image_tensor, labels, cell_id, current_channels)
    - image_tensor: torch.Tensor with shape (H, W, C) or None
    - labels: int/float or None
    - cell_id: str containing dataset name and index
    - current_channels: int (number of channels without padding) or None
    """
    assert isinstance(
        result, tuple
    ), f"{dataset_name}: _read_data should return a tuple"
    assert len(result) == 4, (
        f"{dataset_name}: _read_data should return 4 elements "
        f"(image_tensor, labels, cell_id, current_channels), got {len(result)}"
    )

    image_tensor, labels, cell_id, current_channels = result

    if image_tensor is not None:
        assert isinstance(
            image_tensor, torch.Tensor
        ), f"{dataset_name}: image_tensor should be torch.Tensor, got {type(image_tensor)}"
        assert (
            image_tensor.ndim == 3
        ), f"{dataset_name}: image_tensor should be 3D (H, W, C), got {image_tensor.ndim}D"

    # labels can be None (for SSL training) or numeric
    if labels is not None:
        assert isinstance(
            labels, (int, float)
        ), f"{dataset_name}: labels should be int/float or None, got {type(labels)}"

    # cell_id should be a string
    assert isinstance(
        cell_id, str
    ), f"{dataset_name}: cell_id should be str, got {type(cell_id)}"
    assert len(cell_id) > 0, f"{dataset_name}: cell_id should not be empty"

    # current_channels can be None (for invalid samples) or int
    if current_channels is not None:
        assert isinstance(
            current_channels, int
        ), f"{dataset_name}: current_channels should be int or None, got {type(current_channels)}"
        assert (
            current_channels > 0
        ), f"{dataset_name}: current_channels should be positive, got {current_channels}"

    # If image_tensor is valid, current_channels should match
    if image_tensor is not None and current_channels is not None:
        assert current_channels == image_tensor.shape[-1], (
            f"{dataset_name}: current_channels ({current_channels}) should match "
            f"image_tensor channels ({image_tensor.shape[-1]})"
        )


class TestReadDataReturnFormat:
    """Tests to verify _read_data returns unified 4-tuple format across all datasets."""

    def test_chammi_read_data_format(self, chammi_path):
        """Test ChammiDataset._read_data returns correct 4-tuple format."""
        hpa_path = os.path.join(chammi_path, "HPA")
        if not os.path.exists(hpa_path):
            pytest.skip(f"CHAMMI HPA dataset not found at {hpa_path}")

        dataset = ChammiDataset(
            image_path=hpa_path,
            metadata_csv_path=os.path.join(hpa_path, "enriched_meta.csv"),
            split="train",
            fraction_for_mean_std=0.001,
            intensity_normalization_target="image",
        )

        result = dataset._read_data(0)
        validate_read_data_return(result, "ChammiDataset")

        # Check cell_id contains dataset identifier
        cell_id = result[2]
        assert (
            any(name in cell_id.lower() for name in ["hpa", "allen", "cp", "chammi"])
            or "_" in cell_id
        ), f"ChammiDataset: cell_id should contain dataset identifier, got '{cell_id}'"

    def test_pbmc_read_data_format(self, pbmc_path):
        """Test PBMCDataset._read_data returns correct 4-tuple format."""
        train_path = os.path.join(pbmc_path, "Training")
        if not os.path.exists(train_path):
            pytest.skip(f"PBMC dataset not found at {train_path}")

        dataset = PBMCDataset(
            image_path=train_path,
            fraction_for_mean_std=0.001,
        )

        result = dataset._read_data(0)
        validate_read_data_return(result, "PBMCDataset")

        # Check cell_id contains dataset identifier
        cell_id = result[2]
        assert (
            "pbmc" in cell_id.lower()
        ), f"PBMCDataset: cell_id should contain 'pbmc', got '{cell_id}'"

    def test_bsccm_read_data_format(self, bsccm_path):
        """Test BsccmDataset._read_data returns correct 4-tuple format."""
        if not os.path.exists(bsccm_path):
            pytest.skip(f"BSCCM dataset not found at {bsccm_path}")

        # These files are always required
        for f in ["BSCCM_global_metadata.json", "BSCCM_index.csv"]:
            if not os.path.exists(os.path.join(bsccm_path, f)):
                pytest.skip(f"BSCCM required file '{f}' not found at {bsccm_path}")

        if not os.path.exists(os.path.join(bsccm_path, "BSCCM_images.zarr")):
            pytest.skip(f"BSCCM_images.zarr not found at {bsccm_path}")

        # cache_data=True would write processed/ into the data directory (the
        # location is not configurable), so the tests read the zarr directly.
        dataset = BsccmDataset(
            image_path=bsccm_path,
            fraction_for_mean_std=0.001,
            cache_data=False,
        )

        result = dataset._read_data(0)
        validate_read_data_return(result, "BsccmDataset")

        # Check cell_id contains dataset identifier
        cell_id = result[2]
        assert (
            "bsccm" in cell_id.lower()
        ), f"BsccmDataset: cell_id should contain 'bsccm', got '{cell_id}'"


# =============================================================================
# Dataset Tests
# =============================================================================


class TestChammiReader:
    """CHAMMI reader tests on synthetic data (no dataset required)."""

    def test_fold_channels_preserves_channel_order(self):
        """fold_channels turns the tape format (H, W*C) into (H, W, C) in order."""
        h, w, c = 4, 5, 3
        blocks = [100 * k + np.arange(h * w).reshape(h, w) for k in range(c)]
        tape_image = np.concatenate(blocks, axis=1).astype(np.float32)

        folded = fold_channels(tape_image, channel_width=w)

        assert folded.shape == (h, w, c)
        for k in range(c):
            np.testing.assert_array_equal(folded[..., k], blocks[k])

    def test_read_data_resizes_rectangular_and_keeps_square(self, tmp_path):
        """A rectangular crop is resized (not padded) to square, a square one is kept."""
        h, w, c = 6, 10, 3
        rng = np.random.default_rng(0)

        def tape(height):
            # Channel k has values in [60k + 10, 60k + 50), next to each other
            return np.concatenate(
                [rng.integers(60 * k + 10, 60 * k + 50, (height, w)) for k in range(c)],
                axis=1,
            ).astype(np.uint8)

        images = {"rect.png": tape(h), "square.png": tape(w)}
        allen = tmp_path / "Allen"
        (allen / "crops").mkdir(parents=True)
        for name, image in images.items():
            skimage.io.imsave(allen / "crops" / name, image, check_contrast=False)
        pd.DataFrame(
            {
                "file_path": [f"Allen/crops/{name}" for name in images],
                "channel_width": [w, w],
                "train_test_split": ["Train", "Train"],
                "Label": ["M0", "M3"],
            }
        ).to_csv(allen / "enriched_meta.csv", index=False)

        dataset = ChammiDataset(
            image_path=str(allen),
            metadata_csv_path=str(allen / "enriched_meta.csv"),
            split="train",
            fraction_for_mean_std=1.0,
        )

        rect = dataset._read_data(0)[0]
        assert rect.shape == (w, w, c)
        # Padding would leave zero rows at the top and bottom
        assert torch.all(rect.sum(dim=(1, 2)) > 0)
        for k in range(c):
            assert 60 * k + 10 <= rect[..., k].min() <= rect[..., k].max() < 60 * k + 50

        square = dataset._read_data(1)[0]
        expected = fold_channels(images["square.png"], w).astype(np.float32)
        assert torch.equal(square, torch.from_numpy(expected))


def _chammi_subset(chammi_path: str, subset: str) -> str:
    """Path to a CHAMMI subset (HPA, CP or Allen); skips the test if missing."""
    path = os.path.join(chammi_path, subset)
    if not os.path.exists(path):
        pytest.skip(f"CHAMMI {subset} dataset not found at {path}")
    return path


def _chammi_dataset(path: str) -> ChammiDataset:
    return ChammiDataset(
        image_path=path,
        metadata_csv_path=os.path.join(path, "enriched_meta.csv"),
        split="train",
        fraction_for_mean_std=0.001,
        intensity_normalization_target="image",
    )


class TestChammiDataset:
    """Tests for ChammiDataset class."""

    @pytest.mark.parametrize("subset", ["HPA", "CP", "Allen"])
    def test_chammi_instantiation(self, chammi_path, subset):
        """Test that ChammiDataset instantiates correctly for every subset."""
        dataset = _chammi_dataset(_chammi_subset(chammi_path, subset))
        assert len(dataset) > 0

    def test_chammi_hpa_getitem(self, chammi_path):
        """Test that __getitem__ returns dict with 'images' tensor."""
        dataset = _chammi_dataset(_chammi_subset(chammi_path, "HPA"))
        item = dataset[0]
        assert isinstance(item, dict), "Dataset item should be a dictionary"
        assert "images" in item, "Dataset item should contain 'images' key"
        assert isinstance(item["images"], torch.Tensor), "'images' should be a tensor"
        assert item["images"].ndim == 3, "'images' should be 3D (C, H, W)"

    def test_chammi_rectangular_images_resized_to_square(self, chammi_path):
        """Test that rectangular images are resized (not padded) to square.

        Allen images are 238×374. They should be resized to 374×374.
        Note: Allen images naturally have zero rows (cell background), so we cannot
        check for absence of zeros. Instead, we verify:
        1. The output is square (374×374)
        2. There is NO characteristic padding pattern (68 rows of zeros at top/bottom)
        """
        dataset = _chammi_dataset(_chammi_subset(chammi_path, "Allen"))

        # Get raw image via _read_data (before any transforms)
        image_tensor, _, _, _ = dataset._read_data(0)

        # Image should be square
        h, w, c = image_tensor.shape
        assert h == w, f"Image should be square after resize, got {h}×{w}"
        assert h == 374, f"Expected 374×374, got {h}×{w}"

        # Verify NO characteristic padding pattern exists
        # Padding would put (374-238)//2 = 68 rows of zeros at top and bottom
        # With resize, the top rows should contain interpolated data (not all zeros)
        image_np = image_tensor.numpy()
        pad_size = (374 - 238) // 2  # 68 rows that would be padding

        # With padding, the top 68 rows would ALL be zero
        # With resize, at least some pixels in these rows should be non-zero
        top_region = image_np[:pad_size, :, :]
        bottom_region = image_np[-pad_size:, :, :]

        # At least one of the "would-be padding" regions should have non-zero content
        # (resize interpolates data into these regions)
        top_has_data = top_region.sum() > 0
        bottom_has_data = bottom_region.sum() > 0
        assert (
            top_has_data or bottom_has_data
        ), "Both top and bottom regions are all zeros - this suggests padding not resize"


class TestPBMCDataset:
    """Tests for PBMCDataset class."""

    def test_pbmc_getitem(self, pbmc_path):
        """PBMCDataset instantiates and __getitem__ returns dict with 'images'."""
        train_path = os.path.join(pbmc_path, "Training")
        if not os.path.exists(train_path):
            pytest.skip(f"PBMC dataset not found at {train_path}")
        dataset = PBMCDataset(
            image_path=train_path,
            fraction_for_mean_std=0.001,
        )
        assert len(dataset) > 0
        item = dataset[0]
        assert isinstance(item, dict), "Dataset item should be a dictionary"
        assert "images" in item, "Dataset item should contain 'images' key"
        assert isinstance(item["images"], torch.Tensor), "'images' should be a tensor"
        assert item["images"].ndim == 3, "'images' should be 3D (C, H, W)"


class TestBsccmDataset:
    """Tests for BsccmDataset class."""

    def test_bsccm_getitem(self, bsccm_path):
        """BsccmDataset instantiates and __getitem__ returns dict with 'images'."""
        if not os.path.exists(bsccm_path):
            pytest.skip(f"BSCCM dataset not found at {bsccm_path}")
        # cache_data=True would write processed/ into the data directory (the
        # location is not configurable), so the tests read the zarr directly.
        dataset = BsccmDataset(
            image_path=bsccm_path,
            fraction_for_mean_std=0.001,
            cache_data=False,
        )
        assert len(dataset) > 0
        item = dataset[0]
        assert isinstance(item, dict), "Dataset item should be a dictionary"
        assert "images" in item, "Dataset item should contain 'images' key"
        assert isinstance(item["images"], torch.Tensor), "'images' should be a tensor"
        assert item["images"].ndim == 3, "'images' should be 3D (C, H, W)"


# =============================================================================
# Datamodule Tests
# =============================================================================


class TestCellDatamodule:
    """Tests for generic CellDatamodule class."""

    def test_pbmc_datamodule(self, pbmc_path):
        """CellDatamodule on PBMC: non-empty splits and a 4D image batch."""
        if not os.path.exists(os.path.join(pbmc_path, "Training")):
            pytest.skip(f"PBMC dataset not found at {pbmc_path}")
        datamodule = CellDatamodule(
            image_path=pbmc_path,
            config={
                "intensity_normalization_target": "image",
                "num_workers": 2,
                "selected_channels": None,
                "augmentation_mode": "simple",
                "channel_padding": 0,
            },
            batch_size=4,
            num_workers=2,
            fraction_for_mean_std=0.001,
        )
        datamodule.setup("fit")

        assert len(datamodule.train_dataset) > 0, "Train split should have samples"
        assert len(datamodule.val_dataset) > 0, "Val split should have samples"
        assert len(datamodule.test_dataset) > 0, "Test split should have samples"

        batch = next(iter(datamodule.train_dataloader()))
        assert isinstance(batch, dict), "Batch should be a dictionary"
        assert isinstance(batch["images"], torch.Tensor), "'images' should be a tensor"
        assert batch["images"].ndim == 4, "'images' should be 4D (B, C, H, W)"


# =============================================================================
# MultiDatasetDatamodule Tests
# =============================================================================


class TestMultiDatasetDatamodule:
    """Tests for MultiDatasetDatamodule with CHAMMI support."""

    @pytest.fixture
    def chammi_base_path(self, chammi_path):
        """Path to CHAMMI base directory (parent of HPA, Allen, CP)."""
        for subset in ["HPA", "Allen", "CP"]:
            meta = os.path.join(chammi_path, subset, "enriched_meta.csv")
            if not os.path.exists(meta):
                pytest.skip(f"CHAMMI metadata not found at {meta}")
        return chammi_path

    @pytest.fixture
    def minimal_config(self):
        """Minimal config dict for datamodule."""
        return {
            "intensity_normalization_target": "image",
            "num_workers": 2,
            "selected_channels": None,
            "augmentation_mode": "simple",
            "channel_padding": 0,
        }

    def test_chammi_split_parameter_train(self, chammi_base_path, minimal_config):
        """Test that MultiDatasetDatamodule respects CHAMMI split='train' parameter."""
        # Create datamodule with chammi_hpa using train split
        datamodule = MultiDatasetDatamodule(
            dataset_paths={"chammi_hpa": chammi_base_path},
            config=minimal_config,
            batch_size=4,
            num_workers=2,
            fraction_for_mean_std=0.001,
            chammi_split="train",  # Use CHAMMI's train split
        )

        # The rows of CHAMMI's Train split are divided into disjoint train/val sets
        metadata = pd.read_csv(
            os.path.join(chammi_base_path, "HPA", "enriched_meta.csv"),
            usecols=["train_test_split"],
        )
        n_train_rows = int((metadata["train_test_split"].str.lower() == "train").sum())
        hpa = datamodule.datamodules["chammi_hpa"]
        assert len(hpa.base_dataset) == n_train_rows
        assert len(hpa.train_indices) > 0 and len(hpa.val_indices) > 0
        assert set(hpa.train_indices).isdisjoint(hpa.val_indices)
        assert (
            len(datamodule.train_dataset)
            + len(datamodule.val_dataset)
            + len(datamodule.test_dataset)
            == n_train_rows
        )

    def test_chammi_split_parameter_task(self, chammi_base_path, minimal_config):
        """Test that MultiDatasetDatamodule can load CHAMMI Task_one split (OOD evaluation)."""
        datamodule = MultiDatasetDatamodule(
            dataset_paths={"chammi_hpa": chammi_base_path},
            config=minimal_config,
            batch_size=4,
            num_workers=2,
            fraction_for_mean_std=0.001,
            chammi_split="Task_one",  # Use CHAMMI's OOD task split
        )

        # Verify that data is loaded
        assert (
            len(datamodule.train_dataset) > 0
        ), "Train dataset should have samples from Task_one split"

    def test_chammi_mix_instantiation(self, chammi_base_path, minimal_config):
        """Test that chammi_mix type creates combined dataset from all three CHAMMI datasets."""
        datamodule = MultiDatasetDatamodule(
            dataset_paths={"chammi_mix": chammi_base_path},
            config=minimal_config,
            batch_size=4,
            num_workers=2,
            fraction_for_mean_std=0.001,
            include_labels=True,
            chammi_split="Train",  # Use Train split
        )

        # Verify combined dataset has samples
        assert (
            len(datamodule.train_dataset) > 0
        ), "Combined train dataset should have samples"
        assert datamodule.max_channels == 5, "Max channels should be 5 (from CP)"

    def test_chammi_mix_has_unified_label_mapper(
        self, chammi_base_path, minimal_config
    ):
        """Test that chammi_mix has unified label_mapper across all datasets."""
        datamodule = MultiDatasetDatamodule(
            dataset_paths={"chammi_mix": chammi_base_path},
            config=minimal_config,
            batch_size=4,
            num_workers=2,
            fraction_for_mean_std=0.001,
            include_labels=True,
            chammi_split="Train",  # Use Train split for consistent labels
        )

        # Check that label_mapper is set and has classes from all datasets
        assert hasattr(datamodule, "label_mapper"), "Should have label_mapper attribute"
        assert datamodule.label_mapper is not None, "label_mapper should not be None"
        # The Train split has HPA(4) + Allen(6) + CP(4) classes
        assert (
            len(datamodule.label_mapper)
            == DATASET_REGISTRY["chammi_mix"]["num_classes"]
        )

    def test_chammi_mix_dataloader_batch(self, chammi_base_path, minimal_config):
        """Test that chammi_mix dataloader produces valid batches."""
        datamodule = MultiDatasetDatamodule(
            dataset_paths={"chammi_mix": chammi_base_path},
            config=minimal_config,
            batch_size=4,
            num_workers=2,
            fraction_for_mean_std=0.001,
            include_labels=True,
            chammi_split="Train",  # Use Train split
            pretrain=False,  # Use supervised mode for simple tensor output
        )

        # Get one batch
        train_loader = datamodule.train_dataloader()
        batch = next(iter(train_loader))

        assert isinstance(batch, dict), "Batch should be a dictionary"
        assert "images" in batch, "Batch should contain 'images' key"
        assert isinstance(batch["images"], torch.Tensor), "'images' should be a tensor"
        # Check that channels are padded to max_channels
        assert (
            batch["images"].shape[1] == 5
        ), f"Images should have 5 channels, got {batch['images'].shape[1]}"

    def test_multi_chammi_datasets(self, chammi_base_path, minimal_config):
        """Test that multiple CHAMMI datasets can be combined."""
        datamodule = MultiDatasetDatamodule(
            dataset_paths={
                "chammi_hpa": chammi_base_path,
                "chammi_allen": chammi_base_path,
                "chammi_cp": chammi_base_path,
            },
            config=minimal_config,
            batch_size=4,
            num_workers=2,
            fraction_for_mean_std=0.001,
            chammi_split="train",
        )

        # Verify all datasets are loaded
        assert len(datamodule.datamodules) == 3, "Should have 3 datamodules"
        assert (
            len(datamodule.train_dataset) > 0
        ), "Combined train dataset should have samples"
