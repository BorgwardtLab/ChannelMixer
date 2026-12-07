"""BSCCM split, label-map, norm-factor and exclude_labeled checks (CPU-only, no dataset).

The split/label-map/norm-factor checks read the shipped files in
channel_mixer/repro/reference/bsccm. The BsccmDataset checks run its real __init__ on a
tiny synthetic BSCCM root in tmp_path and stop it once the sample set is fixed (just
before any image is read).
"""

import json
from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from channel_mixer.datasets.BSCCM import BsccmDataset

REPO = Path(__file__).resolve().parent.parent
REF_DIR = REPO / "channel_mixer" / "repro" / "reference" / "bsccm"
REPRO_DATASET_DIR = REPO / "channel_mixer" / "conf" / "repro" / "dataset"
TASKS = {"bsccm3": "three_classes", "bsccm10": "ten_classes"}
NUM_BSCCM_CHANNELS = 29


def _repro_cfg(variant):
    # Unresolved: file paths are ${paths.project_dir}/channel_mixer/repro/reference/bsccm/<name>
    return OmegaConf.to_container(OmegaConf.load(REPRO_DATASET_DIR / f"{variant}.yaml"))


def _ref_file(variant, key):
    return REF_DIR / Path(_repro_cfg(variant)["data"][key]).name


def _load_task_files(variant):
    split = json.loads(_ref_file(variant, "supervised_split_file").read_text())
    label_map = json.loads(_ref_file(variant, "label_map_file").read_text())
    return split, label_map


@pytest.mark.parametrize("variant", sorted(TASKS))
def test_shipped_split_is_disjoint_80_5_15_and_fully_labeled(variant):
    split, label_map = _load_task_files(variant)
    assert (
        split["task"] == TASKS[variant] == _repro_cfg(variant)["data"]["include_labels"]
    )

    sets = {k: set(split[f"{k}_idx"]) for k in ("train", "val", "test")}
    for k, s in sets.items():
        assert s and len(s) == len(split[f"{k}_idx"]), f"{k} empty or has duplicates"
    assert not sets["train"] & sets["val"]
    assert not sets["train"] & sets["test"]
    assert not sets["val"] & sets["test"]

    n = sum(len(s) for s in sets.values())
    assert n == split["n_total"] == len(label_map)
    for k, ratio in {"train": 0.80, "val": 0.05, "test": 0.15}.items():
        assert len(sets[k]) / n == pytest.approx(ratio, abs=0.01)
        # cell ids are the same samples as the indices
        assert split[f"{k}_cell_id"] == [f"bsccm_{i}" for i in split[f"{k}_idx"]]

    assert set().union(*sets.values()) == {int(c.split("_")[1]) for c in label_map}


@pytest.mark.parametrize("variant", sorted(TASKS))
def test_label_map_classes_match_num_classes(variant):
    _, label_map = _load_task_files(variant)
    num_classes = _repro_cfg(variant)["training"]["num_classes"]
    assert num_classes == {"bsccm3": 3, "bsccm10": 10}[variant]
    assert set(label_map.values()) == set(range(num_classes))


def test_norm_factors_per_task_differ_and_cover_all_channels():
    nf3 = json.loads((REF_DIR / "norm_factors_3cls.json").read_text())
    nf10 = json.loads((REF_DIR / "norm_factors_10cls.json").read_text())
    for nf in (nf3, nf10):
        assert set(nf) == {"mean", "std", "channel_min", "channel_max"}
        assert all(len(v) == NUM_BSCCM_CHANNELS for v in nf.values())
        assert all(s > 0 for s in nf["std"])
    assert nf3["mean"] != nf10["mean"]
    assert nf3["std"] != nf10["std"]


# --- BsccmDataset.__init__ on a synthetic BSCCM root -------------------------------


class _StopAfterSampleSelection(Exception):
    def __init__(self, dataset):
        self.valid_indices = dataset._valid_indices.tolist()
        self.label_lookup = getattr(dataset, "_label_lookup", None)


def _raise_stop(self):
    raise _StopAfterSampleSelection(self)


def _make_bsccm_root(root, n_cells, ten_class_labels):
    """Minimal BSCCM root: metadata, index, surface-marker gates, and a processed-cache
    marker so BSCCM skips opening BSCCM_images.zarr."""
    root.mkdir()
    (root / "BSCCM_global_metadata.json").write_text(
        json.dumps(
            {
                "fluorescence": {"channel_names": ["Fluor_690-"]},
                "led_array": {"channel_names": ["DPC_Left"]},
            }
        )
    )
    pd.DataFrame(
        {"global_index": range(n_cells), "data_path": [f"p{i}" for i in range(n_cells)]}
    ).to_csv(root / "BSCCM_index.csv", index=False)
    gates = pd.DataFrame(
        {
            f"cluster_{c}_selection_gated": [
                ten_class_labels.get(i) == c for i in range(n_cells)
            ]
            for c in range(10)
        }
    )
    gates.insert(0, "global_index", range(n_cells))
    gates.to_csv(root / "BSCCM_surface_markers.csv", index=False)
    (root / "processed").mkdir()
    (root / "processed" / "data_0.pt").touch()
    return str(root)


def _select_samples(monkeypatch, **kwargs):
    monkeypatch.setattr(BsccmDataset, "_create_optimized_samples", _raise_stop)
    with pytest.raises(_StopAfterSampleSelection) as stop:
        BsccmDataset(cache_data=True, **kwargs)
    return stop.value


def test_exclude_labeled_holds_out_every_labeled_cell(tmp_path, monkeypatch):
    # Cells 0-9 carry each 10-class label once (4/5/6 have no 3-class label);
    # cells 10-19 are unlabeled.
    labels = {i: i for i in range(10)}
    root = _make_bsccm_root(tmp_path / "bsccm", 20, labels)

    kept = _select_samples(
        monkeypatch, image_path=root, include_labels=False, exclude_labeled=True
    ).valid_indices
    assert kept == list(range(10, 20))

    kept_all = _select_samples(
        monkeypatch, image_path=root, include_labels=False, exclude_labeled=False
    ).valid_indices
    assert kept_all == list(range(20))


@pytest.mark.parametrize("variant", sorted(TASKS))
def test_supervised_split_file_path_loads_shipped_split(tmp_path, monkeypatch, variant):
    split, label_map = _load_task_files(variant)
    root = _make_bsccm_root(tmp_path / "bsccm", 5, {})
    cache = tmp_path / "cache"

    out = _select_samples(
        monkeypatch,
        image_path=root,
        cache_path=str(cache),
        include_labels=_repro_cfg(variant)["data"]["include_labels"],
        supervised_split_file=str(_ref_file(variant, "supervised_split_file")),
        label_map_file=str(_ref_file(variant, "label_map_file")),
    )

    all_idx = sorted(split["train_idx"] + split["val_idx"] + split["test_idx"])
    assert out.valid_indices == all_idx
    assert [int(out.label_lookup[i]) for i in all_idx] == [
        label_map[f"bsccm_{i}"] for i in all_idx
    ]

    written = json.loads((cache / "cache_splits.json").read_text())
    for k in ("train", "val", "test"):
        assert [all_idx[j] for j in written[k]] == sorted(split[f"{k}_idx"])


def test_supervised_split_file_rejects_unlabeled_split_index(tmp_path, monkeypatch):
    root = _make_bsccm_root(tmp_path / "bsccm", 5, {})
    split_file = tmp_path / "split.json"
    split_file.write_text(
        json.dumps({"train_idx": [0, 1], "val_idx": [2], "test_idx": [3]})
    )
    label_file = tmp_path / "labels.json"
    label_file.write_text(json.dumps({"bsccm_0": 0, "bsccm_1": 1, "bsccm_2": 2}))

    monkeypatch.setattr(BsccmDataset, "_create_optimized_samples", _raise_stop)
    with pytest.raises(ValueError, match="1 samples in split have no label"):
        BsccmDataset(
            image_path=root,
            cache_path=str(tmp_path / "cache"),
            cache_data=True,
            include_labels="three_classes",
            supervised_split_file=str(split_file),
            label_map_file=str(label_file),
        )
