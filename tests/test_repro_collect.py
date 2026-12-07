"""Reproduction registry, resolver and collector (CPU only)."""

import os

import pandas as pd
import pytest

from channel_mixer.repro import collect, registry, resolve

# Paths config to resolve with: $REPRO_PATHS, else the shipped example.
PATHS = os.environ.get("REPRO_PATHS", "example")


def test_every_cell_has_a_recipe_and_reference_values():
    paper = pd.read_csv(os.path.join(collect.REFERENCE_DIR, "paper_values.csv"))
    original = pd.read_csv(os.path.join(collect.REFERENCE_DIR, "original_per_seed.csv"))
    for cell in registry.CELLS.values():
        assert bool(cell.overrides) != bool(cell.reuses), cell.key
        assert cell.key in set(original.cell), cell.key
        if (
            cell.key != "pretrain/e3d1/so2sat"
        ):  # no paper value for the So2Sat tokenizer
            assert cell.key in set(paper.cell), cell.key


def _numbers(formatted):
    return [float(x) for x in formatted.split("±")]


def test_paper_values_match_original_runs(tmp_path):
    """The shipped original per-seed values reproduce every paper value to 0.01."""
    for table in ("t4", "t5", "t2c", "pretrain"):
        df = collect.collect(table, root=str(tmp_path))
        for row in df.itertuples():
            if row.paper == "-":
                continue
            paper, original = _numbers(row.paper), _numbers(row.original)
            assert original[0] == pytest.approx(paper[0], abs=0.01), (
                row.cell,
                row.metric,
            )
            if len(paper) == 2:
                assert original[1] == pytest.approx(paper[1], abs=0.011), (
                    row.cell,
                    row.metric,
                )


def test_verdict_uses_larger_of_paper_and_rerun_std():
    # Paper Standard-ViT PBMC 95.92±0.05
    assert collect.verdict(95.92, 0.05, [95.70, 95.80, 95.90], 3) == "not reproduced"
    assert collect.verdict(95.92, 0.05, [95.75, 95.85, 95.95], 3) == "reproduced"


def test_verdict_without_paper_std_uses_rerun_std():
    assert collect.verdict(58.29, None, [58.0, 58.5, 59.0], 3) == "reproduced"


def test_single_seed_cell_has_no_verdict():
    assert collect.verdict(92.85, None, [92.10], 1) == "-"


def test_missing_seed_marks_cell_incomplete():
    assert collect.verdict(96.88, 0.07, [96.9, 96.8], 3) == "incomplete (2/3 seeds)"


def test_table5_mean_ood_formula(tmp_path):
    """Mean OOD = mean over sources of each source's mean OOD task score."""
    rows = [
        ("Allen", "Task_two", 0.70),
        ("HPA", "Task_two", 0.90),
        ("HPA", "Task_three", 0.50),
        ("CP", "Task_two", 0.60),
        ("CP", "Task_three", 0.30),
        ("CP", "Task_four", 0.00),
        ("Allen", "Task_one", 0.8),
        ("HPA", "Task_one", 0.9),
        ("CP", "Task_one", 0.7),
    ]
    path = tmp_path / "knn.csv"
    pd.DataFrame(rows, columns=["dataset", "task", "f1_score_macro"]).to_csv(
        path, index=False
    )
    m = collect._chammi_metrics(str(path))
    assert m["mean_OOD"] == pytest.approx((70 + 70 + 30) / 3)
    assert m["IID"] == pytest.approx(80)


def test_resolver_keeps_original_multi_node_layout():
    r = resolve.resolve("t4", "rolledout", "bsccm10", PATHS)
    assert (r["REPRO_GPUS"], r["REPRO_NODES"]) == (4, 2)


def test_cells_pretraining_requires_the_raw_bsccm_images():
    r = resolve.resolve("pretrain", "e3d1", "cells", PATHS)
    data = r["REPRO_DATA"].split()
    assert [os.path.basename(p) for p in data] == [
        "CHAMMI",
        "PBMC",
        "BSCCM_images.zarr",
    ]
    assert (r["REPRO_GPUS"], r["REPRO_NODES"]) == (4, 4)


def test_resolver_outputs_and_smoke_overrides():
    r = resolve.resolve("t4", "cm", "chammi", PATHS)
    assert r["REPRO_RUN_DIR_PATTERN"].endswith("/t4/cm_chammi/seed{seed}")
    assert r["REPRO_SEEDS"] == "42 43 44" and r["REPRO_EVALUATION"] == "chammi_1nn"
    smoke = resolve.resolve("t4", "cm", "chammi", PATHS, smoke="smoke")
    assert (smoke["REPRO_GPUS"], smoke["REPRO_SEEDS"]) == (1, "42")
    assert "/_smoke/t4/cm_chammi/" in smoke["REPRO_RUN_DIR_PATTERN"]
    ddp = resolve.resolve("t4", "cm", "chammi", PATHS, smoke="smoke_ddp")
    assert ddp["REPRO_GPUS"] == 4 and "training.devices" not in ddp["REPRO_EXTRA"]


def test_short_pretraining_keeps_resources_and_stops_early():
    r = resolve.resolve("pretrain", "e3d1", "so2sat", PATHS, smoke="short")
    assert (r["REPRO_GPUS"], r["REPRO_SEEDS"]) == (2, "42")
    assert r["REPRO_EXTRA"] == f"+training.stop_after_epochs={resolve.SHORT_EPOCHS}"
    assert "/_short/pretrain/e3d1_so2sat/" in r["REPRO_RUN_DIR_PATTERN"]
    with pytest.raises(ValueError, match="only applies to pretraining"):
        resolve.resolve("t4", "cm", "chammi", PATHS, smoke="short")


def test_chammi_cells_name_their_shards_as_staging_source():
    for key in ("t4/cm/chammi", "t2c/frozen/chammi", "t2c/scratch/chammi"):
        r = resolve.resolve(*key.split("/"), PATHS)
        assert r["REPRO_STAGE_SRC"].endswith("/CHAMMI_shards"), key
        # The shards are only required when staging is on (reproduce/lib.sh).
        assert r["REPRO_STAGE_SRC"] not in r["REPRO_DATA"].split(), key


def test_cells_with_a_pretrained_tokenizer_name_its_files():
    for key in ("t4/cm/pbmc", "t2c/frozen/pbmc", "t4/cm/so2sat", "dino/cm/bsccm"):
        files = resolve.resolve(*key.split("/"), PATHS)["REPRO_TOKENIZER_FILES"].split()
        assert [os.path.basename(f) for f in files] == ["model.ckpt", "config.yaml"], key
    for key in ("t4/standard/pbmc", "t4/rolledout/pbmc", "t2c/scratch/pbmc", "dino/standard/bsccm"):
        assert resolve.resolve(*key.split("/"), PATHS)["REPRO_TOKENIZER_FILES"] == "", key


def test_paths_with_whitespace_are_refused():
    resolve.check_no_whitespace(["/data/CHAMMI", ""])
    with pytest.raises(ValueError, match="my data"):
        resolve.check_no_whitespace(["/data/CHAMMI", "/my data/PBMC"])


def test_so2sat_cells_copy_their_data_dir():
    r = resolve.resolve("t4", "cm", "so2sat", PATHS)
    assert r["REPRO_STAGE_SRC"].endswith("/So2Sat")
    assert r["REPRO_DATA"].split().count(r["REPRO_STAGE_SRC"]) == 1
    assert resolve.resolve("t4", "cm", "pbmc", PATHS)["REPRO_STAGE_SRC"] == ""


def test_bsccm_cells_seed_their_task_norm_factors():
    for task in ("3", "10"):
        r = resolve.resolve("t2c", "frozen", f"bsccm{task}", PATHS)
        assert r["REPRO_NORM_FACTORS"].endswith(
            f"reference/bsccm/norm_factors_{task}cls.json"
        )
        assert os.path.isfile(r["REPRO_NORM_FACTORS"])
    assert resolve.resolve("t4", "cm", "pbmc", PATHS)["REPRO_NORM_FACTORS"] == ""


def test_resolver_reused_cell_points_at_its_runs():
    r = resolve.resolve("t2c", "trainable", "chammi", PATHS)
    assert r["REPRO_REUSES"] == "t4/cm/chammi"
    assert (
        r["REPRO_OVERRIDES"]
        == "experiment=repro/main repro/method=cm repro/dataset=chammi"
    )


def test_unknown_cell_lists_valid_choices():
    with pytest.raises(KeyError, match="cm/chammi"):
        registry.get("t4", "cm", "chamy")
