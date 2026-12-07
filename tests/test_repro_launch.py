"""Launcher checks in reproduce/lib.sh, driven through bash with a stubbed cell resolution.

Nothing is submitted: sbatch is a shell function that records the call.
"""

import subprocess
from pathlib import Path

LIB = Path(__file__).resolve().parents[1] / "reproduce" / "lib.sh"


def run_lib(tmp_path, body, results=None, cell="", sbatch_ok=False, site=""):
    """Source lib.sh, replace _repro_resolve with a cell living under tmp_path, run body.

    `cell` holds extra bash assignments that override the stub cell's variables, `site`
    the scheduler settings of the environment (none by default).
    """
    results = results or tmp_path / "Results"
    sbatch = (
        'echo "sbatch called: $*" >&2; echo 123'
        if sbatch_ok
        else 'echo "sbatch called: $*" >&2; return 99'
    )
    script = f"""
set -uo pipefail
unset REPRO_PARTITION REPRO_GPU_TYPE REPRO_MEM_PER_GPU REPRO_STAGE_DIR
{site}
source {LIB}
_repro_resolve() {{
    REPRO_KEY=t4/standard/chammi REPRO_REUSES= REPRO_OVERRIDES="experiment=repro/main repro/method=standard repro/dataset=chammi"
    REPRO_SCRIPT=05_train_supervised.py REPRO_SEEDS="42 43 44" REPRO_GPUS=4 REPRO_NODES=1
    REPRO_TIME=10:00:00 REPRO_EVALUATION=chammi_1nn REPRO_CHECKPOINT=best
    REPRO_RESULTS_PATH={results} REPRO_CELL_DIR={tmp_path}/repro/t4/standard_chammi
    REPRO_RUN_DIR_PATTERN={tmp_path}/repro/t4/standard_chammi/seed{{seed}}
    REPRO_DATA={tmp_path} REPRO_EXTRA= REPRO_EST_GPU_H=40.8 REPRO_EVAL_DATASET=chammi
    {cell}
}}
sbatch() {{ {sbatch}; }}
{body}
"""
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True)


def test_existing_output_stops_before_submitting(tmp_path):
    (tmp_path / "repro/t4/standard_chammi/seed42").mkdir(parents=True)
    r = run_lib(tmp_path, "repro_launch t4 standard chammi")
    assert r.returncode != 0
    assert "output already exists" in r.stderr and "seed42" in r.stderr
    assert "sbatch called" not in r.stderr


def test_output_inside_original_results_is_refused(tmp_path):
    r = run_lib(tmp_path, "repro_launch t4 standard chammi", results=tmp_path / "repro")
    assert r.returncode != 0
    assert "inside the original results" in r.stderr


def test_dry_run_prints_plan_without_submitting(tmp_path):
    r = run_lib(tmp_path, "repro_launch t4 standard chammi --dry-run")
    assert r.returncode == 0, r.stderr
    # Without site settings: an untyped GPU request on the default partition.
    assert "--ntasks-per-node=4 --gres=gpu:4 --mem=500000" in r.stdout
    assert "--partition" not in r.stdout
    assert "aftercorr" in r.stdout
    assert "sbatch called" not in r.stderr


def test_site_settings_reach_the_training_request(tmp_path):
    r = run_lib(
        tmp_path,
        "repro_launch t4 standard chammi --dry-run",
        site="REPRO_PARTITION=mypart REPRO_GPU_TYPE=mygpu REPRO_MEM_PER_GPU=1000",
    )
    assert r.returncode == 0, r.stderr
    assert "--gres=gpu:mygpu:4 --partition=mypart --mem=4000" in r.stdout


def test_site_settings_reach_the_evaluation_request(tmp_path):
    _finished_run(tmp_path, 42)
    r = run_lib(
        tmp_path,
        "repro_evaluate t4 standard chammi",
        site="REPRO_PARTITION=mypart REPRO_GPU_TYPE=mygpu REPRO_MEM_PER_GPU=1000",
        sbatch_ok=True,
    )
    assert r.returncode == 0, r.stderr
    assert "--gres=gpu:mygpu:1 --partition=mypart --mem=1000" in r.stderr


def test_table5_without_table4_runs_asks_for_them_first(tmp_path):
    r = run_lib(tmp_path, "repro_evaluate t4 standard chammi")
    assert r.returncode != 0
    assert "run reproduce/table4.sh standard chammi first" in r.stderr


def _finished_run(tmp_path, seed):
    run = tmp_path / f"repro/t4/standard_chammi/seed{seed}"
    (run / "checkpoints").mkdir(parents=True)
    (run / "supervised_metrics.csv").touch()
    return run


def test_table5_evaluates_only_finished_seeds_without_results(tmp_path):
    for seed in (42, 43):
        _finished_run(tmp_path, seed)
    benchmark = tmp_path / "repro/t4/standard_chammi/seed42/chammi_benchmark"
    benchmark.mkdir()
    (benchmark / "knn_l2_full_results.csv").touch()
    r = run_lib(tmp_path, "repro_evaluate t4 standard chammi --dry-run")
    assert r.returncode == 0, r.stderr
    assert "array tasks 1 of seeds" in r.stdout


def test_table5_skips_unfinished_training(tmp_path):
    _finished_run(tmp_path, 42)
    (tmp_path / "repro/t4/standard_chammi/seed43/checkpoints").mkdir(parents=True)
    r = run_lib(tmp_path, "repro_evaluate t4 standard chammi --dry-run")
    assert r.returncode == 0, r.stderr
    assert "array tasks 0 of seeds" in r.stdout
    assert "Skipping seed 43: training not finished" in r.stderr


def test_table5_failed_submission_is_not_reported_as_submitted(tmp_path):
    _finished_run(tmp_path, 42)
    r = run_lib(tmp_path, "repro_evaluate t4 standard chammi")
    assert "sbatch called" in r.stderr
    assert r.returncode != 0
    assert "Submitted" not in r.stdout


def test_table5_incomplete_evaluation_is_not_reported_as_complete(tmp_path):
    for seed in (42, 43, 44):
        _finished_run(tmp_path, seed)
    (tmp_path / "repro/t4/standard_chammi/seed42/CLS_merged").mkdir()
    for seed in (43, 44):
        benchmark = tmp_path / f"repro/t4/standard_chammi/seed{seed}/chammi_benchmark"
        benchmark.mkdir()
        (benchmark / "knn_l2_full_results.csv").touch()
    r = run_lib(tmp_path, "repro_evaluate t4 standard chammi")
    assert r.returncode != 0
    assert "Skipping seed 42" in r.stderr
    assert "All evaluations" not in r.stdout
    assert "sbatch called" not in r.stderr


def test_launch_reserves_seed_dirs_so_a_second_launch_is_refused(tmp_path):
    first = run_lib(tmp_path, "repro_launch t4 standard chammi", sbatch_ok=True)
    assert first.returncode == 0, first.stderr
    for seed in (42, 43, 44):
        assert (tmp_path / f"repro/t4/standard_chammi/seed{seed}").is_dir()
    second = run_lib(tmp_path, "repro_launch t4 standard chammi", sbatch_ok=True)
    assert second.returncode != 0
    assert "output already exists" in second.stderr


def test_failed_submission_releases_reserved_dirs(tmp_path):
    r = run_lib(tmp_path, "repro_launch t4 standard chammi")
    assert r.returncode != 0 and "sbatch called" in r.stderr
    assert not (tmp_path / "repro/t4/standard_chammi/seed42").exists()


def test_pretrained_override_reaches_the_training_args(tmp_path):
    run = tmp_path / "pretraining"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints/best_model.ckpt").touch()
    (run / ".hydra").mkdir()
    (run / ".hydra/config.yaml").touch()
    r = run_lib(
        tmp_path, f"repro_launch t4 standard chammi --dry-run --pretrained {run}"
    )
    assert r.returncode == 0, r.stderr
    assert (
        f"training.pretrained_tokenizer_ckpt={run}/checkpoints/best_model.ckpt"
        in r.stdout
    )
    assert f"training.pretrained_tokenizer_config={run}/.hydra/config.yaml" in r.stdout


def test_missing_pretrained_run_is_refused(tmp_path):
    r = run_lib(
        tmp_path, "repro_launch t4 standard chammi --dry-run --pretrained /x/run"
    )
    assert r.returncode != 0
    assert "missing tokenizer file: /x/run/checkpoints/best_model.ckpt" in r.stderr


def test_missing_archive_tokenizer_is_refused(tmp_path):
    r = run_lib(
        tmp_path,
        "repro_launch t4 standard chammi --dry-run",
        cell=f"REPRO_TOKENIZER_FILES='{tmp_path}/tokenizer_cells/model.ckpt {tmp_path}/tokenizer_cells/config.yaml'",
    )
    assert r.returncode != 0
    assert "missing tokenizer file" in r.stderr
    assert "README: Pretrained models" in r.stderr


def test_staging_is_off_without_a_stage_dir(tmp_path):
    # The staging source does not exist, which only matters when staging is on.
    r = run_lib(
        tmp_path,
        "repro_launch t4 standard chammi --dry-run",
        cell=f"REPRO_STAGE_SRC={tmp_path}/CHAMMI_shards",
    )
    assert r.returncode == 0, r.stderr
    assert "Staging" not in r.stdout


def test_staging_requires_its_source(tmp_path):
    cell = f"REPRO_STAGE_SRC={tmp_path}/CHAMMI_shards"
    r = run_lib(
        tmp_path,
        "repro_launch t4 standard chammi --dry-run",
        cell=cell,
        site="REPRO_STAGE_DIR=/dev/shm",
    )
    assert r.returncode != 0
    assert "missing staging source" in r.stderr
    (tmp_path / "CHAMMI_shards").mkdir()
    r = run_lib(
        tmp_path,
        "repro_launch t4 standard chammi --dry-run",
        cell=cell,
        site="REPRO_STAGE_DIR=/dev/shm",
    )
    assert r.returncode == 0, r.stderr
    assert f"Staging       : {tmp_path}/CHAMMI_shards -> /dev/shm" in r.stdout


def test_missing_input_data_is_refused(tmp_path):
    r = run_lib(
        tmp_path,
        "repro_launch t4 standard chammi --dry-run",
        cell=f"REPRO_DATA={tmp_path}/no_such_data",
    )
    assert r.returncode != 0
    assert "missing input data" in r.stderr


def test_smoke_skips_chained_evaluation(tmp_path):
    r = run_lib(tmp_path, "repro_launch t4 standard chammi --dry-run --smoke")
    assert r.returncode == 0, r.stderr
    assert "Chained eval  : skipped for smoke runs" in r.stdout
    assert "aftercorr" not in r.stdout


SEED_NORM = (
    Path(__file__).resolve().parents[1] / "reproduce" / "slurm" / "seed_norm_factors.sh"
)


def test_seed_norm_factors_names_the_file_after_the_cache_dir(tmp_path):
    src = tmp_path / "norm.json"
    src.write_text('{"mean": [1]}')
    cache = tmp_path / "run" / "cache"
    for _ in range(2):  # a second call with the same content is a no-op
        r = subprocess.run(
            ["bash", SEED_NORM, src, cache], capture_output=True, text=True
        )
        assert r.returncode == 0, r.stderr
    assert (cache / "cache_norm_factors.json").read_text() == src.read_text()


def test_seed_norm_factors_refuses_to_replace_different_factors(tmp_path):
    src = tmp_path / "norm.json"
    src.write_text('{"mean": [1]}')
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "cache_norm_factors.json").write_text('{"mean": [2]}')
    r = subprocess.run(["bash", SEED_NORM, src, cache], capture_output=True, text=True)
    assert r.returncode != 0 and "differs" in r.stderr
    assert (cache / "cache_norm_factors.json").read_text() == '{"mean": [2]}'


STAGE = Path(__file__).resolve().parents[1] / "reproduce" / "slurm" / "stage.sh"


def _shards(tmp_path, manifest_files):
    data = tmp_path / "data" / "DS"
    for i in range(5):
        (data / f"sub{i % 2}").mkdir(parents=True, exist_ok=True)
        (data / f"sub{i % 2}" / f"f{i}.png").write_text(str(i))
    shards = tmp_path / "data" / "DS_shards"
    shards.mkdir()
    for part, names in (("00", "DS/sub0"), ("01", "DS/sub1")):
        subprocess.run(
            ["tar", "-cf", shards / f"part_{part}.tar", "-C", tmp_path / "data", names],
            check=True,
        )
    (shards / "MANIFEST").write_text(f"files {manifest_files}\n")
    return shards


def test_stage_unpacks_all_shards(tmp_path):
    dest = tmp_path / "shm"
    r = subprocess.run(
        ["bash", STAGE, _shards(tmp_path, 5), dest], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr
    assert sorted(p.name for p in dest.rglob("*.png")) == [
        f"f{i}.png" for i in range(5)
    ]


def test_stage_fails_on_file_count_mismatch(tmp_path):
    r = subprocess.run(
        ["bash", STAGE, _shards(tmp_path, 6), tmp_path / "shm"],
        capture_output=True,
        text=True,
    )
    assert r.returncode != 0 and "expected 6" in r.stderr


def test_stage_copies_a_data_dir(tmp_path):
    data = tmp_path / "data" / "DS"
    data.mkdir(parents=True)
    (data / "training.h5").write_bytes(b"x" * 100)
    (data / "testing.h5").write_bytes(b"y" * 10)
    dest = tmp_path / "shm"
    r = subprocess.run(["bash", STAGE, data, dest], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (dest / "DS" / "training.h5").read_bytes() == b"x" * 100
    assert "Staged 2 files" in r.stdout
