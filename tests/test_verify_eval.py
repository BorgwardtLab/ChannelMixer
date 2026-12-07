import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def local_eval(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "model.ckpt").touch()
    cfg = {
        "paths": {"base_data_path": "/old/data"},
        "data": {"image_path": "/old/images", "cache_path": "/old/cache"},
        "model": {},
    }
    OmegaConf.save(OmegaConf.create(cfg), archive / "config.yaml")
    norm = tmp_path / "norm.json"
    norm.write_text('{"mean": [1], "std": [2]}')
    out = tmp_path / "evaluation" / "seed42"
    variables = {
        "REPRO_KEY": "t4/cm/bsccm10",
        "REPRO_SEEDS": "42 43 44",
        "REPRO_ARCHIVE_DIRS": f"{archive} {archive} {archive}",
        "REPRO_RUN_DIR_PATTERN": str(out.parent / "seed{seed}"),
        "REPRO_EVALUATION": "last_bootstrap",
        "REPRO_CHECKPOINT": "last",
        "REPRO_CELL_DIR": str(out.parent),
        "REPRO_BASE_DATA_PATH": str(tmp_path / "data"),
        "REPRO_DATA": str(tmp_path / "data" / "BSCCM"),
        "REPRO_PROJECT_DIR": str(ROOT),
        "REPRO_EVAL_DATASET": "bsccm",
        "REPRO_EVAL_ARGS": "--split-file /reference/splits.json --label-map /reference/labels.json",
        "REPRO_NORM_FACTORS": str(norm),
        "REPRO_PATHS": "example",
        "REPRO_STAGE_SRC": "/must/not/stage",
    }
    resolved = "\n".join(f"{k}={shlex.quote(v)}" for k, v in variables.items())
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Run config patching with real Python; substitute only resolution and inference.
    python = bin_dir / "python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "if sys.argv[1:3] == ['-m', 'channel_mixer.repro.resolve']:\n"
        f"    print({resolved!r})\n"
        "elif sys.argv[1] == '-':\n"
        f"    os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])\n"
        "else:\n"
        "    Path(os.environ['EVAL_CALL']).write_text(json.dumps(sys.argv[1:]))\n"
    )
    python.chmod(0o755)
    for command in ("sbatch", "srun", "conda"):
        stub = bin_dir / command
        stub.write_text(f"#!/bin/sh\necho 'Unexpected {command}' >&2\nexit 99\n")
        stub.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "REPRO_PATHS": "example",
        "REPRO_CONDA_SH": "/must/not/activate",
        "SLURM_ARRAY_TASK_ID": "2",
        "EVAL_CALL": str(tmp_path / "call.json"),
    }
    return env, out, archive, norm


def run_local(env, *args):
    return subprocess.run(
        ["bash", str(ROOT / "reproduce/verify_eval.sh"), "t4", "cm", "bsccm10", "42", "--local", *args],
        env=env, capture_output=True, text=True,
    )


def test_local_eval_patches_copy_and_seeds_norm_without_slurm(local_eval):
    env, out, archive, norm = local_eval
    original = (archive / "config.yaml").read_bytes()
    result = run_local(env)
    assert result.returncode == 0, result.stderr
    cfg = OmegaConf.load(out / ".hydra/config.yaml")
    assert cfg.data.image_path.endswith("/data/BSCCM")
    assert cfg.data.cache_path == str(out / "cache")
    assert cfg.model.pos_embed_image_size == 224
    assert (out / "cache/cache_norm_factors.json").read_bytes() == norm.read_bytes()
    assert (archive / "config.yaml").read_bytes() == original
    call = json.loads(Path(env["EVAL_CALL"]).read_text())
    assert call[0] == "channel_mixer/scripts/eval_bootstrap.py"
    assert call[call.index("--checkpoint") + 1] == str(archive / "model.ckpt")
    assert call[call.index("--seed") + 1] == "42"
    assert call[call.index("--split-file") + 1] == "/reference/splits.json"
    assert call[call.index("--label-map") + 1] == "/reference/labels.json"
    first = call.index("--splits") + 1
    assert call[first : first + 3] == ["val", "test", "--output"]
    repeated = run_local(env)
    assert repeated.returncode != 0
    assert "Output already exists" in repeated.stderr


def test_failed_submission_releases_the_output_for_a_retry(local_eval, tmp_path):
    env, out, _, _ = local_eval
    conda_sh = tmp_path / "conda.sh"
    conda_sh.write_text("conda() { :; }\n")
    env["REPRO_CONDA_SH"] = str(conda_sh)
    result = subprocess.run(
        ["bash", str(ROOT / "reproduce/verify_eval.sh"), "t4", "cm", "bsccm10", "42"],
        env=env, capture_output=True, text=True,
    )
    assert "Unexpected sbatch" in result.stderr
    assert result.returncode != 0
    assert "Submitted" not in result.stdout
    assert not out.exists()


def test_archived_pbmc_checkpoint_is_scored_on_the_test_set_only(local_eval):
    """Its validation split is not archived; a new random one overlaps the training data."""
    env, _, _, _ = local_eval
    python = Path(env["PATH"].split(os.pathsep)[0]) / "python"
    python.write_text(
        python.read_text().replace("REPRO_EVAL_DATASET=bsccm", "REPRO_EVAL_DATASET=pbmc")
    )
    result = run_local(env)
    assert result.returncode == 0, result.stderr
    call = json.loads(Path(env["EVAL_CALL"]).read_text())
    assert call[call.index("--dataset") + 1] == "pbmc"
    first = call.index("--splits") + 1
    assert call[first : first + 2] == ["test", "--output"]


def test_local_dry_run_writes_no_outputs(local_eval):
    env, out, _, _ = local_eval
    result = run_local(env, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "Execution  : local" in result.stdout
    assert not out.parent.exists()
    assert not Path(env["EVAL_CALL"]).exists()


def test_local_chammi_skips_ram_staging_and_runs_probes(local_eval):
    env, out, _, _ = local_eval
    python = Path(env["PATH"].split(os.pathsep)[0]) / "python"
    python.write_text(python.read_text().replace("last_bootstrap", "chammi_1nn"))
    env["REPRO_CHAMMI_DIR"] = "/data/CHAMMI"
    result = run_local(env)
    assert result.returncode == 0, result.stderr
    call = json.loads(Path(env["EVAL_CALL"]).read_text())
    assert call[0] == "channel_mixer/scripts/04b_train_CHAMMI_probes.py"
    assert call[call.index("--combined-embeddings") + 1] == str(out / "CLS_merged/CLS/CLS_X.npy")
    assert not (out / ".hydra").exists()
