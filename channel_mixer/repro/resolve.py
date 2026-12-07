"""Resolve a reproduction cell into the shell variables used by reproduce/lib.sh.

Usage:
    python -m channel_mixer.repro.resolve <table> <method> <variant> --paths <paths config>
                                          [--smoke | --smoke-ddp | --short | --verify-eval]

Prints shell-quoted REPRO_*=value lines. SLURM resources come from the composed
experiment (training.devices / training.num_nodes) and the registry (time). Partition, GPU
type and memory are site settings read by reproduce/lib.sh from the environment.
"""

import argparse
import os
import shlex

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from channel_mixer.repro import registry

# Smoke runs: 1 epoch of 20 batches, no warmup. They still run the full post-training
# prediction passes, which dominate their runtime (~30 min on So2Sat).
SMOKE_OVERRIDES = [
    "training.epochs=1",
    "model.warmup_epochs=0",
    "+training.limit_train_batches=20",
]
SMOKE_TIME = "02:00:00"
# Short pretraining check: the first epochs of seed 42 with the cell's GPUs and full LR/WD
# schedules, to check the early loss curve without a full rerun.
SHORT_EPOCHS = 3
MODES = ("smoke", "smoke_ddp", "short", "verify_eval")
# Datasets that jobs can stage into node-local storage (reproduce/slurm/stage.sh, when
# REPRO_STAGE_DIR is set), because reading them from a shared file system every epoch is
# I/O-bound: CHAMMI's many small files are unpacked from their tar shards
# (reproduce/download_data.sh); So2Sat's 52 GB training.h5, read at random, is copied as is.
SHARDED_DATASETS = ("CHAMMI",)
COPIED_DATASETS = ("So2Sat",)
# The BSCCM paper runs loaded per-task normalization factors from their cache dir (the 3- and 10-class
# files differ); reproduce/slurm/seed_norm_factors.sh puts them into each run's cache.
NORM_FACTORS = {
    v: os.path.join(
        os.path.dirname(__file__),
        "reference",
        "bsccm",
        f"norm_factors_{v.removeprefix('bsccm')}cls.json",
    )
    for v in registry.BSCCM
}


def data_paths(cfg, cell: registry.Cell):
    """Input data the cell needs, so launchers can fail before submitting."""
    if cell.table == "pretrain" and cell.variant == "cells":
        # Pretraining reads the unlabeled BSCCM cells from the raw images, not only the labeled cells.
        bsccm = cfg.data.dataset_paths.bsccm
        others = [p for name, p in cfg.data.dataset_paths.items() if name != "bsccm"]
        return others + [os.path.join(bsccm, "BSCCM_images.zarr")]
    paths = [cfg.data.image_path]
    for key in ("supervised_split_file", "label_map_file"):
        value = OmegaConf.select(cfg, f"data.{key}")
        if value:
            paths.append(value)
    return paths


def stage_source(cfg) -> str:
    """Tar-shard dir or data dir that staging uses for this cell's dataset, or "" if it is always read in place."""
    image_path = (OmegaConf.select(cfg, "data.image_path") or "").rstrip("/")
    name = os.path.basename(image_path)
    if name in SHARDED_DATASETS:
        return image_path + "_shards"
    if name in COPIED_DATASETS:
        return image_path
    return ""


def tokenizer_files(cfg):
    """Pretrained tokenizer checkpoint and config of the cell, if it uses one."""
    files = (
        OmegaConf.select(cfg, f"training.{key}")
        for key in ("pretrained_tokenizer_ckpt", "pretrained_tokenizer_config")
    )
    return [f for f in files if f]


def check_no_whitespace(paths):
    """The launchers pass paths as whitespace-separated lists."""
    bad = [p for p in paths if any(c.isspace() for c in p)]
    if bad:
        raise ValueError(
            f"Paths with whitespace are not supported by the launchers: {bad}"
        )


def resolve(
    table: str,
    method: str,
    variant: str,
    paths: str,
    smoke: str = "",
):
    """REPRO_* variables of one cell; `smoke` is "" (full run) or one of MODES."""
    mode = smoke
    cell = registry.get(table, method, variant)
    if mode == "short" and cell.table != "pretrain":
        raise ValueError(f"--short only applies to pretraining cells, not {cell.key}.")
    runs = registry.runs_of(cell)
    with initialize_config_dir(config_dir=registry.CONF_DIR, version_base=None):
        cfg = compose("config", overrides=[*runs.overrides, f"paths={paths}"])
    root = cfg.paths.repro_root
    extra, seeds, time = [], runs.seeds, runs.time
    gpus, nodes = cfg.training.devices, cfg.training.num_nodes
    if mode:
        root = f"{root}/_{mode}"
    if mode in ("smoke", "smoke_ddp"):
        extra += SMOKE_OVERRIDES
        if table == "dino":
            extra.append("model.warmup_teacher_temp_epochs=0")
        seeds, time = runs.seeds[:1], SMOKE_TIME
    if mode == "short":
        extra.append(f"+training.stop_after_epochs={SHORT_EPOCHS}")
        seeds, time = runs.seeds[:1], SMOKE_TIME
    if mode == "smoke":
        gpus, nodes = 1, 1
        extra += ["training.devices=1", "training.num_nodes=1"]
    script = (
        "01_pretrain_channel_mixer.py"
        if cell.table == "pretrain"
        else "05_train_supervised.py"
    )
    hours = 1.0 if mode in ("smoke", "smoke_ddp") else runs.hours
    if table == "dino":
        script = "02_train_DINO.py"
    if mode == "short":
        hours = runs.hours * SHORT_EPOCHS / cfg.training.epochs
    data = data_paths(cfg, runs)
    if table == "dino":
        data.append(os.path.join(cfg.data.image_path, "BSCCM_images.zarr"))
    stage = stage_source(cfg)
    tokenizer = tokenizer_files(cfg)
    archive_dirs = (
        []
        if cell.table in ("pretrain", "dino")
        else [
            f"{cfg.paths.checkpoints_path}/{registry.archive_dir(cell, s)}"
            for s in cell.seeds
        ]
    )
    check_no_whitespace([*data, stage, *tokenizer, *archive_dirs])
    return {
        "REPRO_KEY": cell.key,
        "REPRO_REUSES": cell.reuses or "",
        "REPRO_OVERRIDES": " ".join(runs.overrides),
        "REPRO_SCRIPT": script,
        "REPRO_PATHS": paths,
        "REPRO_PROJECT_DIR": cfg.paths.project_dir,
        "REPRO_RESULTS_PATH": cfg.paths.results_path,
        "REPRO_BASE_DATA_PATH": cfg.paths.base_data_path,
        "REPRO_CHAMMI_DIR": f"{cfg.paths.base_data_path}/CHAMMI",
        "REPRO_SEEDS": " ".join(map(str, seeds)),
        "REPRO_GPUS": gpus,
        "REPRO_NODES": nodes,
        "REPRO_TIME": time,
        "REPRO_EVALUATION": cell.evaluation,
        "REPRO_CHECKPOINT": cell.checkpoint,
        "REPRO_EVAL_DATASET": cell.eval_dataset,
        # BSCCM's split and label-map files (data_paths order: images, split, labels).
        "REPRO_EVAL_ARGS": (
            f"--split-file {data[1]} --label-map {data[2]}"
            if cell.variant in registry.BSCCM
            else ""
        ),
        "REPRO_CELL_DIR": os.path.dirname(registry.run_dir(root, runs, seeds[0])),
        "REPRO_RUN_DIR_PATTERN": registry.run_dir(root, runs, "{seed}"),
        "REPRO_DATA": " ".join(data),
        "REPRO_TOKENIZER_FILES": " ".join(tokenizer),
        # Staged only when REPRO_STAGE_DIR is set (reproduce/lib.sh).
        "REPRO_STAGE_SRC": stage,
        "REPRO_NORM_FACTORS": NORM_FACTORS.get(cell.variant, ""),
        # Run dirs of the cell's paper runs in the checkpoint archive (reproduce/verify_eval.sh).
        "REPRO_ARCHIVE_DIRS": " ".join(archive_dirs),
        "REPRO_EXTRA": " ".join(extra),
        "REPRO_EST_GPU_H": round(hours * gpus * nodes * len(seeds), 1),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("table")
    parser.add_argument("method")
    parser.add_argument("variant")
    parser.add_argument("--paths", required=True, help="paths config under conf/paths")
    modes = parser.add_mutually_exclusive_group()
    for mode in MODES:
        flag = "--" + mode.replace("_", "-")
        modes.add_argument(flag, action="store_const", const=mode, dest="mode")
    args = parser.parse_args()
    try:
        resolved = resolve(
            args.table,
            args.method,
            args.variant,
            args.paths,
            args.mode or "",
        )
    except (KeyError, ValueError) as e:
        raise SystemExit(e.args[0])
    for key, value in resolved.items():
        print(f"{key}={shlex.quote(str(value))}")


if __name__ == "__main__":
    main()
