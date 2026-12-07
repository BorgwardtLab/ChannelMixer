"""Collect reproduction results for one paper table and compare them with the paper.

Usage:
    python -m channel_mixer.repro.collect <t4|t5|t2c|pretrain|dino> [--paths <paths config>]
    python -m channel_mixer.repro.collect <table> --root <repro_root>/_verify_eval

Prints a markdown table (paper, original runs, rerun, verdict) and writes the same
rows as CSV to <root>/reports/<table>.csv. All values are F1-macro in percent,
except the pretraining reconstruction loss. The dino table (paper Table 3) lists the held-out linear-probe
F1 with its bootstrap standard deviation.
"""

import argparse
import math
import os
import re
import statistics
from typing import Dict, List, Optional

import pandas as pd
import torch
from omegaconf import OmegaConf

from channel_mixer.repro import registry

REFERENCE_DIR = os.path.join(os.path.dirname(__file__), "reference")

_CHAMMI_SOURCE = {"Allen": "WTC", "HPA": "HPA", "CP": "CP"}
_TASK = {"Task_one": "T1", "Task_two": "T2", "Task_three": "T3", "Task_four": "T4"}
T4_CHAMMI = ["WTC_T1", "HPA_T1", "CP_T1"]
T5_CHAMMI = ["mean_OOD", "WTC_T2", "HPA_T2", "HPA_T3", "CP_T2", "CP_T3", "CP_T4"]
# Result file of each evaluation kind, relative to a run dir.
RESULT_FILES = {
    "chammi_1nn": "chammi_benchmark/knn_l2_full_results.csv",
    "test": "supervised_metrics.csv",
    "last_bootstrap": "supervised_metrics_last.csv",
    "pretrain_loss": "checkpoints/best_model.ckpt",
}


def table_cells(table: str) -> List[registry.Cell]:
    """Cells shown in a table; Table 5 is the OOD view of the Table 4 CHAMMI cells."""
    if table == "t5":
        return [
            c
            for c in registry.CELLS.values()
            if c.table == "t4" and c.variant == "chammi"
        ]
    return [c for c in registry.CELLS.values() if c.table == table]


def table_metrics(table: str, cell: registry.Cell) -> List[str]:
    if table == "t5":
        return T5_CHAMMI
    if cell.evaluation == "chammi_1nn":
        return T4_CHAMMI if table == "t4" else ["IID", "mean_OOD"]
    return ["rec_loss"] if table == "pretrain" else ["f1"]


def _chammi_metrics(path: str) -> Dict[str, float]:
    df = pd.read_csv(path)
    m = {
        f"{_CHAMMI_SOURCE[r.dataset]}_{_TASK[r.task]}": 100 * r.f1_score_macro
        for r in df.itertuples()
    }
    m["IID"] = statistics.mean(m[k] for k in T4_CHAMMI)
    # Mean OOD = mean over sources of each source's mean OOD score (paper Table 5).
    m["mean_OOD"] = statistics.mean(
        [
            m["WTC_T2"],
            statistics.mean([m["HPA_T2"], m["HPA_T3"]]),
            statistics.mean([m["CP_T2"], m["CP_T3"], m["CP_T4"]]),
        ]
    )
    return m


def _split_f1(path: str, split: str) -> float:
    df = pd.read_csv(path)
    row = df[(df.split == split) & (df.metric == "f1_macro")]
    return 100 * float(row.value.iloc[0])


def _best_model_score(path: str) -> float:
    ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    scores = [
        float(state["best_model_score"])
        for name, state in ckpt["callbacks"].items()
        if name.startswith("ModelCheckpoint")
        and state.get("best_model_score") is not None
    ]
    if len(scores) != 1:
        raise ValueError(
            f"Expected one ModelCheckpoint best_model_score in {path}, found {len(scores)}"
        )
    return scores[0]


def run_metrics(cell: registry.Cell, run: str) -> Optional[Dict[str, float]]:
    """Metrics of one run directory, or None while the run has no result file yet."""
    path = os.path.join(run, RESULT_FILES[cell.evaluation])
    if not os.path.exists(path):
        return None
    if cell.evaluation == "chammi_1nn":
        return _chammi_metrics(path)
    if cell.evaluation in ("test", "last_bootstrap"):
        return {"f1": _split_f1(path, "test")}
    return {"rec_loss": _best_model_score(path)}


def split_counts(run: str) -> Optional[str]:
    """train/val/test sizes from the run's DATASET SPLIT SUMMARY (reruns only)."""
    log = os.path.join(run, "train.log")
    if not os.path.exists(log):
        return None
    counts = {}
    # Progress bars can leave split multi-byte characters in the log.
    with open(log, errors="replace") as f:
        for line in f:  # printed early by every rank; the log can be large
            match = re.search(r"(train|val|test)_dataset\s*:\s*(\d+) samples", line)
            if match:
                counts.setdefault(match.group(1), match.group(2))
            if len(counts) == 3:
                return "/".join(counts[k] for k in ("train", "val", "test"))
    return None


def checkpoint_epoch(cell: registry.Cell, run: str) -> Optional[int]:
    """Epoch of the checkpoint the cell's metric comes from."""
    name = "last.ckpt" if cell.checkpoint == "last" else "best_model.ckpt"
    path = os.path.join(run, "checkpoints", name)
    if not os.path.exists(path):
        return None
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)["epoch"]


def mean_std(values: List[float]):
    """Mean and unbiased std (n-1), as used for the paper tables."""
    if not values:
        return None, None
    return statistics.mean(values), (
        statistics.stdev(values) if len(values) > 1 else None
    )


def verdict(paper_mean, paper_std, values: List[float], n_seeds: int) -> str:
    """Reproduced when |rerun mean - paper mean| <= max(paper std, rerun std)."""
    if len(values) < n_seeds:
        return f"incomplete ({len(values)}/{n_seeds} seeds)"
    if n_seeds == 1 or paper_mean is None or math.isnan(paper_mean):
        return "-"
    mean, std = mean_std(values)
    tolerance = max(s for s in (paper_std, std) if s is not None and not math.isnan(s))
    return "reproduced" if abs(mean - paper_mean) <= tolerance else "not reproduced"


def _fmt(mean, std, digits: int = 2) -> str:
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "-"
    if std is None or (isinstance(std, float) and math.isnan(std)):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f}±{std:.{digits}f}"


def collect(table: str, root: str, run_dirs=None) -> pd.DataFrame:
    """Rows of (cell, metric) with paper, original and rerun values plus a verdict.

    run_dirs(cell) gives the {seed: run dir} to read; by default the rerun dirs under root.
    """
    if table == "dino":
        rows = []
        for method, cell in registry.DINO_CELLS.items():
            run = registry.run_dir(root, cell, cell.seeds[0])
            row = {"Tokenizer": method}
            for task in ("three_classes", "ten_classes"):
                path = os.path.join(run, "offline_probes", "last", task, "probe_results_holdout.csv")
                row[task] = "pending"
                if os.path.isfile(path):
                    probe = pd.read_csv(path).iloc[0]
                    row[task] = _fmt(100 * probe.f1_macro_mean, 100 * probe.f1_macro_std)
            rows.append(row)
        return pd.DataFrame(rows)
    paper = pd.read_csv(os.path.join(REFERENCE_DIR, "paper_values.csv"))
    original = pd.read_csv(os.path.join(REFERENCE_DIR, "original_per_seed.csv"))
    rows = []
    for cell in table_cells(table):
        runs_cell = registry.runs_of(cell)
        if run_dirs is None:
            runs = {s: registry.run_dir(root, runs_cell, s) for s in cell.seeds}
        else:
            runs = run_dirs(cell)
        per_seed = {s: run_metrics(cell, r) for s, r in runs.items()}
        counts = sorted({split_counts(r) for r in runs.values()} - {None})
        epochs = [checkpoint_epoch(cell, r) for r in runs.values()]
        for metric in table_metrics(table, cell):
            values = [m[metric] for m in per_seed.values() if m is not None]
            key = f"{table}/{cell.method}/{cell.variant}"
            p = paper[(paper.cell == key) & (paper.metric == metric)]
            p_mean = float(p["mean"].iloc[0]) if len(p) else None
            p_std = (
                float(p["std"].iloc[0])
                if len(p) and not pd.isna(p["std"].iloc[0])
                else None
            )
            o = original[
                (original.cell == cell.key) & (original.metric == metric)
            ].value.tolist()
            mean, std = mean_std(values)
            digits = 4 if metric == "rec_loss" else 2
            rows.append(
                {
                    "cell": key,
                    "metric": metric,
                    "paper": _fmt(p_mean, p_std, digits),
                    "original": _fmt(*mean_std(o), digits),
                    "rerun": _fmt(mean, std, digits),
                    "delta": "-"
                    if mean is None or p_mean is None
                    else f"{mean - p_mean:+.{digits}f}",
                    "verdict": verdict(p_mean, p_std, values, len(cell.seeds)),
                    "train/val/test": ",".join(counts) or "-",
                    "ckpt_epochs": ",".join(
                        "-" if e is None else str(e) for e in epochs
                    ),
                }
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("table", choices=["t4", "t5", "t2c", "pretrain", "dino"])
    parser.add_argument(
        "--paths",
        default=os.environ.get("REPRO_PATHS"),
        required="REPRO_PATHS" not in os.environ,
        help="paths config under conf/paths (default: $REPRO_PATHS)",
    )
    parser.add_argument(
        "--root",
        help="rerun root (default: paths.repro_root), e.g. <repro_root>/_verify_eval",
    )
    args = parser.parse_args()

    paths = OmegaConf.load(
        os.path.join(registry.CONF_DIR, "paths", f"{args.paths}.yaml")
    )
    root = args.root or paths.repro_root
    df = collect(args.table, root)
    print(df.to_markdown(index=False))
    out = os.path.join(root, "reports", f"{args.table}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
