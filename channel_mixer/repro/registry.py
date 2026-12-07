"""Registry of the paper cells that the reproduction scripts can rerun.

One entry per (table, method, variant). The registry is the single source of truth
for which Hydra overrides reproduce a cell, how the cell is evaluated and what
SLURM time it needs. Launchers
(reproduce/*.sh via resolve.py), the collector and the config equivalence test
all read it.

Evaluation kinds:
    test            in-training test of the best checkpoint -> supervised_metrics.csv
    chammi_1nn      03_extract_CLS + 04b 1-NN on the merged CHAMMI partition
                    -> chammi_benchmark/knn_l2_full_results.csv
    last_bootstrap  eval_bootstrap.py on last.ckpt -> supervised_metrics_last.csv
    pretrain_loss   best val_total_loss of the autoencoder (best_model_score)
"""

import math
import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

CONF_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "conf")

SEEDS = (42, 43, 44)

DATASETS = ("chammi", "pbmc", "so2sat", "bsccm3", "bsccm10")
BSCCM = ("bsccm3", "bsccm10")


@dataclass(frozen=True)
class Cell:
    # t4 | t2c | pretrain
    table: str
    method: str
    # dataset, or pretraining data (pretrain)
    variant: str
    # Hydra overrides selecting the recipe (experiment=... plus its config-group
    # choices); empty if `reuses` is set
    overrides: Tuple[str, ...]
    evaluation: str
    # best | last
    checkpoint: str
    # training hours per run (measured reruns for Tables 4/2c, original runs otherwise)
    hours: float
    seeds: Tuple[int, ...] = SEEDS
    # key of the cell whose runs this cell reads
    reuses: Optional[str] = None

    @property
    def key(self) -> str:
        return f"{self.table}/{self.method}/{self.variant}"

    @property
    def eval_dataset(self) -> str:
        """eval_bootstrap.py --dataset name."""
        return "bsccm" if self.variant in BSCCM else self.variant

    @property
    def time(self) -> str:
        """SLURM wall time: ~2.5x the training hours, capped at 24 h."""
        hours = min(24, max(2, math.ceil(2.5 * self.hours)))
        return "1-00:00:00" if hours == 24 else f"{hours:02d}:00:00"


# Training hours per run of the reproduction reruns (slowest of 3 seeds, A100 GPUs, rounded up).
# CM So2Sat was measured without staging the data to node-local storage.
_HOURS = {
    ("standard", "chammi"): 3.6,
    ("standard", "pbmc"): 2.1,
    ("standard", "so2sat"): 2.9,
    ("standard", "bsccm3"): 1.0,
    ("standard", "bsccm10"): 1.2,
    ("rolledout", "chammi"): 4.7,
    ("rolledout", "pbmc"): 4.3,
    ("rolledout", "so2sat"): 7.6,
    ("rolledout", "bsccm3"): 2.1,
    ("rolledout", "bsccm10"): 2.2,
    ("cm", "chammi"): 4.1,
    ("cm", "pbmc"): 3.1,
    ("cm", "so2sat"): 8.8,
    ("cm", "bsccm3"): 1.1,
    ("cm", "bsccm10"): 1.2,
    ("frozen", "chammi"): 4.1,
    ("frozen", "pbmc"): 3.0,
    ("frozen", "so2sat"): 2.8,
    ("frozen", "bsccm3"): 1.1,
    ("frozen", "bsccm10"): 1.2,
    ("scratch", "chammi"): 4.2,
    ("scratch", "pbmc"): 4.0,
    ("scratch", "so2sat"): 3.8,
    ("scratch", "bsccm3"): 1.2,
    ("scratch", "bsccm10"): 1.2,
}


def _main(method: str, dataset: str) -> Tuple[str, ...]:
    """Overrides of a Table 4 / Table 2c cell (conf/experiment/repro/main.yaml)."""
    return (
        "experiment=repro/main",
        f"repro/method={method}",
        f"repro/dataset={dataset}",
    )


def _cm_evaluation(dataset: str) -> Tuple[str, str]:
    """(evaluation, checkpoint) of the pretrained/from-scratch CM runs."""
    if dataset == "chammi":
        return "chammi_1nn", "last"
    if dataset in BSCCM:
        return "last_bootstrap", "last"
    return "test", "best"


def _build() -> Dict[str, Cell]:
    cells = []

    # Table 4 (Table 5 is the OOD part of the Table 4 CHAMMI runs).
    for method in ("standard", "rolledout"):
        for ds in DATASETS:
            evaluation = "chammi_1nn" if ds == "chammi" else "test"
            cells.append(
                Cell(
                    "t4",
                    method,
                    ds,
                    _main(method, ds),
                    evaluation,
                    "best",
                    _HOURS[(method, ds)],
                )
            )
    for ds in DATASETS:
        cells.append(
            Cell(
                "t4",
                "cm",
                ds,
                _main("cm", ds),
                *_cm_evaluation(ds),
                _HOURS[("cm", ds)],
            )
        )

    # Table 2c: training modes. "trainable" is the Table 4 CM run.
    for ds in DATASETS:
        cells.append(
            Cell(
                "t2c",
                "frozen",
                ds,
                _main("frozen", ds),
                *_cm_evaluation(ds),
                _HOURS[("frozen", ds)],
            )
        )
        cells.append(
            Cell(
                "t2c",
                "scratch",
                ds,
                _main("scratch", ds),
                *_cm_evaluation(ds),
                _HOURS[("scratch", ds)],
            )
        )
        cells.append(
            Cell(
                "t2c",
                "trainable",
                ds,
                (),
                *_cm_evaluation(ds),
                _HOURS[("cm", ds)],
                reuses=f"t4/cm/{ds}",
            )
        )

    # ChannelMixer e3d1 autoencoder pretraining: the tokenizers of the Table 4 / 2c CM cells.
    cells.append(
        Cell(
            "pretrain",
            "e3d1",
            "cells",
            ("experiment=repro/pretrain/e3d1",),
            "pretrain_loss",
            "best",
            24.0,
            seeds=(42,),
        )
    )
    cells.append(
        Cell(
            "pretrain",
            "e3d1",
            "so2sat",
            ("experiment=repro/pretrain/so2sat_e3d1",),
            "pretrain_loss",
            "best",
            1.5,
            seeds=(42,),
        )
    )
    return {c.key: c for c in cells}


CELLS: Dict[str, Cell] = _build()

# Single-seed SSL rows report held-out bootstrap uncertainty, separately from
# the supervised/pretraining archive of per-seed reference values.
DINO_CELLS = {
    method: Cell(
        "dino", method, "bsccm", overrides, "dino_probe", "last", 23,
        seeds=(42,),
    )
    for method, overrides in {
        "standard": ("experiment=repro/dino",),
        "cm": ("experiment=repro/dino_cm",),
        "rolledout": ("experiment=repro/dino", "model.tokenizer_type=rolled_out", "data.batch_size=32"),
    }.items()
}


def run_dir(repro_root: str, cell: Cell, seed: int) -> str:
    """Rerun output dir; train.sbatch passes it to the run as paths.output_path."""
    return f"{repro_root}/{cell.table}/{cell.method}_{cell.variant}/seed{seed}"


def archive_dir(cell: Cell, seed: int) -> str:
    """Archive dir of a supervised run, relative to paths.checkpoints_path."""
    runs = runs_of(cell)
    return f"supervised/{runs.table}_{runs.method}_{runs.variant}_seed{seed}"


def get(table: str, method: str, variant: str) -> Cell:
    """Look up a cell, failing with the valid choices for the table."""
    key = f"{table}/{method}/{variant}"
    if table == "dino":
        if variant == "bsccm" and method in DINO_CELLS:
            return DINO_CELLS[method]
        raise KeyError(f"Unknown DINO cell {key!r}. Choose standard, cm or rolledout on bsccm.")
    if key not in CELLS:
        choices = sorted(k.split("/", 1)[1] for k in CELLS if k.startswith(f"{table}/"))
        raise KeyError(
            f"Unknown cell {key!r}. Valid '<method>/<variant>' for {table}: {choices}"
        )
    return CELLS[key]


def runs_of(cell: Cell) -> Cell:
    """The cell whose runs hold this cell's results (itself unless it reuses another)."""
    return CELLS[cell.reuses] if cell.reuses else cell
