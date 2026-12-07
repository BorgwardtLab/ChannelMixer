"""
eval_bootstrap.py — Standalone bootstrap evaluation on trained checkpoints.

Loads a trained SupervisedViT checkpoint, creates the appropriate datamodule,
and computes bootstrapped metrics on specified splits.

Usage:
    python eval_bootstrap.py \
        --checkpoint /path/to/last.ckpt \
        --config-dir /path/to/run/.hydra \
        --dataset bsccm \
        --splits val test \
        --output /path/to/metrics.csv
"""

import argparse
import os
from types import SimpleNamespace

import pandas as pd
import torch
from lightning import seed_everything
from omegaconf import OmegaConf

from channel_mixer.datasets import CellDatamodule
from channel_mixer.evaluation import bootstrap_metrics, collect_predictions
from channel_mixer.models import SupervisedViT
from channel_mixer.config_utils import flatten_config

# Same global settings as 05_train_supervised.py, which produced the checkpoints.
# PyTorch 2.6+ requires explicit allowlisting of types for checkpoint loading
torch.serialization.add_safe_globals([SimpleNamespace])
torch.set_float32_matmul_precision("medium")


def main():
    parser = argparse.ArgumentParser(
        description="Bootstrap evaluation on trained checkpoint"
    )
    parser.add_argument(
        "--checkpoint", required=True, help="Path to checkpoint (.ckpt)"
    )
    parser.add_argument("--config-dir", required=True, help="Path to .hydra config dir")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["bsccm", "pbmc", "so2sat"],
        help="Dataset of the checkpoint (CHAMMI is evaluated with 03_extract_CLS.py "
        "and 04b_train_CHAMMI_probes.py instead)",
    )
    parser.add_argument(
        "--split-file", default=None, help="External split file (BSCCM)"
    )
    parser.add_argument("--label-map", default=None, help="External label map (BSCCM)")
    parser.add_argument("--cache-path", default=None, help="Cache path for datamodule")
    parser.add_argument(
        "--splits", nargs="+", default=["val", "test"], help="Splits to evaluate"
    )
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducible splits"
    )
    args = parser.parse_args()

    # Seed for reproducible splits
    seed_everything(args.seed, workers=True)
    print(f"Eval seed: {args.seed}")

    # Load config
    cfg = OmegaConf.load(os.path.join(args.config_dir, "config.yaml"))
    config = flatten_config(cfg)

    # Create datamodule
    # Inject split_file/label_map into config so CellDatamodule passes them
    # to BsccmDataset (it reads these from self.config, not from kwargs)
    if args.split_file:
        config.supervised_split_file = args.split_file
    if args.label_map:
        config.label_map_file = args.label_map

    # For supervised eval, labels must be on (the saved config may have False from the
    # data defaults; the training script switches them on in the same way). BSCCM
    # selects its label set by name (data.include_labels); True is its ten classes.
    include_labels = getattr(config, "include_labels", None) or True

    dm_kwargs = dict(
        image_path=config.image_path,
        config=config,
        pretrain=False,
        augmentation_mode=getattr(config, "augmentation_mode", "full"),
        batch_size=args.batch_size,
        num_workers=12,
        include_labels=include_labels,
        verbose=True,
    )
    if args.cache_path:
        dm_kwargs["cache_path"] = args.cache_path

    datamodule = CellDatamodule(**dm_kwargs)

    # Log dataset sizes
    for split in ["train_dataset", "val_dataset", "test_dataset"]:
        ds = getattr(datamodule, split, None)
        n = len(ds) if ds is not None and hasattr(ds, "__len__") else 0
        print(f"  {split}: {n} samples")

    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = getattr(config, "num_classes", 10)
    use_proxies = getattr(config, "use_proxies", False)

    model = SupervisedViT.load_from_checkpoint(
        args.checkpoint,
        weights_only=False,  # hyper_parameters hold a SimpleNamespace config (torch>=2.6)
        datamodule=datamodule,
        config=config,
        num_classes=num_classes,
        use_proxies=use_proxies,
    )
    model = model.to(device)

    # Bootstrap evaluation on the requested datamodule splits.
    rows = []
    eval_targets = []
    for split in args.splits:
        ds = getattr(datamodule, f"{split}_dataset", None)
        if ds is None or not hasattr(ds, "__len__") or len(ds) == 0:
            print(f"Skipping {split} (empty)")
            continue
        eval_targets.append((split, getattr(datamodule, f"{split}_dataloader")()))

    for split, dataloader in eval_targets:
        print(f"Processing {split}...")
        y_true, y_pred = collect_predictions(model, dataloader, device)
        results = bootstrap_metrics(y_true, y_pred, n_bootstrap=args.n_bootstrap)
        for name, vals in results.items():
            rows.append(
                {
                    "split": split,
                    "metric": name,
                    "value": vals["value"],
                    "mean": vals["mean"],
                    "std": vals["std"],
                    "formatted": f"{vals['mean']:.4f} +/- {vals['std']:.4f}",
                }
            )

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(args.output, index=False)

    print(f"\n{'='*60}")
    print(f"Bootstrap Results ({os.path.basename(args.checkpoint)})")
    print(f"{'='*60}")
    for split in metrics_df["split"].unique():
        sdf = metrics_df[metrics_df["split"] == split]
        if len(sdf) > 0:
            print(f"\n{str(split).upper()}:")
            for _, r in sdf.iterrows():
                print(f"  {r['metric']}: {r['formatted']}")
    print(f"{'='*60}")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
