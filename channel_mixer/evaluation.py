"""Prediction and bootstrap metrics for trained supervised models.

Used by channel_mixer/scripts/05_train_supervised.py after training and by
channel_mixer/scripts/eval_bootstrap.py for existing checkpoints.
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef

from channel_mixer.models import losses


def bootstrap_metrics(y_true, y_pred, n_bootstrap=1000, random_state=42):
    """Compute metrics with bootstrap mean and std."""
    rng = np.random.RandomState(random_state)
    n_samples = len(y_true)

    metrics_fns = {
        "balanced_accuracy": balanced_accuracy_score,
        "f1_macro": lambda yt, yp: f1_score(yt, yp, average="macro"),
        "mcc": matthews_corrcoef,
        "top1_accuracy": lambda yt, yp: (yt == yp).mean(),
    }

    results = {}
    for metric_name, metric_fn in metrics_fns.items():
        point = metric_fn(y_true, y_pred)
        scores = []
        for _ in range(n_bootstrap):
            idx = rng.randint(0, n_samples, size=n_samples)
            # A resample with a single true class has no defined class-balanced metric.
            if len(np.unique(y_true[idx])) < 2:
                continue
            scores.append(metric_fn(y_true[idx], y_pred[idx]))
        scores = np.array(scores)
        results[metric_name] = {
            "value": point,
            "mean": scores.mean(),
            "std": scores.std(),
        }
    return results


def collect_predictions(model, dataloader, device):
    """Collect all predictions and labels from a dataloader."""

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            images = batch["images"].to(device).to(next(model.parameters()).dtype)
            labels = batch["label"].to(device)
            n_channels = batch.get("n_channels", None)
            channel_offset = batch.get("channel_offset", None)

            # Move auxiliary tensors to device if present
            if n_channels is not None:
                n_channels = n_channels.to(device)
            if channel_offset is not None:
                channel_offset = channel_offset.to(device)

            if model.use_proxies:
                # Get embeddings and compute predictions from distances to proxies
                embeddings = model(
                    images, n_real_channels=n_channels, channel_offset=channel_offset
                )
                proxies_emb = model.scale * F.normalize(model.proxies, p=2, dim=-1)
                img_emb = model.scale * F.normalize(embeddings, p=2, dim=-1)
                distances = losses.pairwise_distance(
                    proxies=proxies_emb, x=img_emb, squared=True
                )
                preds = torch.argmin(distances, dim=1)  # Closest proxy
            else:
                # Standard classification
                logits = model(
                    images, n_real_channels=n_channels, channel_offset=channel_offset
                )
                preds = torch.argmax(logits, dim=1)

            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    return np.concatenate(all_labels), np.concatenate(all_preds)
