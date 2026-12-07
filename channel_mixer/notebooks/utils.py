"""Analysis and plotting helpers for the paper notebooks."""

import json
import os
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import combinations
from math import prod
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from matplotlib.cm import hot as hot_cmap
from matplotlib.patches import Rectangle
from omegaconf import OmegaConf
from scipy.ndimage import zoom
from sklearn.metrics import f1_score
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from channel_mixer.models import ChannelMixingAutoEncoder, model_utils
from channel_mixer.models import vision_transformer as vits
from channel_mixer.models.baselines import channelvit_small
from channel_mixer.models.model_utils import extract_model_config_from_checkpoint
from channel_mixer.models.SupervisedViT import SupervisedViT

# Efficiency comparison


class StandardBenchmarkViT(nn.Module):
    """Standard ViT benchmark without dataset-specific empty-patch preprocessing."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x, exclude_empty_patches=False)


def create_standard_vit(
    in_chans: int, num_classes: int, *, img_size, patch_size
) -> nn.Module:
    """Create a Standard ViT-Small with tokenizer-only benchmark preprocessing."""
    model = vits.vit_small(
        patch_size=patch_size,
        in_chans=in_chans,
        img_size=[img_size],  # Must be a list for VisionTransformer
        tokenizer_type="standard",
    )
    model.head = nn.Linear(model.embed_dim, num_classes)
    return StandardBenchmarkViT(model).half()


def create_channel_mixer_vit(
    in_chans: int, num_classes: int, *, img_size, patch_size
) -> nn.Module:
    """Create a ViT-Small with Channel Mixer tokenizer.

    Uses the default Channel Mixer configuration:
    - channel_embed_mode: learned
    - channel_embed_scale: 0.02
    - tokenizer_depth: 3
    - mlp_ratio: 4
    - shared_patch_embed: True
    - use_ada_norm: True

    Note: channel_dropout is set to 0.0 for FLOPs computation (doesn't affect FLOPs).
    """
    tokenizer_kwargs = {
        "channel_embed_mode": "learned",
        "channel_embed_scale": 0.02,
        "tokenizer_depth": 3,
        "mlp_ratio": 4,
        "channel_dropout": 0.0,  # Disable for FLOPs computation
        "shared_patch_embed": True,
        "use_ada_norm": True,
    }
    model = vits.vit_small(
        patch_size=patch_size,
        in_chans=in_chans,
        img_size=[img_size],  # Must be a list for VisionTransformer
        tokenizer_type="channel_mixer",
        tokenizer_kwargs=tokenizer_kwargs,
    )
    model.head = nn.Linear(model.embed_dim, num_classes)
    return model.half()


def create_channelvit(
    in_chans: int, num_classes: int, *, img_size, patch_size
) -> nn.Module:
    """Create ChannelViT-Small."""
    return channelvit_small(
        patch_size=patch_size,
        in_chans=in_chans,
        img_size=img_size,
        num_classes=num_classes,
    ).half()


def sdpa_flop_jit(inputs, outputs):
    """Count the QK^T and attention-times-V matrix multiplications in SDPA."""
    query_shape = inputs[0].type().sizes()
    key_shape = inputs[1].type().sizes()
    value_shape = inputs[2].type().sizes()
    if query_shape is None or key_shape is None or value_shape is None:
        return 0

    batch_heads = prod(query_shape[:-2])
    query_tokens = query_shape[-2]
    key_tokens = key_shape[-2]
    query_head_dim = query_shape[-1]
    value_head_dim = value_shape[-1]
    return batch_heads * query_tokens * key_tokens * (query_head_dim + value_head_dim)


def warmup_flash_forward_backward(model, input_tensor, runs):
    model.train()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for _ in range(runs):
            model.zero_grad(set_to_none=True)
            output = model(input_tensor)
            output.float().square().mean().backward()
        model.zero_grad(set_to_none=True)
        del output
        torch.cuda.synchronize()


def benchmark_flash_forward_backward_once(model, input_tensor):
    """Measure one forward-plus-backward iteration and peak allocated VRAM."""
    if input_tensor.device.type != "cuda":
        raise RuntimeError("Forward-plus-backward benchmarking requires CUDA.")
    model.train()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        start.record()
        output = model(input_tensor)
        output.float().square().mean().backward()
        end.record()
    end.synchronize()
    result = {
        "runtime_ms": start.elapsed_time(end) / input_tensor.shape[0],
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
    }
    del output
    model.zero_grad(set_to_none=True)
    return result


@dataclass(frozen=True)
class AllenTask:
    max_channels: int
    n_real_channels: int
    channel_offset: int
    class_offset: int
    num_classes: int
    patch_size: int


# Allen


def load_allen_classifier(
    checkpoint_path,
    n_channels,
    num_channel_embeds=None,
    *,
    img_size,
    num_classes_global,
):
    datamodule = SimpleNamespace(
        train_dataset=[{"images": torch.zeros(n_channels, img_size, img_size)}],
        num_channel_embeds=num_channel_embeds,
    )
    return load_classifier(
        checkpoint_path, datamodule, img_size=img_size, num_classes=num_classes_global
    )


def pad_to_model_channels(img: torch.Tensor, *, allen) -> torch.Tensor:
    """Pad a (B, C, H, W) image from C=3 to MAX_CHANNELS=5 with zeros."""
    B, C, H, W = img.shape
    if C >= allen.max_channels:
        return img
    pad = torch.zeros(
        B, allen.max_channels - C, H, W, device=img.device, dtype=img.dtype
    )
    return torch.cat([img, pad], dim=1)


def get_allen_logits(model, x, *, allen):
    """Compute logits restricted to Allen classes (indices 4-9).

    Handles both proxy-based and classification-head models.
    Returns tensor of shape (B, NUM_CLASSES) — Allen classes only.
    """
    x_padded = pad_to_model_channels(x, allen=allen)
    n_ch = torch.tensor([allen.n_real_channels], device=x.device).expand(
        x_padded.shape[0]
    )
    ch_off = torch.tensor([allen.channel_offset], device=x.device).expand(
        x_padded.shape[0]
    )
    output = model(x_padded, n_real_channels=n_ch, channel_offset=ch_off)

    if model.use_proxies:
        # Convert proxy embeddings → cosine similarity logits
        emb_norm = model.scale * F.normalize(output, p=2, dim=-1)
        proxy_norm = model.scale * F.normalize(model.proxies, p=2, dim=-1)
        logits_all = emb_norm @ proxy_norm.T  # (B, 14)
    else:
        logits_all = output  # (B, 14)

    # Restrict to Allen class indices
    return logits_all[:, allen.class_offset : allen.class_offset + allen.num_classes]


def get_sample_image_t2(idx, *, allen, dataset):
    sample = dataset[idx]
    images = sample["images"]
    if isinstance(images, list):
        images = images[0]
    return pad_to_model_channels(images.unsqueeze(0).float(), allen=allen)


def predict_all_t2(model, samples_by_class, class_names, *, allen, dataset, device):
    model.eval()
    y_true, y_pred = [], []
    for class_idx, class_name in enumerate(class_names):
        for idx in samples_by_class[class_idx]:
            img = get_sample_image_t2(idx, allen=allen, dataset=dataset).to(device)
            with torch.no_grad():
                logits = get_allen_logits(model, img, allen=allen)
            y_true.append(class_idx)
            y_pred.append(logits.argmax(dim=1).item())
    return np.array(y_true), np.array(y_pred)


def plot_confusion(ax, cm_pct, cm_raw, title, f1, *, class_names):
    ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            pct = cm_pct[i, j]
            count = cm_raw[i, j]
            color = "white" if pct > 50 else "black"
            ax.text(
                j,
                i,
                f"{pct:.1f}%\n({count})",
                ha="center",
                va="center",
                fontsize=8,
                color=color,
            )
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, fontsize=9, rotation=45, ha="right")
    ax.set_yticklabels(class_names, fontsize=10)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True", fontsize=11)
    ax.set_title(f"{title} (F1={f1:.3f})", fontsize=13, fontweight="bold")
    ax.add_patch(Rectangle((-0.5, 0.5), 1, 1, fill=False, edgecolor="red", linewidth=2))


def compute_saliency_batch_t2(
    model, samples_by_class, class_names, n_per_class, *, allen, dataset, device
):
    model.eval()
    results = {}
    for class_idx, class_name in enumerate(class_names):
        indices = samples_by_class[class_idx][:n_per_class]
        importances = []
        for idx in indices:
            img = get_sample_image_t2(idx, allen=allen, dataset=dataset).to(device)
            x = img.requires_grad_(True)
            logits = get_allen_logits(model, x, allen=allen)
            pred_class = logits.argmax(dim=1).item()
            model.zero_grad()
            logits[0, pred_class].backward()
            sal = (x.grad * x).abs()[0].detach().cpu().numpy()
            sal = sal[: allen.n_real_channels]
            ch_imp = sal.mean(axis=(1, 2))
            total = ch_imp.sum()
            if total > 0:
                ch_imp = ch_imp / total
            importances.append(ch_imp)
        results[class_name] = np.array(importances)
    return results


def _norm01(arr):
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / (hi - lo + 1e-8)


def _saliency_for_img(model, img_tensor, class_idx=None, *, allen):
    x = img_tensor.clone().detach().requires_grad_(True)
    logits = get_allen_logits(model, x, allen=allen)
    target = class_idx if class_idx is not None else logits.argmax(1).item()
    model.zero_grad()
    logits[0, target].backward()
    sal = (x.grad * x).abs()[0, : allen.n_real_channels].detach().cpu().numpy()
    C, H, W = sal.shape
    H_p, W_p = H // allen.patch_size, W // allen.patch_size
    sal = sal[:, : H_p * allen.patch_size, : W_p * allen.patch_size]
    sal = sal.reshape(C, H_p, allen.patch_size, W_p, allen.patch_size).mean(axis=(2, 4))
    return sal  # (C, H_p, W_p)


def _upsample_sal(sal, H, W):
    zf = (H / sal.shape[1], W / sal.shape[2])
    return np.stack([zoom(sal[c], zf, order=1) for c in range(sal.shape[0])])


def _overlay(img_ch, sal_ch, sal_alpha=0.55):
    bg = plt.cm.gray(_norm01(img_ch))[:, :, :3]
    fg = hot_cmap(_norm01(sal_ch))[:, :, :3]
    return bg * (1 - sal_alpha) + fg * sal_alpha


def _plot_enhanced_m1m2(
    hit_ds_indices_arg,
    hit_std_preds_arg,
    imgs_arg,
    sal_cm_arg,
    sal_std_arg,
    title_prefix="",
    *,
    allen,
    channel_names,
    class_names,
):
    n_rows = len(imgs_arg)
    n_ch = allen.n_real_channels

    spacer_w = 0.25
    raw_cols = [0, 1, 2]
    std_cols = [4, 5, 6]
    cm_cols = [8, 9, 10]
    n_grid = 11

    wr = [1.0] * 3 + [spacer_w] + [1.0] * 3 + [spacer_w] + [1.0] * 3

    fig = plt.figure(figsize=(n_grid * 1.9, n_rows * 2.4 + 1.8))
    gs = fig.add_gridspec(n_rows, n_grid, width_ratios=wr, wspace=0.04, hspace=0.18)
    axes = np.array(
        [[fig.add_subplot(gs[r, c]) for c in range(n_grid)] for r in range(n_rows)]
    )

    for r in range(n_rows):
        axes[r, 3].set_visible(False)
        axes[r, 7].set_visible(False)

    for row, (ds_idx, std_pred, img, sal_cm, sal_std) in enumerate(
        zip(hit_ds_indices_arg, hit_std_preds_arg, imgs_arg, sal_cm_arg, sal_std_arg)
    ):
        img_np = img[0, :n_ch].cpu().numpy()
        H, W = img_np.shape[1], img_np.shape[2]
        sal_cm_up = _upsample_sal(sal_cm, H, W)
        sal_std_up = _upsample_sal(sal_std, H, W)

        for i, c in enumerate(range(n_ch)):
            axes[row, raw_cols[i]].imshow(_norm01(img_np[c]), cmap="viridis")
        for i, c in enumerate(range(n_ch)):
            axes[row, std_cols[i]].imshow(_overlay(img_np[c], sal_std_up[c]))
        for i, c in enumerate(range(n_ch)):
            axes[row, cm_cols[i]].imshow(_overlay(img_np[c], sal_cm_up[c]))

        axes[row, 0].set_ylabel(
            f"#{row+1}  Std→{class_names[std_pred]}",
            fontsize=8,
            fontweight="bold",
            rotation=0,
            ha="right",
            va="center",
            labelpad=4,
        )

    ch_names = channel_names
    for i, col in enumerate(raw_cols):
        axes[0, col].set_title(ch_names[i], fontsize=9, fontweight="bold", pad=4)
    for i, col in enumerate(std_cols):
        axes[0, col].set_title(ch_names[i], fontsize=9, fontweight="bold", pad=4)
    for i, col in enumerate(cm_cols):
        axes[0, col].set_title(ch_names[i], fontsize=9, fontweight="bold", pad=4)

    axes[0, raw_cols[1]].annotate(
        "Raw Channels",
        xy=(0.5, 1.0),
        xycoords="axes fraction",
        xytext=(0, 28),
        textcoords="offset points",
        fontsize=11,
        fontweight="bold",
        color="black",
        ha="center",
        va="bottom",
        annotation_clip=False,
    )
    axes[0, std_cols[1]].annotate(
        "Standard  (wrong prediction)",
        xy=(0.5, 1.0),
        xycoords="axes fraction",
        xytext=(0, 28),
        textcoords="offset points",
        fontsize=11,
        fontweight="bold",
        color="#cc0000",
        ha="center",
        va="bottom",
        annotation_clip=False,
    )
    axes[0, cm_cols[1]].annotate(
        "ChannelMixer  (correct: M1M2)",
        xy=(0.5, 1.0),
        xycoords="axes fraction",
        xytext=(0, 28),
        textcoords="offset points",
        fontsize=11,
        fontweight="bold",
        color="#007700",
        ha="center",
        va="bottom",
        annotation_clip=False,
    )

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

    fig.suptitle(
        f"{title_prefix} Standard tokenizer failure modes\n"
        "(Raw channels  |  Standard saliency overlay  |  ChannelMixer saliency overlay)",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0.07, 0.0, 1.0, 0.96])
    plt.savefig("enhanced_m1m2_examples.pdf", dpi=300)
    plt.show()


def _hit_to_structure(concat_idx, *, datamodule, train_length):
    if concat_idx < train_length:
        base_idx = datamodule.train_indices[concat_idx]
    else:
        base_idx = datamodule.val_indices[concat_idx - train_length]
    return datamodule.base_dataset.metadata.iloc[base_idx]["Structure"]


def _sig_label(p, n_tests=1):
    if p < 0.001 / n_tests:
        return "***"
    if p < 0.01 / n_tests:
        return "**"
    if p < 0.05 / n_tests:
        return "*"
    return "ns"


def _gini(arr):
    """Gini coefficient (0 = perfectly uniform, 1 = all mass on one pixel)."""
    x = np.sort(arr.ravel().astype(np.float64))
    x -= x.min()
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float(1.0 - (2.0 * np.cumsum(x)[:-1].sum()) / (n * x.sum()) - 1.0 / n)


# BSCCM


class MemoryCheckpointViT(SupervisedViT):
    def on_load_checkpoint(self, checkpoint):
        # Older tokenizers added these two learned vectors before the first block.
        state = checkpoint["state_dict"]
        prefix = "backbone.patch_embed."
        if prefix + "memory_pos_embed" in state:
            state[prefix + "memory_tokens"] = state[
                prefix + "memory_tokens"
            ] + state.pop(prefix + "memory_pos_embed")
        super().on_load_checkpoint(checkpoint)


def extract_memory_to_channel_attention(tokenizer, images, n_channels):
    # Request weights from the real forward pass, preserving its masks and AdaLN.
    weights = []
    first = tokenizer.num_cmt
    end = first + tokenizer.num_memory_tokens

    def request_weights(module, args, kwargs):
        return args, {**kwargs, "return_attention": True}

    def collect_weights(module, args, output):
        features, attention = output
        weights.append(attention[:, :, first:end, end:].detach().cpu())
        return features

    with ExitStack() as stack:
        for block in tokenizer.tokenizer_blocks:
            stack.enter_context(
                block.attn.register_forward_pre_hook(request_weights, with_kwargs=True)
            )
            stack.enter_context(block.attn.register_forward_hook(collect_weights))
        tokenizer(
            images.to(next(tokenizer.parameters()).dtype), n_real_channels=n_channels
        )
    return weights


def _shorten(name):
    return (
        name.replace("Fluor_", "F-")
        .replace("_Bottom", "↓")
        .replace("_Right", "→")
        .replace("_Left", "←")
        .replace("_Top", "↑")
    )


def _find_channel_idx(name, *, channel_names, short_names):
    if name in channel_names:
        return channel_names.index(name)
    if name in short_names:
        return short_names.index(name)
    ns = name.rstrip("-")
    for i, (orig, sh) in enumerate(zip(channel_names, short_names)):
        if orig.rstrip("-") == ns or sh.rstrip("-") == ns:
            return i
    raise ValueError(f"Channel '{name}' not found in channel list")


# PBMC


def load_classifier(checkpoint_path: str, datamodule, *, img_size, num_classes):
    """Create and load a SupervisedViT model from a checkpoint."""
    ckpt_config = extract_model_config_from_checkpoint(checkpoint_path)
    ckpt_config["image_size"] = img_size

    model = SupervisedViT(
        datamodule=datamodule,
        config=ckpt_config,
        num_classes=ckpt_config.get("num_classes", num_classes),
        use_proxies=ckpt_config.get("use_proxies", False),
        use_reconstruction_loss=ckpt_config.get("use_reconstruction_loss", False),
    )

    model_utils.load_pretrained_weights(
        model,
        checkpoint_path,
        "state_dict",
        ckpt_config.get("arch"),
        ckpt_config.get("patch_size"),
    )
    return model


def get_sample_image(dataset, idx: int, *, img_size) -> torch.Tensor:
    """Get a single image from the dataset and prepare for model input."""
    sample = dataset[idx]
    img = sample["images"]  # Shape: (C, H, W)

    # Ensure it's a tensor
    if not isinstance(img, torch.Tensor):
        img = torch.tensor(img)

    # Add batch dimension and convert to float
    img = img.unsqueeze(0).float()

    # Resize to model input size if needed
    if img.shape[-1] != img_size or img.shape[-2] != img_size:
        img = torch.nn.functional.interpolate(
            img, size=(img_size, img_size), mode="bilinear", align_corners=False
        )

    return img


def compute_channel_ablation(
    model,
    dataset,
    samples_by_class,
    class_names,
    n_channels,
    n_per_class,
    *,
    device,
    img_size,
):
    """Compute per-class accuracy with each channel replaced by its mean.

    For each channel c, we replace all pixels x[0, c, :, :] with that
    channel's spatial mean.  This removes spatial information without
    injecting the artificial "minimum-everywhere" signal that zeroing
    would create (images are [0,1]-normalised per-channel, so 0 = min).

    Returns baseline_acc (dict) and ablated_acc (dict -> np.array of shape (n_channels,)).
    """
    model.eval()
    baseline_acc = {}
    ablated_acc = {}

    for class_idx, class_name in enumerate(class_names):
        indices = samples_by_class[class_idx][:n_per_class]
        n = len(indices)

        baseline_correct = 0
        channel_correct = np.zeros(n_channels)

        for idx in indices:
            img = get_sample_image(dataset, idx, img_size=img_size).to(device)

            with torch.no_grad():
                logits = model(img)
                pred = logits.argmax(dim=1).item()
                baseline_correct += pred == class_idx

                for c in range(n_channels):
                    img_abl = img.clone()
                    img_abl[0, c] = img[0, c].mean()  # replace with channel mean
                    logits_abl = model(img_abl)
                    pred_abl = logits_abl.argmax(dim=1).item()
                    channel_correct[c] += pred_abl == class_idx

        baseline_acc[class_name] = baseline_correct / n
        ablated_acc[class_name] = channel_correct / n

    return baseline_acc, ablated_acc


def eval_f1_with_channels_removed(
    model,
    dataset,
    samples_by_class,
    class_names,
    channels_to_remove,
    n_per_class,
    *,
    device,
    img_size,
):
    """Evaluate F1-macro with a specific subset of channels mean-replaced.

    Each removed channel c is replaced by its per-image spatial mean, preserving
    overall intensity statistics while removing spatial information.
    """
    model.eval()
    y_true_all, y_pred_all = [], []

    for class_idx, class_name in enumerate(class_names):
        for idx in samples_by_class[class_idx][:n_per_class]:
            img = get_sample_image(dataset, idx, img_size=img_size).to(device)
            if channels_to_remove:
                img = img.clone()
                for c in channels_to_remove:
                    img[0, c] = img[0, c].mean()
            with torch.no_grad():
                pred = model(img).argmax(dim=1).item()
            y_true_all.append(class_idx)
            y_pred_all.append(pred)

    return f1_score(y_true_all, y_pred_all, average="macro")


def exhaustive_channel_robustness(
    model,
    dataset,
    samples_by_class,
    class_names,
    n_channels,
    n_per_class,
    label="model",
    *,
    device,
    img_size,
):
    """Evaluate F1-macro for every combination of k channels removed, k=0..n_channels-1.

    C(5, k) evaluations per k:  k=0→1,  k=1→5,  k=2→10,  k=3→10,  k=4→5  (31 total).

    Returns dict: k -> list of (removed_combo, f1_score) tuples.
    """
    results = {}
    for k in range(n_channels):
        combos = list(combinations(range(n_channels), k))
        print(f"  k={k}: {len(combos)} combination(s) …", end="", flush=True)
        k_results = []
        for combo in combos:
            f1 = eval_f1_with_channels_removed(
                model,
                dataset,
                samples_by_class,
                class_names,
                list(combo),
                n_per_class,
                device=device,
                img_size=img_size,
            )
            k_results.append((combo, f1))
        results[k] = k_results
        f1_vals = [r[1] for r in k_results]
        print(f"  F1 range [{min(f1_vals):.3f}, {max(f1_vals):.3f}]")

    return results


def _pval_stars(p):
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return "ns"


def _row_minmax_norm(mat):
    """Min-max normalize each row independently to [0, 1] for color mapping."""
    row_min = mat.min(axis=1, keepdims=True)
    row_max = mat.max(axis=1, keepdims=True)
    row_rng = row_max - row_min
    return np.where(row_rng > 0, (mat - row_min) / row_rng, np.zeros_like(mat))


@dataclass(frozen=True)
class ResilienceRun:
    checkpoints: dict
    model_order: list
    seeds: list
    bsccm_data_root: Path
    bsccm_cache_path: Path
    bsccm_reference_dir: Path
    batch_size: int
    num_workers: int
    label_mode: str
    total_channels: int
    num_classes: int
    base_seed: int


# Missing resilience


def find_hydra_config(checkpoint_path: Path) -> Path:
    candidate = checkpoint_path.expanduser().parent / "config.yaml"
    if not candidate.is_file():
        raise FileNotFoundError(f"No config.yaml next to checkpoint: {checkpoint_path}")
    return candidate


def load_run_config(checkpoint_path: Path, *, run):
    hydra_path = find_hydra_config(checkpoint_path)
    root = OmegaConf.load(hydra_path)
    resolved = OmegaConf.create(OmegaConf.to_container(root, resolve=True))
    sections = [
        resolved[name] for name in ("model", "data", "training") if name in resolved
    ]
    if not sections:
        raise ValueError(f"No model/data/training sections found in {hydra_path}")
    config = OmegaConf.merge(*sections)
    config.image_path = str(run.bsccm_data_root)
    config.cache_path = str(run.bsccm_cache_path)
    for field in ("supervised_split_file", "label_map_file"):
        value = getattr(config, field, None)
        if value is not None:
            setattr(config, field, str(run.bsccm_reference_dir / Path(value).name))
    return config, hydra_path


def require_checkpoint_paths(*, run):
    missing = [
        f"seed {seed} / {model_name}: {run.checkpoints[seed][model_name]}"
        for seed in run.seeds
        for model_name in run.model_order
        if not run.checkpoints[seed][model_name].expanduser().is_file()
    ]
    if missing:
        raise FileNotFoundError("Missing required checkpoints: " + "; ".join(missing))


def config_value(config, name):
    value = getattr(config, name, None)
    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=True)
    return value


def build_datamodule(config, *, datamodule_type, run):
    image_path = config_value(config, "image_path")
    if not image_path:
        raise ValueError("The reference checkpoint config does not define image_path")

    kwargs = {
        "image_path": image_path,
        "cache_path": config_value(config, "cache_path"),
        "config": config,
        "pretrain": False,
        "augmentation_mode": config_value(config, "augmentation_mode") or "full",
        "batch_size": run.batch_size,
        "num_workers": run.num_workers,
        "fraction_for_mean_std": (config_value(config, "fraction_for_mean_std") or 0.1),
        "include_labels": run.label_mode,
        "verbose": True,
    }
    split_proportions = config_value(config, "split_proportions")
    if split_proportions is not None:
        kwargs["split_proportions"] = split_proportions
    splits_path = config_value(config, "splits_path")
    if splits_path is not None:
        kwargs["splits_path"] = splits_path

    reference_norm_path = (
        run.bsccm_reference_dir / "norm_factors_missing_resilience_figure.json"
    )
    norm_factors = json.loads(reference_norm_path.read_text())

    mean = torch.tensor(norm_factors["mean"])
    std = torch.tensor(norm_factors["std"])
    if mean.numel() != run.total_channels or std.numel() != run.total_channels:
        raise ValueError(
            f"Normalization factors contain {mean.numel()} means and "
            f"{std.numel()} standard deviations; expected {run.total_channels}."
        )
    # CellDatamodule constructs its inference normalizer during initialization.
    cache_dir = Path(kwargs["cache_path"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{cache_dir.name}_norm_factors.json"
    if cache_file.exists():
        if json.loads(cache_file.read_text()) != norm_factors:
            raise ValueError(
                f"{cache_file} does not match the paper figure normalization."
            )
    else:
        cache_file.write_bytes(reference_norm_path.read_bytes())

    datamodule = datamodule_type(**kwargs)

    if datamodule.test_dataset is None or len(datamodule.test_dataset) == 0:
        raise ValueError("The checkpoint produced an empty BSCCM test split")

    batch = next(iter(datamodule.test_dataloader()))
    images = batch["images"]
    labels = batch["label"]
    if images.shape[1] != run.total_channels:
        raise ValueError(
            f"Test images have {images.shape[1]} channels, expected {run.total_channels}."
        )
    if labels.min().item() < 0 or labels.max().item() >= run.num_classes:
        raise ValueError(f"Labels fall outside [0, {run.num_classes - 1}]")

    print(
        f"10-class: {len(datamodule.test_dataset)} test samples, "
        f"image shape {tuple(images.shape[1:])}, "
        f"labels {sorted(labels.unique().tolist())}"
    )
    return datamodule


def generate_missing_subsets(
    total_channels: int,
    missing_counts,
    n_iterations: int,
    base_seed: int,
):
    subsets = {}
    for missing_count in missing_counts:
        if missing_count == 0:
            subsets[missing_count] = [tuple()]
            continue

        rng = np.random.default_rng(np.random.SeedSequence([base_seed, missing_count]))
        unique_subsets = []
        seen = set()
        while len(unique_subsets) < n_iterations:
            subset = tuple(
                sorted(
                    rng.choice(
                        total_channels, size=missing_count, replace=False
                    ).tolist()
                )
            )
            if subset not in seen:
                seen.add(subset)
                unique_subsets.append(subset)
        subsets[missing_count] = unique_subsets
    return subsets


def evaluate_missing_subset(
    model, dataloader, removed_channels, num_classes: int, *, device
):
    model.eval()
    parameter_dtype = next(model.parameters()).dtype
    y_true = []
    y_pred = []

    with torch.inference_mode():
        for batch in dataloader:
            images = batch["images"].to(
                device=device, dtype=parameter_dtype, non_blocking=True
            )
            if removed_channels:
                images = images.clone()
                images[:, list(removed_channels)] = 0

            n_channels = batch.get("n_channels")
            channel_offset = batch.get("channel_offset")
            if n_channels is not None:
                n_channels = n_channels.to(device, non_blocking=True)
            if channel_offset is not None:
                channel_offset = channel_offset.to(device, non_blocking=True)

            logits = model(
                images,
                n_real_channels=n_channels,
                channel_offset=channel_offset,
            )
            if logits.ndim != 2 or logits.shape[1] != num_classes:
                raise ValueError(
                    f"Expected logits shaped (B, {num_classes}), "
                    f"received {tuple(logits.shape)}."
                )
            y_true.append(batch["label"].cpu())
            y_pred.append(logits.argmax(dim=1).cpu())

    y_true = torch.cat(y_true).numpy()
    y_pred = torch.cat(y_pred).numpy()
    return {
        "f1_macro": f1_score(
            y_true,
            y_pred,
            labels=np.arange(num_classes),
            average="macro",
            zero_division=0,
        ),
        "n_samples": len(y_true),
    }


def load_or_initialize_results(*, result_columns, results_path, run):
    if not results_path.exists():
        return pd.DataFrame(columns=result_columns)

    frame = pd.read_csv(results_path)
    missing_columns = set(result_columns).difference(frame.columns)
    if missing_columns:
        raise ValueError(
            f"{results_path} is missing columns {sorted(missing_columns)}. "
            "Rename the incompatible cache before continuing."
        )
    if not frame.empty:
        if set(frame["num_classes"].astype(int)) != {run.num_classes}:
            raise ValueError("Cached num_classes does not match this run.")
        if set(frame["total_channels"].astype(int)) != {run.total_channels}:
            raise ValueError("Cached total_channels does not match this run.")
        if set(frame["base_seed"].astype(int)) != {run.base_seed}:
            raise ValueError("Cached base_seed does not match this run.")
        unexpected_seeds = set(frame["seed"].astype(int)).difference(run.seeds)
        if unexpected_seeds:
            raise ValueError(
                f"Cached results contain unexpected seeds: {unexpected_seeds}"
            )
        unexpected_models = set(frame["model"]).difference(run.model_order)
        if unexpected_models:
            raise ValueError(
                f"Cached results contain unexpected models: {unexpected_models}"
            )
        for seed in run.seeds:
            for model_name in run.model_order:
                expected = str(run.checkpoints[seed][model_name].expanduser().resolve())
                observed = frame.loc[
                    (frame["seed"].astype(int) == seed)
                    & (frame["model"] == model_name),
                    "checkpoint",
                ].unique()
                if len(observed) and set(observed) != {expected}:
                    raise ValueError(
                        f"Cached checkpoint for seed {seed} / {model_name} is "
                        f"{observed.tolist()}, expected {expected}. Rename "
                        f"{results_path} before starting a different run."
                    )
    return frame


# Visualize reconstructions


def _load_ae_config(ckpt_path, img_size):
    """Build ChannelMixingAutoEncoder config from the checkpoint.

    Prefers reading the config.yaml stored next to the checkpoint
    (checkpoint archive layout ``<run_dir>/{model.ckpt,config.yaml}``).  Falls back to
    ``extract_model_config_from_checkpoint`` for checkpoints that have
    stored their hyper-parameters inside the .ckpt file.
    """
    hydra_path = os.path.join(os.path.dirname(ckpt_path), "config.yaml")

    if os.path.exists(hydra_path):
        with open(hydra_path) as f:
            hydra_cfg = yaml.safe_load(f)
        m = hydra_cfg["model"]
        # Shallow copy so we don't mutate the parsed YAML dict.
        # Drop the training-only masking config: the referenced class may no
        # longer exist, and masking is not needed for inference.
        tokenizer_kwargs = dict(m.get("tokenizer_kwargs", {}))
        tokenizer_kwargs.pop("masking", None)
        config = {
            "arch": m["arch"],
            "tokenizer_kwargs": tokenizer_kwargs,
            "drop_path_rate": m.get("drop_path_rate", 0.0),
            "image_size": img_size,
            "channel_padding": 0,
        }
        print(f"Config loaded from: {hydra_path}")
    else:
        config = extract_model_config_from_checkpoint(ckpt_path)
        config["image_size"] = img_size
        config["channel_padding"] = 0
        if isinstance(config.get("tokenizer_kwargs"), dict):
            config["tokenizer_kwargs"].pop("masking", None)
        print(f"Config extracted from checkpoint (no config.yaml found)")

    print(f"  arch={config['arch']}  masking=None (inference)")
    return config


def _check_path(path, label):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{label} checkpoint not found: {path}")


def _trim_state_dict(sd, n_channels):
    """Slice AE decoder channel embeddings to the selected dataset channels."""
    trimmed = {}
    for key, value in sd.items():
        if (
            "decoder_pos_embed" in key
            and value.ndim == 3
            and value.shape[1] > n_channels
        ):
            trimmed[key] = value[:, :n_channels, :]
            print(f"  Sliced {key}: {list(value.shape)} -> {list(trimmed[key].shape)}")
        else:
            trimmed[key] = value
    return trimmed


def load_ae_checkpoint(ckpt_path, datamodule, config, device):
    """Instantiate ChannelMixingAutoEncoder and load its checkpoint."""
    ae_model = ChannelMixingAutoEncoder(datamodule=datamodule, config=config)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = _trim_state_dict(raw.get("state_dict", raw), ae_model.n_channels)
    missing, unexpected = ae_model.load_state_dict(state_dict, strict=False)
    if missing:
        print(
            f"  Missing keys  ({len(missing)}): {missing[:5]}"
            f"{'…' if len(missing) > 5 else ''}"
        )
    if unexpected:
        print(
            f"  Unexpected keys ({len(unexpected)}): {unexpected[:5]}"
            f"{'…' if len(unexpected) > 5 else ''}"
        )
    return ae_model.eval().to(device).float()


def load_supervised_checkpoint(ckpt_path, device):
    """Load the SupervisedViT and its tokenizer-level reconstruction decoder."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = raw["state_dict"]
    checkpoint_channels = state_dict["tokenizer_decoder.decoder_pos_embed"].shape[1]
    num_channel_embeds = (
        state_dict["backbone.patch_embed.pos_channel_embed"].shape[1] - 1
    )

    # SupervisedViT uses the datamodule only to infer these two architecture sizes.
    checkpoint_datamodule = SimpleNamespace(
        train_dataset=[{"images": torch.empty(checkpoint_channels, 1, 1)}],
        num_channel_embeds=num_channel_embeds,
    )
    del raw, state_dict

    supervised_model = SupervisedViT.load_from_checkpoint(
        ckpt_path,
        datamodule=checkpoint_datamodule,
        map_location="cpu",
    )
    if (
        not supervised_model.use_tokenizer_reconstruction_loss
        or supervised_model.tokenizer_decoder is None
    ):
        raise ValueError(
            "The supervised checkpoint does not contain a tokenizer reconstruction decoder."
        )

    print(f"  Input/output channels : {supervised_model.n_channels}")
    print(f"  Channel embeddings    : {num_channel_embeds}")
    print(f"  Backbone              : {type(supervised_model.backbone).__name__}")
    print("  Reconstruction source : pre-positional tokenizer patch outputs")
    return supervised_model.eval().to(device).float()


@torch.no_grad()
def decoder_output_to_images(pred, patch_size):
    """Convert decoder output [B, N, C, P^2] to channel-first images."""
    B, n_patches, channels, patch_dim = pred.shape
    grid_size = int(n_patches**0.5)
    if grid_size**2 != n_patches:
        raise ValueError(f"Expected a square patch grid, received {n_patches} patches.")

    pred = pred.permute(0, 1, 3, 2)
    pred = pred.reshape(B, grid_size, grid_size, patch_size, patch_size, channels)
    pred = torch.einsum("nhwpqc->nchpwq", pred)
    return pred.reshape(B, channels, grid_size * patch_size, grid_size * patch_size)


@torch.no_grad()
def reconstruct_ae(model, images):
    """Reconstruct from the AE tokenizer's per-patch CMT outputs."""
    cmt_tokens = model.encode(images)
    pred = model.decode(cmt_tokens)
    return decoder_output_to_images(pred, model.patch_size)


def prepare_supervised_input(model, images, dataset_name, *, channel_counts):
    """Pad one CHAMMI dataset and construct its original channel metadata."""
    if images.shape[1] > model.n_channels:
        raise ValueError(
            f"Input has {images.shape[1]} channels, checkpoint expects {model.n_channels}."
        )

    padding = model.n_channels - images.shape[1]
    padded_images = torch.cat(
        [
            images,
            images.new_zeros(
                images.shape[0], padding, images.shape[2], images.shape[3]
            ),
        ],
        dim=1,
    )

    dataset_order = list(model.hparams.config.dataset_subset)
    dataset_position = dataset_order.index(dataset_name)
    offset = sum(channel_counts[name] for name in dataset_order[:dataset_position])
    n_real_channels = torch.full(
        (images.shape[0],), images.shape[1], dtype=torch.long, device=images.device
    )
    channel_offset = torch.full(
        (images.shape[0],), offset, dtype=torch.long, device=images.device
    )
    return padded_images, n_real_channels, channel_offset


@torch.no_grad()
def reconstruct_supervised(model, images, dataset_name, *, channel_counts):
    """Reconstruct from the supervised model's per-patch tokenizer outputs."""
    padded_images, n_real_channels, channel_offset = prepare_supervised_input(
        model,
        images,
        dataset_name,
        channel_counts=channel_counts,
    )

    _, tokenizer_tokens = model(
        padded_images,
        n_real_channels=n_real_channels,
        channel_offset=channel_offset,
        return_tokenizer_output=True,
    )
    pred = model.tokenizer_decoder(tokenizer_tokens)
    reconstructed = decoder_output_to_images(pred, model.config.patch_size)
    return reconstructed, padded_images


def reconstruction_target(model, images):
    """Return the pixel target used by the model reconstruction loss."""
    target = model.patchify(images)
    if model.norm_pix_loss:
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, keepdim=True)
        target = (target - mean) / (var + 1.0e-6) ** 0.5

    B, n_patches, flat_dim = target.shape
    channels = images.shape[1]
    patch_dim = flat_dim // channels
    target = target.reshape(B, n_patches, patch_dim, channels)
    target = target.permute(0, 1, 3, 2)
    patch_size = getattr(model, "patch_size", None)
    if patch_size is None:
        patch_size = model.config.patch_size
    return decoder_output_to_images(target, patch_size)


@torch.no_grad()
def evaluate_task1_mae(
    ae_model, supervised_model, loader, dataset_name, device, *, channel_counts
):
    ae_absolute_error = 0.0
    ae_elements = 0
    supervised_absolute_error = 0.0
    supervised_elements = 0
    num_images = 0

    for batch in loader:
        batch_images = batch["images"]
        if isinstance(batch_images, list):
            batch_images = batch_images[0]
        batch_images = batch_images.to(device).float()
        real_channels = batch_images.shape[1]

        ae_prediction = reconstruct_ae(ae_model, batch_images)
        ae_target = reconstruction_target(ae_model, batch_images)
        ae_absolute_error += (ae_prediction - ae_target).abs().sum().item()
        ae_elements += ae_target.numel()

        supervised_prediction, padded_images = reconstruct_supervised(
            supervised_model,
            batch_images,
            dataset_name,
            channel_counts=channel_counts,
        )
        supervised_target = reconstruction_target(supervised_model, padded_images)
        supervised_prediction = supervised_prediction[:, :real_channels]
        supervised_target = supervised_target[:, :real_channels]
        supervised_absolute_error += (
            (supervised_prediction - supervised_target).abs().sum().item()
        )
        supervised_elements += supervised_target.numel()
        num_images += batch_images.shape[0]

    return {
        "images": num_images,
        "ae_mae": ae_absolute_error / ae_elements,
        "supervised_mae": supervised_absolute_error / supervised_elements,
    }


def _robust_norm01(arr, lower_percentile=1.0, upper_percentile=99.5):
    lo, hi = np.percentile(arr, [lower_percentile, upper_percentile])
    return np.clip((arr - lo) / (hi - lo + 1e-8), 0, 1)


def plot_full_reconstruction_grid(
    original_images,
    reconstructed_ae,
    reconstructed_sup,
    channel_names=None,
    cmap="viridis",
    gamma=2.0,
    *,
    dataset_name,
):
    B, C, H, W = original_images.shape
    channel_names = channel_names or [f"Ch {i}" for i in range(C)]

    n_per_row = B // 2  # samples per row-group  (2 for B=4)
    n_row_groups = 2  # number of row-groups

    # ── Column layout: n_per_row triplets + spacers ───────────────────────────
    spacer_w = 0.4
    width_ratios = []
    for i in range(n_per_row):
        width_ratios.extend([1.0, 1.0, 1.0])
        if i < n_per_row - 1:
            width_ratios.append(spacer_w)

    # ── Row layout: C channel rows per group + spacer between groups ──────────
    spacer_h = 0.25
    height_ratios = []
    for g in range(n_row_groups):
        height_ratios.extend([1.0] * C)
        if g < n_row_groups - 1:
            height_ratios.append(spacer_h)

    n_cols = len(width_ratios)
    n_rows = len(height_ratios)

    fig_w = 3.0 * (n_per_row * 3 + (n_per_row - 1) * spacer_w)
    fig_h = 3.0 * (n_row_groups * C + (n_row_groups - 1) * spacer_h)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(fig_w, fig_h),
        gridspec_kw={
            "width_ratios": width_ratios,
            "height_ratios": height_ratios,
            "wspace": 0.08,
            "hspace": 0.18,
        },
    )
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    if n_cols == 1:
        axes = axes[:, np.newaxis]

    # Hide spacer columns
    for j in range(n_per_row - 1):
        spacer_col = j * 4 + 3
        for r in range(n_rows):
            axes[r, spacer_col].set_visible(False)

    # Hide spacer row between the two row-groups
    _spacer_row = C  # index of the spacer row
    for c_idx in range(n_cols):
        axes[_spacer_row, c_idx].set_visible(False)

    for sample_idx in range(B):
        group = sample_idx // n_per_row  # 0 or 1
        pos = sample_idx % n_per_row  # 0 or 1
        row_offset = group * (C + 1)  # +1 accounts for spacer row
        col_o = pos * 4
        col_ae = pos * 4 + 1
        col_sup = pos * 4 + 2

        # Column titles on the first channel row of each group
        axes[row_offset, col_o].set_title(
            f"Original\nSample {sample_idx+1}", fontsize=11.25, fontweight="bold"
        )
        axes[row_offset, col_sup].set_title(
            f"Recon. Supervised\nSample {sample_idx+1}",
            fontsize=11.25,
            fontweight="bold",
        )
        axes[row_offset, col_ae].set_title(
            f"Recon. AE\nSample {sample_idx+1}", fontsize=11.25, fontweight="bold"
        )

        for ch in range(C):
            row = row_offset + ch
            orig_np = original_images[sample_idx, ch].cpu().numpy()
            ae_np = reconstructed_ae[sample_idx, ch].cpu().numpy()
            sup_np = reconstructed_sup[sample_idx, ch].cpu().numpy()

            orig_display = _robust_norm01(orig_np) ** gamma
            ae_display = _robust_norm01(ae_np) ** gamma
            sup_display = _robust_norm01(sup_np) ** gamma

            axes[row, col_o].imshow(orig_display, cmap=cmap, vmin=0, vmax=1)
            axes[row, col_ae].imshow(ae_display, cmap=cmap, vmin=0, vmax=1)
            axes[row, col_sup].imshow(sup_display, cmap=cmap, vmin=0, vmax=1)

            for ax in (axes[row, col_o], axes[row, col_sup], axes[row, col_ae]):
                ax.axis("off")

        # Channel labels on the left-most sample of each row-group
        if pos == 0:
            for ch in range(C):
                row = row_offset + ch
                axes[row, col_o].text(
                    -0.1,
                    0.5,
                    channel_names[ch],
                    transform=axes[row, col_o].transAxes,
                    ha="right",
                    va="center",
                    fontsize=12.5,
                    fontweight="bold",
                    rotation=90,
                )

    fig.suptitle(
        f"ChannelMixer reconstruction — {dataset_name} dataset\n",
        fontsize=22.5,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig("full_reconstructions_hpa.pdf", dpi=400, bbox_inches="tight")
    plt.show()
