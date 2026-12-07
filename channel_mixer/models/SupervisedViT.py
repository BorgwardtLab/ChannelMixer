import math
import warnings
from typing import Dict, List, Optional

import lightning as L
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassF1Score,
    MulticlassMatthewsCorrCoef,
)

import channel_mixer.models.vision_transformer as vits
from channel_mixer.models import losses, model_utils
from channel_mixer.models.channel_mixing_autoencoder import ChannelMixingDecoder
from channel_mixer.models.model_utils import load_model_config


class SupervisedViT(L.LightningModule):
    """A supervised Vision Transformer (ViT) for image classification.

    This module uses a ViT backbone and a linear classification head to perform
    supervised learning. It is designed to be used with PyTorch Lightning.

    Parameters
    ----------
    datamodule : L.LightningDataModule
        The datamodule providing the data
    config : str, dict or SimpleNamespace
        Path to a JSON/YAML model configuration file, a configuration dictionary,
        or a config object (see model_utils.load_model_config)
    num_classes : int
        The number of classes for classification
    use_layerwise_lr_decay : bool, optional
        Whether to use layerwise learning rate decay for entire backbone.
        Recommended when fine-tuning from fully pretrained weights, by default False
    lr_decay_rate : float, optional
        The decay rate for layerwise learning rate decay.
        Earlier layers get lr * decay^(depth), later layers get higher lr, by default 0.65
    tokenizer_lr_factor : float, optional
        Simple factor to reduce pretrained tokenizer LR (e.g., 0.1).
        If set, pretrained tokenizer params get lr * tokenizer_lr_factor,
        newly initialized tokenizer params and rest of model get full lr.
        Only used when pretrained tokenizer is available, by default None
    use_proxies : bool, optional
        Whether to use proxy loss (CHAMMI-style) instead of cross-entropy, by default False
    use_reconstruction_loss : bool, optional
        Whether to add reconstruction loss alongside supervised loss, by default False
    use_tokenizer_reconstruction_loss : bool, optional
        Whether to reconstruct patches directly from tokenizer outputs, by default False
    supervised_loss_weight : float, optional
        Weight for the supervised loss (classification or proxy), by default 1.0
    reconstruction_loss_weight : float, optional
        Weight for the reconstruction loss, by default 1.0
    tokenizer_reconstruction_loss_weight : float, optional
        Weight for the tokenizer reconstruction loss, by default 1.0
    """

    def __init__(
        self,
        datamodule: L.LightningDataModule,
        config: str,
        num_classes: int,
        use_layerwise_lr_decay: bool = False,
        lr_decay_rate: float = 0.65,
        tokenizer_lr_factor: Optional[float] = None,
        use_proxies: bool = False,
        use_reconstruction_loss: bool = False,
        use_tokenizer_reconstruction_loss: bool = False,
        supervised_loss_weight: float = 1.0,
        reconstruction_loss_weight: float = 1.0,
        tokenizer_reconstruction_loss_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["datamodule"])
        self.config = load_model_config(config)

        # Store datamodule reference for per-dataset metrics
        self._datamodule = datamodule

        # Storage for per-dataset validation outputs
        self._val_outputs: List[Dict[str, torch.Tensor]] = []

        # Get number of input channels from datamodule (access dataset directly, not via dataloader)
        self.n_channels = datamodule.train_dataset[0]["images"].shape[0]

        # Store loss weights
        self.supervised_loss_weight = supervised_loss_weight
        self.reconstruction_loss_weight = reconstruction_loss_weight
        self.use_reconstruction_loss = use_reconstruction_loss
        self.tokenizer_reconstruction_loss_weight = tokenizer_reconstruction_loss_weight
        self.use_tokenizer_reconstruction_loss = use_tokenizer_reconstruction_loss

        # Get num_channel_embeds from datamodule for separate channel embedding mode
        # This allows each dataset to have distinct channel embeddings
        tokenizer_kwargs = dict(getattr(self.config, "tokenizer_kwargs", {}))
        if hasattr(datamodule, "num_channel_embeds"):
            tokenizer_kwargs["num_channel_embeds"] = datamodule.num_channel_embeds

        # Get memory token count (ChA-MAEViT style)
        self.num_memory_tokens = getattr(self.config, "num_memory_tokens", 0)

        # Resolve the image_size that the backbone (and pos_embed) will use.
        # 05_train_supervised.py flattens model + data sections into one namespace
        # before constructing this module; data.image_size overrides
        # model.image_size in that flatten step, so we read the resolved value
        # (config.image_size) and FAIL LOUDLY if it's missing. The launcher is
        # responsible for keeping model.image_size and data.image_size in agreement
        # (see _validate_supervised_resolution in 05_train_supervised.py).
        config_img_size = getattr(self.config, "image_size", None)
        if config_img_size is None:
            raise ValueError(
                "SupervisedViT requires image_size to be set explicitly via the "
                "Hydra config (model.image_size=… AND data.image_size=…) — there "
                "is no silent fallback to the default ViT img_size=224. If this "
                "divergence is intentional, specify it explicitly."
            )
        if config_img_size % self.config.patch_size != 0:
            raise ValueError(
                f"SupervisedViT image_size ({config_img_size}) must be divisible by "
                f"patch_size ({self.config.patch_size})."
            )
        self._resolved_image_size = int(config_img_size)
        n_grid = self._resolved_image_size // self.config.patch_size
        # num_cmt > 1 makes the ViT sequence longer than the patch count, so report both:
        # this print exists to make silent misconfiguration visible, and num_patches alone
        # would now be misleading.
        num_cmt = tokenizer_kwargs.get("num_cmt", 1)
        print(
            f"[SupervisedViT] arch={self.config.arch}, image_size={self._resolved_image_size}, "
            f"patch_size={self.config.patch_size}, grid={n_grid}x{n_grid}, "
            f"num_patches={n_grid * n_grid}, num_cmt={num_cmt}, "
            f"vit_seq_len={1 + self.num_memory_tokens + num_cmt * n_grid * n_grid}"
        )

        # Initialize the Vision Transformer backbone using the same approach as DINO.
        # Pass img_size explicitly so backbone.pos_embed is sized for the actual grid
        # (avoids silent reliance on the default img_size=224 with bicubic interp).
        # pos_embed_image_size sizes pos_embed for another image size, e.g. 224 for
        # the paper's So2Sat checkpoints (see conf/model/default.yaml).
        pos_embed_image_size = getattr(self.config, "pos_embed_image_size", None)
        if pos_embed_image_size is not None:
            print(
                f"[SupervisedViT] pos_embed sized for image_size={pos_embed_image_size}, "
                f"resized to the {n_grid}x{n_grid} grid on every forward pass"
            )
        self.backbone = vits.__dict__[self.config.arch](
            img_size=[pos_embed_image_size or self._resolved_image_size],
            patch_size=self.config.patch_size,
            drop_path_rate=getattr(self.config, "drop_path_rate", 0.1),
            in_chans=self.n_channels,
            tokenizer_type=getattr(self.config, "tokenizer_type", "standard"),
            tokenizer_kwargs=tokenizer_kwargs,
            num_memory_tokens=self.num_memory_tokens,
        )

        # Get embed_dim from the backbone
        self.embed_dim = self.backbone.embed_dim

        # Store number of classes
        self.num_classes = num_classes
        self.use_proxies = use_proxies

        # Initialize the classification head or proxies
        if self.use_proxies:
            # Learnable proxy embeddings for each class
            self.proxies = nn.Parameter(torch.empty(num_classes, self.embed_dim))
            nn.init.orthogonal_(self.proxies)

            # Scale parameter for proxy loss (sqrt (1 / temperature))
            self.scale = torch.math.sqrt(
                1 / getattr(self.config, "proxy_temperature", 0.11)
            )

            # No classification head needed for proxy loss
            self.classification_head = None

        else:
            # Standard linear classification head
            self.classification_head = nn.Linear(self.embed_dim, num_classes)
            self.proxies = None
            self.scale = None

        # Initialize decoder if using reconstruction loss
        if self.use_reconstruction_loss:
            self.decoder = ChannelMixingDecoder(
                drop_rate=0.0,
                attn_drop_rate=0.0,
                n_channels=self.n_channels,
                img_size=self.config.image_size,
                patch_size=self.config.patch_size,
                encoder_embed_dim=self.embed_dim,
                decoder_embed_dim=getattr(self.config, "decoder_embed_dim", 384),
                decoder_depth=getattr(self.config, "decoder_depth", 1),
                decoder_num_heads=getattr(self.config, "decoder_num_heads", 4),
                mlp_ratio=getattr(self.config, "decoder_mlp_ratio", 1.0),
                drop_path_rate=getattr(self.config, "drop_path_rate", 0.0),
            )
        else:
            self.decoder = None

        if self.use_tokenizer_reconstruction_loss:
            if getattr(self.config, "tokenizer_type", "standard") != "channel_mixer":
                raise ValueError(
                    "Tokenizer reconstruction requires tokenizer_type='channel_mixer'."
                )
            if self.backbone.tokens_per_patch != 1:
                raise ValueError(
                    "Tokenizer reconstruction requires exactly one tokenizer output "
                    f"per patch, but received {self.backbone.tokens_per_patch}."
                )
            self.tokenizer_decoder = ChannelMixingDecoder(
                drop_rate=0.0,
                attn_drop_rate=0.0,
                n_channels=self.n_channels,
                img_size=self.config.image_size,
                patch_size=self.config.patch_size,
                encoder_embed_dim=self.embed_dim,
                decoder_embed_dim=tokenizer_kwargs["decoder_embed_dim"],
                decoder_depth=tokenizer_kwargs["decoder_depth"],
                decoder_num_heads=tokenizer_kwargs["decoder_num_heads"],
                mlp_ratio=tokenizer_kwargs["decoder_mlp_ratio"],
                drop_path_rate=getattr(self.config, "drop_path_rate", 0.0),
            )
        else:
            self.tokenizer_decoder = None

        if self.use_reconstruction_loss or self.use_tokenizer_reconstruction_loss:
            self.norm_pix_loss = getattr(self.config, "norm_pix_loss", True)

        # Loss function
        self.criterion = nn.CrossEntropyLoss()

        # Metrics - using ModuleDict for cleaner organization
        metric_kwargs = {"num_classes": num_classes}

        self.train_metrics = nn.ModuleDict(
            {
                "bal_acc": MulticlassAccuracy(average="macro", **metric_kwargs),
                "top1_acc": MulticlassAccuracy(average="micro", **metric_kwargs),
                "f1": MulticlassF1Score(average="macro", **metric_kwargs),
                "mcc": MulticlassMatthewsCorrCoef(**metric_kwargs),
            }
        )

        self.val_metrics = nn.ModuleDict(
            {
                "bal_acc": MulticlassAccuracy(average="macro", **metric_kwargs),
                "top1_acc": MulticlassAccuracy(average="micro", **metric_kwargs),
                "f1": MulticlassF1Score(average="macro", **metric_kwargs),
                "mcc": MulticlassMatthewsCorrCoef(**metric_kwargs),
            }
        )

        self.test_metrics = nn.ModuleDict(
            {
                "bal_acc": MulticlassAccuracy(average="macro", **metric_kwargs),
                "top1_acc": MulticlassAccuracy(average="micro", **metric_kwargs),
                "f1": MulticlassF1Score(average="macro", **metric_kwargs),
                "mcc": MulticlassMatthewsCorrCoef(**metric_kwargs),
            }
        )

        # Flag for lazy initialization of weight decay scheduler
        self.schedules_are_initialized = False

    def patchify(self, imgs):
        """
        imgs: (N, C, H, W)
        x: (N, L, patch_size**2 * C)
        """
        p = self.config.patch_size
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

        h = w = imgs.shape[2] // p
        c = imgs.shape[1]
        x = imgs.reshape(shape=(imgs.shape[0], c, h, p, w, p))
        x = torch.einsum("nchpwq->nhwpqc", x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p**2 * c))
        return x

    def compute_reconstruction_loss(self, cls_token, images):
        """Compute reconstruction loss from CLS token.

        Parameters
        ----------
        cls_token : torch.Tensor
            CLS tokens from backbone of shape (B, embed_dim)
        images : torch.Tensor
            Original images of shape (B, C, H, W)

        Returns
        -------
        torch.Tensor
            Reconstruction loss value
        """
        # Get number of patches
        n_patches = (self.config.image_size // self.config.patch_size) ** 2

        # The decoder expects [B, n_patches, embed_dim], so we need to expand the CLS token
        # We'll repeat the CLS token for each patch
        B = cls_token.shape[0]
        cls_token_expanded = cls_token.unsqueeze(1).expand(
            B, n_patches, -1
        )  # [B, n_patches, embed_dim]

        # Decode to reconstruct patches
        pred = self.decoder(cls_token_expanded)  # [B, n_patches, C, patch_size**2]

        return self._compute_patch_reconstruction_loss(pred, images)

    def compute_tokenizer_reconstruction_loss(self, tokenizer_tokens, images):
        """Compute per-patch reconstruction loss directly from tokenizer outputs."""
        pred = self.tokenizer_decoder(tokenizer_tokens)
        return self._compute_patch_reconstruction_loss(pred, images)

    def _compute_patch_reconstruction_loss(self, pred, images):
        B, n_patches, C, patch_dim = pred.shape
        # Transpose to convert from channel-major [C, patch_dim] to pixel-major [patch_dim, C]
        pred = pred.permute(0, 1, 3, 2)  # [B, n_patches, patch_dim, C]
        pred = pred.reshape(
            B, n_patches, patch_dim * C
        )  # [B, n_patches, patch_dim * C]

        # Patchify the target
        target = self.patchify(images)  # [B, n_patches, patch_size**2 * C]

        # Normalize pixel values if configured
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.0e-6) ** 0.5

        if pred.shape != target.shape:
            raise ValueError(
                f"Reconstruction shape mismatch: pred={tuple(pred.shape)}, "
                f"target={tuple(target.shape)}."
            )

        return ((pred - target) ** 2).mean()

    def forward(
        self,
        x,
        n_real_channels=None,
        channel_offset=None,
        return_tokenizer_output=False,
    ):
        """Forward pass through the model.

        Parameters
        ----------
        x : torch.Tensor or dict
            Input tensor of shape (B, C, H, W) or dict with 'images' key
        n_real_channels : torch.Tensor, optional
            Number of real (non-padded) channels per sample, shape (B,).
            Used by backbone to mask attention for padded channels.
        channel_offset : torch.Tensor, optional
            Per-sample offset into the channel embedding table, shape (B,).
            Used for separate channel embeddings across datasets.
        return_tokenizer_output : bool, optional
            Return the pre-positional-embedding tokenizer outputs with the model output.

        Returns
        -------
        torch.Tensor
            Logits of shape (B, num_classes) or embeddings if using proxies
        """
        # Get CLS token from the backbone
        if isinstance(x, dict):
            n_real_channels = x.get("n_channels", n_real_channels)
            channel_offset = x.get("channel_offset", channel_offset)
            x = x["images"]

        backbone_out = self.backbone(
            x,
            n_real_channels=n_real_channels,
            channel_offset=channel_offset,
            return_all_embeddings=False,
            return_tokenizer_output=return_tokenizer_output,
        )
        if return_tokenizer_output:
            backbone_out, tokenizer_output = backbone_out

        cls_token = backbone_out

        if self.use_proxies:
            # Return embeddings for proxy loss computation
            output = cls_token
        else:
            # Pass CLS token through the classification head
            output = self.classification_head(cls_token)

        if return_tokenizer_output:
            return output, tokenizer_output
        return output

    def initialize_wd_scheduler_multi_gpu(self) -> None:
        """Initialize weight decay scheduler for multi-GPU training."""
        weight_decay_end = getattr(
            self.config, "weight_decay_end", self.config.weight_decay
        )
        # Skip schedule when weight decay is constant (start == end)
        if self.config.weight_decay == weight_decay_end:
            self.wd_schedule = None
            print(
                f"Weight decay is constant at {self.config.weight_decay} (no schedule)"
            )
        else:
            self.wd_schedule = model_utils.cosine_scheduler_multi_gpu(
                self.config.weight_decay,
                weight_decay_end,
                self.config.epochs,
                model_utils.get_n_batches_per_epoch(self.trainer.datamodule),
                self.trainer.world_size,
            )

    def _shared_step(self, batch, batch_idx, stage):
        """
        A shared step for training, validation, and testing.
        """
        # Initialize weight decay scheduler lazily (needs trainer to be available)
        if not self.schedules_are_initialized:
            self.initialize_wd_scheduler_multi_gpu()
            self.schedules_are_initialized = True

        # Update weight decay from schedule (skip if constant)
        if self.wd_schedule is not None:
            for param_group in self.trainer.optimizers[0].param_groups:
                param_group["weight_decay"] = self.wd_schedule[
                    min(self.global_step, len(self.wd_schedule) - 1)
                ]

        images = batch["images"]
        labels = batch["label"]
        n_channels = batch.get("n_channels", None)
        channel_offset = batch.get("channel_offset", None)
        B = images.shape[0]

        # Compute supervised loss
        if self.use_proxies:
            # Get embeddings from forward pass
            model_output = self(
                images,
                n_real_channels=n_channels,
                channel_offset=channel_offset,
                return_tokenizer_output=self.use_tokenizer_reconstruction_loss,
            )
            if self.use_tokenizer_reconstruction_loss:
                embeddings, tokenizer_tokens = model_output
            else:
                embeddings = model_output
            # Compute proxy loss
            supervised_loss = losses.proxy_loss(
                self.proxies, embeddings, labels, self.scale
            )
            # Compute predictions from distances to proxies
            with torch.no_grad():
                proxies_emb = self.scale * F.normalize(self.proxies, p=2, dim=-1)
                img_emb = self.scale * F.normalize(embeddings, p=2, dim=-1)
                distances = losses.pairwise_distance(
                    proxies=proxies_emb, x=img_emb, squared=True
                )
                preds = torch.argmin(distances, dim=1)  # Closest proxy
            cls_token = embeddings  # For reconstruction loss
        else:
            # Standard cross-entropy classification
            model_output = self(
                images,
                n_real_channels=n_channels,
                channel_offset=channel_offset,
                return_tokenizer_output=self.use_tokenizer_reconstruction_loss,
            )
            if self.use_tokenizer_reconstruction_loss:
                logits, tokenizer_tokens = model_output
            else:
                logits = model_output
            supervised_loss = self.criterion(logits, labels)
            preds = torch.argmax(logits, dim=1)
            if self.use_reconstruction_loss:
                cls_token = self.backbone(
                    images, n_real_channels=n_channels, channel_offset=channel_offset
                )

        # Apply supervised loss weight
        total_loss = self.supervised_loss_weight * supervised_loss

        # Add reconstruction loss if enabled
        if self.use_reconstruction_loss:
            reconstruction_loss = self.compute_reconstruction_loss(cls_token, images)
            total_loss = (
                total_loss + self.reconstruction_loss_weight * reconstruction_loss
            )

            # Log reconstruction loss
            self.log(
                f"{stage}_reconstruction_loss",
                reconstruction_loss,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                logger=True,
                sync_dist=True,
                batch_size=B,
            )

        if self.use_tokenizer_reconstruction_loss:
            tokenizer_reconstruction_loss = self.compute_tokenizer_reconstruction_loss(
                tokenizer_tokens, images
            )
            total_loss = (
                total_loss
                + self.tokenizer_reconstruction_loss_weight
                * tokenizer_reconstruction_loss
            )
            self.log(
                f"{stage}_tokenizer_reconstruction_loss",
                tokenizer_reconstruction_loss,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                logger=True,
                sync_dist=True,
                batch_size=B,
            )

        # Store predictions for reuse in validation_step (avoids redundant forward pass)
        self._last_preds = preds.detach()
        self._last_labels = labels.detach()

        # Get metrics for the current stage
        metrics = getattr(self, f"{stage}_metrics")

        # Update metrics (accumulate, don't compute yet)
        for metric in metrics.values():
            metric.update(preds, labels)

        # Log supervised loss
        self.log(
            f"{stage}_supervised_loss",
            supervised_loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
            batch_size=B,
        )

        # Log total loss
        self.log(
            f"{stage}_loss",
            total_loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
            batch_size=B,
        )

        # Collapse diagnostic for multiple CMTs: the tokenizer stashes the mean pairwise
        # cosine similarity between its CMT outputs (None when num_cmt == 1). If it stays
        # at its ~0.97 initial value, the CMTs never specialised. Logging only - no
        # effect on the loss.
        cmt_cos = getattr(self.backbone.patch_embed, "_last_cmt_cos", None)
        if cmt_cos is not None:
            self.log(
                f"{stage}_cmt_cos_sim",
                cmt_cos,
                on_step=True,
                on_epoch=True,
                prog_bar=False,
                logger=True,
                batch_size=B,
                # Reduce across ranks like every other logged quantity here. Without it
                # the logger (rank-zero only) records rank 0's accumulation over its own
                # shard -- an unbiased estimate from 1/N of the batches, but with ~sqrt(N)
                # times the standard error. Diagnostic only: nothing downstream reads it.
                sync_dist=True,
            )

        # Log weight decay (only during training)
        if stage == "train":
            self.log(
                "weight_decay",
                self.trainer.optimizers[0].param_groups[0]["weight_decay"],
                on_step=True,
                on_epoch=False,
                logger=True,
            )

        return total_loss

    def _shared_epoch_end(self, stage):
        """
        Compute and log metrics at the end of an epoch.
        """
        metrics = getattr(self, f"{stage}_metrics")

        metric_names = {
            "bal_acc": "balanced_accuracy",
            "top1_acc": "top1_accuracy",
            "f1": "f1_macro",
            "mcc": "mcc",
        }

        for key, metric in metrics.items():
            value = metric.compute()
            self.log(
                f"{stage}_{metric_names[key]}",
                value,
                prog_bar=True,
                logger=True,
                sync_dist=True,
            )
            metric.reset()

    def training_step(self, batch, batch_idx):
        # Log learning rates and weight norms for different parameter groups
        # (useful for tracking that newly initialized params get full LR
        # and verifying frozen params don't change)
        if batch_idx == 0 or batch_idx % 100 == 0:  # Log periodically to avoid overhead
            self._log_parameter_group_lrs()
            self._log_tokenizer_weight_norms()
        return self._shared_step(batch, batch_idx, "train")

    def on_train_epoch_end(self):
        self._shared_epoch_end("train")

    def validation_step(self, batch, batch_idx):
        loss = self._shared_step(batch, batch_idx, "val")

        # Reuse predictions from _shared_step (avoids redundant forward pass)
        output = {
            "preds": self._last_preds,
            "labels": self._last_labels,
        }
        if "dataset_id" in batch:
            output["dataset_id"] = batch["dataset_id"].detach()
        self._val_outputs.append(output)

        return loss

    def on_validation_epoch_end(self):
        # First compute aggregate metrics using existing torchmetrics
        self._shared_epoch_end("val")

        # Then compute per-dataset metrics if dataset_id is available
        self._compute_per_dataset_metrics()

    def test_step(self, batch, batch_idx):
        return self._shared_step(batch, batch_idx, "test")

    def on_test_epoch_end(self):
        self._shared_epoch_end("test")

    def _compute_per_dataset_metrics(self) -> None:
        """Compute and log per-dataset metrics at end of validation epoch.

        Groups predictions by dataset_id and computes separate metrics for each
        dataset. This provides meaningful per-dataset evaluation when training
        on multiple datasets with different label spaces.
        """
        # Check if we have dataset_id info
        if not self._val_outputs or "dataset_id" not in self._val_outputs[0]:
            self._val_outputs.clear()
            return

        # Get per-dataset info from datamodule
        datamodule = getattr(self, "_datamodule", None)
        if datamodule is None:
            self._val_outputs.clear()
            return

        dataset_id_to_name = getattr(datamodule, "dataset_id_to_name", {})
        dataset_valid_labels = getattr(datamodule, "dataset_valid_labels", {})

        if not dataset_id_to_name or not dataset_valid_labels:
            self._val_outputs.clear()
            return

        # Gather all predictions, labels, dataset_ids from all GPUs
        all_preds, all_labels, all_dataset_ids = self._gather_val_outputs()

        # Compute metrics only on rank 0
        per_dataset_metrics = {}
        if self.trainer.is_global_zero and all_preds.shape[0] > 0:
            all_preds_np = all_preds.cpu().numpy()
            all_labels_np = all_labels.cpu().numpy()
            all_dataset_ids_np = all_dataset_ids.cpu().numpy()

            per_dataset_metrics = self._compute_metrics_per_dataset(
                all_preds_np,
                all_labels_np,
                all_dataset_ids_np,
                dataset_id_to_name,
                dataset_valid_labels,
            )

        # Broadcast metrics to all ranks
        per_dataset_metrics = self._broadcast_per_dataset_metrics(
            per_dataset_metrics, dataset_id_to_name, dataset_valid_labels
        )

        # Log metrics
        for metric_name, value in per_dataset_metrics.items():
            show_in_prog_bar = metric_name.endswith("/mean")
            self.log(
                f"val/{metric_name}",
                value,
                prog_bar=show_in_prog_bar,
                sync_dist=True,  # Redundant (already broadcast) but silences Lightning warning
                rank_zero_only=True,
            )

        self._val_outputs.clear()

    def _gather_val_outputs(self) -> tuple:
        """Gather validation outputs from all GPUs for per-dataset metrics.

        Returns
        -------
        tuple
            (all_preds, all_labels, all_dataset_ids) tensors
        """
        # Concatenate local outputs
        local_preds = torch.cat([x["preds"] for x in self._val_outputs])
        local_labels = torch.cat([x["labels"] for x in self._val_outputs])
        local_dataset_ids = torch.cat([x["dataset_id"] for x in self._val_outputs])

        # Single GPU - no gathering needed
        if self.trainer.world_size == 1:
            return local_preds, local_labels, local_dataset_ids

        # Multi-GPU: use Lightning's all_gather
        gathered_preds = self.all_gather(local_preds)
        gathered_labels = self.all_gather(local_labels)
        gathered_ids = self.all_gather(local_dataset_ids)

        # Flatten across ranks
        all_preds = gathered_preds.view(-1)
        all_labels = gathered_labels.view(-1)
        all_dataset_ids = gathered_ids.view(-1)

        return all_preds, all_labels, all_dataset_ids

    def _compute_metrics_per_dataset(
        self,
        preds: np.ndarray,
        labels: np.ndarray,
        dataset_ids: np.ndarray,
        dataset_id_to_name: Dict[int, str],
        dataset_valid_labels: Dict[str, List[int]],
    ) -> Dict[str, float]:
        """Compute accuracy and F1 metrics for each dataset.

        Parameters
        ----------
        preds : np.ndarray
            Predictions in global label space
        labels : np.ndarray
            Ground truth labels in global label space
        dataset_ids : np.ndarray
            Dataset ID for each sample
        dataset_id_to_name : Dict[int, str]
            Mapping from dataset_id to dataset name
        dataset_valid_labels : Dict[str, List[int]]
            Mapping from dataset name to valid labels in global space

        Returns
        -------
        Dict[str, float]
            Per-dataset and aggregate metrics
        """

        all_metrics = {}
        dataset_acc_scores = []
        dataset_f1_scores = []

        unique_dataset_ids = np.unique(dataset_ids)

        for dataset_id in unique_dataset_ids:
            dataset_id = int(dataset_id)
            dataset_name = dataset_id_to_name.get(dataset_id)
            if dataset_name is None:
                continue

            # Get indices for this dataset
            mask = dataset_ids == dataset_id
            ds_preds = preds[mask]
            ds_labels = labels[mask]

            # Get valid labels for this dataset
            valid_labels = dataset_valid_labels.get(dataset_name, [])
            if not valid_labels:
                continue

            # Filter to only valid labels
            valid_label_set = set(valid_labels)
            valid_mask = np.array([l in valid_label_set for l in ds_labels])
            ds_preds = ds_preds[valid_mask]
            ds_labels = ds_labels[valid_mask]

            if len(ds_preds) < 2:
                continue

            # Remap from global to local label space for metrics
            label_map = {
                global_label: local_idx
                for local_idx, global_label in enumerate(sorted(valid_labels))
            }
            ds_labels_local = np.array([label_map.get(l, -1) for l in ds_labels])
            ds_preds_local = np.array([label_map.get(p, -1) for p in ds_preds])

            # Filter out any unmapped predictions (shouldn't happen but be safe)
            valid_local = (ds_labels_local >= 0) & (ds_preds_local >= 0)
            ds_labels_local = ds_labels_local[valid_local]
            ds_preds_local = ds_preds_local[valid_local]

            if len(ds_labels_local) < 2:
                continue

            # Check we have at least 2 classes
            if len(np.unique(ds_labels_local)) < 2:
                continue

            acc = balanced_accuracy_score(ds_labels_local, ds_preds_local)
            f1 = f1_score(ds_labels_local, ds_preds_local, average="macro")

            all_metrics[f"balanced_accuracy/{dataset_name}"] = acc
            all_metrics[f"f1_macro/{dataset_name}"] = f1

            dataset_acc_scores.append(acc)
            dataset_f1_scores.append(f1)

        # Compute aggregate metrics
        if dataset_acc_scores:
            all_metrics["balanced_accuracy/mean"] = float(np.mean(dataset_acc_scores))
            all_metrics["f1_macro/mean"] = float(np.mean(dataset_f1_scores))

        return all_metrics

    def _get_expected_metric_names(
        self,
        dataset_id_to_name: Dict[int, str],
        dataset_valid_labels: Dict[str, List[int]],
    ) -> List[str]:
        """Get ordered list of expected metric names for DDP broadcasting."""
        metric_names = []
        dataset_names = sorted(dataset_id_to_name.values())
        for ds_name in dataset_names:
            metric_names.extend(
                [
                    f"balanced_accuracy/{ds_name}",
                    f"f1_macro/{ds_name}",
                ]
            )
        metric_names.extend(
            [
                "balanced_accuracy/mean",
                "f1_macro/mean",
            ]
        )
        return metric_names

    def _broadcast_per_dataset_metrics(
        self,
        metrics: Dict[str, float],
        dataset_id_to_name: Dict[int, str],
        dataset_valid_labels: Dict[str, List[int]],
    ) -> Dict[str, float]:
        """Broadcast per-dataset metrics from rank 0 to all ranks."""
        if self.trainer.world_size == 1:
            return metrics

        metric_names = self._get_expected_metric_names(
            dataset_id_to_name, dataset_valid_labels
        )

        metric_values = torch.tensor(
            [metrics.get(name, float("nan")) for name in metric_names],
            device=self.device,
            dtype=torch.float32,
        )

        dist.broadcast(metric_values, src=0)

        result = {}
        for name, value in zip(metric_names, metric_values.tolist()):
            if not math.isnan(value):
                result[name] = value

        return result

    def _log_parameter_group_lrs(self):
        """
        Log learning rates for different parameter groups to wandb.

        This is particularly useful for tracking that newly initialized tokenizer
        parameters (e.g., pos_channel_embed, adaLN) receive the full learning rate
        while pretrained tokenizer parameters receive a reduced learning rate.
        """
        if not hasattr(self.trainer, "optimizers") or not self.trainer.optimizers:
            return

        optimizer = self.trainer.optimizers[0]

        for i, group in enumerate(optimizer.param_groups):
            group_name = group.get("name", f"group_{i}")
            lr = group["lr"]

            # Log learning rate for this group
            self.log(
                f"lr/{group_name}",
                lr,
                on_step=True,
                on_epoch=False,
                logger=True,
            )

    def _log_tokenizer_weight_norms(self) -> None:
        """
        Log weight norms for tokenizer parameter groups to wandb.

        Logs separate weight norms for:
        - Pretrained tokenizer parameters
        - Newly added channel embedding parameters
        - Newly added adaLN parameters

        This helps verify that frozen parameters are not changing while
        trainable parameters are being updated.
        """
        # Get pretrained param names (if any)
        pretrained_param_names = getattr(
            self, "_pretrained_tokenizer_param_names", set()
        )

        # Find tokenizer
        tokenizer = getattr(self.backbone, "patch_embed", None)

        if tokenizer is None:
            return

        # Compute weight norms for different categories
        pretrained_norm_sq = 0.0
        channel_embed_norm_sq = 0.0
        adaln_norm_sq = 0.0

        for name, param in tokenizer.named_parameters():
            param_norm_sq = param.data.norm(2).item() ** 2

            if name in pretrained_param_names:
                pretrained_norm_sq += param_norm_sq
            elif "pos_channel_embed" in name or "channel_embed" in name:
                channel_embed_norm_sq += param_norm_sq
            elif "adaLN" in name or "ada_norm" in name:
                adaln_norm_sq += param_norm_sq

        # Log weight norms
        if pretrained_param_names:
            self.log(
                "weight_norm/tokenizer_pretrained",
                pretrained_norm_sq**0.5,
                on_step=True,
                on_epoch=False,
                logger=True,
            )

        if channel_embed_norm_sq > 0:
            self.log(
                "weight_norm/tokenizer_channel_embed",
                channel_embed_norm_sq**0.5,
                on_step=True,
                on_epoch=False,
                logger=True,
            )

        if adaln_norm_sq > 0:
            self.log(
                "weight_norm/tokenizer_adaln",
                adaln_norm_sq**0.5,
                on_step=True,
                on_epoch=False,
                logger=True,
            )

    def _get_tokenizer_parameter_groups_with_lr_factor(self):
        """
        Create parameter groups with a simple uniform LR factor for pretrained tokenizer.

        This method distinguishes between:
        1. Pretrained tokenizer parameters (from checkpoint) → reduced LR
        2. Newly added tokenizer parameters (e.g., learned channel embeddings, adaLN) → full LR
        3. Rest of the model → full LR

        This is important when the tokenizer was pretrained with different settings
        (e.g., channel_embed_mode="none") but is now used with new components
        (e.g., channel_embed_mode="learned" or use_ada_norm=True).

        Returns
        -------
        list
            Parameter groups with different learning rates.
        """

        lr = self.config.lr
        tokenizer_lr_factor = self.hparams.tokenizer_lr_factor
        weight_decay = self.config.weight_decay

        # Track assigned parameters
        assigned_params = set()
        parameter_groups = []

        # Check if backbone has a tokenizer (patch_embed)
        if not hasattr(self.backbone, "patch_embed"):
            warnings.warn(
                "tokenizer_lr_factor set but no patch_embed found. "
                "Using standard parameter groups."
            )
            return [
                {"params": self.parameters(), "lr": lr, "weight_decay": weight_decay}
            ]

        tokenizer = self.backbone.patch_embed

        # Get the set of pretrained parameter names (relative to tokenizer)
        # This was stored by maybe_load_channel_mixing_tokenizer_weights
        pretrained_param_names = getattr(
            self, "_pretrained_tokenizer_param_names", set()
        )

        # Separate tokenizer parameters into pretrained and newly added
        # Further categorize newly added params by type for detailed tracking
        pretrained_tokenizer_params = []
        new_channel_embed_params = []  # pos_channel_embed parameters
        new_adaln_params = []  # adaLN_modulation parameters
        new_other_params = []  # other newly added parameters

        for name, param in tokenizer.named_parameters():
            assigned_params.add(id(param))
            if name in pretrained_param_names:
                pretrained_tokenizer_params.append(param)
            else:
                # Categorize newly added parameters for detailed tracking
                if "pos_channel_embed" in name or "channel_embed" in name:
                    new_channel_embed_params.append(param)
                elif "adaLN" in name or "ada_norm" in name:
                    new_adaln_params.append(param)
                else:
                    new_other_params.append(param)

        # Pretrained tokenizer parameters get reduced learning rate
        if pretrained_tokenizer_params:
            parameter_groups.append(
                {
                    "params": pretrained_tokenizer_params,
                    "lr": lr * tokenizer_lr_factor,
                    "weight_decay": weight_decay,
                    "name": "tokenizer_pretrained",
                }
            )

        # Newly added channel embedding parameters get full learning rate
        if new_channel_embed_params:
            parameter_groups.append(
                {
                    "params": new_channel_embed_params,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "name": "tokenizer_new_channel_embed",
                }
            )

        # Newly added adaLN parameters get full learning rate
        if new_adaln_params:
            parameter_groups.append(
                {
                    "params": new_adaln_params,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "name": "tokenizer_new_adaln",
                }
            )

        # Other newly added tokenizer parameters get full learning rate
        if new_other_params:
            parameter_groups.append(
                {
                    "params": new_other_params,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "name": "tokenizer_new_other",
                }
            )

        # All other model parameters get full learning rate
        remaining_params = []
        for param in self.parameters():
            if id(param) not in assigned_params:
                remaining_params.append(param)

        if remaining_params:
            parameter_groups.append(
                {
                    "params": remaining_params,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "name": "model_remaining",
                }
            )

        return parameter_groups

    def _get_parameter_groups_with_lr_decay(self):
        """
        Create parameter groups with layerwise learning rate decay for entire backbone.

        Earlier layers (closer to input) get lower learning rates, while
        later layers (closer to output) get higher learning rates.
        This is beneficial when fine-tuning from fully pretrained weights.

        Frozen parameters (requires_grad=False) are excluded from all groups
        to avoid unnecessary memory usage in optimizer state.

        Returns
        -------
        list
            Parameter groups with different learning rates.
        """
        lr = self.config.lr
        decay_rate = self.hparams.lr_decay_rate
        weight_decay = self.config.weight_decay

        # Get the number of transformer blocks
        num_layers = len(self.backbone.blocks)

        # Track assigned parameters to avoid duplicates
        assigned_params = set()

        # Build parameter groups
        parameter_groups = []

        # Count frozen params for logging
        frozen_param_count = 0

        # Patch embedding and position embedding get the lowest learning rate
        # lr * decay^(num_layers + 1)
        patch_embed_params = []
        for name, param in self.backbone.named_parameters():
            if "patch_embed" in name or "pos_embed" in name or "cls_token" in name:
                assigned_params.add(id(param))
                # Skip frozen parameters
                if not param.requires_grad:
                    frozen_param_count += param.numel()
                    continue
                patch_embed_params.append(param)

        if patch_embed_params:
            parameter_groups.append(
                {
                    "params": patch_embed_params,
                    "lr": lr * (decay_rate ** (num_layers + 1)),
                    "weight_decay": weight_decay,
                    "name": "patch_embed",
                }
            )

        # Each transformer block gets lr * decay^(num_layers - block_idx)
        for block_idx in range(num_layers):
            block_params = []
            block_name = f"blocks.{block_idx}."
            for name, param in self.backbone.named_parameters():
                if block_name in name and id(param) not in assigned_params:
                    assigned_params.add(id(param))
                    # Skip frozen parameters
                    if not param.requires_grad:
                        frozen_param_count += param.numel()
                        continue
                    block_params.append(param)

            if block_params:
                block_lr = lr * (decay_rate ** (num_layers - block_idx))
                parameter_groups.append(
                    {
                        "params": block_params,
                        "lr": block_lr,
                        "weight_decay": weight_decay,
                        "name": f"block_{block_idx}",
                    }
                )

        # Remaining backbone params (e.g., final norm) get full learning rate
        remaining_backbone_params = []
        for name, param in self.backbone.named_parameters():
            if id(param) not in assigned_params:
                assigned_params.add(id(param))
                # Skip frozen parameters
                if not param.requires_grad:
                    frozen_param_count += param.numel()
                    continue
                remaining_backbone_params.append(param)

        # Add classification head or proxy parameters with full learning rate
        if self.use_proxies:
            # self.proxies is a single nn.Parameter tensor, wrap in list
            head_params = [self.proxies]
        else:
            head_params = list(self.classification_head.parameters())

        # Add decoder parameters if using reconstruction loss
        if self.use_reconstruction_loss:
            decoder_params = list(self.decoder.parameters())
            head_params.extend(decoder_params)
        if self.use_tokenizer_reconstruction_loss:
            head_params.extend(self.tokenizer_decoder.parameters())

        # Combine remaining backbone and head params
        full_lr_params = remaining_backbone_params + head_params

        if full_lr_params:
            parameter_groups.append(
                {
                    "params": full_lr_params,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "name": "full_lr",
                }
            )

        # Log frozen parameter info
        if frozen_param_count > 0:
            print(f"  Excluded {frozen_param_count:,} frozen parameters from optimizer")

        return parameter_groups

    def configure_optimizers(self):
        """
        Configure the optimizer and learning rate scheduler.

        Three modes are supported:
        1. use_layerwise_lr_decay=True: Layerwise decay for entire backbone (for fully pretrained models)
        2. tokenizer_lr_factor set: Simple uniform LR reduction for pretrained tokenizer params
           (newly initialized tokenizer params get full LR)
        3. None of the above: Standard uniform learning rate (for training from scratch)

        Uses cosine annealing with warmup, exactly as in DINO.
        """
        if self.hparams.use_layerwise_lr_decay:
            # Use layerwise learning rate decay for entire backbone
            print("\n" + "=" * 80)
            print("Using layerwise learning rate decay for ENTIRE BACKBONE")
            print(f"  - Base LR: {self.config.lr}")
            print(f"  - Decay rate: {self.hparams.lr_decay_rate}")
            print("  - Mode: Full model fine-tuning")
            print("=" * 80 + "\n")

            parameter_groups = self._get_parameter_groups_with_lr_decay()
            optimizer = torch.optim.AdamW(
                parameter_groups,
                lr=self.config.lr,  # Required for scheduler to compute correct multipliers
                weight_decay=self.config.weight_decay,
            )

        elif self.hparams.tokenizer_lr_factor is not None:
            # Use simple uniform LR factor for pretrained tokenizer params
            # Newly added tokenizer params (e.g., learned channel embeddings, adaLN) get full LR
            print("\n" + "=" * 80)
            print("Using REDUCED LEARNING RATE for PRETRAINED TOKENIZER params")
            print(f"  - Base LR: {self.config.lr}")
            print(f"  - Tokenizer LR factor: {self.hparams.tokenizer_lr_factor}")
            print(
                f"  - Pretrained tokenizer LR: {self.config.lr * self.hparams.tokenizer_lr_factor:.6f}"
            )
            print(f"  - Newly added tokenizer params LR: {self.config.lr} (full LR)")
            print(
                "  - Mode: Pretrained tokenizer with reduced LR, new params with full LR"
            )
            print("=" * 80 + "\n")

            parameter_groups = self._get_tokenizer_parameter_groups_with_lr_factor()

            # Log the learning rates for each group
            print("Parameter groups with learning rates:")
            for i, group in enumerate(parameter_groups):
                group_name = group.get("name", f"group_{i}")
                num_params = sum(p.numel() for p in group["params"])
                lr = group["lr"]
                wd = group.get("weight_decay", "N/A")
                print(
                    f"  {group_name:25s}: lr={lr:.6f}, num_params={num_params:,}, weight_decay={wd}"
                )
            print("=" * 80 + "\n")

            optimizer = torch.optim.AdamW(
                parameter_groups,
                lr=self.config.lr,  # Required for scheduler to compute correct multipliers
                weight_decay=self.config.weight_decay,
            )

        else:
            # Standard training with uniform learning rate
            print(f"\nUsing standard optimizer with uniform LR={self.config.lr}\n")
            optimizer = torch.optim.AdamW(
                self.parameters(),
                lr=self.config.lr,
                weight_decay=self.config.weight_decay,
            )

        # Learning rate scheduler with warmup (same as DINO)
        lr_schedule = model_utils.cosine_scheduler_multi_gpu(
            self.config.lr,
            self.config.min_lr,
            self.config.epochs,
            model_utils.get_n_batches_per_epoch(self.trainer.datamodule),
            self.trainer.world_size,
            warmup_epochs=self.config.warmup_epochs,
        )
        lr_scheduler = model_utils.cosine_scheduler_lightning_wrapper(
            optimizer,
            lr_schedule,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": lr_scheduler,
                "monitor": "train_loss",
                "interval": "step",
                "frequency": 1,
            },
        }
