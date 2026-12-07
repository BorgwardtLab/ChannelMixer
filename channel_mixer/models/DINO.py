# Based on DINOv2, Copyright (c) Meta Platforms, Inc. and affiliates.
# Apache-2.0; see licenses/Apache-2.0.txt.
# Modified for ChannelMixer: port to Lightning with multi-channel tokenizers.
from typing import Optional, Dict, Any, List, Union, Tuple
import math
import warnings

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import channel_mixer.models.vision_transformer as vits
from channel_mixer.models.vision_transformer import DINOHead
from channel_mixer.models import model_utils
from channel_mixer.models.model_utils import MaskingGenerator
from channel_mixer.models import losses
from channel_mixer.models.channel_mixing_autoencoder import ChannelMixingDecoder


class DINO(L.LightningModule):
    """DINOv2 (Self-Distillation with No Labels).

    This is a port of DINOv2 to pytorch lightning. It uses a student-teacher architecture for self-supervised learning.

    Parameters
    ----------
    datamodule : L.LightningDataModule
        Lightning data module containing the dataset
    config : Optional[Dict[str, Any]], optional
        Configuration dictionary, by default None
    pretrain : bool, optional
        Whether to use pretraining mode, by default False
    **kwargs : Any
        Additional keyword arguments passed to the model configuration
    """

    def __init__(
        self,
        datamodule: L.LightningDataModule,
        config: Optional[Dict[str, Any]] = None,
        pretrain: bool = False,
        **kwargs: Any,
    ) -> None:
        super(DINO, self).__init__()

        # Load hyperparameters
        self.config = model_utils.load_model_config(config, **kwargs)
        self.pretrain = pretrain

        # Storage for validation outputs (for running probe)
        self._validation_step_outputs = []
        # External probe dataloader for when SSL data has no labels
        # (e.g., exclude_labeled=True). Set via set_probe_dataloader().
        self._probe_dataloader = None

        # For multi-dataset training, use max_channels from datamodule if available
        # This ensures the model is configured for the padded channel count
        if hasattr(datamodule, "max_channels") and datamodule.max_channels is not None:
            self.n_channels = datamodule.max_channels
        else:
            self.n_channels = len(datamodule.base_dataset.selected_channels)
        self.embed_dim = vits.__dict__[self.config.arch]().embed_dim
        self.rwfe_embeddings = None

        # Tokenizer LR factor for pretrained tokenizer (reduced LR for pretrained params, full LR for new params)
        self.tokenizer_lr_factor = getattr(self.config, "tokenizer_lr_factor", None)
        self.has_pretrained_tokenizer = (
            getattr(self.config, "pretrained_tokenizer_ckpt", None) is not None
        )
        self.use_tokenizer_reconstruction_loss = getattr(
            self.config, "use_tokenizer_reconstruction_loss", False
        )
        self.tokenizer_reconstruction_loss_weight = getattr(
            self.config, "tokenizer_reconstruction_loss_weight", 0.3
        )
        self.tokenizer_decoder = None

        # Get num_channel_embeds from datamodule for separate channel embedding mode
        # This allows each dataset to have distinct channel embeddings
        tokenizer_kwargs = dict(getattr(self.config, "tokenizer_kwargs", {}))
        if hasattr(datamodule, "num_channel_embeds"):
            tokenizer_kwargs["num_channel_embeds"] = datamodule.num_channel_embeds

        # Get memory token count (ChA-MAEViT style)
        self.num_memory_tokens = getattr(self.config, "num_memory_tokens", 0)

        # Load DINO neural networks
        self.student = vits.__dict__[self.config.arch](
            img_size=[self.config.image_size],
            patch_size=self.config.patch_size,
            drop_path_rate=self.config.drop_path_rate,
            in_chans=self.n_channels,
            tokenizer_type=self.config.tokenizer_type,
            tokenizer_kwargs=tokenizer_kwargs,
            num_memory_tokens=self.num_memory_tokens,
        )

        if self.pretrain:
            self.student = model_utils.MultiCropWrapper(
                self.student,
                vits.DINOHead(
                    self.embed_dim,
                    self.config.out_dim,
                    use_bn=self.config.use_bn_in_head,
                    norm_last_layer=self.config.norm_last_layer,
                ),
            )

            # Initialize teacher network
            self.teacher = vits.__dict__[self.config.arch](
                img_size=[self.config.image_size],
                patch_size=self.config.patch_size,
                in_chans=self.n_channels,
                tokenizer_type=self.config.tokenizer_type,
                tokenizer_kwargs=tokenizer_kwargs,
                num_memory_tokens=self.num_memory_tokens,
            )

            self.teacher = model_utils.MultiCropWrapper(
                self.teacher,
                vits.DINOHead(
                    self.embed_dim,
                    self.config.out_dim,
                    self.config.use_bn_in_head,
                ),
            )

            # Load student weights as initial weights for teacher
            self.teacher.load_state_dict(self.student.state_dict(), strict=True)

            # Freeze teacher parameters (only updated by EMA)
            for p in self.teacher.parameters():
                p.requires_grad = False

            # Keep teacher deterministic for target generation.
            self.teacher.eval()

            self.schedules_are_initialized = False

            # DINOLoss is created here with placeholder schedule values so it is
            # registered as a submodule (needed for trainer access / all_gather).
            # The teacher temp schedule is recalculated in on_train_start when
            # self.trainer.world_size is available for multi-node correctness.
            # Use train_dataset (the actual training set) not base_dataset
            # (which may be a single sub-dataset in multi-dataset mode).
            # This must match what the DataLoader iterates over for consistent
            # iters_per_epoch between the teacher temp schedule and LR/WD schedules.
            self._dataset_size = len(datamodule.train_dataset)
            self.dino_loss = losses.DINOLoss(
                self.config.out_dim,
                student_temp=self.config.student_temp,
                center_momentum=0.9,
                warmup_teacher_temp=self.config.warmup_teacher_temp,
                teacher_temp=self.config.teacher_temp,
                warmup_teacher_temp_iters=0,
                total_iters=1,
            )

            if self.config.do_ibot:
                # iBOT masks patch tokens on a square spatial grid (MaskingGenerator uses
                # ceil(sqrt(num_patches))). With several CMTs per patch the patch-token
                # count is num_cmt*num_patches, which is not that grid, so the masks would
                # be built over the wrong geometry. Refuse until iBOT is made CMT-aware.
                # self.student is already a MultiCropWrapper here, so go via .backbone.
                tokens_per_patch = getattr(
                    self.student.backbone.patch_embed, "tokens_per_patch", 1
                )
                if tokens_per_patch > 1:
                    raise NotImplementedError(
                        f"iBOT is not supported with multiple CMTs per patch "
                        f"(tokens_per_patch={tokens_per_patch}): its block masking assumes "
                        f"a square patch grid. Set do_ibot=false or num_cmt=1."
                    )
                assert (
                    max(self.config.ibot["mask_ratio_min_max"]) > 0
                ), "please provide a positive mask ratio tuple for ibot"
                assert (
                    self.config.ibot["mask_probability"] > 0
                ), "please provide a positive mask probability for ibot"

                self.ibot_loss_weight = self.config.ibot["loss_weight"]
                # For simplicity, use the same head as DINO (could be made configurable)
                self.ibot_separate_head = False
                self.ibot_out_dim = self.config.out_dim
                self.ibot_loss = losses.iBOTPatchLoss(self.ibot_out_dim)

            if self.config.do_koleo:
                self.koleo_loss = losses.KoLeoLoss()

            if self.use_tokenizer_reconstruction_loss:
                if self.config.tokenizer_type != "channel_mixer":
                    raise ValueError(
                        "Tokenizer reconstruction loss requires tokenizer_type='channel_mixer'."
                    )
                tokens_per_patch = getattr(
                    self.student.backbone.patch_embed, "tokens_per_patch", 1
                )
                if tokens_per_patch != 1:
                    raise ValueError(
                        "Tokenizer reconstruction loss requires exactly one tokenizer "
                        f"token per patch, got tokens_per_patch={tokens_per_patch}."
                    )
                self.norm_pix_loss = getattr(self.config, "norm_pix_loss", True)
                self.tokenizer_decoder = ChannelMixingDecoder(
                    encoder_embed_dim=self.embed_dim,
                    decoder_embed_dim=tokenizer_kwargs["decoder_embed_dim"],
                    n_channels=self.n_channels,
                    img_size=self.config.image_size,
                    patch_size=self.config.patch_size,
                    decoder_depth=tokenizer_kwargs["decoder_depth"],
                    decoder_num_heads=tokenizer_kwargs["decoder_num_heads"],
                    mlp_ratio=tokenizer_kwargs["decoder_mlp_ratio"],
                    drop_path_rate=self.config.drop_path_rate,
                    norm_layer=nn.LayerNorm,
                )

    def train(self, mode: bool = True):
        """Keep teacher in eval mode during SSL training."""
        super().train(mode)
        if mode and self.pretrain and hasattr(self, "teacher"):
            self.teacher.eval()
        return self

    def _log_parameter_group_lrs(self, batch_size: int) -> None:
        """
        Log learning rates for different parameter groups to wandb.

        This is particularly useful for tracking that newly initialized tokenizer
        parameters (e.g., pos_channel_embed, adaLN) receive the full learning rate
        while pretrained tokenizer parameters receive a reduced learning rate.

        Parameters
        ----------
        batch_size : int
            Batch size for logging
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
                batch_size=batch_size,
            )

    def _log_tokenizer_weight_norms(self, batch_size: int) -> None:
        """
        Log weight norms for tokenizer parameter groups to wandb.

        Logs separate weight norms for:
        - Pretrained tokenizer parameters
        - Newly added channel embedding parameters
        - Newly added adaLN parameters

        This helps verify that frozen parameters are not changing while
        trainable parameters are being updated.

        Parameters
        ----------
        batch_size : int
            Batch size for logging
        """
        # Get pretrained param names (if any)
        pretrained_param_names = getattr(
            self, "_pretrained_tokenizer_param_names", set()
        )

        # Find tokenizer
        tokenizer = None
        if hasattr(self.student, "backbone"):
            tokenizer = getattr(self.student.backbone, "patch_embed", None)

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
                batch_size=batch_size,
            )

        if channel_embed_norm_sq > 0:
            self.log(
                "weight_norm/tokenizer_channel_embed",
                channel_embed_norm_sq**0.5,
                on_step=True,
                on_epoch=False,
                logger=True,
                batch_size=batch_size,
            )

        if adaln_norm_sq > 0:
            self.log(
                "weight_norm/tokenizer_adaln",
                adaln_norm_sq**0.5,
                on_step=True,
                on_epoch=False,
                logger=True,
                batch_size=batch_size,
            )

    def _get_tokenizer_parameter_groups_with_lr_factor(
        self, base_lr: float = None
    ) -> List[Dict[str, Any]]:
        """Create parameter groups with simple uniform LR factor for pretrained tokenizer.

        This method distinguishes between:
        1. Pretrained tokenizer parameters (from checkpoint) → reduced LR
        2. Newly added tokenizer parameters (e.g., learned channel embeddings, adaLN) → full LR
        3. Rest of the model → full LR

        This is important when the tokenizer was pretrained with different settings
        (e.g., channel_embed_mode="none") but is now used with new components
        (e.g., channel_embed_mode="learned" or use_ada_norm=True).

        Parameters
        ----------
        base_lr : float, optional
            Base learning rate to use. If None, uses self.config.lr.
            For DINO with linear scaling, pass the scaled LR.

        Returns
        -------
        List[Dict[str, Any]]
            List of parameter groups with different learning rates
        """
        lr = base_lr if base_lr is not None else self.config.lr
        tokenizer_lr_factor = self.tokenizer_lr_factor

        # Track assigned parameters
        assigned_params = set()
        parameter_groups = []

        # Check if student has a tokenizer
        has_tokenizer = hasattr(self.student, "backbone") and hasattr(
            self.student.backbone, "patch_embed"
        )

        if not has_tokenizer:
            warnings.warn(
                "tokenizer_lr_factor set but no patch_embed found. "
                "Using standard parameter groups."
            )
            return model_utils.get_params_groups(self.student)

        tokenizer = self.student.backbone.patch_embed

        # Get the set of pretrained parameter names (relative to tokenizer)
        # This was stored by maybe_load_channel_mixing_tokenizer_weights
        pretrained_param_names = getattr(
            self, "_pretrained_tokenizer_param_names", set()
        )

        # Separate tokenizer parameters into pretrained and newly added
        # Further separate each into regularized and non-regularized
        # Also categorize newly added params by type for detailed tracking
        pretrained_regularized = []
        pretrained_not_regularized = []
        # Newly added params categorized by type
        new_channel_embed_regularized = []
        new_channel_embed_not_regularized = []
        new_adaln_regularized = []
        new_adaln_not_regularized = []
        new_other_regularized = []
        new_other_not_regularized = []

        for name, param in tokenizer.named_parameters():
            assigned_params.add(id(param))
            is_not_regularized = (
                param.ndim <= 1
                or name.endswith(".bias")
                or "bn" in name
                or "norm" in name
            )

            if name in pretrained_param_names:
                if is_not_regularized:
                    pretrained_not_regularized.append(param)
                else:
                    pretrained_regularized.append(param)
            else:
                # Categorize newly added parameters for detailed tracking
                is_channel_embed = (
                    "pos_channel_embed" in name or "channel_embed" in name
                )
                is_adaln = "adaLN" in name or "ada_norm" in name

                if is_channel_embed:
                    if is_not_regularized:
                        new_channel_embed_not_regularized.append(param)
                    else:
                        new_channel_embed_regularized.append(param)
                elif is_adaln:
                    if is_not_regularized:
                        new_adaln_not_regularized.append(param)
                    else:
                        new_adaln_regularized.append(param)
                else:
                    if is_not_regularized:
                        new_other_not_regularized.append(param)
                    else:
                        new_other_regularized.append(param)

        # Pretrained tokenizer parameters get reduced learning rate
        if pretrained_regularized:
            parameter_groups.append(
                {
                    "params": pretrained_regularized,
                    "lr": lr * tokenizer_lr_factor,
                    "weight_decay": self.config.weight_decay,
                    "name": "tokenizer_pretrained_regularized",
                }
            )

        if pretrained_not_regularized:
            parameter_groups.append(
                {
                    "params": pretrained_not_regularized,
                    "lr": lr * tokenizer_lr_factor,
                    "weight_decay": 0.0,
                    "no_weight_decay": True,
                    "name": "tokenizer_pretrained_not_regularized",
                }
            )

        # Newly added channel embedding parameters get full learning rate
        if new_channel_embed_regularized:
            parameter_groups.append(
                {
                    "params": new_channel_embed_regularized,
                    "lr": lr,
                    "weight_decay": self.config.weight_decay,
                    "name": "tokenizer_new_channel_embed_reg",
                }
            )

        if new_channel_embed_not_regularized:
            parameter_groups.append(
                {
                    "params": new_channel_embed_not_regularized,
                    "lr": lr,
                    "weight_decay": 0.0,
                    "no_weight_decay": True,
                    "name": "tokenizer_new_channel_embed_noreg",
                }
            )

        # Newly added adaLN parameters get full learning rate
        if new_adaln_regularized:
            parameter_groups.append(
                {
                    "params": new_adaln_regularized,
                    "lr": lr,
                    "weight_decay": self.config.weight_decay,
                    "name": "tokenizer_new_adaln_reg",
                }
            )

        if new_adaln_not_regularized:
            parameter_groups.append(
                {
                    "params": new_adaln_not_regularized,
                    "lr": lr,
                    "weight_decay": 0.0,
                    "no_weight_decay": True,
                    "name": "tokenizer_new_adaln_noreg",
                }
            )

        # Other newly added tokenizer parameters get full learning rate
        if new_other_regularized:
            parameter_groups.append(
                {
                    "params": new_other_regularized,
                    "lr": lr,
                    "weight_decay": self.config.weight_decay,
                    "name": "tokenizer_new_other_reg",
                }
            )

        if new_other_not_regularized:
            parameter_groups.append(
                {
                    "params": new_other_not_regularized,
                    "lr": lr,
                    "weight_decay": 0.0,
                    "no_weight_decay": True,
                    "name": "tokenizer_new_other_noreg",
                }
            )

        # All other student parameters get standard treatment
        remaining_student_params = []
        for param in self.student.parameters():
            if id(param) not in assigned_params:
                remaining_student_params.append(param)

        # Apply standard parameter grouping logic to remaining params
        if remaining_student_params:
            regularized = []
            not_regularized = []

            for name, param in self.student.named_parameters():
                if id(param) in assigned_params:
                    continue
                if (
                    param.ndim <= 1
                    or name.endswith(".bias")
                    or "bn" in name
                    or "norm" in name
                ):
                    not_regularized.append(param)
                else:
                    regularized.append(param)

            if regularized:
                parameter_groups.append(
                    {
                        "params": regularized,
                        "lr": lr,
                        "weight_decay": self.config.weight_decay,
                        "name": "remaining_regularized",
                    }
                )

            if not_regularized:
                parameter_groups.append(
                    {
                        "params": not_regularized,
                        "lr": lr,
                        "weight_decay": 0.0,
                        "no_weight_decay": True,
                        "name": "remaining_not_regularized",
                    }
                )

        return parameter_groups

    def _append_tokenizer_decoder_param_groups(
        self, parameter_groups: List[Dict[str, Any]], lr: float
    ) -> List[Dict[str, Any]]:
        if self.tokenizer_decoder is None:
            return parameter_groups

        decoder_groups = model_utils.get_params_groups(self.tokenizer_decoder)
        for i, group in enumerate(decoder_groups):
            group["lr"] = lr
            group["name"] = f"tokenizer_decoder_{i}"
        return parameter_groups + decoder_groups

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        p = self.config.patch_size
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

        h = w = imgs.shape[2] // p
        c = imgs.shape[1]
        x = imgs.reshape(shape=(imgs.shape[0], c, h, p, w, p))
        x = torch.einsum("nchpwq->nhwpqc", x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p**2 * c))
        return x

    def compute_tokenizer_reconstruction_loss(
        self, tokenizer_tokens: torch.Tensor, images: torch.Tensor
    ) -> torch.Tensor:
        if self.tokenizer_decoder is None:
            raise ValueError(
                "Tokenizer reconstruction loss requested but tokenizer_decoder is not initialized."
            )

        pred = self.tokenizer_decoder(tokenizer_tokens)
        B, n_patches, C, patch_dim = pred.shape
        pred = pred.permute(0, 1, 3, 2).reshape(B, n_patches, patch_dim * C)
        target = self.patchify(images)

        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.0e-6) ** 0.5

        if pred.shape != target.shape:
            raise ValueError(
                f"Tokenizer reconstruction shape mismatch: pred={tuple(pred.shape)}, "
                f"target={tuple(target.shape)}."
            )

        return ((pred - target) ** 2).mean()

    def configure_optimizers(self) -> Dict[str, Any]:
        """Configure optimizers and learning rate schedulers.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing optimizer and scheduler configuration
        """
        # Compute the scaled base LR (linear scaling rule)
        scaled_base_lr = (
            self.config.lr
            * self.config.batch_size_per_gpu
            * self.trainer.world_size  # this takes into account the effective batch size over all gpus
            / 256.0
        )

        # Use tokenizer_lr_factor for pretrained tokenizer if enabled
        if self.tokenizer_lr_factor is not None and self.has_pretrained_tokenizer:
            # Use simple uniform LR factor for pretrained tokenizer params
            # Newly added tokenizer params (e.g., learned channel embeddings, adaLN) get full LR
            print("\n" + "=" * 80)
            print("Using REDUCED LEARNING RATE for PRETRAINED TOKENIZER params")
            print(f"  - Config LR: {self.config.lr}")
            print(f"  - Scaled base LR (linear scaling): {scaled_base_lr:.6f}")
            print(f"  - Tokenizer LR factor: {self.tokenizer_lr_factor}")
            print(
                f"  - Pretrained tokenizer LR: {scaled_base_lr * self.tokenizer_lr_factor:.6f}"
            )
            print(
                f"  - Newly added tokenizer params LR: {scaled_base_lr:.6f} (full LR)"
            )
            print(
                "  - Mode: Pretrained tokenizer with reduced LR, new params with full LR"
            )
            print("=" * 80 + "\n")

            # Pass scaled_base_lr to use linear scaling for all parameter groups
            parameter_groups = self._get_tokenizer_parameter_groups_with_lr_factor(
                base_lr=scaled_base_lr
            )
            parameter_groups = self._append_tokenizer_decoder_param_groups(
                parameter_groups, lr=scaled_base_lr
            )

            # Log the learning rates for each group
            print("Parameter groups with learning rates:")
            for i, group in enumerate(parameter_groups):
                group_name = group.get("name", f"group_{i}")
                num_params = sum(p.numel() for p in group["params"])
                lr = group["lr"]
                wd = group.get("weight_decay", "default")
                print(
                    f"  {group_name:40s}: lr={lr:.6f}, num_params={num_params:,}, weight_decay={wd}"
                )
            print("=" * 80 + "\n")

            optimizer = torch.optim.AdamW(
                parameter_groups,
                lr=scaled_base_lr,  # Required for scheduler to compute correct multipliers
            )

        else:
            if (
                self.tokenizer_lr_factor is not None
                and not self.has_pretrained_tokenizer
            ):
                print(
                    "\nWARNING: tokenizer_lr_factor set but no pretrained tokenizer found."
                )
                print("Using standard optimizer configuration.\n")
            parameter_groups = self._append_tokenizer_decoder_param_groups(
                model_utils.get_params_groups(self.student), lr=self.config.lr
            )
            optimizer = torch.optim.AdamW(parameter_groups, lr=self.config.lr)

        # Learning rate scheduler
        lr_schedule = model_utils.cosine_scheduler_multi_gpu(
            self.config.lr
            * self.config.batch_size_per_gpu
            * self.trainer.world_size  # this takes into account the effective batch size over all gpus
            / 256.0,  # linear scaling rule
            self.config.min_lr * self.trainer.world_size,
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

    def initialize_wd_scheduler_multi_gpu(self) -> None:
        """Initialize weight decay scheduler for multi-GPU training."""
        self.wd_schedule = model_utils.cosine_scheduler_multi_gpu(
            self.config.weight_decay,
            self.config.weight_decay_end,
            self.config.epochs,
            model_utils.get_n_batches_per_epoch(self.trainer.datamodule),
            self.trainer.world_size,
        )

    def initialize_momentum_scheduler_multi_gpu(self) -> None:
        """Initialize momentum scheduler for multi-GPU training.

        Uses a fixed starting momentum (DINOv2-style), without scaling by
        world_size. The cosine schedule goes from momentum_teacher → 1.0.
        """
        m_start = self.config.momentum_teacher
        self.momentum_schedule = model_utils.cosine_scheduler_multi_gpu(
            m_start,
            1,
            self.config.epochs,
            model_utils.get_n_batches_per_epoch(self.trainer.datamodule),
            self.trainer.world_size,
        )

    def forward(
        self,
        x: Dict[str, torch.Tensor],
        *,
        return_all_embeddings: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """Forward pass through the model.

        Parameters
        ----------
        x : Dict[str, torch.Tensor]
            Input dictionary containing 'images' and optionally 'n_channels'
        return_all_embeddings : bool, optional
            Whether to return all embeddings, by default False

        Returns
        -------
        Union[torch.Tensor, Tuple[torch.Tensor, ...]]
            Model output tensor(s)
        """
        n_real_channels = x.get("n_channels", None)
        channel_offset = x.get("channel_offset", None)

        if self.pretrain:
            # Note: Multi-crop training does not currently support n_real_channels
            # as crops are concatenated by resolution, losing sample correspondence.
            # For single-dataset pretraining this is fine; for multi-dataset with
            # varying channels, consider running each dataset separately.
            return self.student(
                x["images"],
            )

        else:
            return self.student(
                x["images"],
                return_all_embeddings=return_all_embeddings,
                n_real_channels=n_real_channels,
                channel_offset=channel_offset,
            )

    def _get_ibot_patch_tokens(self, all_tokens: torch.Tensor) -> torch.Tensor:
        """Return spatial patch tokens, excluding CLS and memory/register tokens."""
        num_extra_tokens = 1 + self.num_memory_tokens
        num_patches = all_tokens.shape[1] - num_extra_tokens
        if num_patches <= 0:
            raise ValueError(
                f"iBOT requires patch tokens, got {all_tokens.shape[1]} tokens "
                f"with {num_extra_tokens} extra tokens"
            )
        return all_tokens[:, num_extra_tokens:]

    def on_train_start(self) -> None:
        """Recalculate the DINOLoss teacher temp schedule using trainer.world_size.

        DINOLoss is created in __init__ with placeholder schedule values (so it is
        registered as a submodule for trainer/all_gather access). Here we replace
        the schedule with the correct one based on the true world_size.
        """
        effective_batch_size = self.config.batch_size_per_gpu * self.trainer.world_size
        iters_per_epoch = (
            self._dataset_size + effective_batch_size - 1
        ) // effective_batch_size
        warmup_teacher_temp_iters = (
            self.config.warmup_teacher_temp_epochs * iters_per_epoch
        )
        total_iters = self.config.epochs * iters_per_epoch
        print(
            f"[DINO] Teacher temp schedule: world_size={self.trainer.world_size}, "
            f"effective_bs={effective_batch_size}, "
            f"iters_per_epoch={iters_per_epoch}, "
            f"warmup_teacher_temp_iters={warmup_teacher_temp_iters}, "
            f"total_iters={total_iters}"
        )
        warmup_schedule = np.linspace(
            self.config.warmup_teacher_temp,
            self.config.teacher_temp,
            warmup_teacher_temp_iters,
        )
        constant_schedule = (
            np.ones(total_iters - warmup_teacher_temp_iters) * self.config.teacher_temp
        )
        self.dino_loss.teacher_temp_schedule = np.concatenate(
            [warmup_schedule, constant_schedule]
        )

    def _common_step(
        self, batch: Dict[str, torch.Tensor], batch_idx: int, mode: str = "train"
    ) -> torch.Tensor:
        """Common step for training and validation.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Input batch dictionary
        batch_idx : int
            Batch index
        mode : str, optional
            Mode of operation ('train' or 'val'), by default "train"

        Returns
        -------
        torch.Tensor
            Loss value
        """
        # Initialize momentum and weight decay schedulers in first step of training,
        # so that they do not need to be recalculated in every training step.
        if not self.schedules_are_initialized:
            self.initialize_momentum_scheduler_multi_gpu()
            self.initialize_wd_scheduler_multi_gpu()
            self.schedules_are_initialized = True

        # Update schedulers
        # Clamp step to valid range to handle slight variations in iterations per epoch
        model_utils.set_weight_decay(
            self.trainer.optimizers[0],
            self.wd_schedule[min(self.global_step, len(self.wd_schedule) - 1)],
        )
        for param_group in self.trainer.optimizers[0].param_groups:
            param_group["m"] = self.momentum_schedule[
                min(self.global_step, len(self.momentum_schedule) - 1)
            ]

        # Forward pass
        # Extract channel info from batch for multi-dataset support
        n_real_channels = batch.get("n_channels", None)
        channel_offset = batch.get("channel_offset", None)

        with torch.no_grad():
            teacher_output = self.teacher(
                x=batch["images"][:2],
                n_real_channels=n_real_channels,
                channel_offset=channel_offset,
            )  # Only the 2 global views pass through the teacher

            # Reverse teacher crops for cross-view matching (DINOv2 approach)
            # Split into 2 crops, reverse order, then concatenate
            # This ensures crop_A student learns from crop_B teacher (and vice versa)
            teacher_output_chunks = teacher_output.chunk(2)
            teacher_output = torch.cat(
                (teacher_output_chunks[1], teacher_output_chunks[0])
            )

        student_output = self.student(
            batch["images"],
            n_real_channels=n_real_channels,
            channel_offset=channel_offset,
            return_tokenizer_output=self.use_tokenizer_reconstruction_loss,
        )
        global_crop_dimensions = int(
            student_output.shape[0] / (2 + self.config.local_crops_number) * 2
        )
        n_local_crops_loss_terms = max(2 * self.config.local_crops_number, 1)
        n_global_crops_loss_terms = 2

        # Get current teacher temperature from iteration-based schedule
        teacher_temp = self.dino_loss.get_teacher_temp(self.global_step)

        # Center teacher prototypes
        if self.config.centering == "sinkhorn_knopp":
            teacher_dino_softmaxed_centered = self.dino_loss.sinkhorn_knopp_teacher(
                teacher_output, teacher_temp=teacher_temp
            )
            self.dino_loss.update_center(teacher_output)
        else:
            teacher_dino_softmaxed_centered = self.dino_loss.softmax_center_teacher(
                teacher_output, teacher_temp
            )
            self.dino_loss.update_center(teacher_output)

        # Reshape for global and local crops: [batch*2, out_dim] -> [2, batch, out_dim]
        teacher_dino_softmaxed_centered_list = teacher_dino_softmaxed_centered.view(
            2, -1, teacher_dino_softmaxed_centered.shape[-1]
        )

        # Compute global dino loss (DINOv2 approach: process global crops together)
        loss_scales = 2  # Accounts for processing both global crops together

        dino_loss_global = (
            self.dino_loss(
                student_output_list=[
                    student_output[:global_crop_dimensions]
                ],  # Single tensor [batch*2, out_dim]
                teacher_out_softmaxed_centered_list=[
                    teacher_dino_softmaxed_centered_list.flatten(0, 1)
                ],  # Flatten to [batch*2, out_dim]
            )
            * loss_scales  # Multiply by 2 to account for both global crop pairs
            / (n_global_crops_loss_terms + n_local_crops_loss_terms)
        )

        # Compute local dino loss
        if self.config.local_crops_number > 0:
            dino_loss_local = self.dino_loss(
                student_output_list=student_output[global_crop_dimensions:].chunk(
                    self.config.local_crops_number
                ),
                teacher_out_softmaxed_centered_list=teacher_dino_softmaxed_centered_list,  # [2, batch, out_dim]
            ) / (n_global_crops_loss_terms + n_local_crops_loss_terms)
        else:
            dino_loss_local = 0.0

        # Apply DINO loss weight
        dino_loss_weight = getattr(self.config, "dino_loss_weight", 1.0)
        loss = dino_loss_weight * (dino_loss_global + dino_loss_local)

        # Log DINO loss separately
        for scope, dino_loss in zip(
            ["global", "local"], [dino_loss_global, dino_loss_local]
        ):
            self.log(
                f"{mode}_{scope}_dino_loss",
                dino_loss,
                prog_bar=True,
                on_step=True,
                on_epoch=True,
                batch_size=(self.config.batch_size_per_gpu * self.trainer.world_size),
            )

        # Add iBOT loss if enabled
        if self.config.do_ibot:
            # Get patch tokens from student and teacher backbones
            # Use both global views for iBOT
            ibot_loss = 0.0

            for i in range(2):
                # iBOT requires a dense spatial patch grid for block-mask sampling.
                # Empty-patch removal shortens/pads sequences and returns token_valid_mask;
                # if ignored here, iBOT can train on synthetic padded tokens.
                backbone_kwargs = {
                    "return_all_embeddings": True,
                    "exclude_empty_patches": False,
                }
                if n_real_channels is not None:
                    backbone_kwargs["n_real_channels"] = n_real_channels
                if channel_offset is not None:
                    backbone_kwargs["channel_offset"] = channel_offset

                with torch.no_grad():
                    teacher_backbone_out = self.teacher.backbone(
                        x=batch["images"][i],
                        **backbone_kwargs,
                    )
                    # backbone returns (embeddings, token_valid_mask) tuple
                    teacher_all_tokens = (
                        teacher_backbone_out[0]
                        if isinstance(teacher_backbone_out, tuple)
                        else teacher_backbone_out
                    )

                student_backbone_out = self.student.backbone(
                    x=batch["images"][i],
                    **backbone_kwargs,
                )
                student_all_tokens = (
                    student_backbone_out[0]
                    if isinstance(student_backbone_out, tuple)
                    else student_backbone_out
                )
                student_patch_tokens = self._get_ibot_patch_tokens(student_all_tokens)
                teacher_patch_tokens = self._get_ibot_patch_tokens(teacher_all_tokens)
                if student_patch_tokens.shape[1] != teacher_patch_tokens.shape[1]:
                    raise ValueError(
                        "Student and teacher iBOT patch-token counts differ: "
                        f"{student_patch_tokens.shape[1]} vs {teacher_patch_tokens.shape[1]}"
                    )

                # Create block-based masks for iBOT using DINOv2-style batch masking
                batch_size, num_patches = student_patch_tokens.shape[:2]

                # DINOv2-style batch masking: determine which samples get masked
                n_samples_masked = int(
                    batch_size * self.config.ibot["mask_probability"]
                )

                # Create progressive masking ratios across batch
                mask_ratio_min, mask_ratio_max = self.config.ibot["mask_ratio_min_max"]
                probs = torch.linspace(
                    mask_ratio_min, mask_ratio_max, n_samples_masked + 1
                )

                # Randomize which samples get masked
                sample_order = torch.randperm(batch_size)

                # Generate block-based masks for each sample in batch
                student_masks_flat = torch.zeros(
                    batch_size, num_patches, device=student_patch_tokens.device
                )

                for b in range(batch_size):
                    sample_idx = sample_order[b].item()

                    if b < n_samples_masked:
                        # Progressive masking for masked samples
                        prob_min = probs[b].item()
                        prob_max = probs[b + 1].item()
                        mask_ratio = (
                            torch.rand(1).item() * (prob_max - prob_min) + prob_min
                        )
                        num_masked_patches = int(num_patches * mask_ratio)

                        # Create a square grid that approximates the patch layout
                        approx_grid_size = int(math.ceil(math.sqrt(num_patches)))

                        # Generate block-based mask using MaskingGenerator
                        temp_masking_generator = MaskingGenerator(
                            input_size=(approx_grid_size, approx_grid_size),
                            min_num_patches=4,
                            max_num_patches=int(
                                0.5 * approx_grid_size * approx_grid_size
                            ),
                            min_aspect=0.3,
                            max_aspect=None,
                        )

                        # Generate mask and truncate/pad to match actual number of patches
                        mask_2d = temp_masking_generator(num_masked_patches)
                        mask_flat = torch.from_numpy(mask_2d.flatten()).half()

                        # Ensure mask size matches the actual number of patches
                        if len(mask_flat) >= num_patches:
                            student_masks_flat[sample_idx] = mask_flat[:num_patches].to(
                                student_patch_tokens.device
                            )
                        else:
                            # Pad with zeros if mask is too small
                            temp_mask = torch.zeros(
                                num_patches, device=student_patch_tokens.device
                            )
                            temp_mask[: len(mask_flat)] = mask_flat.to(
                                student_patch_tokens.device
                            )
                            student_masks_flat[sample_idx] = temp_mask

                # Extract only masked patches for efficient iBOT computation
                # This follows DINOv2's approach: only process masked patches through heads
                batch_size, num_patches, embed_dim = student_patch_tokens.shape

                # Flatten patches for indexing
                student_patches = student_patch_tokens.reshape(
                    batch_size * num_patches, embed_dim
                )
                teacher_patches = teacher_patch_tokens.reshape(
                    batch_size * num_patches, embed_dim
                )

                # Get flat indices of masked patches across the batch
                # student_masks_flat shape: [batch, num_patches]
                masked_indices_list = []
                for b in range(batch_size):
                    mask_b = student_masks_flat[b]
                    masked_positions = torch.nonzero(mask_b, as_tuple=True)[0]
                    if len(masked_positions) > 0:
                        # Convert to global indices in flattened [batch*num_patches] tensor
                        global_indices = b * num_patches + masked_positions
                        masked_indices_list.append(global_indices)

                # Skip if no patches are masked
                if len(masked_indices_list) == 0:
                    continue

                masked_indices_flat = torch.cat(masked_indices_list)
                n_masked_patches_total = len(masked_indices_flat)

                # Extract only masked patches
                student_patches_masked = torch.index_select(
                    student_patches, dim=0, index=masked_indices_flat
                )
                teacher_patches_masked = torch.index_select(
                    teacher_patches, dim=0, index=masked_indices_flat
                )

                # Pass only masked patches through heads (2x efficiency gain)
                student_output_for_ibot = self.student.head(
                    student_patches_masked
                )  # [n_masked_total, out_dim]
                teacher_output_for_ibot = self.teacher.head(
                    teacher_patches_masked
                )  # [n_masked_total, out_dim]

                # Center teacher features using Sinkhorn-Knopp
                teacher_output_for_ibot = self.ibot_loss.sinkhorn_knopp_teacher(
                    teacher_output_for_ibot,
                    teacher_temp=teacher_temp,
                    n_masked_patches_tensor=student_masks_flat.sum().int(),
                )

                # Compute iBOT loss using optimized forward_masked
                crop_ibot_loss = self.ibot_loss.forward_masked(
                    student_patch_tokens_masked=student_output_for_ibot,
                    teacher_patch_tokens_masked=teacher_output_for_ibot,
                    student_masks_flat=student_masks_flat.bool(),  # Convert to bool for indexing
                    n_masked_patches=n_masked_patches_total,
                    masks_weight=None,  # Let function compute from mask
                )
                ibot_loss += crop_ibot_loss

            # Average the iBOT loss over the two global crops
            ibot_loss = ibot_loss / 2.0

            loss += self.ibot_loss_weight * ibot_loss

            # Log iBOT loss with DINOv2-style display normalization (divide by 2)
            self.log(
                f"{mode}_ibot_loss",
                ibot_loss / 2,  # Display normalization like DINOv2
                prog_bar=True,
                on_step=True,
                on_epoch=True,
                batch_size=(self.config.batch_size_per_gpu * self.trainer.world_size),
            )

        # Add KoLeo loss if enabled
        if self.config.do_koleo:
            # Apply a small weight to KoLeo loss (typical value from DINOv2)
            koleo_weight = getattr(self.config, "koleo_weight", 0.003)
            # Use cached CLS tokens from the main student forward pass
            # Global crops are the first 2 entries in the cached list
            cached_cls = self.student._cached_cls_tokens
            koleo_loss = koleo_weight * sum(
                self.koleo_loss(cached_cls[i]) for i in range(2)
            )  # we don't apply koleo loss between cls tokens of a same image
            loss += koleo_loss

            self.log(
                f"{mode}_koleo_loss",
                koleo_loss,
                prog_bar=True,
                on_step=True,
                on_epoch=True,
                batch_size=(self.config.batch_size_per_gpu * self.trainer.world_size),
            )

        if self.use_tokenizer_reconstruction_loss:
            cached_tokenizer_outputs = self.student._cached_tokenizer_outputs
            if len(cached_tokenizer_outputs) < 2:
                raise ValueError(
                    "Tokenizer reconstruction loss needs cached tokenizer outputs "
                    "for the two global student crops."
                )
            tokenizer_reconstruction_loss = (
                sum(
                    self.compute_tokenizer_reconstruction_loss(
                        cached_tokenizer_outputs[i], batch["images"][i]
                    )
                    for i in range(2)
                )
                / 2.0
            )
            loss += (
                self.tokenizer_reconstruction_loss_weight
                * tokenizer_reconstruction_loss
            )

            self.log(
                f"{mode}_tokenizer_reconstruction_loss",
                tokenizer_reconstruction_loss,
                prog_bar=True,
                on_step=True,
                on_epoch=True,
                batch_size=(self.config.batch_size_per_gpu * self.trainer.world_size),
            )

        # EMA update for the teacher
        with torch.no_grad():
            m = self.momentum_schedule[
                min(self.global_step, len(self.momentum_schedule) - 1)
            ]  # momentum parameter
            for param_q, param_k in zip(
                self.student.parameters(), self.teacher.parameters()
            ):
                param_k.data.mul_(m).add_((1 - m) * param_q.detach().data)

        # Logging
        self.log(
            f"{mode}_total_loss",
            loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=(self.config.batch_size_per_gpu * self.trainer.world_size),
        )
        self.log(
            "teacher_temp",
            teacher_temp,
            prog_bar=True,
            on_step=True,
            on_epoch=False,
            batch_size=(self.config.batch_size_per_gpu * self.trainer.world_size),
        )
        self.log(
            "lr",
            self.trainer.optimizers[0].param_groups[0]["lr"],
            prog_bar=True,
            on_step=True,
            on_epoch=False,
            batch_size=(self.config.batch_size_per_gpu * self.trainer.world_size),
        )
        self.log(
            "m",
            self.trainer.optimizers[0].param_groups[0]["m"],
            prog_bar=True,
            on_step=True,
            on_epoch=False,
            batch_size=(self.config.batch_size_per_gpu * self.trainer.world_size),
        )
        self.log(
            "weight_decay",
            self.trainer.optimizers[0].param_groups[0]["weight_decay"],
            prog_bar=True,
            on_step=True,
            on_epoch=False,
            batch_size=(self.config.batch_size_per_gpu * self.trainer.world_size),
        )

        # Log learning rates for different parameter groups (useful for tracking
        # that newly initialized params like pos_channel_embed/adaLN get full LR)
        # Only log periodically to avoid overhead
        if self.global_step % 100 == 0:
            batch_size = self.config.batch_size_per_gpu * self.trainer.world_size
            self._log_parameter_group_lrs(batch_size=batch_size)
            self._log_tokenizer_weight_norms(batch_size=batch_size)

        return loss

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        """Clip the gradients and freeze the last layer, between backward and the update."""
        if self.config.clip_grad:
            param_norms = model_utils.clip_gradients(
                self.student, self.config.clip_grad
            )
            if self.tokenizer_decoder is not None:
                param_norms.extend(
                    model_utils.clip_gradients(
                        self.tokenizer_decoder, self.config.clip_grad
                    )
                )
            self.log("grad_norm_max", max(param_norms), on_step=True, on_epoch=False)

        model_utils.cancel_gradients_last_layer(
            self.current_epoch, self.student, self.config.freeze_last_layer
        )

    def training_step(
        self, batch: Dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """Training step.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Input batch dictionary
        batch_idx : int
            Batch index

        Returns
        -------
        torch.Tensor
            Loss value
        """
        return self._common_step(batch, batch_idx, mode="train")

    def validation_step(
        self, batch: Dict[str, torch.Tensor], batch_idx: int
    ) -> Dict[str, torch.Tensor]:
        """Validation step.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Input batch dictionary
        batch_idx : int
            Batch index

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary containing loss and optionally embeddings/labels for probe
        """
        images = batch["images"]
        is_multi_crop = isinstance(images, (list, tuple))

        # Only compute DINO loss if multi-crop format; otherwise skip (use probe metrics)
        if is_multi_crop:
            loss = self._common_step(batch, batch_idx, mode="val")
            image_for_embedding = images[0]
        else:
            loss = torch.tensor(0.0, device=self.device)
            image_for_embedding = images

        # Collect embeddings for running probe if enabled
        if getattr(self.config, "run_probe", False) and "label" in batch:
            with torch.no_grad():
                # Use student backbone (not projection head) for embeddings
                # Extract CLS token embeddings from backbone (384 dims for vit_small)
                n_real_channels = batch.get("n_channels", None)
                channel_offset = batch.get("channel_offset", None)
                backbone_output = self.student.backbone(
                    x=image_for_embedding,
                    n_real_channels=n_real_channels,
                    channel_offset=channel_offset,
                    return_all_embeddings=True,  # Extract the CLS token below
                )
                # Handle tuple output from some models (e.g., XCiT)
                if isinstance(backbone_output, tuple):
                    backbone_output = backbone_output[0]

                if backbone_output.dim() == 3:
                    embeddings = backbone_output[:, 0]  # CLS token
                else:
                    embeddings = backbone_output

                # Filter embeddings and labels for valid labels only
                valid_labels = batch["label"] != -1
                embeddings = embeddings[valid_labels]
                labels = batch["label"][valid_labels]

                output = {
                    "loss": loss,
                    "embeddings": embeddings.detach(),
                    "labels": labels.detach(),
                }
                self._validation_step_outputs.append(output)
                return output

        return {"loss": loss}

    def _gather_validation_outputs(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Gather validation embeddings and labels from all GPUs.

        In DDP training, each GPU processes a portion of the validation data.
        This method gathers embeddings/labels from all GPUs so the probe
        can be trained on the complete validation set.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            (all_embeddings, all_labels)
        """
        val_outputs = self._validation_step_outputs

        # Check if we have outputs with embeddings
        if not val_outputs or "embeddings" not in val_outputs[0]:
            empty_emb = torch.empty(0, self.embed_dim, device=self.device)
            empty_lab = torch.empty(0, device=self.device, dtype=torch.long)
            return empty_emb, empty_lab

        # Concatenate local outputs
        local_embeddings = torch.cat([x["embeddings"] for x in val_outputs]).float()
        local_labels = torch.cat([x["labels"] for x in val_outputs])

        # Single GPU - no gathering needed
        if self.trainer.world_size == 1:
            return local_embeddings, local_labels

        # Multi-GPU: all_gather requires identical tensor shapes across ranks.
        # After label filtering (label != -1), ranks may have different counts.
        # Pad to the max size across ranks, gather, then trim.
        local_n = torch.tensor(
            [local_embeddings.shape[0]], device=self.device, dtype=torch.long
        )
        all_sizes = self.all_gather(local_n).view(-1)  # [world_size]
        max_n = int(all_sizes.max().item())

        pad_n = max_n - local_embeddings.shape[0]
        if pad_n > 0:
            local_embeddings = F.pad(local_embeddings, (0, 0, 0, pad_n))
            local_labels = F.pad(local_labels, (0, pad_n), value=-1)

        gathered_emb = self.all_gather(local_embeddings)  # [world_size, max_n, D]
        gathered_lab = self.all_gather(local_labels)  # [world_size, max_n]

        # Trim padding per rank and concatenate
        emb_chunks, lab_chunks = [], []
        for i, sz in enumerate(all_sizes.tolist()):
            emb_chunks.append(gathered_emb[i, :sz])
            lab_chunks.append(gathered_lab[i, :sz])

        all_embeddings = torch.cat(emb_chunks, dim=0)
        all_labels = torch.cat(lab_chunks, dim=0)

        return all_embeddings, all_labels

    def set_probe_dataloader(
        self,
        train_dataloader: torch.utils.data.DataLoader,
        val_dataloader: torch.utils.data.DataLoader,
    ) -> None:
        """Set external labeled dataloaders for probe evaluation.

        Use this when SSL training data has no labels (e.g., exclude_labeled=True)
        but you want online probe evaluation using a separate labeled dataset.
        The probe extracts CLS features from these dataloaders instead of
        collecting from the SSL validation step.
        """
        self._probe_dataloader = {
            "train": train_dataloader,
            "val": val_dataloader,
        }

    def _extract_probe_features(self) -> tuple:
        """Extract CLS features from the external probe dataloaders.

        Returns (train_X, train_y, val_X, val_y) as numpy arrays, or four None
        values if there is no probe dataloader.
        """
        if self._probe_dataloader is None:
            return None, None, None, None

        self.eval()
        results = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for split_name, loader in self._probe_dataloader.items():
                all_X, all_y = [], []
                for batch in loader:
                    for key in batch:
                        if isinstance(batch[key], torch.Tensor):
                            batch[key] = batch[key].to(self.device)
                    # Extract CLS features through the student backbone.
                    backbone_kwargs = dict(
                        x=batch["images"],
                        n_real_channels=batch.get("n_channels", None),
                        channel_offset=batch.get("channel_offset", None),
                    )

                    output = self.student.backbone(**backbone_kwargs)
                    if isinstance(output, tuple):
                        output = output[0]

                    if output.dim() == 3:
                        cls = output[:, 0]
                    else:
                        cls = output
                    cls = nn.functional.normalize(cls.float(), dim=1, p=2)
                    valid = batch["label"] != -1
                    all_X.append(cls[valid].cpu())
                    all_y.append(batch["label"][valid].cpu())
                if all_X:
                    results[split_name] = (
                        torch.cat(all_X).numpy(),
                        torch.cat(all_y).numpy(),
                    )
                else:
                    results[split_name] = (np.empty((0, self.embed_dim)), np.empty(0))
        self.train()
        return (
            results.get("train", (None, None))[0],
            results.get("train", (None, None))[1],
            results.get("val", (None, None))[0],
            results.get("val", (None, None))[1],
        )

    def on_validation_epoch_end(self) -> None:
        """Run the linear probe evaluation at end of validation epoch if enabled.

        Trains one linear probe on the embeddings and labels collected in
        validation_step and logs its metrics as val_probe/combined/<metric>.

        When an external probe dataloader is set (via set_probe_dataloader),
        uses that for feature extraction instead of the SSL validation outputs.
        """
        if not getattr(self.config, "run_probe", False):
            return

        # Skip during sanity check (insufficient data) - synchronized across all ranks
        if self.trainer.sanity_checking:
            return

        # Check if we should run probe this epoch - must be synchronized across all ranks
        probe_frequency = getattr(self.config, "probe_frequency", 1)
        if self.current_epoch % probe_frequency != 0:
            self._validation_step_outputs.clear()
            return

        # If external probe dataloader is set, use it (only on rank 0)
        if self._probe_dataloader is not None:
            all_probe_metrics = {}
            if self.trainer.is_global_zero:
                train_X, train_y, val_X, val_y = self._extract_probe_features()
                if train_X is not None and len(train_X) >= 10 and len(val_X) >= 10:
                    try:
                        # Choose C on the dedicated validation split
                        best_C, best_score = 1.0, 0
                        for C in [0.01, 0.1, 1.0, 10.0, 100.0]:
                            clf = LogisticRegression(
                                C=C, max_iter=1000, random_state=42
                            )
                            clf.fit(train_X, train_y)
                            score = f1_score(val_y, clf.predict(val_X), average="macro")
                            if score > best_score:
                                best_score, best_C = score, C

                        clf = LogisticRegression(
                            C=best_C, max_iter=1000, random_state=42
                        )
                        clf.fit(train_X, train_y)
                        val_pred = clf.predict(val_X)

                        all_probe_metrics = {
                            "combined/f1_macro": float(
                                f1_score(val_y, val_pred, average="macro")
                            ),
                            "combined/balanced_accuracy": float(
                                balanced_accuracy_score(val_y, val_pred)
                            ),
                            "combined/mcc": float(matthews_corrcoef(val_y, val_pred)),
                        }
                    except Exception as e:
                        warnings.warn(f"External probe failed: {e}")

            # Broadcast metrics from rank 0
            metric_names = [
                "combined/f1_macro",
                "combined/balanced_accuracy",
                "combined/mcc",
            ]
            if self.trainer.world_size > 1:
                values = torch.tensor(
                    [all_probe_metrics.get(n, float("nan")) for n in metric_names],
                    device=self.device,
                )
                dist.broadcast(values, src=0)
                all_probe_metrics = {
                    n: v.item()
                    for n, v in zip(metric_names, values)
                    if not np.isnan(v.item())
                }

            for metric_name, value in all_probe_metrics.items():
                self.log(
                    f"val_probe/{metric_name}",
                    value,
                    prog_bar=metric_name.endswith("balanced_accuracy"),
                    sync_dist=False,
                    rank_zero_only=False,
                )

            self._validation_step_outputs.clear()
            return

        # Standard path: gather embeddings and labels from ALL GPUs
        # This ensures the probe is trained on the full validation set, not just rank 0's portion
        all_embeddings, all_labels = self._gather_validation_outputs()

        # Initialize probe metrics dict (populated on rank 0, broadcast to others)
        all_probe_metrics = {}

        # Compute probe only on rank 0 (with gathered data from all GPUs)
        if self.trainer.is_global_zero and all_embeddings.shape[0] > 0:
            combined_metrics = self._train_and_evaluate_probe(
                all_embeddings.cpu().numpy(), all_labels.cpu().numpy()
            )
            all_probe_metrics = {
                f"combined/{k}": v for k, v in combined_metrics.items()
            }

        # Broadcast metrics from rank 0 to all ranks so ModelCheckpoint can find them
        all_probe_metrics = self._broadcast_probe_metrics(all_probe_metrics)

        # Log metrics on all ranks (required for ModelCheckpoint to find the metric)
        # rank_zero_only=True ensures only rank 0 logs to wandb
        for metric_name, value in all_probe_metrics.items():
            self.log(
                f"val_probe/{metric_name}",
                value,
                sync_dist=True,  # Redundant (already broadcast) but silences Lightning warning
                rank_zero_only=True,
            )

        # Clear stored outputs on all ranks
        self._validation_step_outputs.clear()

    def _train_and_evaluate_probe(
        self, embeddings: np.ndarray, labels: np.ndarray
    ) -> Dict[str, float]:
        """
        Train and evaluate a linear probe on validation embeddings.

        Parameters
        ----------
        embeddings : np.ndarray
            Embeddings from validation set, shape [n_samples, embed_dim]
        labels : np.ndarray
            Labels from validation set, shape [n_samples]

        Returns
        -------
        Dict[str, float]
            Dictionary with probe metrics (f1_macro, balanced_accuracy, mcc)
        """

        # Split validation set for probe training (70/30)
        X_train, X_test, y_train, y_test = train_test_split(
            embeddings,
            labels,
            test_size=0.3,
            stratify=labels,
            random_state=42,
        )

        # Standardize features
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # Train probe with fixed hyperparameters
        probe_C = getattr(self.config, "probe_C", 1.0)
        probe_max_iter = getattr(self.config, "probe_max_iter", 5000)
        probe = LogisticRegression(
            C=probe_C,
            penalty="l2",
            max_iter=probe_max_iter,
            tol=1e-4,
            solver="lbfgs",
            random_state=42,
            n_jobs=-1,
        )
        probe.fit(X_train, y_train)

        # Evaluate
        y_pred = probe.predict(X_test)

        return {
            "f1_macro": f1_score(y_test, y_pred, average="macro"),
            "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
            "mcc": matthews_corrcoef(y_test, y_pred),
        }

    def _broadcast_probe_metrics(self, metrics: Dict[str, float]) -> Dict[str, float]:
        """
        Broadcast probe metrics from rank 0 to all ranks for DDP training.

        Since ModelCheckpoint needs access to metrics on all ranks, we must broadcast
        the computed metrics. Uses NaN to mark missing metrics (e.g., if no labeled
        validation samples were collected and no probe was trained).

        Parameters
        ----------
        metrics : Dict[str, float]
            Metrics computed on rank 0 (empty dict on other ranks)

        Returns
        -------
        Dict[str, float]
            Metrics available on all ranks (with NaN values filtered out)
        """
        if self.trainer.world_size == 1:
            return metrics

        # All ranks must use the same ordered list so broadcast tensor indices align
        metric_names = [
            "combined/f1_macro",
            "combined/balanced_accuracy",
            "combined/mcc",
        ]

        # Create tensor with metric values (use NaN for missing)
        metric_values = torch.tensor(
            [metrics.get(name, float("nan")) for name in metric_names],
            device=self.device,
            dtype=torch.float32,
        )

        dist.broadcast(metric_values, src=0)

        # Reconstruct dict, filtering out NaN values (missing metrics)
        result = {}
        for name, value in zip(metric_names, metric_values.tolist()):
            if not math.isnan(value):
                result[name] = value

        return result
