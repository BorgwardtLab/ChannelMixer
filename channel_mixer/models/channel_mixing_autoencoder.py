from typing import Optional, Dict, Any, Type
from functools import partial

import torch
import torch.nn as nn
import lightning as L

from channel_mixer.models import vision_transformer as vits
from channel_mixer.models import model_utils
from channel_mixer.models.model_utils import trunc_normal_


class ChannelMixingDecoder(nn.Module):
    """Transformer-based decoder for ChannelMixingAutoEncoder.

    Reconstructs all channel values per patch from channel_cls_token.

    Parameters
    ----------
    encoder_embed_dim : int
        Embedding dimension of the encoder
    decoder_embed_dim : int
        Embedding dimension of the decoder
    n_channels : int
        Number of channels to reconstruct
    img_size : int, optional
        Input image size, by default 224
    patch_size : int, optional
        Size of each patch, by default 16
    decoder_depth : int, optional
        Number of decoder transformer blocks, by default 4
    decoder_num_heads : int, optional
        Number of attention heads in decoder, by default 8
    mlp_ratio : float, optional
        Ratio of MLP hidden dim to embedding dim, by default 4.0
    drop_rate : float, optional
        Dropout rate, by default 0.0
    attn_drop_rate : float, optional
        Attention dropout rate, by default 0.0
    drop_path_rate : float, optional
        Stochastic depth rate, by default 0.0
    norm_layer : Type[nn.Module], optional
        Normalization layer type, by default partial(nn.LayerNorm, eps=1e-6)
    """

    def __init__(
        self,
        encoder_embed_dim: int,
        decoder_embed_dim: int,
        n_channels: int,
        img_size: int = 224,
        patch_size: int = 16,
        decoder_depth: int = 4,
        decoder_num_heads: int = 8,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        norm_layer: Type[nn.Module] = partial(nn.LayerNorm, eps=1e-6),
    ) -> None:
        super().__init__()
        self.decoder_embed = nn.Linear(encoder_embed_dim, decoder_embed_dim, bias=True)
        self.n_channels = n_channels
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, n_channels, decoder_embed_dim),
            requires_grad=True,
        )
        # Layer-wise drop path as in MAE
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, decoder_depth)]
        self.decoder_blocks = nn.ModuleList(
            [
                vits.Block(
                    decoder_embed_dim,
                    decoder_num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                )
                for i in range(decoder_depth)
            ]
        )
        self.decoder_norm = norm_layer(decoder_embed_dim)
        # Predicts the pixels of one channel's patch per decoder token
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size**2, bias=True)

        self._initialize_weights(img_size, patch_size)

    def _initialize_weights(self, img_size, patch_size):
        n_patches = (img_size // patch_size) ** 2
        trunc_normal_(self.decoder_pos_embed, std=0.02)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, channel_cls_tokens: torch.Tensor) -> torch.Tensor:
        """Decode channel CLS tokens to reconstructed patches.

        Parameters
        ----------
        channel_cls_tokens : torch.Tensor
            Channel CLS tokens of shape (B, n_patches, encoder_embed_dim)

        Returns
        -------
        torch.Tensor
            Reconstructed patches of shape (B, n_patches, n_channels, patch_size**2)
        """
        x = self.decoder_embed(
            channel_cls_tokens
        )  # to x shape: [B, n_patches, decoder_embed_dim]
        B, n_patches, D = x.shape
        # Repeat channel_cls_tokens n_channel times
        x = x.unsqueeze(2)  # [B, n_patches, 1, decoder_embed_dim]
        x = x.repeat(1, 1, self.n_channels, 1)  # [B, n_patches, C, decoder_embed_dim]
        x = x.reshape(B * n_patches, self.n_channels, D)
        # Add positional embeddings
        x = x + self.decoder_pos_embed
        # Transformer decoder
        for layer in self.decoder_blocks:
            x = layer(x)
        x = self.decoder_norm(x)
        # Predict all channels at each patch from [CLS] token at each position
        pred = self.decoder_pred(x)  # [B * n_patches, C, patch_size**2]
        out = pred.reshape(
            B, n_patches, self.n_channels, -1
        )  # [B, n_patches, C, patch_size**2]
        return out


class ChannelMixingAutoEncoder(L.LightningModule):
    """Autoencoder for ChannelMixingTokenizer backbone.

    Reconstructs all channels per patch from the channel_cls_token.

    Parameters
    ----------
    datamodule : L.LightningDataModule
        Lightning data module containing the dataset
    img_size : int, optional
        Input image size, by default None: config.image_size if set, else 224
    patch_size : int, optional
        Size of each patch, by default None: config.patch_size if set, else 16
    drop_rate : float, optional
        Dropout rate, by default 0.0
    attn_drop_rate : float, optional
        Attention dropout rate, by default 0.0
    drop_path_rate : float, optional
        Stochastic depth rate, by default 0.0
    norm_layer : Type[nn.Module], optional
        Normalization layer type, by default partial(nn.LayerNorm, eps=1e-6)
    channel_dropout : float, optional
        Ignored. Masking is configured via tokenizer_kwargs.masking; the parameter
        is accepted so that configs containing it still load.
    config : Optional[Dict[str, Any]], optional
        Configuration dictionary, by default None
    **kwargs : Any
        Additional keyword arguments passed to the model configuration
    """

    _IMG_SIZE_DEFAULT = 224
    _PATCH_SIZE_DEFAULT = 16

    def __init__(
        self,
        datamodule: L.LightningDataModule,
        img_size: Optional[int] = None,
        patch_size: Optional[int] = None,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        norm_layer: Type[nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        channel_dropout: float = 0.0,
        config: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        super(ChannelMixingAutoEncoder, self).__init__()

        # channel_dropout has no effect; masking is configured via
        # tokenizer_kwargs.masking (see channel_mixer.models.masking).
        self.channel_dropout = channel_dropout
        self.config = model_utils.load_model_config(config, **kwargs)
        self.embed_dim = vits.__dict__[self.config.arch]().embed_dim

        # Resolve img_size and patch_size: kwarg takes precedence, then config, then default.
        # If both kwarg and config are provided and disagree, fail loudly instead of
        # silently preferring one of them.
        config_img_size = getattr(self.config, "image_size", None)
        config_patch_size = getattr(self.config, "patch_size", None)
        if (
            img_size is not None
            and config_img_size is not None
            and img_size != config_img_size
        ):
            raise ValueError(
                f"img_size mismatch: kwarg img_size={img_size} but "
                f"config.image_size={config_img_size}. Pass only one or make them agree."
            )
        if (
            patch_size is not None
            and config_patch_size is not None
            and patch_size != config_patch_size
        ):
            raise ValueError(
                f"patch_size mismatch: kwarg patch_size={patch_size} but "
                f"config.patch_size={config_patch_size}. Pass only one or make them agree."
            )
        self.img_size = (
            img_size
            if img_size is not None
            else config_img_size
            if config_img_size is not None
            else self._IMG_SIZE_DEFAULT
        )
        resolved_patch_size = (
            patch_size
            if patch_size is not None
            else config_patch_size
            if config_patch_size is not None
            else self._PATCH_SIZE_DEFAULT
        )
        if self.img_size % resolved_patch_size != 0:
            raise ValueError(
                f"img_size ({self.img_size}) must be divisible by patch_size "
                f"({resolved_patch_size})."
            )
        # Cross-check against datamodule's expected image size (from its config) if available.
        dm_image_size = None
        if hasattr(datamodule, "config") and datamodule.config is not None:
            dm_image_size = getattr(datamodule.config, "image_size", None)
        if dm_image_size is not None and dm_image_size != self.img_size:
            raise ValueError(
                f"Model img_size={self.img_size} disagrees with datamodule "
                f"config.image_size={dm_image_size}. The data pipeline would feed "
                f"images of a different size than the model expects."
            )

        # For multi-dataset training, use max_channels from datamodule if available
        # This ensures the model is configured for the padded channel count
        if hasattr(datamodule, "max_channels") and datamodule.max_channels is not None:
            self.n_channels = datamodule.max_channels
        else:
            self.n_channels = len(datamodule.base_dataset.selected_channels)

        self.patch_size = resolved_patch_size
        self.norm_pix_loss = getattr(self.config, "norm_pix_loss", True)
        self.drop_path_rate = getattr(self.config, "drop_path_rate", 0.0)
        self.tokenizer_kwargs = getattr(self.config, "tokenizer_kwargs", {})

        n_patches_per_channel = (self.img_size // self.patch_size) ** 2
        print(
            f"[ChannelMixingAutoEncoder] img_size={self.img_size}, "
            f"patch_size={self.patch_size}, n_channels={self.n_channels}, "
            f"n_spatial_patches={n_patches_per_channel}, "
            f"encoder_seq_len={n_patches_per_channel} (+1 if CLS used downstream)"
        )

        self.encoder = vits.ChannelMixingTokenizer(
            img_size=self.img_size,
            embed_dim=self.embed_dim,
            patch_size=self.patch_size,
            in_chans=self.n_channels,
            drop_path_rate=self.drop_path_rate,
            **self.tokenizer_kwargs,
        )

        # The decoder reconstructs the C channels of a patch from ONE token per patch
        # (it repeats that token C times, see ChannelMixingDecoder.forward). With
        # cmt_readout="flatten" and num_cmt > 1 the encoder emits num_cmt tokens per
        # patch, which the decoder would silently misread as extra patches - the
        # reconstruction-loss shape check would then fail with a confusing message.
        # Fail here instead, naming the two knobs involved.
        if self.encoder.tokens_per_patch != 1:
            raise ValueError(
                f"The autoencoder decoder consumes one token per patch, but the encoder "
                f"emits {self.encoder.tokens_per_patch} "
                f"(num_cmt={self.encoder.num_cmt}, "
                f"cmt_readout={self.encoder.cmt_readout!r}). Set "
                f"tokenizer_kwargs.cmt_readout='pooled' for autoencoder pretraining."
            )
        self.schedules_are_initialized = False

        # Decoder params
        decoder_embed_dim = self.tokenizer_kwargs["decoder_embed_dim"]
        decoder_depth = self.tokenizer_kwargs["decoder_depth"]
        decoder_num_heads = self.tokenizer_kwargs["decoder_num_heads"]
        decoder_mlp_ratio = self.tokenizer_kwargs["decoder_mlp_ratio"]
        decoder_norm_layer = norm_layer

        self.decoder = ChannelMixingDecoder(
            encoder_embed_dim=self.encoder.embed_dim,
            decoder_embed_dim=decoder_embed_dim,
            n_channels=self.n_channels,
            img_size=self.img_size,
            patch_size=self.patch_size,
            decoder_depth=decoder_depth,
            decoder_num_heads=decoder_num_heads,
            mlp_ratio=decoder_mlp_ratio,
            drop_path_rate=self.drop_path_rate,
            norm_layer=decoder_norm_layer,
        )

        # NOTE: Handles multi-resolution training
        self.autoencoder = model_utils.MAEMultiCropWrapper(
            self.encoder,
            self.decoder,
        )

    def encode(self, x: torch.Tensor):
        """
        Encode the full input (no masking in eval mode).
        Returns the mixed token of every patch, shape [B, num_patches, embed_dim].
        """
        # x is of shape [B, nc, w, h]
        # cls_patch_tokens are [B, num_patches, embed_dim]
        cls_patch_tokens = self.encoder(x)
        # Each cls_patch_token represents the cls_channel_tokens for each patch,
        # from these we want to reconstruct the individual channels of x
        return cls_patch_tokens

    def decode(self, channel_cls_tokens: torch.Tensor) -> torch.Tensor:
        """
        Delegates decoding to ChannelMixingDecoder.
        """
        return self.decoder(channel_cls_tokens)

    def patchify(self, imgs):
        """
        imgs: (N, C, H, W)
        x: (N, L, patch_size**2 *C)
        """
        p = self.patch_size
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

        h = w = imgs.shape[2] // p
        c = imgs.shape[1]
        x = imgs.reshape(shape=(imgs.shape[0], c, h, p, w, p))
        x = torch.einsum("nchpwq->nhwpqc", x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p**2 * c))
        return x

    def unpatchify(self, x, C: int = None):
        """
        x: (N, L, patch_size**2 *C)
        imgs: (N, C, H, W)
        number of channels C could differ, thus set to -1
        """
        p = self.patch_size
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]
        if C is None:
            C = -1
        x = x.reshape(shape=(x.shape[0], h, w, p, p, C))
        x = torch.einsum("nhwpqc->nchpwq", x)
        imgs = x.reshape(shape=(x.shape[0], C, h * p, h * p))
        return imgs

    def forward(
        self,
        x: torch.Tensor,
        n_real_channels: Optional[torch.Tensor] = None,
        channel_offset: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pred = self.autoencoder(
            x, n_real_channels=n_real_channels, channel_offset=channel_offset
        )
        return pred

    def _common_step(
        self, batch: Dict[str, torch.Tensor], batch_idx: int, mode: str = "train"
    ) -> torch.Tensor:
        """
        Common step for training & validation.
        Computes the MAE-style reconstruction loss as the mean squared error over all
        patches and channels (masked or not).
        """
        if not self.schedules_are_initialized:
            self.initialize_wd_scheduler_multi_gpu()
            self.schedules_are_initialized = True

        # Update schedulers
        # Clamp step to valid range to handle slight variations in iterations per epoch
        model_utils.set_weight_decay(
            self.trainer.optimizers[0],
            self.wd_schedule[min(self.global_step, len(self.wd_schedule) - 1)],
        )

        x = batch["images"]  # list of global and local crops with different n_patches
        n_real_channels = batch.get("n_channels", None)
        channel_offset = batch.get("channel_offset", None)
        # Normalize x to always be a list (validation uses single tensor, training uses list of crops)
        if isinstance(x, torch.Tensor):
            x = [x]
        preds = self(
            x, n_real_channels=n_real_channels, channel_offset=channel_offset
        )  # list of global and local crops grouped together: 2 x [B, n_patches_i, C, patch_size**2]
        idx_crops = [0] + model_utils.get_idx_crops(x).tolist()
        loss = 0
        per_sample_losses = []
        per_sample_dataset_ids = []
        has_dataset_id = "dataset_id" in batch
        for idx in range(len(preds)):
            pred = preds[idx]
            B, n_patches, C, patch_dim = pred.shape
            # Transpose to convert from channel-major [C, patch_dim] to pixel-major [patch_dim, C]
            # This matches how patchify organizes the target: for each pixel, all channels
            pred = pred.permute(0, 1, 3, 2)  # [B, n_patches, patch_dim, C]
            pred = pred.reshape(
                B, n_patches, patch_dim * C
            )  # [B, n_patches, patch_dim * C] pixel-major

            start_idx = idx_crops[idx]
            end_idx = idx_crops[idx + 1]
            x_cat = torch.cat(x[start_idx:end_idx], 0)
            target = self.patchify(x_cat)  # [B, H*W, patch_size**2 * n_channels]
            # Need preds in same shape as target
            if pred.shape != target.shape:
                print(
                    f"[ERROR] Shape mismatch in common step pred.shape: {pred.shape} target.shape: {target.shape}"
                )
                raise ValueError(
                    "Shape mismatch in common step pred.shape: ",
                    pred.shape,
                    " target.shape: ",
                    target.shape,
                )
            if self.norm_pix_loss:
                mean = target.mean(dim=-1, keepdim=True)
                var = target.var(dim=-1, keepdim=True)
                target = (target - mean) / (var + 1.0e-6) ** 0.5

            loss_ = (pred - target) ** 2
            loss += loss_.mean()

            if has_dataset_id:
                n_crops = end_idx - start_idx
                per_sample_losses.append(loss_.mean(dim=(1, 2)))  # (B_crop,)
                per_sample_dataset_ids.append(batch["dataset_id"].repeat(n_crops))

        # Logging
        self.log(
            f"{mode}_total_loss",
            loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            sync_dist=(mode == "val"),
            batch_size=(self.config.batch_size_per_gpu * self.trainer.world_size),
        )

        # Per-dataset reconstruction loss logging
        if has_dataset_id and per_sample_losses:
            if not hasattr(self, "_dataset_id_to_name"):
                dm = self.trainer.datamodule
                if hasattr(dm, "dataset_id_to_name"):
                    self._dataset_id_to_name = dm.dataset_id_to_name
                else:
                    self._dataset_id_to_name = None
            if self._dataset_id_to_name is not None:
                all_losses = torch.cat(per_sample_losses)
                all_ids = torch.cat(per_sample_dataset_ids)
                for did in all_ids.unique():
                    mask = all_ids == did
                    ds_name = self._dataset_id_to_name.get(
                        did.item(), f"dataset_{did.item()}"
                    )
                    self.log(
                        f"{mode}_rec_loss/{ds_name}",
                        all_losses[mask].mean(),
                        on_step=False,
                        on_epoch=True,
                        sync_dist=True,
                        batch_size=mask.sum().item(),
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
            "weight_decay",
            self.trainer.optimizers[0].param_groups[0]["weight_decay"],
            prog_bar=True,
            on_step=True,
            on_epoch=False,
            batch_size=(self.config.batch_size_per_gpu * self.trainer.world_size),
        )
        return loss

    def initialize_wd_scheduler_multi_gpu(self) -> None:
        """Initialize weight decay scheduler for multi-GPU training."""
        self.wd_schedule = model_utils.cosine_scheduler_multi_gpu(
            self.config.weight_decay,
            self.config.weight_decay_end,
            self.config.epochs,
            model_utils.get_n_batches_per_epoch(self.trainer.datamodule),
            self.trainer.world_size,
        )

    def configure_optimizers(self) -> Dict[str, Any]:
        """Configure optimizers and learning rate schedulers."""
        optimizer = torch.optim.AdamW(
            model_utils.get_params_groups(self), lr=self.config.lr
        )

        lr_schedule = model_utils.cosine_scheduler_multi_gpu(
            self.config.lr
            * self.config.batch_size_per_gpu
            * self.trainer.world_size
            / 256.0,
            self.config.min_lr * self.trainer.world_size,
            self.config.epochs,
            model_utils.get_n_batches_per_epoch(self.trainer.datamodule),
            self.trainer.world_size,
            warmup_epochs=self.config.warmup_epochs,
        )
        lr_scheduler = model_utils.cosine_scheduler_lightning_wrapper(
            optimizer, lr_schedule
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

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        """Clip the gradients, between backward and the update."""
        if self.config.clip_grad:
            param_norms = model_utils.clip_gradients(self, self.config.clip_grad)
            self.log("grad_norm_max", max(param_norms), on_step=True, on_epoch=False)

    def training_step(
        self, batch: Dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """
        Training step for masked image/channel modeling.
        """
        return self._common_step(batch, batch_idx, mode="train")

    def validation_step(
        self, batch: Dict[str, torch.Tensor], batch_idx: int
    ) -> Dict[str, torch.Tensor]:
        """
        Validation step.
        """
        loss = self._common_step(batch, batch_idx, mode="val")
        return {"loss": loss}
