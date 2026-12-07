"""
Simplified ChAMAEViT (Channel-Aware MAE ViT) for FLOPs measurement.

This is a minimal implementation that removes all training-time complexity:
- No MAE decoder/reconstruction
- No dynamic channel/patch sampling (DCP)
- No hierarchical channel sampling (HCS)
- No proxy loss, cross-entropy loss, or diverse regularization
- No memory tokens

Only keeps the core forward pass for clean FLOPs computation.

Based on NeurIPS'25 paper: ChA-MAEViT - Unifying Channel-Aware Masked Autoencoders 
and Multi-Channel Vision Transformers for Improved Cross-Channel Learning
Paper: https://arxiv.org/pdf/2503.19331
"""

import math
from functools import partial

import torch
import torch.nn as nn
from torch import Tensor


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    """Truncated normal initialization."""
    with torch.no_grad():
        # Method based on https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
        def norm_cdf(x):
            return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


class Mlp(nn.Module):
    """MLP as used in Vision Transformer."""

    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    """Multi-head self attention."""

    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask=None):
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        x = (
            nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                dropout_p=self.attn_drop if self.training else 0.0,
                scale=self.scale,
            )
            .transpose(1, 2)
            .reshape(B, N, C)
        )
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    """Transformer block."""

    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path = nn.Identity()  # Simplified: no drop path
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=nn.GELU,
            drop=drop,
        )

    def forward(self, x, mask=None):
        x = x + self.drop_path(self.attn(self.norm1(x), mask=mask))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbedPerChannel(nn.Module):
    """Per-channel patch embedding using Conv3d with orthogonal channel tokens."""

    def __init__(
        self,
        img_size: tuple[int, int] = (224, 224),
        patch_size: int = 16,
        max_in_channels: int = 3,
        embed_dim: int = 768,
        channel_tokens_init: str = "orthogonal",
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (
            (img_size[0] // patch_size) * (img_size[1] // patch_size) * max_in_channels
        )
        self.embed_dim = embed_dim

        # Conv3d for per-channel patch embedding
        self.proj = nn.Conv3d(
            1,
            embed_dim,
            kernel_size=(1, patch_size, patch_size),
            stride=(1, patch_size, patch_size),
        )

        # Channel tokens with orthogonal initialization (ChAMAEViT default)
        self.channel_tokens = nn.Parameter(
            torch.zeros(1, embed_dim, max_in_channels, 1, 1)
        )
        if channel_tokens_init == "orthogonal":
            orthogonal_tensor = torch.empty(embed_dim, max_in_channels)
            nn.init.orthogonal_(orthogonal_tensor)
            with torch.no_grad():
                self.channel_tokens[:, :, :, 0, 0].copy_(orthogonal_tensor)
        elif channel_tokens_init == "random":
            trunc_normal_(self.channel_tokens, std=0.02)
        else:
            trunc_normal_(self.channel_tokens, std=0.02)

    def forward(self, x: Tensor):
        """
        Forward pass through patch embedding.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C, H, W).

        Returns
        -------
        x : torch.Tensor
            Patch embeddings of shape (B, Cout, Cin, H', W').
        channel_tokens : torch.Tensor
            Channel tokens of shape (1, Cout, Cin, 1, 1).
        """
        # Shared projection layer across channels
        x = self.proj(x.unsqueeze(1))  # B, Cout, Cin, H', W'
        return x, self.channel_tokens


class ChAMAEViT(nn.Module):
    """
    Simplified ChAMAEViT for FLOPs measurement.

    Removes all training-time complexity, keeping only the core forward pass:
    - Per-channel patch embedding with orthogonal channel tokens
    - Shared positional embeddings across channels
    - Standard transformer encoder with CLS token
    """

    def __init__(
        self,
        img_size=(224, 224),
        patch_size=16,
        in_chans=3,
        num_classes=0,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        norm_layer=nn.LayerNorm,
        channel_tokens_init: str = "orthogonal",
        **kwargs,
    ):
        super().__init__()
        self.num_features = self.embed_dim = embed_dim
        self.max_in_channels = in_chans
        self.patch_size = patch_size
        self.num_classes = num_classes

        # Patch embedding
        self.patch_embed = PatchEmbedPerChannel(
            img_size=img_size,
            patch_size=patch_size,
            max_in_channels=in_chans,
            embed_dim=embed_dim,
            channel_tokens_init=channel_tokens_init,
        )
        self.num_patches_per_channel = self.patch_embed.num_patches // in_chans
        self.num_extra_tokens = 1  # CLS token only (no memory tokens for simplicity)

        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Positional embedding (shared across channels)
        self.pos_embed = nn.Parameter(
            torch.zeros(
                1, self.num_patches_per_channel + self.num_extra_tokens, embed_dim
            )
        )
        self.pos_drop = nn.Dropout(p=drop_rate)

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    norm_layer=norm_layer,
                )
                for _ in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)

        # Classification head (optional)
        if num_classes > 0:
            self.head = nn.Linear(embed_dim, num_classes)
        else:
            self.head = nn.Identity()

        # Initialize weights
        trunc_normal_(self.pos_embed, std=0.02)
        trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def interpolate_pos_encoding(self, total_tokens, dim, w, h, nc):
        """Interpolate positional encoding for different image sizes."""
        num_extra_tokens = self.num_extra_tokens
        n_patches = total_tokens - num_extra_tokens
        n_patches_per_channel = self.pos_embed.shape[1] - num_extra_tokens

        # Convert to Python ints for math operations (needed for JIT tracing)
        w = int(w)
        h = int(h)
        nc = int(nc)

        if n_patches == n_patches_per_channel and w == h:
            return self.pos_embed

        class_pos_embed = self.pos_embed[:, :num_extra_tokens]
        patch_pos_embed = self.pos_embed[:, num_extra_tokens:]

        w0 = float(w // self.patch_size) + 0.1
        h0 = float(h // self.patch_size) + 0.1
        sqrt_n = math.sqrt(n_patches_per_channel)

        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(1, int(sqrt_n), int(sqrt_n), dim).permute(
                0, 3, 1, 2
            ),
            scale_factor=(w0 / sqrt_n, h0 / sqrt_n),
            mode="bicubic",
        )

        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, 1, -1, dim)
        patch_pos_embed = patch_pos_embed.expand(1, nc, -1, dim).reshape(1, -1, dim)

        return torch.cat((class_pos_embed, patch_pos_embed), dim=1)

    def prepare_tokens(self, x: Tensor):
        """Prepare input tokens for transformer."""
        B, nc, w, h = x.shape
        n_patches = self.num_patches_per_channel * nc
        total_tokens = n_patches + self.num_extra_tokens

        # Patch embedding
        x, channel_tokens = self.patch_embed(x)  # B, Cout, Cin, H', W'

        # Add channel tokens
        x = x + channel_tokens  # B, Cout, Cin, H', W'

        # Flatten to sequence
        x = x.flatten(2)  # B, Cout, Cin*H'*W'
        x = x.transpose(1, 2)  # B, Cin*H'*W', Cout

        # Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # Add positional encoding
        x = x + self.interpolate_pos_encoding(total_tokens, self.embed_dim, w, h, nc)

        return self.pos_drop(x)

    def forward(self, x: Tensor):
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C, H, W).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (B, num_classes) or (B, embed_dim) if num_classes=0.
        """
        # Prepare tokens
        x = self.prepare_tokens(x)

        # Transformer blocks
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        # CLS token output
        cls_output = x[:, 0]

        # Classification head
        return self.head(cls_output)


def chamaevit_tiny(
    img_size=(224, 224), patch_size=16, in_chans=3, num_classes=0, **kwargs
):
    """ChAMAEViT-Tiny: embed_dim=192, depth=12, num_heads=3"""
    return ChAMAEViT(
        img_size=img_size,
        patch_size=patch_size,
        in_chans=in_chans,
        num_classes=num_classes,
        embed_dim=192,
        depth=12,
        num_heads=3,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )


def chamaevit_small(
    img_size=(224, 224), patch_size=16, in_chans=3, num_classes=0, **kwargs
):
    """ChAMAEViT-Small: embed_dim=384, depth=12, num_heads=6"""
    return ChAMAEViT(
        img_size=img_size,
        patch_size=patch_size,
        in_chans=in_chans,
        num_classes=num_classes,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )


def chamaevit_base(
    img_size=(224, 224), patch_size=16, in_chans=3, num_classes=0, **kwargs
):
    """ChAMAEViT-Base: embed_dim=768, depth=12, num_heads=12"""
    return ChAMAEViT(
        img_size=img_size,
        patch_size=patch_size,
        in_chans=in_chans,
        num_classes=num_classes,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
