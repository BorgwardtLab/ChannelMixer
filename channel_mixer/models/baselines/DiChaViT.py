"""
Simplified DiChaViT for FLOPs measurement.

Adapted from DiChaViT (Diverse Channel ViT) implementation.

This is a minimal implementation that removes training-time complexity
(channel sampling, proxy loss, orthogonal loss, etc.) to enable clean FLOPs
computation and comparison with other tokenizer architectures.

DiChaViT is similar to ChannelViT but adds:
- Orthogonal channel embedding initialization option
- Proxy-based learning (removed in this simplified version)
- Various channel sampling strategies (removed in this simplified version)
"""

import math
from functools import partial
from typing import Optional

import torch
import torch.nn as nn
from einops import repeat


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    """Truncated normal initialization."""
    with torch.no_grad():
        return tensor.normal_(mean, std).clamp_(a, b)


class Mlp(nn.Module):
    """MLP block."""

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: type = nn.GELU,
        drop: float = 0.0,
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
    """Multi-head self-attention."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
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
                dropout_p=self.attn_drop if self.training else 0.0,
                scale=self.scale,
            )
            .transpose(1, 2)
            .reshape(B, N, C)
        )
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class Block(nn.Module):
    """Transformer block."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        norm_layer: type = nn.LayerNorm,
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
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbedPerChannel(nn.Module):
    """
    Per-channel patch embedding (DiChaViT style).

    Each channel is embedded separately using a shared Conv3d projection,
    then channel-specific embeddings are added (with optional orthogonal init).

    Output sequence length: num_patches * in_chans (+ CLS token added later)
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        orthogonal_channel_init: bool = True,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.num_patches_per_channel = (img_size // patch_size) ** 2
        self.num_patches = self.num_patches_per_channel * in_chans

        # Shared projection across channels using Conv3d
        # Input: (B, 1, C, H, W) -> Output: (B, embed_dim, C, H//p, W//p)
        self.proj = nn.Conv3d(
            1,
            embed_dim,
            kernel_size=(1, patch_size, patch_size),
            stride=(1, patch_size, patch_size),
        )

        # Learnable channel embeddings
        self.channel_embed = nn.Embedding(in_chans, embed_dim)

        # DiChaViT uses orthogonal initialization for channel embeddings
        if orthogonal_channel_init:
            nn.init.orthogonal_(self.channel_embed.weight)
        else:
            trunc_normal_(self.channel_embed.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through patch embedding.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C, H, W).

        Returns
        -------
        torch.Tensor
            Embedded patches of shape (B, C*num_patches_per_channel, embed_dim).
        """
        B, C, H, W = x.shape

        # Get channel embeddings: (C, embed_dim) -> (B, embed_dim, C)
        channel_ids = torch.arange(C, device=x.device)
        channel_embed = self.channel_embed(channel_ids)  # (C, embed_dim)
        channel_embed = repeat(channel_embed, "C D -> B D C", B=B)

        # Project patches: (B, C, H, W) -> (B, 1, C, H, W) -> (B, embed_dim, C, H', W')
        x = self.proj(x.unsqueeze(1))  # (B, embed_dim, C, H', W')

        # Add channel embeddings (broadcast over spatial dims)
        x = x + channel_embed.unsqueeze(-1).unsqueeze(-1)

        # Flatten spatial and channel dims: (B, embed_dim, C*H'*W')
        x = x.flatten(2)

        # Transpose to (B, C*H'*W', embed_dim)
        x = x.transpose(1, 2)

        return x


class DiChaViT(nn.Module):
    """
    Simplified DiChaViT (Diverse Channel ViT) for FLOPs measurement.

    Similar to ChannelViT but with:
    - Orthogonal channel embedding initialization (default)
    - Same rolled-out sequence: C * num_patches tokens
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        num_classes: int = 0,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        norm_layer: type = nn.LayerNorm,
        orthogonal_channel_init: bool = True,
    ):
        super().__init__()
        self.num_features = self.embed_dim = embed_dim
        self.in_chans = in_chans
        self.num_classes = num_classes
        self.patch_size = patch_size

        # Patch embedding (per-channel with orthogonal init)
        self.patch_embed = PatchEmbedPerChannel(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            orthogonal_channel_init=orthogonal_channel_init,
        )
        num_patches_per_channel = self.patch_embed.num_patches_per_channel

        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Position embeddings (shared across channels, per spatial position + CLS)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches_per_channel + 1, embed_dim)
        )

        self.pos_drop = nn.Dropout(p=drop_rate)

        # Transformer blocks
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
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
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )

        self.norm = norm_layer(embed_dim)

        # Classification head
        self.head = (
            nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        )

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

    def interpolate_pos_encoding(
        self, x: torch.Tensor, w: int, h: int, nc: int
    ) -> torch.Tensor:
        """Interpolate position embeddings for different image sizes."""
        npatch = x.shape[1] - 1  # exclude CLS
        N = self.pos_embed.shape[1] - 1

        if npatch == N * nc and w == h:
            # Repeat pos_embed for each channel
            class_pos_embed = self.pos_embed[:, :1]
            patch_pos_embed = self.pos_embed[:, 1:]
            patch_pos_embed = patch_pos_embed.expand(1, nc, -1, -1).reshape(
                1, -1, self.embed_dim
            )
            return torch.cat((class_pos_embed, patch_pos_embed), dim=1)

        class_pos_embed = self.pos_embed[:, :1]
        patch_pos_embed = self.pos_embed[:, 1:]

        dim = x.shape[-1]
        w0 = w // self.patch_embed.patch_size
        h0 = h // self.patch_embed.patch_size
        w0, h0 = w0 + 0.1, h0 + 0.1

        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(
                1, int(math.sqrt(N)), int(math.sqrt(N)), dim
            ).permute(0, 3, 1, 2),
            scale_factor=(w0 / math.sqrt(N), h0 / math.sqrt(N)),
            mode="bicubic",
        )
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, 1, -1, dim)
        patch_pos_embed = patch_pos_embed.expand(1, nc, -1, dim).reshape(1, -1, dim)

        return torch.cat((class_pos_embed, patch_pos_embed), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C, H, W).

        Returns
        -------
        torch.Tensor
            CLS token output of shape (B, embed_dim) or (B, num_classes).
        """
        B, nc, w, h = x.shape

        # Patch embedding
        x = self.patch_embed(x)  # (B, nc*num_patches, embed_dim)

        # Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # Add position encoding
        x = x + self.interpolate_pos_encoding(x, w, h, nc)
        x = self.pos_drop(x)

        # Transformer blocks
        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)

        # Return CLS token
        cls_output = x[:, 0]

        return self.head(cls_output)


# =============================================================================
# Model variants
# =============================================================================


def dichavit_tiny(patch_size: int = 16, in_chans: int = 3, **kwargs):
    """DiChaViT-Tiny: ~5.5M params"""
    return DiChaViT(
        patch_size=patch_size,
        in_chans=in_chans,
        embed_dim=192,
        depth=12,
        num_heads=3,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )


def dichavit_small(patch_size: int = 16, in_chans: int = 3, **kwargs):
    """DiChaViT-Small: ~21.7M params"""
    return DiChaViT(
        patch_size=patch_size,
        in_chans=in_chans,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )


def dichavit_base(patch_size: int = 16, in_chans: int = 3, **kwargs):
    """DiChaViT-Base: ~86M params"""
    return DiChaViT(
        patch_size=patch_size,
        in_chans=in_chans,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )


# =============================================================================
# Test / Demo
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("DiChaViT FLOPs Test")
    print("=" * 60)

    # Test configuration (PBMC-like)
    img_size = 224
    patch_size = 16
    in_chans = 5
    num_classes = 8
    batch_size = 1

    # Create models
    model_small = dichavit_small(
        patch_size=patch_size,
        in_chans=in_chans,
        img_size=img_size,
        num_classes=num_classes,
    )

    # Count parameters
    total_params = sum(p.numel() for p in model_small.parameters())
    print(f"\nDiChaViT-Small:")
    print(f"  Parameters: {total_params:,} ({total_params/1e6:.2f}M)")

    # Sequence length
    num_patches = (img_size // patch_size) ** 2
    seq_len = num_patches * in_chans + 1  # +1 for CLS
    print(
        f"  Sequence length: {seq_len} ({num_patches} patches × {in_chans} channels + 1 CLS)"
    )

    # Test forward pass
    x = torch.randn(batch_size, in_chans, img_size, img_size)
    model_small.eval()
    with torch.no_grad():
        out = model_small(x)
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {out.shape}")

    # Check orthogonal initialization
    channel_embed = model_small.patch_embed.channel_embed.weight
    gram = channel_embed @ channel_embed.T
    off_diag = gram - torch.diag(torch.diag(gram))
    print(f"  Channel embed orthogonality (off-diag mean): {off_diag.abs().mean():.6f}")

    # FLOPs estimation (if fvcore available)
    try:
        from fvcore.nn import FlopCountAnalysis

        flops = FlopCountAnalysis(model_small, x)
        print(f"  FLOPs: {flops.total():,} ({flops.total()/1e9:.2f} GFLOPs)")
    except ImportError:
        print("  (Install fvcore for FLOPs count: pip install fvcore)")

    print("\n" + "=" * 60)
