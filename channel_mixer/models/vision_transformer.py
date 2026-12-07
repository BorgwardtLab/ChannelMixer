# Copyright (c) Facebook, Inc. and its affiliates.
# Modified for ChannelMixer: multi-channel tokenizers, masking and attention.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Mostly copy-paste from timm library.
https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py
"""

import math
from functools import partial
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple, Type, Union

import torch
import torch.nn as nn
from hydra.utils import instantiate

from channel_mixer.models.model_utils import trunc_normal_

# Type-only import to avoid circular dependencies
if TYPE_CHECKING:
    from channel_mixer.models.masking.base import MaskingStrategy


def create_channel_mask_from_count(
    n_real_channels: torch.Tensor,
    total_channels: int,
    device: torch.device,
) -> torch.Tensor:
    """Create a boolean mask indicating which channels contain real data.

    Given the number of real channels per sample, creates a mask where the first
    n_real_channels are True (real data) and the rest are False (padding).
    This assumes real channels come first and padding channels come last.

    Parameters
    ----------
    n_real_channels : torch.Tensor
        Number of real (non-padded) channels per sample, shape (B,)
    total_channels : int
        Total number of channels including padding
    device : torch.device
        Device to create the mask on

    Returns
    -------
    torch.Tensor
        Boolean mask of shape (B, total_channels) where True = real channel
    """
    B = n_real_channels.shape[0]
    # Create channel indices: (1, total_channels)
    channel_indices = torch.arange(total_channels, device=device).unsqueeze(0)
    # Compare with n_real_channels: (B, 1) < (1, total_channels) -> (B, total_channels)
    channel_has_data = channel_indices < n_real_channels.unsqueeze(1)
    return channel_has_data


def drop_path(
    x: torch.Tensor, drop_prob: float = 0.0, training: bool = False
) -> torch.Tensor:
    """Drop paths (Stochastic Depth) per sample.

    This function is used to randomly drop entire paths (layers) during training
    for regularization, similar to dropout but on a structural level.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor
    drop_prob : float, optional
        Probability of dropping a path, by default 0.0
    training : bool, optional
        Whether in training mode, by default False

    Returns
    -------
    torch.Tensor
        Output tensor with paths dropped during training
    """
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (
        x.ndim - 1
    )  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize

    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample when applied in main path of residual blocks.

    This module is a wrapper around the drop_path function that can be used as a layer
    in a neural network.

    Parameters
    ----------
    drop_prob : float, optional
        Probability of dropping a path, by default None
    """

    def __init__(self, drop_prob: Optional[float] = None) -> None:
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the drop path layer.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor

        Returns
        -------
        torch.Tensor
            Output tensor with paths potentially dropped
        """
        return drop_path(x, self.drop_prob, self.training)


class Mlp(nn.Module):
    """Multilayer Perceptron (MLP) module.

    This module implements a standard MLP with configurable hidden dimensions
    and dropout rates.

    Parameters
    ----------
    in_features : int
        Number of input features
    hidden_features : int, optional
        Number of hidden features, by default None (same as in_features)
    out_features : int, optional
        Number of output features, by default None (same as in_features)
    act_layer : Type[nn.Module], optional
        Activation layer type, by default nn.GELU
    drop : float, optional
        Dropout probability, by default 0.0
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Type[nn.Module] = nn.GELU,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the MLP.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor

        Returns
        -------
        torch.Tensor
            Output tensor after passing through the MLP
        """
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class MaskedAttention(nn.Module):
    """Masked Multi-head Self Attention module.

    This module implements masked multi-head self attention with optional
    return of attention scores.

    Parameters
    ----------
    dim : int
        Input dimension
    num_heads : int, optional
        Number of attention heads, by default 8
    qkv_bias : bool, optional
        Whether to include bias in query, key, value projections, by default False
    qk_scale : float, optional
        Override default qk scale of head_dim ** -0.5 if set, by default None
    attn_drop : float, optional
        Attention dropout rate, by default 0.0
    proj_drop : float, optional
        Output dropout rate, by default 0.0
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.default_scale = head_dim**-0.5
        self.scale = qk_scale

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass of the masked attention module.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor
        mask : torch.Tensor, optional
            Attention mask tensor, by default None
        return_attention : bool, optional
            Whether to return attention scores, by default False

        Returns
        -------
        Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
            Output tensor and optionally attention scores
        """
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        # If we don't require attention scores, use efficient SDPA implementation
        if not return_attention:
            x = (
                nn.functional.scaled_dot_product_attention(
                    query=q,
                    key=k,
                    value=v,
                    attn_mask=mask,
                    dropout_p=self.attn_drop if self.training else 0.0,
                    scale=self.scale,
                )
                .transpose(1, 2)
                .reshape(B, N, C)
            )

        # Fall back to naive implementation otherwise
        else:
            scale = self.scale if self.scale is not None else self.default_scale
            attn = (q @ k.transpose(-2, -1)) * scale
            if mask is not None:
                # Mask should be of shape (B, 1, 1, N) or (B, 1, N, N) depending on its use
                # Boolean mask: True = keep, False = mask out
                attn = attn.masked_fill(mask.logical_not(), float("-inf"))

            attn_weights = attn.softmax(dim=-1)

            # Apply attention to values
            x = (attn_weights @ v).transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)
        x = self.proj_drop(x)

        if return_attention:
            return x, attn_weights
        return x


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    Apply affine transformation (shift and scale) to normalized features.

    This is the core modulation function used in DiT's adaLN-Zero.

    Parameters
    ----------
    x : torch.Tensor
        Normalized input tensor of shape (B, N, D)
    shift : torch.Tensor
        Shift parameters of shape (1, N, D) or (B, N, D)
    scale : torch.Tensor
        Scale parameters of shape (1, N, D) or (B, N, D)

    Returns
    -------
    torch.Tensor
        Modulated tensor: x * (1 + scale) + shift
    """
    return x * (1 + scale) + shift


class AdaLayerNormZero(nn.Module):
    """
    Adaptive Layer Normalization with Zero initialization (adaLN-Zero).

    Based on DiT (Scalable Diffusion Models with Transformers).
    Uses a shared MLP to generate modulation parameters (shift, scale, gate)
    from channel embeddings, enabling efficient OOD adaptation.

    Key differences from standard AdaLayerNorm:
    1. Shared MLP across all channels (not per-channel embeddings)
    2. Generates shift, scale, AND gate parameters
    3. Zero-initialized for identity mapping at initialization
    4. More parameter-efficient for OOD adaptation (only channel embeddings change)

    Parameters
    ----------
    dim : int
        Embedding dimension
    num_outputs : int, optional
        Number of output parameters (2 for shift/scale, 6 for full block), by default 6
    init_gate_bias : float, optional
        Initial bias value for gate parameters, by default 1.0.
        With 0.0 (DiT default), gates start closed and blocks act as identity.
        With 1.0, gates start open and pretrained attention/MLP outputs pass through,
        which is important when using frozen pretrained weights.
    zero_init : bool, optional
        Whether a VisionTransformer's weight initialization keeps this initialization,
        by default False. With False it re-initializes the modulation layer like any
        linear layer (weights with std 0.02, zero bias, gates included), as in the
        paper runs. Outside a VisionTransformer the module is always zero-initialized.
    """

    def __init__(
        self,
        dim: int,
        num_outputs: int = 6,
        init_gate_bias: float = 1.0,
        zero_init: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.num_outputs = num_outputs
        self.init_gate_bias = init_gate_bias
        self.zero_init = zero_init

        # Shared modulation MLP: generates (shift, scale, gate) from channel embeddings
        # Uses SiLU activation followed by linear projection
        # Zero-initialized to start with identity transformation
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, num_outputs * dim, bias=True)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Zero-initialize the modulation layer and set the gate biases."""
        # Zero initialization for the final linear layer
        # This ensures the block starts as identity (shift=0, scale=0, gate=0)
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

        # Optionally set gate biases to a non-zero value (e.g. 1.0)
        # so that pretrained attention/MLP outputs pass through at init.
        # Gates are every 3rd output in the (shift, scale, gate) triplets.
        # Note: no_grad() only suppresses autograd tracking for this assignment;
        # the bias remains a trainable nn.Parameter with requires_grad=True.
        if self.init_gate_bias != 0.0:
            with torch.no_grad():
                bias = self.adaLN_modulation[1].bias
                for i in range(self.num_outputs // 3):
                    gate_start = (3 * i + 2) * self.dim
                    gate_end = (3 * i + 3) * self.dim
                    bias[gate_start:gate_end] = self.init_gate_bias

    def forward(self, channel_embeds: torch.Tensor) -> torch.Tensor:
        """
        Generate modulation parameters from channel embeddings.

        Parameters
        ----------
        channel_embeds : torch.Tensor
            Channel embeddings of shape (B, N, D) or (B, D)
            where N is number of tokens (e.g., patches × channels)

        Returns
        -------
        torch.Tensor
            Modulation parameters of shape (B, N, num_outputs * D) or (B, num_outputs * D)
            Can be chunked into (shift, scale, gate, ...) components
        """
        return self.adaLN_modulation(channel_embeds)


class Block(nn.Module):
    """Transformer block module with optional adaLN-Zero conditioning.

    This module implements a standard transformer block with self-attention
    and feed-forward network components. When use_ada_norm=True, uses DiT's
    adaLN-Zero approach for channel-adaptive normalization.

    Parameters
    ----------
    dim : int
        Input dimension
    num_heads : int
        Number of attention heads
    mlp_ratio : float, optional
        Ratio of mlp hidden dim to embedding dim, by default 4.0
    qkv_bias : bool, optional
        Whether to use bias in query, key, value projections, by default False
    qk_scale : float, optional
        Override default qk scale of head_dim ** -0.5 if set, by default None
    drop : float, optional
        Dropout rate, by default 0.0
    attn_drop : float, optional
        Attention dropout rate, by default 0.0
    drop_path : float, optional
        Stochastic depth rate, by default 0.0
    act_layer : Type[nn.Module], optional
        Activation layer type, by default nn.GELU
    norm_layer : Type[nn.Module], optional
        Normalization layer type, by default nn.LayerNorm
    use_ada_norm : bool, optional
        Whether to use adaptive layer normalization (adaLN-Zero), by default False
    adaln_init_gate_bias : float, optional
        Initial bias for AdaLN gate parameters, by default 1.0.
        Set explicitly to 0.0 for closed-gate initialization.
    adaln_zero_init : bool, optional
        Passed to AdaLayerNormZero as zero_init, by default False.
    num_channels : int, optional
        Number of channels (unused in new implementation, kept for compatibility)
    """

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
        act_layer: Type[nn.Module] = nn.GELU,
        norm_layer: Type[nn.Module] = nn.LayerNorm,
        use_ada_norm: bool = False,
        adaln_init_gate_bias: float = 1.0,
        adaln_zero_init: bool = False,
        num_channels: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.use_ada_norm = use_ada_norm

        # If AdaLN is used, use parameter-free LayerNorm elsewhere (no affine transformation)
        # Modulation is handled by adaLN_modulation when use_ada_norm=True
        self.norm1 = norm_layer(dim, elementwise_affine=(not use_ada_norm), eps=1e-6)
        self.norm2 = norm_layer(dim, elementwise_affine=(not use_ada_norm), eps=1e-6)

        # Shared modulation MLP (only created if using adaLN-Zero)
        if use_ada_norm:
            # Generates 6 parameters: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
            self.adaLN_modulation = AdaLayerNormZero(
                dim,
                num_outputs=6,
                init_gate_bias=adaln_init_gate_bias,
                zero_init=adaln_zero_init,
            )

        self.attn = MaskedAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
        channel_embeds: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass of the transformer block.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, N, D)
        mask : torch.Tensor, optional
            Attention mask tensor, by default None
        return_attention : bool, optional
            Whether to return attention scores, by default False
        channel_embeds : torch.Tensor, optional
            Channel embeddings for adaLN-Zero of shape (B, N, D) or (B, D)
            Required if use_ada_norm=True

        Returns
        -------
        Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
            Output tensor and optionally attention scores
        """
        if self.use_ada_norm:
            if channel_embeds is None:
                raise ValueError("channel_embeds required when use_ada_norm=True")

            modulation = self.adaLN_modulation(channel_embeds)
            (
                shift_msa,
                scale_msa,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
            ) = modulation.chunk(6, dim=-1)

            spatial_layout = x.dim() == 4
            flattened_patch_broadcast = (
                channel_embeds.dim() == 3
                and x.dim() == 3
                and channel_embeds.size(0) != x.size(0)
            )

            if spatial_layout:
                batch_size, num_patches, num_tokens, embed_dim = x.shape
                if channel_embeds.dim() != 3:
                    raise ValueError(
                        "Spatial tokenizer input requires conditioning shaped (B, T, D)"
                    )
                if channel_embeds.shape[:2] != (batch_size, num_tokens):
                    raise ValueError(
                        f"x has batch/tokens {(batch_size, num_tokens)} but "
                        f"conditioning has {tuple(channel_embeds.shape[:2])}"
                    )

                def apply_modulation(value, shift, scale):
                    return modulate(value, shift.unsqueeze(1), scale.unsqueeze(1))

                def apply_gate(gate, value):
                    return gate.unsqueeze(1) * value

                def apply_drop_path(value):
                    flattened = value.reshape(
                        batch_size * num_patches, num_tokens, embed_dim
                    )
                    return self.drop_path(flattened).reshape_as(value)

                def apply_attention(value, return_weights=False):
                    flattened = value.reshape(
                        batch_size * num_patches, num_tokens, embed_dim
                    )
                    result = self.attn(
                        flattened,
                        mask=mask,
                        return_attention=return_weights,
                    )
                    if return_weights:
                        attention_output, attention_weights = result
                        return attention_output.reshape_as(value), attention_weights
                    return result.reshape_as(value)

            elif flattened_patch_broadcast:
                # Compatibility for callers that flatten x but provide compact
                # conditioning. The tokenizer itself uses the spatial path above.
                batch_size = channel_embeds.size(0)
                if x.size(0) % batch_size != 0:
                    raise ValueError(
                        f"x batch {x.size(0)} is not divisible by conditioning "
                        f"batch {batch_size}"
                    )
                if channel_embeds.size(1) != x.size(1):
                    raise ValueError(
                        f"x has {x.size(1)} tokens but conditioning has "
                        f"{channel_embeds.size(1)}"
                    )
                num_patches = x.size(0) // batch_size

                def apply_modulation(value, shift, scale):
                    value = value.reshape(
                        batch_size, num_patches, value.size(1), value.size(2)
                    )
                    value = modulate(value, shift.unsqueeze(1), scale.unsqueeze(1))
                    return value.reshape(
                        batch_size * num_patches, value.size(2), value.size(3)
                    )

                def apply_gate(gate, value):
                    value = value.reshape(
                        batch_size, num_patches, value.size(1), value.size(2)
                    )
                    value = gate.unsqueeze(1) * value
                    return value.reshape(
                        batch_size * num_patches, value.size(2), value.size(3)
                    )

                def apply_drop_path(value):
                    return self.drop_path(value)

                def apply_attention(value, return_weights=False):
                    return self.attn(value, mask=mask, return_attention=return_weights)

            else:
                # Backward-compatible Block API: shared (T, D) conditioning or
                # already-expanded (B, T, D) conditioning.
                if channel_embeds.dim() == 2:
                    shift_msa = shift_msa.unsqueeze(0)
                    scale_msa = scale_msa.unsqueeze(0)
                    gate_msa = gate_msa.unsqueeze(0)
                    shift_mlp = shift_mlp.unsqueeze(0)
                    scale_mlp = scale_mlp.unsqueeze(0)
                    gate_mlp = gate_mlp.unsqueeze(0)

                def apply_modulation(value, shift, scale):
                    return modulate(value, shift, scale)

                def apply_gate(gate, value):
                    return gate * value

                def apply_drop_path(value):
                    return self.drop_path(value)

                def apply_attention(value, return_weights=False):
                    return self.attn(value, mask=mask, return_attention=return_weights)

            if return_attention:
                attn_out, attn_weights = apply_attention(
                    apply_modulation(self.norm1(x), shift_msa, scale_msa),
                    return_weights=True,
                )
                x = x + apply_gate(gate_msa, apply_drop_path(attn_out))
                x = x + apply_gate(
                    gate_mlp,
                    apply_drop_path(
                        self.mlp(apply_modulation(self.norm2(x), shift_mlp, scale_mlp))
                    ),
                )
                return x, attn_weights

            attn_out = apply_attention(
                apply_modulation(self.norm1(x), shift_msa, scale_msa)
            )
            x = x + apply_gate(gate_msa, apply_drop_path(attn_out))
            x = x + apply_gate(
                gate_mlp,
                apply_drop_path(
                    self.mlp(apply_modulation(self.norm2(x), shift_mlp, scale_mlp))
                ),
            )
        else:
            # Standard transformer block without adaptive normalization
            if return_attention:
                attn_out, attn_weights = self.attn(
                    self.norm1(x), mask=mask, return_attention=True
                )
                x = x + self.drop_path(attn_out)
                x = x + self.drop_path(self.mlp(self.norm2(x)))
                return x, attn_weights
            else:
                x = x + self.drop_path(self.attn(self.norm1(x), mask=mask))
                x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


class PatchEmbed(nn.Module):
    """Image to Patch Embedding module.

    This module converts an image into a sequence of patch embeddings using
    a convolutional layer.

    Parameters
    ----------
    img_size : int, optional
        Size of input image, by default 224
    patch_size : int, optional
        Size of each patch, by default 16
    in_chans : int, optional
        Number of input channels, by default 3
    embed_dim : int, optional
        Embedding dimension, by default 768
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        num_patches = (img_size // patch_size) * (img_size // patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the patch embedding module.

        Parameters
        ----------
        x : torch.Tensor
            Input image tensor of shape (B, C, H, W)

        Returns
        -------
        torch.Tensor
            Sequence of patch embeddings of shape (B, N, D)
        """
        B, C, H, W = x.shape
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class PatchEmbedPerChannel(nn.Module):
    """Image to Patch Embedding module with separate embeddings per channel.

    This module converts an image into a sequence of patch embeddings using
    separate convolutional layers for each channel.

    Parameters
    ----------
    img_size : int, optional
        Size of input image, by default 224
    patch_size : int, optional
        Size of each patch, by default 16
    in_chans : int, optional
        Number of input channels, by default 3
    embed_dim : int, optional
        Embedding dimension, by default 768
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        num_patches = (img_size // patch_size) * (img_size // patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(
            in_channels=in_chans,
            out_channels=embed_dim * in_chans,
            kernel_size=patch_size,
            stride=patch_size,
            groups=in_chans,
        )

        # Convert conv weights to channels_last for better performance
        # This is a one-time operation
        self.proj.weight.data = self.proj.weight.data.to(
            memory_format=torch.channels_last
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the per-channel patch embedding module.

        Parameters
        ----------
        x : torch.Tensor
            Input image tensor of shape (B, C, H, W)

        Returns
        -------
        torch.Tensor
            Patch embeddings of shape (B, C, N, D): each channel is embedded
            separately into its own sequence of N patches
        """
        B, C, H, W = x.shape

        # Convert input to channels_last (in-place)
        x = x.contiguous(memory_format=torch.channels_last)

        # Apply grouped convolution
        x = self.proj(x)  # (B, C*embed_dim, num_patches_h, num_patches_w)

        # Reshape more efficiently: avoid intermediate .shape[0] access
        # (B, C*embed_dim, num_patches_h, num_patches_w) -> (B, C, embed_dim, num_patches)
        x = x.view(B, C, self.embed_dim, -1)

        # Transpose to final shape: (B, C, num_patches, embed_dim)
        x = x.transpose(2, 3).contiguous()

        return x


class PatchEmbedSharedPerChannel(nn.Module):
    """Image to Patch Embedding module with shared embedding weights across all channels.

    This module converts an image into a sequence of patch embeddings by applying
    the *same* convolutional layer to each channel independently (weight sharing).
    Patch representations are created channel-wise, but all channels share the same
    patch embedding kernel for maximal parameter efficiency.

    Parameters
    ----------
    img_size : int, optional
        Size of input image, by default 224
    patch_size : int, optional
        Size of each patch, by default 16
    in_chans : int, optional
        Number of input channels, by default 3
    embed_dim : int, optional
        Embedding dimension, by default 768
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        num_patches = (img_size // patch_size) * (img_size // patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        # Shared patch embedding across all channels: 1 input channel
        self.proj = nn.Conv2d(
            in_channels=1,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the patch embedding module with shared weights for all channels.

        Parameters
        ----------
        x : torch.Tensor
            Input image tensor of shape (B, C, H, W)

        Returns
        -------
        torch.Tensor
            Patch embeddings of shape (B, num_channels, num_patches, embed_dim).
            Each channel is embedded with the same kernel.
        """
        # Keep channels as the depth axis and apply the shared spatial kernel in
        # one Conv3D operation. The depth-1 kernel cannot mix channels. Retaining
        # the Conv2D-shaped parameter and unsqueezing it at execution time keeps
        # all existing checkpoint keys and tensor shapes backward-compatible.
        x = nn.functional.conv3d(
            x.unsqueeze(1),
            self.proj.weight.unsqueeze(2),
            self.proj.bias,
            stride=(1, self.patch_size, self.patch_size),
        )  # (B, embed_dim, C, patches_h, patches_w)

        return x.flatten(3).permute(0, 2, 3, 1)  # (B, C, num_patches, embed_dim)


class ChannelAdaptiveTokenizer(nn.Module):
    """Base class for channel-adaptive tokenizers.

    This abstract base class provides common functionality for tokenizers that
    process channels separately before combining them. It handles:
    - Patch embedding initialization (shared or per-channel)
    - Channel embedding modes (none, learned)

    Subclasses should implement the forward() method to define how channels
    are combined.

    Parameters
    ----------
    img_size : int, optional
        Size of input image, by default 224
    patch_size : int, optional
        Size of each patch, by default 16
    in_chans : int, optional
        Number of input channels, by default 3
    embed_dim : int, optional
        Embedding dimension, by default 768
    drop_rate : float, optional
        Dropout rate, by default 0.0
    channel_embed_mode : Literal["none", "learned"], optional
        Mode for channel embeddings, by default "learned".
        - "none": No channel-specific embeddings
        - "learned": Learnable embeddings per channel (fixed after training)
    channel_embed_scale : float, optional
        Scale factor for channel embeddings, by default 0.02.
    shared_patch_embed : bool, optional
        Whether to share patch embedding weights across all channels, by default True.
    **kwargs : Any
        Additional keyword arguments
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        drop_rate: float = 0.0,
        channel_embed_mode: Literal["none", "learned"] = "learned",
        channel_embed_scale: float = 0.02,
        shared_patch_embed: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.num_features = self.embed_dim = embed_dim
        self.in_chans = in_chans
        self.num_patches = (img_size // patch_size) * (img_size // patch_size)
        self.patch_size = patch_size
        self.channel_embed_mode = channel_embed_mode
        self.channel_embed_scale = channel_embed_scale
        self.shared_patch_embed = shared_patch_embed
        self.drop_rate = drop_rate

        # Validate channel_embed_mode
        if channel_embed_mode not in ["none", "learned"]:
            raise ValueError(
                f"channel_embed_mode must be one of ['none', 'learned'], "
                f"got '{channel_embed_mode}'"
            )

        # Initialize patch embedding based on shared_patch_embed parameter
        if self.shared_patch_embed:
            self.patch_embed = PatchEmbedSharedPerChannel(
                img_size=img_size,
                patch_size=patch_size,
                in_chans=in_chans,
                embed_dim=embed_dim,
            )
        else:
            self.patch_embed = PatchEmbedPerChannel(
                img_size=img_size,
                patch_size=patch_size,
                in_chans=in_chans,
                embed_dim=embed_dim,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass - to be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement forward()")


class ChannelMixingTokenizer(ChannelAdaptiveTokenizer):
    """Channel Mixing Tokenizer module.

    This module implements a tokenizer that mixes information across channels
    using transformer blocks before producing the final patch embeddings.

    Parameters
    ----------
    img_size : int, optional
        Size of input image, by default 224
    patch_size : int, optional
        Size of each patch, by default 16
    in_chans : int, optional
        Number of input channels, by default 3
    embed_dim : int, optional
        Embedding dimension, by default 768
    drop_rate : float, optional
        Dropout rate, by default 0.0
    tokenizer_depth : int, optional
        Number of transformer blocks in tokenizer, by default 3
    num_heads : int, optional
        Number of attention heads, by default 6
    mlp_ratio : float, optional
        Ratio of mlp hidden dim to embedding dim, by default 1
    qkv_bias : bool, optional
        Whether to use bias in query, key, value projections, by default True
    qk_scale : float, optional
        Override default qk scale of head_dim ** -0.5 if set, by default None
    attn_drop_rate : float, optional
        Attention dropout rate, by default 0.0
    drop_path_rate : float, optional
        Stochastic depth rate, by default 0.0
    norm_layer : Type[nn.Module], optional
        Normalization layer type, by default partial(nn.LayerNorm, eps=1e-6)
    channel_embed_mode : Literal["none", "learned"], optional
        Mode for channel embeddings, by default "learned".
        - "none": No channel-specific embeddings
        - "learned": Learnable embeddings per channel (fixed after training)
    channel_embed_scale : float, optional
        Scale factor for channel embeddings, by default 0.02.
        For "learned" mode, this is the norm of the whole embedding table at
        initialization (the table is drawn as one random vector of that norm).
    shared_patch_embed : bool, optional
        Whether to share patch embedding weights across all channels, by default True.
        If True, uses PatchEmbedSharedPerChannel (same kernel for all channels).
        If False, uses PatchEmbedPerChannel (separate kernels per channel).
    use_ada_norm : bool, optional
        Whether to use adaptive layer normalization in tokenizer blocks, by default False.
        When True, each channel gets its own learned scale/shift parameters for normalization.
    num_channel_embeds : int, optional
        Total number of channel embeddings to create. If None, defaults to in_chans.
        For multi-dataset training with separate embeddings, this should be the sum
        of channels across all datasets (e.g., 12 for CHAMMI: 4+3+5).
    num_memory_tokens : int, optional
        Number of learnable per-patch memory tokens, by default 0.
        Memory tokens are inserted after CLS: [CLS, mem_0..M-1, ch_0..ch_{C-1}].
        They participate in attention but are excluded from output aggregation.
        They are register-like: no positional embedding, near-zero initialization.
    masking_strategy : MaskingStrategy, optional
        Pluggable masking strategy instance for training (DCP, ChannelDropout, etc.).
        Use DCPMasking for ChaMAEViT-style dynamic channel-patch masking.
        Use ChannelDropoutMasking for per-patch Bernoulli dropout.
        If None (default), no channel masking is applied during training.
    masking : dict, optional
        Alternative to masking_strategy: Hydra config dict with _target_ key.
        Example: {"_target_": "channel_mixer.models.masking.DCPMasking", "patch_ratio": 0.5}
        If both masking_strategy and masking are provided, masking_strategy takes precedence.
    adaln_init_gate_bias : float, optional
        Initial bias for AdaLN gate parameters, by default 1.0 (gates open).
        Set explicitly to 0.0 for DiT-style closed-gate initialization.
    adaln_zero_init : bool, optional
        Whether a VisionTransformer's weight initialization keeps the AdaLN-Zero
        initialization (zero weights, configured gate bias), by default False. False
        re-initializes the modulation layers with weights of std 0.02 and zero bias,
        as the paper runs did.
    num_cmt : int, optional
        Number of channel-mixing tokens (CMTs) per patch, by default 1.
        With k > 1 the sequence becomes [CMT_0..CMT_{k-1}, mem_0..M-1, ch_0..ch_{C-1}]
        and a CMT may not attend to another CMT (all other attention is unchanged).
        k = 1 is the original single-CMT model, bit-for-bit.
    cmt_readout : Literal["flatten", "pooled"], optional
        How the k CMT outputs are handed to the consumer, by default "flatten".
        - "flatten": emit all k tokens per patch -> (B, k*num_patches, embed_dim).
          Used for supervised training, where the ViT consumes every CMT.
        - "pooled": collapse them to one token per patch -> (B, num_patches, embed_dim).
          Required by the autoencoder decoder. Only implemented for num_cmt=1.
    **kwargs : Any
        Additional keyword arguments
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        drop_rate: float = 0.0,
        tokenizer_depth: int = 3,  # Default tokenizer depth
        num_heads: int = 6,  # Set to default of ViT-Small
        mlp_ratio: float = 1,  # MLP ratio for tokenizer blocks
        qkv_bias: bool = True,  # Set to default of ViTs
        qk_scale: Optional[float] = None,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        norm_layer: Type[nn.Module] = partial(
            nn.LayerNorm, eps=1e-6
        ),  # Set to default of ViTs
        channel_embed_mode: Literal["none", "learned"] = "learned",
        channel_embed_scale: float = 0.02,
        shared_patch_embed: bool = True,
        use_ada_norm: bool = False,
        num_channel_embeds: Optional[int] = None,
        num_memory_tokens: int = 0,
        masking_strategy: Optional["MaskingStrategy"] = None,
        masking: Optional[Dict[str, Any]] = None,
        adaln_init_gate_bias: float = 1.0,
        adaln_zero_init: bool = False,
        # Number of CMTs per patch and how they are handed downstream. Declared
        # explicitly (not swallowed by **kwargs) so a misspelled key raises.
        num_cmt: int = 1,
        cmt_readout: Literal["flatten", "pooled"] = "flatten",
        **kwargs: Any,
    ) -> None:
        # Call parent class to initialize common components
        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            drop_rate=drop_rate,
            channel_embed_mode=channel_embed_mode,
            channel_embed_scale=channel_embed_scale,
            shared_patch_embed=shared_patch_embed,
            **kwargs,
        )

        # Masking strategy for channel dropout during training
        # Priority: masking_strategy > masking config dict
        if masking_strategy is not None:
            self.masking_strategy = masking_strategy
        elif masking is not None:
            # Use Hydra's instantiate for _target_ based config

            self.masking_strategy = instantiate(masking)
        else:
            self.masking_strategy = None

        # Store use_ada_norm flag
        self.use_ada_norm = use_ada_norm
        self.adaln_init_gate_bias = adaln_init_gate_bias

        # Number of CMTs per patch. Everything downstream indexes the CMT block as
        # [0 : num_cmt], so this replaces the hard-coded 1 throughout this class.
        if num_cmt < 1:
            raise ValueError(f"num_cmt must be >= 1, got {num_cmt}")
        if cmt_readout not in ("flatten", "pooled"):
            raise ValueError(
                f"cmt_readout must be 'flatten' or 'pooled', got {cmt_readout!r}"
            )
        # "pooled" with several CMTs needs an attention-pooling head, which is not
        # implemented. Reject at construction rather than on the first forward pass, so a
        # misconfigured run dies immediately.
        if cmt_readout == "pooled" and num_cmt > 1:
            raise NotImplementedError(
                f"cmt_readout='pooled' with num_cmt={num_cmt} requires a CMT attention "
                f"pooling head, which is not implemented. Use "
                f"cmt_readout='flatten' for supervised training, or num_cmt=1."
            )
        self.num_cmt = num_cmt
        self.cmt_readout = cmt_readout
        # Tokens this tokenizer emits per spatial patch. The ViT reads this to size its
        # positional embedding and masks; the autoencoder requires it to be 1.
        self.tokens_per_patch = num_cmt if cmt_readout == "flatten" else 1
        # Diagnostic slot: mean pairwise cosine similarity between the k CMT outputs,
        # filled during forward() when k > 1 and read by the LightningModules for
        # logging. Plain attribute (not a buffer) so it never enters state_dict/DDP.
        self._last_cmt_cos: Optional[torch.Tensor] = None

        # Number of channel embeddings: may differ from in_chans for separate embedding mode
        self.num_channel_embeds = (
            num_channel_embeds if num_channel_embeds is not None else in_chans
        )

        # Tokenizer memory tokens. They are local, per-patch latent tokens
        # inserted into the ChannelMixer sequence, but are kept register-like:
        # no learned positional embedding and near-zero initialization.
        self.num_memory_tokens = num_memory_tokens
        if num_memory_tokens > 0:
            # Shape: (1, 1, M, D) - expandable to (B, num_patches, M, D)
            self.memory_tokens = nn.Parameter(
                torch.zeros(1, 1, num_memory_tokens, embed_dim)
            )
        else:
            self.memory_tokens = None

        # Add channel embeddings based on mode (4D for mixer: includes patch dim)
        if self.channel_embed_mode == "learned":
            # Learned channel-specific positional embedding
            # Shape: (1, num_cmt+num_channel_embeds, 1, embed_dim) - one embedding per CMT
            # (rows 0..num_cmt-1) plus one per channel (rows num_cmt..). Each CMT gets its
            # own learnable row, which is the "separate PE per CMT" design decision; at
            # num_cmt=1 this is the original (1, num_channel_embeds+1, 1, embed_dim).
            # CMT rows are initialized non-zero like the channel rows: with an all-zero
            # row the AdaLN modulation of that token would be its bias alone.
            # Note: num_channel_embeds >= in_chans for separate embedding mode
            pos_channel_embed = torch.zeros(
                1, self.num_cmt + self.num_channel_embeds, 1, embed_dim
            )
            self.pos_channel_embed = nn.Parameter(pos_channel_embed)

            # Initialize all embeddings (including the CMT rows). orthogonal_ treats the
            # table as a single row, so this draws one random vector with total norm
            # channel_embed_scale; the individual embeddings are not mutually orthogonal.
            nn.init.orthogonal_(self.pos_channel_embed, gain=channel_embed_scale)

        # AdaLN conditions on the learned channel embeddings.
        if use_ada_norm and channel_embed_mode == "none":
            raise ValueError(
                "channel_embed_mode cannot be 'none' when use_ada_norm=True. "
                "Please set channel_embed_mode to 'learned'."
            )

        # The channel-mixing tokens (CMTs) themselves: num_cmt learnable queries, shared
        # across patches and samples. Kept under the historical name `channel_cls_token`
        # because it is a checkpoint key (tokenizer_utils matches by name) - renaming it
        # would silently break every existing autoencoder checkpoint.
        # Shape (1, num_cmt, 1, D); the trunc_normal_ below gives each CMT its own draw.
        self.channel_cls_token = nn.Parameter(
            torch.zeros(1, self.num_cmt, 1, embed_dim)
        )
        dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, tokenizer_depth)
        ]  # stochastic depth decay rule
        self.tokenizer_blocks = nn.ModuleList(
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
                    use_ada_norm=use_ada_norm,
                    adaln_init_gate_bias=adaln_init_gate_bias,
                    adaln_zero_init=adaln_zero_init,
                    num_channels=in_chans + 1,  # +1 for CLS token
                )
                for i in range(tokenizer_depth)
            ]
        )

        self.tokenizer_norm = norm_layer(embed_dim)

        # Initialize channel CLS token separately
        trunc_normal_(self.channel_cls_token, std=0.02)

        # Initialize tokenizer memory tokens like DINOv2-style registers:
        # near-zero learned latents with no positional embedding.
        if self.num_memory_tokens > 0:
            nn.init.normal_(self.memory_tokens, std=1e-6)

    def _generate_zero_channel_mask(
        self,
        channel_has_data: torch.Tensor,
        num_patches: int,
        num_channels: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Generate attention mask for zero-padded channels.

        Builds the mask that prevents attention to the channels marked as empty in
        channel_has_data (the caller detects the all-zero channels).

        Parameters
        ----------
        channel_has_data : torch.Tensor
            Boolean tensor of shape (B, nc) indicating which channels have non-zero data
        num_patches : int
            Number of patches per image
        num_channels : int
            Number of data channels (excluding CLS token)
        device : torch.device
            Device to create tensor on

        Returns
        -------
        torch.Tensor
            Boolean attention mask of shape (B*num_patches, 1, 1, num_cmt+num_channels)
            where True = attend (keep), False = mask out.
            Compatible with MaskedAttention's masked_fill logic.
        """
        B = channel_has_data.shape[0]

        # The num_cmt CMT columns are always readable, prepend them: (B, k+nc)
        full_mask = torch.cat(
            [
                torch.ones(B, self.num_cmt, dtype=torch.bool, device=device),
                channel_has_data,
            ],
            dim=1,
        )

        # Expand for all patches and reshape for attention: (B*num_patches, 1, 1, nc+1)
        attn_mask = (
            full_mask.unsqueeze(1)
            .expand(-1, num_patches, -1)
            .reshape(B * num_patches, 1, 1, -1)
        )

        # Return as boolean: True = attend, False = mask out
        return attn_mask

    def _convert_strategy_mask_to_attn_mask(
        self,
        strategy_mask: torch.Tensor,
        batch_size: int,
        num_patches: int,
    ) -> torch.Tensor:
        """Convert MaskingStrategy output to attention mask format.

        Converts from strategy format (B, num_patches, num_channels) to
        attention format (B*num_patches, 1, 1, num_channels+1) with CLS token.

        Parameters
        ----------
        strategy_mask : torch.Tensor
            Boolean mask from MaskingStrategy.generate_mask() of shape
            (B, num_patches, num_channels) where True=visible, False=masked.
        batch_size : int
            Batch size (B)
        num_patches : int
            Number of patches per image (N)

        Returns
        -------
        torch.Tensor
            Boolean attention mask of shape (B*num_patches, 1, 1, num_cmt+num_channels)
            where True=attend, False=mask. The CMT columns are always True.
        """
        B, N, C = strategy_mask.shape
        device = strategy_mask.device

        # The num_cmt CMT columns are always visible (positions 0..k-1): (B, N, k)
        cls_mask = torch.ones(B, N, self.num_cmt, dtype=torch.bool, device=device)

        # Concatenate CMTs with channel mask: (B, N, k+C)
        full_mask = torch.cat([cls_mask, strategy_mask], dim=-1)

        # Reshape for attention: (B*N, 1, 1, k+C)
        attn_mask = full_mask.reshape(B * N, 1, 1, -1)

        return attn_mask

    def _apply_cmt_block_mask(self, key_mask: torch.Tensor) -> torch.Tensor:
        """Forbid attention between distinct CMTs."""
        if self.num_cmt == 1:
            return key_mask

        sequence_length = key_mask.shape[-1]
        allow = key_mask.expand(-1, -1, sequence_length, -1).clone()
        allow[:, :, : self.num_cmt, : self.num_cmt] = torch.eye(
            self.num_cmt, dtype=torch.bool, device=allow.device
        )
        return allow

    def _build_embedding_indices(
        self,
        channel_offset: torch.Tensor,
        num_channels: int,
        channel_has_data: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build indices for selecting channel embeddings with per-sample offset.

        For separate embedding mode, each dataset has its own range of embedding
        indices. This method builds the index tensor to select the correct
        embeddings for each sample based on its channel_offset.

        The embedding table has structure:
        - Index 0..num_cmt-1: CMT embeddings (one row per channel-mixing token)
        - Index num_cmt..: Data channel embeddings

        When images are padded to max_channels (e.g., a 5-channel dataset padded
        to 29), the padded channels would produce out-of-range indices. The
        channel_has_data mask identifies which channels are real; padded channels
        get index 0 (CMT_0 — a valid dummy that is masked out in attention anyway).

        Parameters
        ----------
        channel_offset : torch.Tensor
            Per-sample channel offsets, shape (B,)
        num_channels : int
            Number of data channels per sample (may include padding)
        channel_has_data : torch.Tensor, optional
            Boolean mask of shape (B, num_channels) indicating which channels
            have real data. Padded channels get a safe dummy index.
            If None, all channels are assumed real.

        Returns
        -------
        torch.Tensor
            Index tensor of shape (B, num_channels) containing data channel indices.
            Real channels: [offset+num_cmt, ..., offset+num_cmt+n_real-1].
            Padded channels: 0 (safe dummy, masked out in attention).
            Note: the CMT indices (0..num_cmt-1) are NOT included - they are always
            selected separately.
        """
        B = channel_offset.shape[0]
        device = channel_offset.device

        # Base indices for data channels: [num_cmt, ..., num_cmt+num_channels-1]
        # (starting at num_cmt because rows 0..num_cmt-1 are reserved for the CMTs)
        base_indices = torch.arange(
            self.num_cmt, num_channels + self.num_cmt, device=device
        ).unsqueeze(0)

        # Add per-sample offset: (B, 1) + (1, nc) -> (B, nc)
        indices = channel_offset.unsqueeze(1) + base_indices

        # Safety: map padded channel indices to 0 to prevent out-of-bounds access.
        # In separate embedding mode, each dataset's offset only covers its real
        # channels. With channel padding (e.g., 5-ch dataset padded to 29), the
        # formula offset + [1..29] would exceed the table for later datasets.
        #
        # Index 0 (CLS embedding) is used as the fallback. The fetched value is
        # irrelevant: all three call sites (prepare_tokens, adaLN, RolledOut)
        # multiply embeddings by channel_has_data before use, so padded positions
        # are always zeroed out regardless of what embedding was fetched.
        if channel_has_data is not None:
            indices = indices.masked_fill(~channel_has_data, 0)

        return indices

    def prepare_tokens(
        self,
        x: torch.Tensor,
        channel_has_data: Optional[torch.Tensor] = None,
        channel_offset: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Prepare tokens from input tensor with optional channel masking.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C, H, W)
        channel_has_data : torch.Tensor, optional
            Boolean mask of shape (B, C) indicating which channels have real data.
            If provided, channel embeddings are only added to real channels.
            If None, embeddings are added to all channels.
        channel_offset : torch.Tensor, optional
            Per-sample channel embedding offsets, shape (B,).
            For separate embedding mode, each sample selects embeddings from
            [offset+num_cmt : offset+num_cmt+nc] instead of [num_cmt : num_cmt+nc].
            If None, uses default indices [0, ..., num_cmt+nc-1] (shared mode).

        Returns
        -------
        torch.Tensor
            Prepared tokens of shape (B, num_patches, num_cmt+C, embed_dim)
        """
        B, nc, w, h = x.shape
        x = self.patch_embed(
            x
        )  # patch linear embedding per channel (B, nc, num_patches, D)
        # Then prepend the num_cmt channel-mixing tokens, which will summarize information
        # across the channel tokens of this patch.
        # NOTE: The number of patches can differ during training, thus we expand the channel_cls_token by x.shape[2] which corresponds to num_patches
        # expand() is already generic over the CMT axis, so this line is unchanged by k.
        channel_cls_tokens = self.channel_cls_token.expand(B, -1, x.shape[2], -1)
        x = torch.cat([channel_cls_tokens, x], dim=1)  # (B, num_cmt+nc, N, D)

        # Add channel embeddings based on mode
        # Only add embeddings to real channels (not padding) when channel_has_data is provided
        if not self.use_ada_norm:
            if self.channel_embed_mode == "learned":
                # Determine whether to use offset-based embedding selection
                use_offset = channel_offset is not None and channel_offset.any()

                if use_offset:
                    # Separate embedding mode: select embeddings based on per-sample offset
                    # Build indices for data channels: (B, nc) with [offset+num_cmt, ..., offset+num_cmt+n_real-1]
                    data_indices = self._build_embedding_indices(
                        channel_offset, nc, channel_has_data
                    )
                    # Prepend the num_cmt CMT rows (always 0..num_cmt-1, dataset-independent):
                    # (B, num_cmt+nc) with [0, .., num_cmt-1, offset+num_cmt, ...]
                    cls_idx = (
                        torch.arange(self.num_cmt, dtype=torch.long, device=x.device)
                        .unsqueeze(0)
                        .expand(B, -1)
                    )
                    indices = torch.cat([cls_idx, data_indices], dim=1)
                    # pos_channel_embed: (1, num_cmt+num_channel_embeds, 1, D)
                    # pos_channel_embed[0]: (num_cmt+num_channel_embeds, 1, D)
                    # After indexing with indices: (B, num_cmt+nc, 1, D)
                    selected_embeds = self.pos_channel_embed[
                        0, indices
                    ]  # (B, num_cmt+nc, 1, D)

                    if channel_has_data is not None:
                        # Create mask for real channels: (B, num_cmt+nc, 1, 1)
                        cls_mask = torch.ones(
                            B, self.num_cmt, dtype=torch.bool, device=x.device
                        )
                        full_mask = torch.cat([cls_mask, channel_has_data], dim=1)
                        real_mask = full_mask.unsqueeze(-1).unsqueeze(-1)
                        x = x + selected_embeds * real_mask.to(x.dtype)
                    else:
                        x = x + selected_embeds
                else:
                    # Shared embedding mode: use embeddings [0, ..., num_cmt+nc-1] directly
                    if channel_has_data is not None:
                        # Create mask for real channels: (B, num_cmt+nc, 1, 1)
                        # Indices 0..num_cmt-1 are the CMTs (always real), the rest are channels
                        cls_mask = torch.ones(
                            B, self.num_cmt, dtype=torch.bool, device=x.device
                        )
                        full_mask = torch.cat([cls_mask, channel_has_data], dim=1)
                        real_mask = full_mask.unsqueeze(-1).unsqueeze(
                            -1
                        )  # (B, num_cmt+nc, 1, 1)
                        # Only add embeddings where mask is True
                        x = x + self.pos_channel_embed[
                            :, : nc + self.num_cmt
                        ] * real_mask.to(x.dtype)
                    else:
                        x = x + self.pos_channel_embed[:, : nc + self.num_cmt]

        # Go from (B, num_cmt+nc, Num_Patches, D) to (B, Num_Patches, num_cmt+nc, D)
        x = x.transpose(1, 2)
        return x

    def forward(
        self,
        x: torch.Tensor,
        n_real_channels: Optional[torch.Tensor] = None,
        channel_offset: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass of the channel mixing tokenizer.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C, H, W)
        n_real_channels : torch.Tensor, optional
            Number of real (non-padded) channels per sample, shape (B,).
            If provided, uses this to determine which channels are real vs padding.
            Real channels must come first, padding channels last.
            If None, training treats all channels as real. During inference,
            channels whose complete input plane is zero are treated as unavailable.
        channel_offset : torch.Tensor, optional
            Per-sample channel embedding offsets, shape (B,).
            For separate embedding mode, each sample selects embeddings from
            [offset+num_cmt : offset+num_cmt+nc] instead of [num_cmt : num_cmt+nc].
            If None, uses default indices (shared mode).

        Returns
        -------
        torch.Tensor
            Patch tokens of shape (B, num_patches*tokens_per_patch, embed_dim):
            (B, num_patches, D) with a single CMT or a pooled readout, and
            (B, num_cmt*num_patches, D) with cmt_readout="flatten" and num_cmt > 1
            (patch-major: [p0_cmt0, p0_cmt1, p1_cmt0, ...]).
        """
        B, nc, w, h = x.shape

        # Determine which channels have real data. Automatic zero-channel
        # detection is inference-only so training behavior and cost are unchanged.
        if n_real_channels is not None:
            channel_has_data = create_channel_mask_from_count(
                n_real_channels, nc, x.device
            )
            if not self.training:
                channel_has_data = channel_has_data & torch.count_nonzero(
                    x.detach(), dim=(2, 3)
                ).ne(0)
        elif not self.training:
            channel_has_data = torch.count_nonzero(x.detach(), dim=(2, 3)).ne(0)
        else:
            channel_has_data = torch.ones(B, nc, dtype=torch.bool, device=x.device)

        # For each image patch we get nc channel wise tokens + 1 channel-aware cls token
        x = self.prepare_tokens(
            x, channel_has_data=channel_has_data, channel_offset=channel_offset
        )

        num_patches = x.size(1)

        # Generate attention masks
        attn_mask = None

        # Do not pass an all-True mask for dense inference because arbitrary
        # attention masks can prevent CUDA SDPA from selecting FlashAttention.
        has_inferred_missing_channels = (
            not self.training
            and n_real_channels is None
            and not channel_has_data.all().item()
        )
        if n_real_channels is not None or has_inferred_missing_channels:
            attn_mask = self._generate_zero_channel_mask(
                channel_has_data=channel_has_data,
                num_patches=num_patches,
                num_channels=nc,
                device=x.device,
            )

        # 2. Apply masking strategy during training
        if self.training and self.masking_strategy is not None:
            # Use pluggable masking strategy (DCP, ChannelDropout, etc.)
            strategy_mask = self.masking_strategy.generate_mask(
                batch_size=B,
                num_patches=num_patches,
                num_channels=nc,
                channel_has_data=channel_has_data,
                device=x.device,
            )
            # Convert strategy format (B, N, C) to attention format (B*N, 1, 1, num_cmt+C)
            strategy_attn_mask = self._convert_strategy_mask_to_attn_mask(
                strategy_mask, B, num_patches
            )
            # Combine with the padding mask when one is present.
            if attn_mask is None:
                attn_mask = strategy_attn_mask
            else:
                attn_mask = attn_mask & strategy_attn_mask

        # Insert memory tokens into attention mask if configured
        # Memory tokens are ALWAYS valid (never masked out)
        if self.num_memory_tokens > 0 and attn_mask is not None:
            # Current mask: (B*num_patches, 1, 1, k+nc) where [CMT_0..k-1, ch_0..ch_{nc-1}]
            # Insert M True values after the CMT block
            # New mask: (B*num_patches, 1, 1, k+M+nc) = [CMT_0..k-1, mem_0..M-1, ch_0..nc-1]
            B_patches = attn_mask.shape[0]
            mem_mask = torch.ones(
                B_patches,
                1,
                1,
                self.num_memory_tokens,
                dtype=torch.bool,
                device=attn_mask.device,
            )
            # Split at num_cmt instead of 1: the CMT block is now k columns wide.
            cls_mask = attn_mask[:, :, :, : self.num_cmt]  # CMTs at indices 0..k-1
            ch_mask = attn_mask[:, :, :, self.num_cmt :]  # Channels after them
            attn_mask = torch.cat([cls_mask, mem_mask, ch_mask], dim=-1)

        # Generate channel embeddings for adaLN-Zero if enabled
        # These will be used by the shared MLP to generate modulation parameters
        channel_embeds = None
        if self.use_ada_norm:
            # Create channel embeddings: one embedding per channel (including CLS)
            embed_dim = x.size(-1)
            num_patches = x.size(1)

            if self.channel_embed_mode == "learned":
                # Determine whether to use offset-based embedding selection
                use_offset = channel_offset is not None and channel_offset.any()

                if use_offset:
                    # Separate embedding mode: select embeddings based on per-sample offset
                    # Build indices for data channels: (B, nc) with [offset+k, ..., offset+k+n_real-1]
                    data_indices = self._build_embedding_indices(
                        channel_offset, nc, channel_has_data
                    )
                    # Prepend the k CMT rows: (B, k+nc) with [0..k-1, offset+k, ...]
                    cls_idx = (
                        torch.arange(self.num_cmt, dtype=torch.long, device=x.device)
                        .unsqueeze(0)
                        .expand(B, -1)
                    )
                    indices = torch.cat([cls_idx, data_indices], dim=1)
                    # pos_channel_embed[0, :, 0, :]: (num_cmt+num_channel_embeds, embed_dim)
                    base_embeds_table = self.pos_channel_embed[0, :, 0, :]
                    # After indexing: (B, k+nc, embed_dim)
                    channel_embeds = base_embeds_table[indices]
                else:
                    # Shared embedding mode: use embeddings [0, ..., k+nc-1] directly
                    # Shape: (1, num_cmt+num_channel_embeds, 1, D) -> (k+nc, D)
                    base_embeds = self.pos_channel_embed[0, : nc + self.num_cmt, 0, :]
                    # Expand to (B, k+nc, D)
                    channel_embeds = base_embeds.unsqueeze(0).expand(B, -1, -1).clone()

                # Create per-sample mask: the k CMTs are always real, then data channels
                # channel_has_data is (B, nc), we prepend True for every CMT
                cls_mask = torch.ones(
                    B, self.num_cmt, dtype=torch.bool, device=x.device
                )
                full_mask = torch.cat([cls_mask, channel_has_data], dim=1)  # (B, k+nc)

                # Zero out padded channel embeddings per sample
                channel_embeds = channel_embeds * full_mask.unsqueeze(-1).to(
                    channel_embeds.dtype
                )

                # Keep conditioning compact as (B, k+nc, D). Each Block
                # projects it once and broadcasts modulation over spatial patches.

                # Insert zeros for memory tokens after the CMTs (memory tokens don't need channel embeddings)
                if self.num_memory_tokens > 0:
                    # channel_embeds: (B, k+nc, D) = [CMT_0..k-1, ch_0..nc-1]
                    # Insert M zeros after the CMT block
                    mem_embeds = torch.zeros(
                        B,
                        self.num_memory_tokens,
                        channel_embeds.size(-1),
                        dtype=channel_embeds.dtype,
                        device=channel_embeds.device,
                    )
                    # Split at num_cmt instead of 1 (k CMT conditioning rows).
                    cls_embeds = channel_embeds[:, : self.num_cmt, :]  # CMTs
                    ch_embeds = channel_embeds[:, self.num_cmt :, :]  # Channels
                    channel_embeds = torch.cat(
                        [cls_embeds, mem_embeds, ch_embeds], dim=1
                    )

        # Insert memory tokens into sequence if configured. These are plain
        # unpositioned latent tokens: no memory_pos_embed is added.
        # x is currently (B, num_patches, k+nc, D) = [CMT_0..k-1, ch_0, ..., ch_{nc-1}]
        # After insertion: (B, num_patches, k+M+nc, D) = [CMT_0..k-1, mem_0..M-1, ch_0..nc-1]
        if self.num_memory_tokens > 0:
            # Expand memory tokens to (B, num_patches, M, D)
            mem = self.memory_tokens.expand(B, num_patches, -1, -1)

            # Split x into the k CMTs and the channels (split at num_cmt, not 1)
            cls_tok = x[:, :, : self.num_cmt, :]  # (B, num_patches, k, D)
            channels = x[:, :, self.num_cmt :, :]  # (B, num_patches, nc, D)

            # Concatenate: [CMTs, memory, channels]
            x = torch.cat([cls_tok, mem, channels], dim=2)

        # Promote the key mask to a query-specific mask and block only off-diagonal
        # attention within the CMT block.
        if self.num_cmt > 1 and attn_mask is None:
            attn_mask = torch.ones(
                B * num_patches,
                1,
                1,
                x.size(2),
                dtype=torch.bool,
                device=x.device,
            )
        if attn_mask is not None:
            attn_mask = self._apply_cmt_block_mask(attn_mask)

        # With AdaLN, retain (B, patches, tokens, D) through normalization,
        # modulation, gating, residuals, and MLPs. Blocks flatten only around
        # attention and DropPath, whose batch semantics are per spatial patch.
        # The non-AdaLN path keeps its historical flattened representation.
        if not self.use_ada_norm:
            x = x.reshape(-1, x.size(2), x.size(3))
        for blk in self.tokenizer_blocks:
            x = blk(x, mask=attn_mask, channel_embeds=channel_embeds)
        x = self.tokenizer_norm(x)

        # Extract CMTs and restore the historical flattened patch-major layout
        # used by readout and the optional multi-CMT collapse diagnostic.
        if self.use_ada_norm:
            cls_channel_tokens = x[:, :, : self.num_cmt, :].reshape(
                B * num_patches, self.num_cmt, x.size(-1)
            )
        else:
            cls_channel_tokens = x[:, : self.num_cmt, :]

        # Record how similar the CMTs ended up being, as a collapse diagnostic: k queries
        # over the same keys can converge to the same function. Detached, logged by the
        # LightningModules.
        if self.num_cmt > 1:
            self._last_cmt_cos = self._mean_pairwise_cmt_cosine(cls_channel_tokens)

        if self.cmt_readout == "flatten":
            # Emit every CMT to the consumer (the ViT). Reshape back to
            # [B, num_cmt*num_patches, embed_dim] in PATCH-MAJOR order, i.e.
            # [p0_cmt0, p0_cmt1, p1_cmt0, ...], because the leading axis of x is
            # (batch, patch). The ViT's positional-embedding and mask expansions use
            # repeat_interleave to match exactly this ordering.
            # NOTE: using -1 at the num_patches dimensions is important, as we can have varying number of patches during training
            patch_tokens = cls_channel_tokens.reshape(B, -1, x.size(-1))
        else:
            # "pooled": one token per patch. num_cmt > 1 is rejected in __init__, so here
            # num_cmt == 1 and this is the same reshape as the flatten branch.
            patch_tokens = cls_channel_tokens.reshape(B, -1, x.size(-1))
        # The extracted tokens now hold the information aggregated across all channels per patch
        return patch_tokens

    @staticmethod
    def _mean_pairwise_cmt_cosine(cmts: torch.Tensor) -> torch.Tensor:
        """Mean cosine similarity over all CMT pairs, averaged over patches and samples.

        Diagnostic only (see forward): ~0.97 at initialisation for k=2. Values that stay
        there or rise indicate the CMTs did not specialise.

        Parameters
        ----------
        cmts : torch.Tensor
            CMT outputs of shape (B*num_patches, num_cmt, embed_dim).

        Returns
        -------
        torch.Tensor
            Detached scalar.
        """
        with torch.no_grad():
            normed = nn.functional.normalize(cmts.float(), dim=-1)
            # Gram matrix of the k tokens per patch, then average its off-diagonal.
            gram = normed @ normed.transpose(1, 2)  # (B*N, k, k)
            k = gram.size(1)
            off_diag = ~torch.eye(k, dtype=torch.bool, device=gram.device)
            return gram[:, off_diag].mean().detach()

    def get_attention_flow(
        self,
        x: torch.Tensor,
        n_real_channels: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Compute channel-specific attention maps using attention rollout.

        This method traces how attention flows from the tokenizer CLS token (per patch)
        through the channel tokens to understand which channels are important for each
        spatial location. This only analyzes the tokenizer blocks, not the full model.

        For full model attention flow from global CLS to channels, use
        VisionTransformer.get_channel_attention_flow() instead.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C, H, W)
        n_real_channels : torch.Tensor, optional
            Number of real (non-padded) channels per sample, shape (B,).
            If provided, uses this to determine which channels are real vs padding.
            If None, all channels are treated as real (no padding assumed).

        Returns
        -------
        dict[str, torch.Tensor]
            Dictionary containing:
            - "channel_attention": Attention from tokenizer CLS to each channel,
              shape (B, num_patches, C)
            - "spatial_maps": Channel-specific 2D attention maps,
              shape (B, C, H_patches, W_patches)
            - "channel_has_data": Boolean mask of active channels, shape (B, C)

        Notes
        -----
        Uses attention rollout (Abnar & Zuidema, 2020) to accumulate attention across
        tokenizer layers. This shows which channels the tokenizer CLS token attends to,
        but does NOT trace back to the global CLS token.

        References
        ----------
        Abnar, S., & Zuidema, W. (2020). "Quantifying Attention Flow in Transformers."
        ACL 2020.
        """
        # The rollout below indexes the CMT block as a single row (eye(nc+1),
        # rollout[:, 0, :]). Generalising it to k CMTs is an interpretability question of
        # its own (which CMT's flow to report, or how to combine them), so refuse rather
        # than return a silently wrong attribution map.
        if self.num_cmt > 1:
            raise NotImplementedError(
                f"get_attention_flow() assumes a single CMT per patch but num_cmt="
                f"{self.num_cmt}. Attention rollout for multiple CMTs is not defined yet."
            )

        B, nc, H, W = x.shape
        num_patches_h = H // self.patch_size
        num_patches_w = W // self.patch_size
        num_patches = num_patches_h * num_patches_w

        # Determine which channels have real data
        if n_real_channels is not None:
            channel_has_data = create_channel_mask_from_count(
                n_real_channels, nc, x.device
            )
        else:
            # No explicit count provided - treat all channels as real
            channel_has_data = torch.ones(B, nc, dtype=torch.bool, device=x.device)

        # Prepare tokens (same as forward pass)
        x = self.prepare_tokens(x, channel_has_data=channel_has_data)

        # Generate attention mask
        zero_mask = self._generate_zero_channel_mask(
            channel_has_data=channel_has_data,
            num_patches=num_patches,
            num_channels=nc,
            device=x.device,
        )
        attn_mask = zero_mask

        # Generate channel embeddings for adaLN-Zero if enabled
        channel_embeds = None
        if self.use_ada_norm:
            embed_dim = x.size(-1)

            if self.channel_embed_mode == "learned":
                # Use learned channel embeddings from pos_channel_embed
                channel_embeds = self.pos_channel_embed[0, :, 0, :]

                # Zero out embeddings for padded channels
                cls_mask = torch.ones(1, dtype=torch.bool, device=x.device)
                if n_real_channels is not None:
                    max_real = n_real_channels.max().item()
                    single_mask = torch.arange(nc, device=x.device) < max_real
                else:
                    single_mask = channel_has_data[0]
                full_mask = torch.cat([cls_mask, single_mask])
                channel_embeds = channel_embeds * full_mask.unsqueeze(-1).to(
                    channel_embeds.dtype
                )

        # Reshape x to process all patches in parallel
        x = x.reshape(-1, x.size(2), x.size(3))

        # Collect attention matrices from each tokenizer layer
        layer_attentions = []

        for blk in self.tokenizer_blocks:
            # Get attention from this layer
            x_out, attn = blk(
                x, mask=attn_mask, return_attention=True, channel_embeds=channel_embeds
            )
            x = x_out

            # Store attention: shape (B*num_patches, num_heads, nc+1, nc+1)
            # Average over heads: (B*num_patches, nc+1, nc+1)
            attn_avg = attn.mean(dim=1)
            layer_attentions.append(attn_avg)

        # Attention rollout: multiply attention matrices across layers
        # Start with identity matrix
        rollout_attn = (
            torch.eye(nc + 1, device=x.device, dtype=x.dtype)
            .unsqueeze(0)
            .expand(B * num_patches, -1, -1)
        )

        for attn in layer_attentions:
            # Add residual connection (50% residual + 50% attention)
            # This prevents gradient vanishing in deep networks
            attn_with_residual = 0.5 * attn + 0.5 * torch.eye(
                nc + 1, device=attn.device, dtype=attn.dtype
            ).unsqueeze(0)

            # Normalize rows to sum to 1
            attn_normalized = attn_with_residual / attn_with_residual.sum(
                dim=-1, keepdim=True
            )

            # Matrix multiply to accumulate attention flow
            rollout_attn = torch.matmul(rollout_attn, attn_normalized)

        # Extract attention from CLS token (index 0) to all channel tokens
        # Shape: (B*num_patches, nc+1)
        cls_to_channels = rollout_attn[:, 0, :]

        # Remove CLS token self-attention, keep only attention to data channels
        # Shape: (B*num_patches, nc)
        cls_to_data_channels = cls_to_channels[:, 1:]

        # Reshape to (B, num_patches, nc)
        channel_attention = cls_to_data_channels.reshape(B, num_patches, nc)

        # Create spatial maps for each channel
        # Shape: (B, nc, num_patches_h, num_patches_w)
        spatial_maps = channel_attention.permute(0, 2, 1).reshape(
            B, nc, num_patches_h, num_patches_w
        )

        return {
            "channel_attention": channel_attention,
            "spatial_maps": spatial_maps,
            "channel_has_data": channel_has_data,
        }


class RolledOutTokenizer(ChannelAdaptiveTokenizer):
    """Rolled Out Tokenizer module.

    This module implements a tokenizer that flattens all patches and channels
    into a single sequence, without any channel mixing. Each patch-channel
    combination becomes a separate token in the sequence.

    Output sequence length: (num_patches × num_channels) + 1 (CLS token)

    Parameters
    ----------
    img_size : int, optional
        Size of input image, by default 224
    patch_size : int, optional
        Size of each patch, by default 16
    in_chans : int, optional
        Number of input channels, by default 3
    embed_dim : int, optional
        Embedding dimension, by default 768
    drop_rate : float, optional
        Dropout rate for the output, by default 0.0
    channel_embed_mode : Literal["none", "learned"], optional
        Mode for channel embeddings, by default "learned".
        - "none": No channel-specific embeddings
        - "learned": Learnable embeddings per channel (fixed after training)
    channel_embed_scale : float, optional
        Scale factor for channel embeddings, by default 0.02.
    shared_patch_embed : bool, optional
        Whether to share patch embedding weights across all channels, by default True.
    masking_strategy : MaskingStrategy, optional
        Pluggable masking strategy instance for training.
        If None, no masking is applied.
    masking : dict, optional
        Alternative to masking_strategy: Hydra config dict with _target_ key.
        Example: {"_target_": "channel_mixer.models.masking.DCPMasking", "patch_ratio": 0.5}
        If both masking_strategy and masking are provided, masking_strategy takes precedence.
    **kwargs : Any
        Additional keyword arguments (ignored, for compatibility)
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        drop_rate: float = 0.0,
        channel_embed_mode: Literal["none", "learned"] = "learned",
        channel_embed_scale: float = 0.02,
        shared_patch_embed: bool = True,
        num_channel_embeds: Optional[int] = None,
        masking_strategy: Optional["MaskingStrategy"] = None,
        masking: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        # Call parent class to initialize common components
        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            drop_rate=drop_rate,
            channel_embed_mode=channel_embed_mode,
            channel_embed_scale=channel_embed_scale,
            shared_patch_embed=shared_patch_embed,
            **kwargs,
        )

        # Masking strategy for channel dropout during training
        # Priority: masking_strategy > masking config dict
        if masking_strategy is not None:
            self.masking_strategy = masking_strategy
        elif masking is not None:
            # Use Hydra's instantiate for _target_ based config

            self.masking_strategy = instantiate(masking)
        else:
            self.masking_strategy = None

        # Store num_channel_embeds (defaults to in_chans for backward compat)
        self.num_channel_embeds = (
            num_channel_embeds if num_channel_embeds is not None else in_chans
        )

        # CLS token - single global CLS token for the whole sequence
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Patch positional embeddings - one per spatial location
        # These will be added to all channels at that patch position
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))

        # Channel embeddings based on mode (3D for rolled out: no patch dim)
        # Use num_channel_embeds to allow separate embeddings per dataset
        if self.channel_embed_mode == "learned":
            # Learned channel-specific positional embedding
            # Shape: (1, num_channel_embeds, embed_dim)
            self.channel_embed = nn.Parameter(
                torch.zeros(1, self.num_channel_embeds, embed_dim)
            )
            nn.init.orthogonal_(self.channel_embed, gain=channel_embed_scale)

        # Dropout for output
        self.drop = nn.Dropout(p=drop_rate)

        # Initialize weights
        trunc_normal_(self.cls_token, std=0.02)
        trunc_normal_(self.pos_embed, std=0.02)

    def _build_embedding_indices(
        self,
        channel_offset: torch.Tensor,
        num_channels: int,
        channel_has_data: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build indices for selecting channel embeddings from the embedding table.

        For separate channel embeddings, each sample may have a different offset.
        This method builds a (B, num_channels) index tensor for torch.gather.

        Parameters
        ----------
        channel_offset : torch.Tensor
            Per-sample offset into the embedding table, shape (B,).
        num_channels : int
            Number of channels in this batch (may include padding).
        channel_has_data : torch.Tensor, optional
            Boolean mask of shape (B, num_channels) indicating which channels
            have real data. Padded channels get index 0 (safe dummy).
            If None, all channels are assumed real.

        Returns
        -------
        torch.Tensor
            Index tensor of shape (B, num_channels) for gathering embeddings.
        """
        B = channel_offset.shape[0]
        device = channel_offset.device

        # Base indices for channels: [0, 1, 2, ..., num_channels-1]
        base_indices = torch.arange(num_channels, device=device).unsqueeze(0)  # (1, nc)

        # Add per-sample offset: (B, 1) + (1, nc) -> (B, nc)
        indices = channel_offset.unsqueeze(1) + base_indices

        # Safety: map padded channel indices to 0 to prevent out-of-bounds access.
        # Same rationale as ChannelMixingTokenizer._build_embedding_indices:
        # padded channels would exceed the table, so we map them to index 0.
        # The fetched value is irrelevant — the call site multiplies embeddings
        # by channel_has_data, zeroing out padded positions.
        if channel_has_data is not None:
            indices = indices.masked_fill(~channel_has_data, 0)

        return indices

    def _interpolate_pos_embed(
        self, num_patches: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Interpolate positional embeddings to match the current number of patches.

        This is needed for multi-crop training where local crops have fewer patches
        than the global crops the model was initialized with.

        Parameters
        ----------
        num_patches : int
            Current number of patches
        device : torch.device
            Device for the output tensor
        dtype : torch.dtype
            Data type for the output tensor

        Returns
        -------
        torch.Tensor
            Interpolated positional embeddings of shape (1, num_patches, embed_dim)
        """
        if num_patches == self.num_patches:
            return self.pos_embed

        # Reshape to 2D grid for interpolation
        # pos_embed: (1, N, embed_dim) -> (1, sqrt(N), sqrt(N), embed_dim)
        N = self.num_patches
        pos_embed = self.pos_embed.reshape(
            1, int(math.sqrt(N)), int(math.sqrt(N)), self.embed_dim
        )
        pos_embed = pos_embed.permute(0, 3, 1, 2)  # (1, embed_dim, H, W)

        # Calculate target size
        target_size = int(math.sqrt(num_patches))

        # Interpolate
        pos_embed = nn.functional.interpolate(
            pos_embed.float(),  # interpolate requires float
            size=(target_size, target_size),
            mode="bicubic",
            align_corners=False,
        )

        # Reshape back: (1, embed_dim, H, W) -> (1, num_patches, embed_dim)
        pos_embed = pos_embed.permute(0, 2, 3, 1).reshape(
            1, num_patches, self.embed_dim
        )

        return pos_embed.to(dtype)

    def forward(
        self,
        x: torch.Tensor,
        n_real_channels: Optional[torch.Tensor] = None,
        channel_offset: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C, H, W)
        n_real_channels : torch.Tensor, optional
            Number of real (non-padded) channels per sample, shape (B,).
            If provided, uses this to determine which channels are real vs padding.
            Real channels must come first, padding channels last.
            If None, all channels are treated as real (no padding assumed).
        channel_offset : torch.Tensor, optional
            Per-sample offset into the channel embedding table, shape (B,).
            Used for separate channel embeddings across datasets.
            If None, defaults to 0 for all samples.

        Returns
        -------
        torch.Tensor
            Output tensor of shape (B, num_patches * C + 1, embed_dim)
            where position 0 is the CLS token
        """
        B, nc, H, W = x.shape

        # Determine which channels have real data
        if n_real_channels is not None:
            channel_has_data = create_channel_mask_from_count(
                n_real_channels, nc, x.device
            )
        else:
            # No explicit count provided - treat all channels as real
            channel_has_data = torch.ones(B, nc, dtype=torch.bool, device=x.device)

        # Get patch embeddings: (B, nc, num_patches, embed_dim)
        x = self.patch_embed(x)
        num_patches = x.shape[2]

        # Get positional embeddings (interpolate if needed for multi-crop)
        pos_embed = self._interpolate_pos_embed(num_patches, x.device, x.dtype)

        # Add patch positional embeddings (broadcast across channels)
        # pos_embed: (1, num_patches, embed_dim) -> (1, 1, num_patches, embed_dim)
        x = x + pos_embed.unsqueeze(1)

        # Add channel embeddings based on mode - only to real channels
        if self.channel_embed_mode == "learned":
            # Handle per-sample channel offsets for separate embeddings
            if channel_offset is not None:
                # Select channel embeddings based on per-sample offset
                # Build indices: (B, nc)
                indices = self._build_embedding_indices(
                    channel_offset, nc, channel_has_data
                )
                # Gather embeddings: (1, num_channel_embeds, embed_dim) -> (B, nc, embed_dim)
                channel_embed = self.channel_embed.expand(
                    B, -1, -1
                )  # (B, num_embeds, embed_dim)
                indices_expanded = indices.unsqueeze(-1).expand(-1, -1, self.embed_dim)
                channel_embed = torch.gather(
                    channel_embed, dim=1, index=indices_expanded
                )
                # Add patch dimension: (B, nc, embed_dim) -> (B, nc, 1, embed_dim)
                channel_embed = channel_embed.unsqueeze(2)
            else:
                # Standard path: use first nc embeddings (backward compatible)
                # channel_embed: (1, nc, embed_dim) -> (1, nc, 1, embed_dim)
                channel_embed = self.channel_embed[:, :nc, :].unsqueeze(2)
            # Only add embeddings to real channels
            real_mask = channel_has_data.unsqueeze(-1).unsqueeze(-1)  # (B, nc, 1, 1)
            x = x + channel_embed * real_mask.to(x.dtype)

        # Zero out padded channel tokens entirely
        # This ensures they don't contribute to the sequence
        real_mask = channel_has_data.unsqueeze(-1).unsqueeze(-1)  # (B, nc, 1, 1)
        x = x * real_mask.to(x.dtype)

        # Apply masking strategy during training (only to real channels)
        if self.training and self.masking_strategy is not None:
            # Generate mask: (B, num_patches, nc)
            mask = self.masking_strategy.generate_mask(
                batch_size=B,
                num_patches=num_patches,
                num_channels=nc,
                channel_has_data=channel_has_data,
                device=x.device,
            )
            # Transpose to (B, nc, num_patches) -> (B, nc, num_patches, 1)
            mask = mask.permute(0, 2, 1).unsqueeze(-1)
            # Apply mask (zeros out masked tokens)
            x = x * mask.to(x.dtype)

        # Roll out: (B, nc, num_patches, embed_dim) -> (B, nc * num_patches, embed_dim)
        # We flatten such that patches of the same channel are grouped together
        # Order: [ch0_patch0, ch0_patch1, ..., ch0_patchN, ch1_patch0, ..., chC_patchN]
        x = x.reshape(B, nc * num_patches, self.embed_dim)

        # Prepend CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        # Apply dropout
        x = self.drop(x)

        return x


def initialize_patch_embedding(
    img_size: int,
    patch_size: int,
    in_chans: int,
    embed_dim: int,
    tokenizer_type: Literal[
        "standard",
        "channel_mixer",
        "rolled_out",
    ],
    tokenizer_kwargs: dict,
):
    """Initialize patch embedding module based on specified type.

    Parameters
    ----------
    img_size : int
        Size of input image
    patch_size : int
        Size of each patch
    in_chans : int
        Number of input channels
    embed_dim : int
        Embedding dimension
    tokenizer_type : str
        Type of tokenizer to use:
        - "standard": Standard patch embedding (all channels combined)
        - "channel_mixer": Channel-aware tokenizer with transformer mixing
        - "rolled_out": Flattened patch-channel sequence (no mixing)
    tokenizer_kwargs : dict
        Additional arguments for the tokenizer

    Returns
    -------
    nn.Module
        Initialized patch embedding module
    """
    # Multiple CMTs are a ChannelMixer concept: the standard tokenizer has no channel
    # tokens to mix and the rolled-out one keeps every channel token instead. Refuse the
    # combination rather than silently ignoring num_cmt (tokenizer_kwargs is a **kwargs
    # sink, so an ignored key would look like it took effect).
    if tokenizer_type != "channel_mixer" and tokenizer_kwargs.get("num_cmt", 1) != 1:
        raise ValueError(
            f"num_cmt={tokenizer_kwargs['num_cmt']} is only supported by "
            f"tokenizer_type='channel_mixer', got '{tokenizer_type}'."
        )

    if tokenizer_type == "standard":
        patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
    elif tokenizer_type == "channel_mixer":
        patch_embed = ChannelMixingTokenizer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            **tokenizer_kwargs,
        )
    elif tokenizer_type == "rolled_out":
        patch_embed = RolledOutTokenizer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            **tokenizer_kwargs,
        )
    else:
        raise ValueError(
            f"Unknown tokenizer type: {tokenizer_type}. Must be one of "
            f"['standard', 'channel_mixer', 'rolled_out']"
        )
    return patch_embed


class VisionTransformer(nn.Module):
    """Vision Transformer model.

    This module implements the Vision Transformer architecture with support for
    masked channel processing and optional memory tokens.

    Parameters
    ----------
    img_size : Union[int, List[int]], optional
        Size of input image(s), by default [224]
    patch_size : int, optional
        Size of each patch, by default 16
    in_chans : int, optional
        Number of input channels, by default 3
    num_classes : int, optional
        Number of output classes, by default 0
    embed_dim : int, optional
        Embedding dimension, by default 768
    depth : int, optional
        Number of transformer blocks, by default 12
    num_heads : int, optional
        Number of attention heads, by default 12
    mlp_ratio : float, optional
        Ratio of mlp hidden dim to embedding dim, by default 4.0
    qkv_bias : bool, optional
        Whether to use bias in query, key, value projections, by default False
    qk_scale : float, optional
        Override default qk scale of head_dim ** -0.5 if set, by default None
    drop_rate : float, optional
        Dropout rate, by default 0.0
    attn_drop_rate : float, optional
        Attention dropout rate, by default 0.0
    drop_path_rate : float, optional
        Stochastic depth rate, by default 0.0
    norm_layer : Type[nn.Module], optional
        Normalization layer type, by default nn.LayerNorm
    tokenizer_type : str, optional
        Type of tokenizer to use, by default "standard":
        - "standard": Standard patch embedding (all channels combined)
        - "channel_mixer": Channel-aware tokenizer with transformer mixing
        - "rolled_out": Flattened patch-channel sequence (no mixing)
    tokenizer_kwargs : Dict[str, Any], optional
        Additional arguments for the tokenizer, by default {}
    num_memory_tokens : int, optional
        Number of learnable backbone register tokens (DINOv2 style), by default 0.
        Register tokens are inserted after CLS: [CLS, reg_0..M-1, patches].
        They participate in attention but are excluded from pooling and patch losses.
    **kwargs : Any
        Additional keyword arguments
    """

    def __init__(
        self,
        img_size: Union[int, List[int]] = [224],
        patch_size: int = 16,
        in_chans: int = 3,
        num_classes: int = 0,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        norm_layer: Type[nn.Module] = nn.LayerNorm,
        tokenizer_type: Literal[
            "standard",
            "channel_mixer",
            "rolled_out",
        ] = "standard",
        tokenizer_kwargs: Optional[Dict[str, Any]] = None,
        num_memory_tokens: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if tokenizer_kwargs is None:
            tokenizer_kwargs = {}
        self.num_features = self.embed_dim = embed_dim
        self.tokenizer_type = tokenizer_type

        # Backbone register tokens (DINOv2 style). We keep the public
        # num_memory_tokens name for backwards-compatible configs/scripts.
        self.num_memory_tokens = num_memory_tokens
        self.num_extra_tokens = 1 + num_memory_tokens  # CLS + register tokens

        self.patch_embed = initialize_patch_embedding(
            img_size=img_size[0],
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            tokenizer_type=tokenizer_type,
            tokenizer_kwargs=tokenizer_kwargs,
        )

        # Channel-adaptive tokenizers accept per-sample channel metadata
        # (n_real_channels / channel_offset) in prepare_tokens. Every such
        # tokenizer (channel_mixer, rolled_out) subclasses ChannelAdaptiveTokenizer,
        # so detect the capability by type rather than enumerating names.
        self._tokenizer_uses_channel_args = isinstance(
            self.patch_embed, ChannelAdaptiveTokenizer
        )

        num_patches = self.patch_embed.num_patches

        # Tokens the tokenizer emits per spatial patch (> 1 only for ChannelMixer with
        # num_cmt > 1 and cmt_readout="flatten"). Single source of truth: read from the
        # tokenizer rather than duplicating num_cmt in the backbone config. pos_embed
        # below stays sized per *patch*; the extra CMTs share their patch's embedding.
        self.tokens_per_patch = getattr(self.patch_embed, "tokens_per_patch", 1)

        # For rolled_out tokenizer, CLS and pos_embed are handled internally by the tokenizer
        # Only create these parameters for standard and channel_mixer tokenizers
        if tokenizer_type != "rolled_out":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            # Register tokens: learnable latent vectors inserted after positional
            # encoding. They intentionally do not have positional embeddings.
            if num_memory_tokens > 0:
                self.memory_tokens = nn.Parameter(
                    torch.zeros(1, num_memory_tokens, embed_dim)
                )
            else:
                self.memory_tokens = None
            # pos_embed covers only: [CLS, patch_0..N-1].
            # Register tokens are inserted after positional encoding, matching DINOv2.
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        else:
            self.cls_token = None
            self.memory_tokens = None
            self.pos_embed = None
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, depth)
        ]  # stochastic depth decay rule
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

        # Classifier head
        self.head = (
            nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        )

        if self.pos_embed is not None:
            trunc_normal_(self.pos_embed, std=0.02)
        if self.cls_token is not None:
            trunc_normal_(self.cls_token, std=0.02)
        if self.memory_tokens is not None:
            nn.init.normal_(self.memory_tokens, std=1e-6)
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        """Initialize the weights of the module.

        Applied to every submodule, including the tokenizer.

        Parameters
        ----------
        m : nn.Module
            Module to initialize
        """
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, AdaLayerNormZero) and m.zero_init:
            # apply() visits a module after its children, so this restores the AdaLN-Zero
            # initialization that the nn.Linear branch above has just replaced.
            m.reset_parameters()
        elif isinstance(m, nn.LayerNorm):
            try:
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            except AttributeError:
                pass

    def interpolate_pos_encoding(self, x: torch.Tensor, w: int, h: int) -> torch.Tensor:
        """Interpolate positional encoding to match input size.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, 1 + num_patches, D), before register insertion.
        w : int
            Width of input
        h : int
            Height of input

        Returns
        -------
        torch.Tensor
            Interpolated positional encoding
        """
        # x has shape (B, 1 + tokens_per_patch*num_patches, D). Register tokens are
        # inserted after positional encoding and are therefore not represented in
        # pos_embed. Divide by tokens_per_patch to recover the *spatial* patch count:
        # with several CMTs per patch the raw token count is no longer the grid size, and
        # feeding it to the interpolation below would resize to the wrong grid.
        npatch = (x.shape[1] - 1) // self.tokens_per_patch
        N = self.pos_embed.shape[1] - 1
        if npatch == N and w == h:
            return self.pos_embed
        # Extract positional embeddings for CLS and patch tokens.
        cls_pos_embed = self.pos_embed[:, :1]  # (1, 1, D)
        patch_pos_embed = self.pos_embed[:, 1:]  # (1, N, D)
        dim = x.shape[-1]
        w0 = w // self.patch_embed.patch_size
        h0 = h // self.patch_embed.patch_size
        # we add a small number to avoid floating point error in the interpolation
        # see discussion at https://github.com/facebookresearch/dino/issues/8
        w0, h0 = w0 + 0.1, h0 + 0.1
        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(
                1, int(math.sqrt(N)), int(math.sqrt(N)), dim
            ).permute(0, 3, 1, 2),
            scale_factor=(w0 / math.sqrt(N), h0 / math.sqrt(N)),
            mode="bicubic",
        )
        assert (
            int(w0) == patch_pos_embed.shape[-2]
            and int(h0) == patch_pos_embed.shape[-1]
        )
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((cls_pos_embed, patch_pos_embed), dim=1)

    def prepare_tokens(
        self,
        x: torch.Tensor,
        n_real_channels: Optional[torch.Tensor] = None,
        channel_offset: Optional[torch.Tensor] = None,
        return_tokenizer_output: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Prepare tokens from input tensor.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor
        n_real_channels : torch.Tensor, optional
            Number of real (non-padding) channels for each sample in the batch.
            Shape: (B,) with integer values. Used by channel_mixer and rolled_out
            tokenizers to properly handle padded channels.
        channel_offset : torch.Tensor, optional
            Per-sample offset into the channel embedding table, shape (B,).
            Used for separate channel embeddings across datasets.
        return_tokenizer_output : bool, optional
            Return the tokenizer output before spatial positional embeddings, by default False.

        Returns
        -------
        Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
            Prepared tokens, optionally paired with the tokenizer output.
        """
        B, nc, w, h = x.shape

        # Pass n_real_channels and channel_offset to tokenizers that support it
        if self._tokenizer_uses_channel_args:
            x = self.patch_embed(
                x, n_real_channels=n_real_channels, channel_offset=channel_offset
            )
        else:
            x = self.patch_embed(
                x
            )  # standard tokenizer doesn't support n_real_channels/channel_offset
        tokenizer_output = x

        # For rolled_out tokenizer, CLS token and positional embeddings are already included
        if self.tokenizer_type == "rolled_out":
            x = self.pos_drop(x)
            return (x, tokenizer_output) if return_tokenizer_output else x

        # Add CLS and positional embeddings first: [CLS, patch_0..N-1].
        # Register tokens are inserted afterwards and receive no positional embedding.
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, D)
        x = torch.cat((cls_tokens, x), dim=1)
        pos_embed = self.interpolate_pos_encoding(x, w, h)
        # With several CMTs per patch, every CMT of a patch gets that patch's positional
        # embedding: repeat_interleave matches the tokenizer's patch-major token order
        # ([p0_cmt0, p0_cmt1, p1_cmt0, ...]) - a plain repeat() would misalign them.
        # The CLS row (index 0) is left alone. Guarded so tokens_per_patch == 1 is
        # byte-identical to the original single-CMT path.
        if self.tokens_per_patch > 1:
            pos_embed = torch.cat(
                (
                    pos_embed[:, :1],
                    pos_embed[:, 1:].repeat_interleave(self.tokens_per_patch, dim=1),
                ),
                dim=1,
            )
        x = x + pos_embed

        # Insert register tokens after CLS: [CLS, reg_0..M-1, patch_0..N-1].
        if self.memory_tokens is not None:
            memory_tokens = self.memory_tokens.expand(B, -1, -1)  # (B, M, D)
            x = torch.cat((x[:, :1], memory_tokens, x[:, 1:]), dim=1)

        x = self.pos_drop(x)
        return (x, tokenizer_output) if return_tokenizer_output else x

    def detect_empty_patches(self, x: torch.Tensor) -> torch.Tensor:
        """Detect patches where all channels are zero (empty/uninformative regions).

        This identifies patches that contain no useful information across any channel,
        which are common in cell microscopy images where the cell only occupies part
        of the image. These patches can be excluded from computation to save resources.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C, H, W)

        Returns
        -------
        torch.Tensor
            Boolean mask of shape (B, num_extra_tokens + num_patches) where True = valid.
            Extra tokens (CLS + memory) are always True (valid).
        """
        B = x.shape[0]

        with torch.no_grad():
            # Sum absolute values across all channels
            channel_sum = x.abs().sum(dim=1, keepdim=True)  # (B, 1, H, W)

            # Use average pooling to get mean absolute value per patch
            # (equivalent to checking if all pixels in the patch are zero)
            patch_means = nn.functional.avg_pool2d(
                channel_sum,
                kernel_size=self.patch_embed.patch_size,
                stride=self.patch_embed.patch_size,
            )
            # patch_means: (B, 1, H//patch_size, W//patch_size)

            # Flatten and check if patch has any non-zero content
            valid_patches = (patch_means.flatten(1) > 0).squeeze(1)  # (B, num_patches)

            # Prepend True for extra tokens (CLS + memory) - always valid
            extra_token_mask = torch.ones(
                B, self.num_extra_tokens, device=x.device, dtype=torch.bool
            )
            valid_mask = torch.cat([extra_token_mask, valid_patches], dim=1)

        return valid_mask

    @torch.compiler.disable
    def remove_unused_tokens(
        self,
        x: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Remove unused tokens based on masks.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor
        token_mask : torch.Tensor, optional
            Mask for tokens, by default None
        pad_mask : torch.Tensor, optional
            Padding mask, by default None

        Returns
        -------
        Tuple[torch.Tensor, Optional[torch.Tensor]]
            Tensor with unused tokens removed, and the padding mask (recomputed
            when token_mask is given)
        """
        if token_mask is not None:
            valid_tokens = [t[m.bool()] for t, m in zip(x, token_mask)]
            T = max(t.shape[0] for t in valid_tokens)
            x = torch.stack(
                [
                    torch.nn.functional.pad(t, (0, 0, 0, T - t.shape[0]))
                    for t in valid_tokens
                ]
            )
            pad_mask = torch.all(x == 0, dim=-1).logical_not()[:, None, None, :]

        return x, pad_mask

    def forward(
        self,
        x: torch.Tensor,
        return_all_embeddings: bool = False,
        return_tokenizer_output: bool = False,
        exclude_empty_patches: bool = True,
        n_real_channels: Optional[torch.Tensor] = None,
        channel_offset: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """Forward pass through the Vision Transformer.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C, H, W)
        return_all_embeddings : bool, optional
            Whether to return all token embeddings, by default False
        return_tokenizer_output : bool, optional
            Whether to also return tokens before spatial positional embeddings and
            backbone blocks, by default False.
        exclude_empty_patches : bool, optional
            Whether to exclude empty patches, by default True
        n_real_channels : torch.Tensor, optional
            Number of real (non-padding) channels for each sample in the batch.
            Shape: (B,) with integer values. When provided, tokenizers will:
            - Only add channel embeddings to real channels
            - Mask attention to prevent attending to padded channels
            - Exclude padded channels from adaptive layer normalization
            If not provided, all channels are treated as real (no padding assumed).
        channel_offset : torch.Tensor, optional
            Per-sample offset into the channel embedding table, shape (B,).
            Used for separate channel embeddings across datasets.

        Returns
        -------
        Union[torch.Tensor, Tuple[torch.Tensor, ...]]
            Output embeddings, optionally with the token validity mask
        """
        # Detect empty patches (all channels zero) BEFORE any processing
        # This must happen on the raw input to correctly identify uninformative regions
        if exclude_empty_patches:
            combined_mask = self.detect_empty_patches(x)
        else:
            combined_mask = None

        prepared_tokens = self.prepare_tokens(
            x,
            n_real_channels=n_real_channels,
            channel_offset=channel_offset,
            return_tokenizer_output=return_tokenizer_output,
        )
        if return_tokenizer_output:
            x, tokenizer_output = prepared_tokens
        else:
            x = prepared_tokens

        # For rolled_out tokenizer, expand the spatial mask to match the rolled-out
        # token sequence. The mask is (B, num_patches+1) with [CLS, patch0, ..., patchN],
        # but rolled_out tokens are (B, num_channels*num_patches+1, embed_dim) with
        # [CLS, ch0_p0, ..., ch0_pN, ch1_p0, ..., chC_pN].
        # Each spatial patch validity applies to ALL channels at that position.
        if combined_mask is not None and self.tokenizer_type == "rolled_out":
            cls_mask = combined_mask[:, :1]  # (B, 1) - CLS token
            patch_mask = combined_mask[:, 1:]  # (B, num_patches)
            num_channels = x.shape[1] // patch_mask.shape[1]  # infer from token count
            # Repeat each patch entry for all channels:
            # (B, num_patches) -> (B, num_channels, num_patches) -> (B, num_channels*num_patches)
            expanded_mask = (
                patch_mask.unsqueeze(1)
                .expand(-1, num_channels, -1)
                .reshape(patch_mask.shape[0], -1)
            )
            combined_mask = torch.cat([cls_mask, expanded_mask], dim=1)

        # Same idea for several CMTs per patch, but PATCH-MAJOR: the tokenizer emits
        # [p0_cmt0, p0_cmt1, p1_cmt0, ...], so each patch's validity is repeat_interleave'd
        # k times. NOTE the ordering differs from the rolled_out branch above, which is
        # channel-major (expand+reshape) - the two are not interchangeable, and a mix-up
        # would misalign masks with tokens silently. Hence the assert below.
        elif combined_mask is not None and self.tokens_per_patch > 1:
            cls_mask = combined_mask[
                :, : self.num_extra_tokens
            ]  # CLS + register tokens
            patch_mask = combined_mask[:, self.num_extra_tokens :]  # (B, num_patches)
            expanded_mask = patch_mask.repeat_interleave(self.tokens_per_patch, dim=1)
            combined_mask = torch.cat([cls_mask, expanded_mask], dim=1)
            assert combined_mask.shape[1] == x.shape[1], (
                f"Token/mask misalignment: {combined_mask.shape[1]} mask entries for "
                f"{x.shape[1]} tokens (tokens_per_patch={self.tokens_per_patch})."
            )

        x, pad_mask = self.remove_unused_tokens(x, combined_mask)

        # Dense inputs produce an all-True padding mask. Keep it for the
        # returned token_valid_mask, but do not send the no-op mask through SDPA because
        # arbitrary masks can prevent FlashAttention dispatch.
        attention_mask = pad_mask
        if pad_mask is not None and bool(pad_mask.all()):
            attention_mask = None

        for blk in self.blocks:
            x = blk(x, mask=attention_mask)

        x = self.norm(x)

        # Convert pad_mask to simple (B, T) boolean format for external use
        # pad_mask from remove_unused_tokens is (B, 1, 1, T) or None
        if pad_mask is not None:
            token_valid_mask = pad_mask.squeeze(1).squeeze(1)  # (B, T)
        else:
            token_valid_mask = None

        if return_all_embeddings:
            output = (x, token_valid_mask)
        else:
            output = x[:, 0]

        if return_tokenizer_output:
            return output, tokenizer_output
        return output

    def get_channel_attention_flow(
        self,
        x: torch.Tensor,
        n_real_channels: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Compute attention maps using full attention flow.

        This method traces attention from the final global CLS token through the main ViT
        blocks. For ChannelMixingTokenizer, it also flows through tokenizer blocks to
        individual channels, providing channel-specific attention at each spatial location.

        For standard PatchEmbed, only spatial attention is computed (no channel distinction)
        since all channels are combined into single patch embeddings.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C, H, W)
        n_real_channels : torch.Tensor, optional
            Number of real (non-padding) channels for each sample in the batch.
            Shape: (B,) with integer values. If provided, used to create channel mask.
            If not provided, all channels are treated as real (no padding assumed).

        Returns
        -------
        dict[str, torch.Tensor]
            For ChannelMixingTokenizer:
            - "channel_attention": Attention from global CLS to each channel at each patch,
              shape (B, num_patches, C)
            - "spatial_maps": Channel-specific 2D attention maps,
              shape (B, C, H_patches, W_patches)
            - "channel_has_data": Boolean mask of active channels, shape (B, C)

            For standard PatchEmbed:
            - "spatial_attention": Attention from global CLS to each patch,
              shape (B, num_patches)
            - "spatial_map": 2D attention map, shape (B, H_patches, W_patches)

        Notes
        -----
        Uses attention rollout (Abnar & Zuidema, 2020) to accumulate attention across
        all layers. For ChannelMixingTokenizer, the method:
        1. Flows attention from global CLS through main ViT blocks to patch tokens
        2. Maps patch token attention to tokenizer CLS tokens (one per patch)
        3. Flows tokenizer CLS attention through tokenizer blocks to channel tokens
        4. Combines these flows to get global CLS → channel attention per patch

        Raises
        ------
        NotImplementedError
            If tokenizer is RolledOutTokenizer (not yet supported)

        References
        ----------
        Abnar, S., & Zuidema, W. (2020). "Quantifying Attention Flow in Transformers."
        ACL 2020.
        """
        # The rollout assumes one token per patch throughout (tokenizer_x[:, :1, :] and a
        # (1+num_patches) identity below). With several CMTs per patch the flow would have
        # to be attributed per CMT, which is an open interpretability question, so refuse
        # instead of returning a wrong map.
        if self.tokens_per_patch > 1:
            raise NotImplementedError(
                f"get_channel_attention_flow() assumes one token per patch but "
                f"tokens_per_patch={self.tokens_per_patch}. Attention rollout for "
                f"multiple CMTs is not defined yet."
            )

        B, nc, H, W = x.shape
        num_patches_h = H // self.patch_embed.patch_size
        num_patches_w = W // self.patch_embed.patch_size
        num_patches = num_patches_h * num_patches_w

        # Determine which channels have data using explicit count
        if n_real_channels is not None:
            channel_has_data = create_channel_mask_from_count(
                n_real_channels, nc, x.device
            )
        else:
            # No explicit count provided - treat all channels as real
            channel_has_data = torch.ones(B, nc, dtype=torch.bool, device=x.device)

        # ===== PART 1: Tokenizer blocks (patch-level channel mixing) =====
        # Get tokenizer output and attention
        if isinstance(self.patch_embed, ChannelMixingTokenizer):
            # Prepare tokens within tokenizer
            tokenizer_x = self.patch_embed.prepare_tokens(
                x, channel_has_data=channel_has_data
            )

            # Generate attention mask for tokenizer
            zero_mask = self.patch_embed._generate_zero_channel_mask(
                channel_has_data=channel_has_data,
                num_patches=num_patches,
                num_channels=nc,
                device=x.device,
            )

            # Reshape for parallel processing
            tokenizer_x = tokenizer_x.reshape(
                -1, tokenizer_x.size(2), tokenizer_x.size(3)
            )

            # Get channel embeddings for adaLN if enabled
            channel_embeds = None
            if getattr(self.patch_embed, "use_ada_norm", False):
                if self.patch_embed.channel_embed_mode == "learned":
                    # Use learned channel embeddings from pos_channel_embed
                    # Shape: (1, nc+1, 1, embed_dim) -> (nc+1, embed_dim)
                    channel_embeds = self.patch_embed.pos_channel_embed[0, :, 0, :]

            # Collect tokenizer attention matrices
            tokenizer_attentions = []
            for blk in self.patch_embed.tokenizer_blocks:
                tokenizer_x, attn = blk(
                    tokenizer_x,
                    mask=zero_mask,
                    return_attention=True,
                    channel_embeds=channel_embeds,
                )
                # Average over heads: (B*num_patches, nc+1, nc+1)
                tokenizer_attentions.append(attn.mean(dim=1))

            # Rollout through tokenizer blocks
            # Start with identity: (B*num_patches, nc+1, nc+1)
            tokenizer_rollout = (
                torch.eye(nc + 1, device=tokenizer_x.device, dtype=tokenizer_x.dtype)
                .unsqueeze(0)
                .expand(B * num_patches, -1, -1)
            )

            for attn in tokenizer_attentions:
                # Add residual
                attn_with_residual = 0.5 * attn + 0.5 * torch.eye(
                    nc + 1, device=attn.device, dtype=attn.dtype
                ).unsqueeze(0)
                # Normalize
                attn_normalized = attn_with_residual / attn_with_residual.sum(
                    dim=-1, keepdim=True
                )
                # Accumulate
                tokenizer_rollout = torch.matmul(tokenizer_rollout, attn_normalized)

            # Extract CLS → channels attention: (B*num_patches, nc+1)
            tokenizer_cls_to_tokens = tokenizer_rollout[:, 0, :]
            # Remove CLS self-attention: (B*num_patches, nc)
            tokenizer_cls_to_channels = tokenizer_cls_to_tokens[:, 1:]

            # Apply normalization
            tokenizer_x = self.patch_embed.tokenizer_norm(tokenizer_x)

            # Extract tokenizer CLS tokens: (B*num_patches, 1, embed_dim)
            patch_tokens = tokenizer_x[:, :1, :].reshape(B, num_patches, -1)

        elif isinstance(self.patch_embed, RolledOutTokenizer):
            # For rolled out, each patch-channel is a separate token. Grouping them by
            # patch to compute per-channel importance is not implemented.
            raise NotImplementedError(
                "Attention flow for RolledOutTokenizer not yet implemented. "
                "Use ChannelMixingTokenizer instead."
            )

        else:  # Standard PatchEmbed
            # For standard patch embedding, there's no channel mixing or channel-specific attention
            # We only compute spatial attention (global CLS → patches)
            # Get patch embeddings: (B, num_patches, embed_dim)
            patch_tokens = self.patch_embed(x)

            # Set flag to skip channel-specific flow
            use_channel_flow = False

        # ===== PART 2: Main ViT blocks (spatial mixing) =====
        # Continue with main ViT forward pass
        # Add CLS token and positional embeddings
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat(
            (cls_tokens, patch_tokens), dim=1
        )  # (B, 1+num_patches, embed_dim)
        x = x + self.interpolate_pos_encoding(x, W, H)
        x = self.pos_drop(x)

        # Collect main ViT attention matrices
        main_attentions = []
        for blk in self.blocks:
            x, attn = blk(x, return_attention=True)
            # Average over heads: (B, 1+num_patches, 1+num_patches)
            main_attentions.append(attn.mean(dim=1))

        # Rollout through main ViT blocks
        # Start with identity: (B, 1+num_patches, 1+num_patches)
        main_rollout = (
            torch.eye(1 + num_patches, device=x.device, dtype=x.dtype)
            .unsqueeze(0)
            .expand(B, -1, -1)
        )

        for attn in main_attentions:
            # Add residual
            attn_with_residual = 0.5 * attn + 0.5 * torch.eye(
                1 + num_patches, device=attn.device, dtype=attn.dtype
            ).unsqueeze(0)
            # Normalize
            attn_normalized = attn_with_residual / attn_with_residual.sum(
                dim=-1, keepdim=True
            )
            # Accumulate
            main_rollout = torch.matmul(main_rollout, attn_normalized)

        # Extract global CLS → patch tokens attention: (B, 1+num_patches)
        global_cls_to_tokens = main_rollout[:, 0, :]
        # Remove CLS self-attention: (B, num_patches)
        global_cls_to_patches = global_cls_to_tokens[:, 1:]

        # ===== PART 3: Combine flows =====
        if isinstance(self.patch_embed, PatchEmbed):
            # Standard tokenizer: only spatial attention, no channel distinction
            # Reshape to 2D map: (B, num_patches_h, num_patches_w)
            spatial_map = global_cls_to_patches.reshape(B, num_patches_h, num_patches_w)

            return {
                "spatial_attention": global_cls_to_patches,
                "spatial_map": spatial_map,
            }
        else:
            # Channel-aware tokenizers: combine spatial and channel flows
            # global_cls_to_patches: (B, num_patches) - attention from global CLS to each patch
            # tokenizer_cls_to_channels: (B*num_patches, nc) or (B, num_patches, nc)

            # Reshape tokenizer attention: (B, num_patches, nc)
            tokenizer_cls_to_channels = tokenizer_cls_to_channels.reshape(
                B, num_patches, nc
            )

            # Multiply: for each channel at each patch, multiply global→patch × patch→channel
            # Expand global_cls_to_patches: (B, num_patches, 1)
            global_cls_to_patches_expanded = global_cls_to_patches.unsqueeze(-1)

            # Element-wise multiply: (B, num_patches, nc)
            channel_attention = (
                global_cls_to_patches_expanded * tokenizer_cls_to_channels
            )

            # Create spatial maps for each channel
            # Shape: (B, nc, num_patches_h, num_patches_w)
            spatial_maps = channel_attention.permute(0, 2, 1).reshape(
                B, nc, num_patches_h, num_patches_w
            )

            return {
                "channel_attention": channel_attention,
                "spatial_maps": spatial_maps,
                "channel_has_data": channel_has_data,
            }


def vit_tiny(patch_size=16, **kwargs):
    """Create a Vision Transformer (ViT) tiny model.

    Parameters
    ----------
    patch_size : int, optional
        Size of each patch, by default 16
    **kwargs : dict
        Additional arguments passed to VisionTransformer

    Returns
    -------
    VisionTransformer
        Initialized ViT-tiny model
    """
    model = VisionTransformer(
        patch_size=patch_size,
        embed_dim=192,
        depth=12,
        num_heads=3,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def vit_small(patch_size=16, **kwargs):
    """Create a Vision Transformer (ViT) small model.

    Parameters
    ----------
    patch_size : int, optional
        Size of each patch, by default 16
    **kwargs : dict
        Additional arguments passed to VisionTransformer

    Returns
    -------
    VisionTransformer
        Initialized ViT-small model
    """
    model = VisionTransformer(
        patch_size=patch_size,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def vit_base(patch_size=16, **kwargs):
    """Create a Vision Transformer (ViT) base model.

    Parameters
    ----------
    patch_size : int, optional
        Size of each patch, by default 16
    **kwargs : dict
        Additional arguments passed to VisionTransformer

    Returns
    -------
    VisionTransformer
        Initialized ViT-base model
    """
    model = VisionTransformer(
        patch_size=patch_size,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


class DINOHead(nn.Module):
    """DINO head module for self-supervised learning.

    This module implements the projection head used in DINO (Self-Distillation with No Labels)
    for self-supervised learning.

    Parameters
    ----------
    in_dim : int
        Input dimension
    out_dim : int
        Output dimension
    use_bn : bool, optional
        Whether to use batch normalization, by default False
    norm_last_layer : bool, optional
        Whether to normalize the last layer, by default True
    nlayers : int, optional
        Number of layers, by default 3
    hidden_dim : int, optional
        Hidden dimension, by default 2048
    bottleneck_dim : int, optional
        Bottleneck dimension, by default 256
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        use_bn: bool = False,
        norm_last_layer: bool = True,
        nlayers: int = 3,
        hidden_dim: int = 2048,
        bottleneck_dim: int = 256,
    ) -> None:
        super().__init__()
        nlayers = max(nlayers, 1)
        if nlayers == 1:
            self.mlp = nn.Linear(in_dim, bottleneck_dim)
        else:
            layers = [nn.Linear(in_dim, hidden_dim)]
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.GELU())
            for _ in range(nlayers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                if use_bn:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.GELU())
            layers.append(nn.Linear(hidden_dim, bottleneck_dim))
            self.mlp = nn.Sequential(*layers)
        self.apply(self._init_weights)
        self.last_layer = nn.utils.weight_norm(
            nn.Linear(bottleneck_dim, out_dim, bias=False)
        )
        self.last_layer.weight_g.data.fill_(1)
        if norm_last_layer:
            self.last_layer.weight_g.requires_grad = False

    def _init_weights(self, m: nn.Module) -> None:
        """Initialize the weights of the module.

        Parameters
        ----------
        m : nn.Module
            Module to initialize
        """
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the DINO head.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor

        Returns
        -------
        torch.Tensor
            Output tensor after projection
        """
        x = self.mlp(x)
        x = nn.functional.normalize(x, dim=-1, p=2)
        x = self.last_layer(x)
        return x
