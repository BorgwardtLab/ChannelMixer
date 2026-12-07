"""Utilities for ChannelMixingTokenizer weight loading and configuration.

This module provides functions for:
- Adapting tokenizer configuration when loading from pretrained checkpoints
- Loading pretrained tokenizer weights from autoencoder checkpoints
- Freezing tokenizer parameters during training
"""

import os
import warnings
from typing import Optional, Set

import torch
import torch.nn.functional as F
from torch import nn

from channel_mixer.models.model_utils import load_model_config


def _bicubic_resize_patch_embed(
    weight: torch.Tensor, target_kernel: int, source_kernel: int
) -> torch.Tensor:
    """Bicubic-interpolate a patch_embed Conv2d kernel to a different spatial size.

    Mirrors timm.layers.patch_embed.resize_patch_embed: weight has shape
    (C_out, C_in, kH, kW); only kH/kW are resized. Used to transfer a tokenizer
    pretrained at one (image_size, patch_size) to another, e.g. 16x16 -> 8x8.

    Parameters
    ----------
    weight : torch.Tensor
        Conv2d weight of shape (C_out, C_in, source_kernel, source_kernel).
    target_kernel : int
        Desired spatial size of the kernel.
    source_kernel : int
        Current spatial size of the kernel (must match weight.shape[-1]).

    Returns
    -------
    torch.Tensor
        Resized weight of shape (C_out, C_in, target_kernel, target_kernel).
    """
    if weight.shape[-1] != source_kernel or weight.shape[-2] != source_kernel:
        raise ValueError(
            f"_bicubic_resize_patch_embed: expected source kernel "
            f"{source_kernel}x{source_kernel} but got {tuple(weight.shape[-2:])}."
        )
    # F.interpolate requires float; convert if needed and convert back.
    orig_dtype = weight.dtype
    w = weight.to(torch.float32)
    w = F.interpolate(
        w, size=(target_kernel, target_kernel), mode="bicubic", align_corners=False
    )
    return w.to(orig_dtype)


def load_pretrained_channel_mixer_weights(
    model: nn.Module,
    tokenizer_ckpt_path: str,
    tokenizer_config_path: Optional[str] = None,
    verbose: bool = True,
) -> Set[str]:
    """Load pretrained ChannelMixingTokenizer weights from an autoencoder checkpoint.

    The autoencoder (ChannelMixingAutoEncoder) saves the tokenizer as 'encoder.*', while
    DINO stores it as 'student.backbone.patch_embed.*' and 'teacher.backbone.patch_embed.*'.
    This function handles the key mapping between these two naming conventions.

    Parameters
    ----------
    model : nn.Module
        The model to load weights into. Must have backbone.patch_embed structure
        (ChannelMixingTokenizer). Works with both DINO (student/teacher) and SupervisedViT.
    tokenizer_ckpt_path : str
        Path to the autoencoder checkpoint (.ckpt file from Lightning).
    tokenizer_config_path : str, optional
        Path to the tokenizer config file. Currently used for logging purposes only.
        Can be used for architecture validation in the future. By default None.
    verbose : bool, optional
        Whether to print loading information, by default True.

    Returns
    -------
    set
        Set of encoder parameter names (relative to the tokenizer, e.g., 'proj.weight')
        that were successfully loaded from the checkpoint. This can be used to distinguish
        between pretrained and newly initialized parameters when configuring optimizer groups.

    Raises
    ------
    FileNotFoundError
        If the tokenizer checkpoint file does not exist.
    ValueError
        If no encoder weights are found in the checkpoint, or if no weights
        could be mapped to the model.

    Examples
    --------
    >>> model = DINO(datamodule, config=config_path)
    >>> loaded_param_names = load_pretrained_channel_mixer_weights(
    ...     model,
    ...     tokenizer_ckpt_path="/path/to/autoencoder/best_model.ckpt",
    ...     tokenizer_config_path="/path/to/tokenizer/config.json",  # optional
    ... )
    >>> print(f"Loaded {len(loaded_param_names)} pretrained parameters")
    """
    if not os.path.isfile(tokenizer_ckpt_path):
        raise FileNotFoundError(
            f"Tokenizer checkpoint not found: {tokenizer_ckpt_path}"
        )

    if verbose:
        print(
            f"Loading pretrained ChannelMixingTokenizer weights from: {tokenizer_ckpt_path}"
        )
        if tokenizer_config_path:
            print(f"Tokenizer config: {tokenizer_config_path}")

    # Load the checkpoint
    checkpoint = torch.load(tokenizer_ckpt_path, map_location="cpu", weights_only=False)

    # Lightning checkpoints store model weights under 'state_dict'
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    # Extract only the encoder weights (the ChannelMixingTokenizer)
    encoder_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("encoder."):
            # Remove 'encoder.' prefix to get the tokenizer-relative key
            new_key = key[len("encoder.") :]
            encoder_state_dict[new_key] = value

    if not encoder_state_dict:
        raise ValueError(
            f"No 'encoder.*' keys found in checkpoint at {tokenizer_ckpt_path}. "
            "Is this an autoencoder (ChannelMixingAutoEncoder) checkpoint?"
        )

    if verbose:
        print(f"Found {len(encoder_state_dict)} encoder parameters in checkpoint")

    # Get the current model state dict to understand the structure
    model_state_dict = model.state_dict()

    # Dynamically detect patch_embed prefixes from model state dict
    # Supports both DINO (student.backbone.patch_embed.*, teacher.backbone.patch_embed.*)
    # and SupervisedViT (backbone.patch_embed.*)
    patch_embed_prefixes = set()
    for k in model_state_dict.keys():
        if "patch_embed." in k:
            prefix = k[: k.index("patch_embed.") + len("patch_embed.")]
            patch_embed_prefixes.add(prefix)

    if verbose:
        print(f"Detected patch_embed prefixes in model: {list(patch_embed_prefixes)}")

    new_state_dict = {}
    matched_keys = 0
    resized_keys = []

    for key, value in encoder_state_dict.items():
        for prefix in patch_embed_prefixes:
            target_key = prefix + key
            if target_key in model_state_dict:
                target_shape = model_state_dict[target_key].shape
                if target_shape == value.shape:
                    new_state_dict[target_key] = value
                    matched_keys += 1
                    continue

                # Special-case: patch_embed.proj.weight Conv2d kernel mismatch on the
                # spatial dims (e.g. (D,1,16,16) vs (D,1,8,8)) is the only mismatch
                # we can resolve safely — bicubic-interpolate to the target kernel
                # so the pretrained patch projection still transfers across
                # different (image_size, patch_size) configurations. This must be
                # explicit, not silent: log the resize loudly.
                if (
                    key.endswith("proj.weight")
                    and value.dim() == 4
                    and len(target_shape) == 4
                    and target_shape[0] == value.shape[0]
                    and target_shape[1] == value.shape[1]
                    and target_shape[2] == target_shape[3]
                    and value.shape[2] == value.shape[3]
                ):
                    src_k = int(value.shape[-1])
                    tgt_k = int(target_shape[-1])
                    print(
                        f"[tokenizer_utils] Bicubic-resizing patch_embed kernel "
                        f"{target_key}: {tuple(value.shape)} -> {tuple(target_shape)} "
                        f"(src patch_size={src_k}, tgt patch_size={tgt_k})"
                    )
                    new_state_dict[target_key] = _bicubic_resize_patch_embed(
                        value, target_kernel=tgt_k, source_kernel=src_k
                    )
                    matched_keys += 1
                    resized_keys.append(target_key)
                    continue

                # Any other shape mismatch is a hard error: skipping it silently
                # would leave those parameters randomly initialized.
                raise ValueError(
                    f"Shape mismatch for {target_key}: "
                    f"model={target_shape}, checkpoint={value.shape}.\n"
                    f"  Loading pretrained tokenizer weights would silently "
                    f"randomize this parameter. This is almost always a "
                    f"configuration bug (mismatched embed_dim / mlp_ratio / "
                    f"tokenizer_depth, or a non-spatial difference in the conv "
                    f"kernel like in_chans). If this divergence is intentional, "
                    f"explicitly preprocess the checkpoint or update your model "
                    f"config to match before calling "
                    f"load_pretrained_channel_mixer_weights."
                )

    if not new_state_dict:
        # Print debugging information
        print("Available encoder keys:", list(encoder_state_dict.keys())[:10])
        print(
            "Model patch_embed keys (sample):",
            [k for k in model_state_dict.keys() if "patch_embed" in k][:10],
        )
        print("Detected prefixes:", list(patch_embed_prefixes))
        raise ValueError(
            "Could not map any tokenizer weights to model. "
            "Check that the model uses tokenizer_type='channel_mixer' and architectures are compatible."
        )

    # Load the weights (strict=False because we're only loading a subset)
    model.load_state_dict(new_state_dict, strict=False)

    # Track which encoder parameter names were successfully loaded (relative to tokenizer)
    # This is used to distinguish pretrained vs newly initialized params for optimizer groups
    loaded_encoder_param_names = set(encoder_state_dict.keys()) & set(
        key
        for key, value in encoder_state_dict.items()
        if any((prefix + key) in new_state_dict for prefix in patch_embed_prefixes)
    )

    if verbose:
        num_prefixes = len(patch_embed_prefixes)
        print(
            f"Successfully loaded {len(new_state_dict)} tokenizer parameters into model"
        )
        print(
            f"  - Matched {matched_keys} parameters ({matched_keys // num_prefixes if num_prefixes else 0} unique across {num_prefixes} prefix(es))"
        )
        if resized_keys:
            print(
                f"  - Bicubic-resized {len(resized_keys)} patch_embed kernel(s): {resized_keys}"
            )

        # Report any tokenizer keys that were NOT loaded (unexpected)
        loaded_tokenizer_keys = set(encoder_state_dict.keys())
        model_tokenizer_keys = set()
        for k in model_state_dict.keys():
            for prefix in patch_embed_prefixes:
                if prefix in k:
                    model_tokenizer_keys.add(k.replace(prefix, ""))
                    break

        missing_in_model = loaded_tokenizer_keys - model_tokenizer_keys
        missing_in_ckpt = model_tokenizer_keys - loaded_tokenizer_keys

        if missing_in_model:
            print(
                f"  - Checkpoint keys not in model (ignored): {list(missing_in_model)[:5]}..."
            )
        if missing_in_ckpt:
            print(
                f"  - Model tokenizer keys not in checkpoint (newly initialized): {list(missing_in_ckpt)}"
            )

    return loaded_encoder_param_names


def load_pretrained_channel_mixer_decoder_weights(
    model: nn.Module,
    tokenizer_ckpt_path: str,
    verbose: bool = True,
) -> None:
    """Load the autoencoder decoder into a tokenizer reconstruction decoder."""
    tokenizer_decoder = getattr(model, "tokenizer_decoder", None)
    if tokenizer_decoder is None:
        raise ValueError(
            "The model does not have a tokenizer_decoder. Enable "
            "use_tokenizer_reconstruction_loss before loading decoder weights."
        )
    if not os.path.isfile(tokenizer_ckpt_path):
        raise FileNotFoundError(
            f"Tokenizer checkpoint not found: {tokenizer_ckpt_path}"
        )

    checkpoint = torch.load(tokenizer_ckpt_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    decoder_state_dict = {
        key[len("decoder.") :]: value
        for key, value in state_dict.items()
        if key.startswith("decoder.")
    }
    if not decoder_state_dict:
        raise ValueError(
            f"No 'decoder.*' keys found in checkpoint at {tokenizer_ckpt_path}."
        )

    target_state_dict = tokenizer_decoder.state_dict()
    missing = sorted(set(target_state_dict) - set(decoder_state_dict))
    unexpected = sorted(set(decoder_state_dict) - set(target_state_dict))
    if missing or unexpected:
        raise ValueError(
            "Pretrained tokenizer decoder keys do not match the target decoder. "
            f"Missing: {missing}; unexpected: {unexpected}."
        )

    for key, value in decoder_state_dict.items():
        if (
            key == "decoder_pos_embed"
            and value.ndim == 3
            and value.shape[0] == target_state_dict[key].shape[0]
            and value.shape[2] == target_state_dict[key].shape[2]
            and value.shape[1] >= target_state_dict[key].shape[1]
        ):
            if value.shape[1] != target_state_dict[key].shape[1]:
                if verbose:
                    print(
                        "Slicing pretrained decoder channel embeddings: "
                        f"{tuple(value.shape)} -> {tuple(target_state_dict[key].shape)}"
                    )
                decoder_state_dict[key] = value[:, : target_state_dict[key].shape[1], :]
            continue
        if value.shape != target_state_dict[key].shape:
            raise ValueError(
                f"Shape mismatch for tokenizer_decoder.{key}: "
                f"model={tuple(target_state_dict[key].shape)}, "
                f"checkpoint={tuple(value.shape)}."
            )

    tokenizer_decoder.load_state_dict(decoder_state_dict, strict=True)
    if verbose:
        print(
            f"Loaded {len(decoder_state_dict)} pretrained tokenizer decoder "
            f"parameters from: {tokenizer_ckpt_path}"
        )


def adapt_tokenizer_kwargs_if_needed(
    config, args, overwrite_channel_embed_mode: str = None
):
    """Adapt config.tokenizer_kwargs to match those of a pretrained tokenizer config.

    Modifies config in-place.

    Strategy
    --------
    - Architectural parameters (tokenizer_depth, mlp_ratio, shared_patch_embed) are taken
      from pretrained config (required for weight compatibility)
    - Training-time or additive parameters (masking, channel_embed_mode, use_ada_norm,
      channel_embed_scale, num_memory_tokens) can be overridden by user config.
      Tokenizer memory tokens are additive: if the pretrained checkpoint has zero
      memory tokens and the current config requests them, they remain newly initialized.

    Parameters
    ----------
    config : object
        Configuration object with tokenizer_kwargs attribute.
    args : object
        Arguments object (may contain checkpoint_path).
    overwrite_channel_embed_mode : str, optional
        If provided, overwrite channel_embed_mode with this value.
    """
    pretrained_tokenizer_ckpt = getattr(config, "pretrained_tokenizer_ckpt", None)
    pretrained_tokenizer_config_path = getattr(
        config, "pretrained_tokenizer_config", None
    )
    # Only adapt if all relevant info is provided and proper tokenizer type
    if (
        pretrained_tokenizer_ckpt is not None
        and pretrained_tokenizer_config_path is not None
        and getattr(config, "tokenizer_type", "standard") == "channel_mixer"
    ):
        pretrained_config = load_model_config(pretrained_tokenizer_config_path)

        # Validate that the pretrained checkpoint also used channel_mixer tokenizer
        pretrained_tok_type = getattr(pretrained_config, "tokenizer_type", None)
        if pretrained_tok_type is None and hasattr(pretrained_config, "model"):
            model_cfg = pretrained_config.model
            if isinstance(model_cfg, dict):
                pretrained_tok_type = model_cfg.get("tokenizer_type")
            else:
                pretrained_tok_type = getattr(model_cfg, "tokenizer_type", None)
        if pretrained_tok_type is not None and pretrained_tok_type != "channel_mixer":
            raise ValueError(
                f"Pretrained tokenizer config has tokenizer_type='{pretrained_tok_type}', "
                f"but current config uses 'channel_mixer'. "
                f"The pretrained checkpoint must also use channel_mixer tokenizer_type."
            )

        # load_model_config on a Hydra YAML preserves the hierarchical structure
        # (model, data, training, etc.), so tokenizer_kwargs is nested under model
        pretrained_kwargs = getattr(pretrained_config, "tokenizer_kwargs", None)
        if pretrained_kwargs is None and hasattr(pretrained_config, "model"):
            model_cfg = pretrained_config.model
            if isinstance(model_cfg, dict):
                pretrained_kwargs = model_cfg.get("tokenizer_kwargs", {})
            else:
                pretrained_kwargs = getattr(model_cfg, "tokenizer_kwargs", {})
        pretrained_kwargs = dict(pretrained_kwargs or {})
        current_kwargs = dict(getattr(config, "tokenizer_kwargs", {}) or {})

        # Drop legacy no-op key from old configs so it is not restored into
        # runtime tokenizer kwargs when loading pretrained tokenizers.
        pretrained_kwargs.pop("channel_dropout", None)
        current_kwargs.pop("channel_dropout", None)

        # Parameters that can be safely overridden by user.
        # Most are training-time parameters. num_memory_tokens is an additive
        # architecture extension: checkpoint loading uses strict=False and leaves
        # requested memory-token parameters newly initialized when absent from the
        # pretrained tokenizer.
        user_overridable_params = {
            "masking",  # masking strategy config
            "channel_embed_mode",
            "use_ada_norm",
            "channel_embed_scale",
            "adaln_init_gate_bias",
            "adaln_init_from_pretrained_ln",
            "adaln_zero_init",
            "num_memory_tokens",
        }

        # Save user values for overridable params before merging
        user_overrides = {
            k: v for k, v in current_kwargs.items() if k in user_overridable_params
        }

        if pretrained_kwargs != current_kwargs:
            # Check which architectural params differ (these are problematic)
            arch_mismatches = {
                k: (current_kwargs.get(k), pretrained_kwargs.get(k))
                for k in set(current_kwargs) | set(pretrained_kwargs)
                if k not in user_overridable_params
                and current_kwargs.get(k) != pretrained_kwargs.get(k)
            }
            if arch_mismatches:
                warnings.warn(
                    f"Architectural tokenizer_kwargs mismatch! Using pretrained values for compatibility.\n"
                    f"  Mismatched: {arch_mismatches}"
                )

            # Start with pretrained kwargs (for architectural compatibility)
            config.tokenizer_kwargs = pretrained_kwargs.copy()

            # Apply user overrides for training-time parameters
            for k, v in user_overrides.items():
                if v != pretrained_kwargs.get(k):
                    print(
                        f"Using user-specified {k}={v} (pretrained: {pretrained_kwargs.get(k)})"
                    )
                config.tokenizer_kwargs[k] = v

        if overwrite_channel_embed_mode is not None:
            prev_value = config.tokenizer_kwargs.get("channel_embed_mode")
            config.tokenizer_kwargs["channel_embed_mode"] = overwrite_channel_embed_mode
            print(
                f"channel_embed_mode was overwritten from {prev_value} to {overwrite_channel_embed_mode}."
            )


def maybe_load_channel_mixing_tokenizer_weights(model, config, args, verbose=True):
    """Load ChannelMixingTokenizer weights into a model, if appropriate config params are set.

    Stores the set of successfully loaded parameter names on the model as
    `_pretrained_tokenizer_param_names` for use in optimizer configuration.
    This allows distinguishing between pretrained params (reduced LR) and
    newly initialized params (full LR) when using tokenizer_lr_factor.

    If `freeze_pretrained_tokenizer` is set in config, the pretrained tokenizer
    parameters will have requires_grad=False, which is more efficient than
    setting tokenizer_lr_factor=0 (no gradient computation).

    Parameters
    ----------
    model : nn.Module
        The model to load weights into (DINO or SupervisedViT).
    config : object
        Configuration object with pretrained_tokenizer_ckpt, pretrained_tokenizer_config, etc.
    args : object
        Arguments object (checked for checkpoint_path to avoid double loading).
    verbose : bool
        Whether to print loading information.
    """
    pretrained_tokenizer_ckpt = getattr(config, "pretrained_tokenizer_ckpt", None)
    pretrained_tokenizer_config_path = getattr(
        config, "pretrained_tokenizer_config", None
    )
    freeze_pretrained_tokenizer = getattr(config, "freeze_pretrained_tokenizer", False)
    is_resuming = hasattr(args, "checkpoint_path") and args.checkpoint_path not in (
        None,
        "auto",
        "none",
    )
    if (
        pretrained_tokenizer_ckpt is not None
        and getattr(config, "tokenizer_type", "standard") == "channel_mixer"
        and (not is_resuming or freeze_pretrained_tokenizer)
    ):
        if not is_resuming:
            print("Loading pretrained ChannelMixingTokenizer weights...")
        else:
            print(
                "Resume with frozen tokenizer: loading pretrained weights temporarily "
                "to determine which params to freeze (Lightning will restore the "
                "further-trained weights from last.ckpt)..."
            )
        loaded_param_names = load_pretrained_channel_mixer_weights(
            model,
            tokenizer_ckpt_path=pretrained_tokenizer_ckpt,
            tokenizer_config_path=pretrained_tokenizer_config_path,
            verbose=verbose and not is_resuming,
        )

        tokenizer_kwargs = getattr(config, "tokenizer_kwargs", {}) or {}
        if (
            not is_resuming
            and tokenizer_kwargs.get("use_ada_norm", False)
            and tokenizer_kwargs.get("adaln_init_from_pretrained_ln", False)
        ):
            initialize_adaln_from_pretrained_layernorm(
                model,
                tokenizer_ckpt_path=pretrained_tokenizer_ckpt,
                gate_bias=tokenizer_kwargs.get("adaln_init_gate_bias", 1.0),
                verbose=verbose,
            )

        # Store loaded parameter names on the model for use in optimizer configuration
        # This allows _get_tokenizer_parameter_groups_with_lr_factor to distinguish
        # between pretrained params (reduced LR) and newly initialized params (full LR)
        model._pretrained_tokenizer_param_names = loaded_param_names

        if verbose and not is_resuming:
            print(
                f"Stored {len(loaded_param_names)} pretrained parameter names for optimizer configuration"
            )

        # Freeze pretrained tokenizer params if configured (more efficient than lr_factor=0)
        if freeze_pretrained_tokenizer:
            _freeze_pretrained_tokenizer_params(model, loaded_param_names, verbose)


def _freeze_pretrained_tokenizer_params(model, pretrained_param_names, verbose=True):
    """Freeze pretrained tokenizer parameters by setting requires_grad=False.

    This is more efficient than setting tokenizer_lr_factor=0 because it avoids
    gradient computation entirely for these parameters.

    Parameters
    ----------
    model : nn.Module
        The model containing the tokenizer.
    pretrained_param_names : set
        Set of parameter names (relative to tokenizer) that were loaded from checkpoint.
    verbose : bool
        Whether to print freezing information.
    """
    # Find the tokenizer (patch_embed) in the model
    # For DINO: model.student.backbone.patch_embed
    # For SupervisedViT: model.backbone.patch_embed
    tokenizer = None
    if hasattr(model, "student") and hasattr(model.student, "backbone"):
        tokenizer = getattr(model.student.backbone, "patch_embed", None)
    elif hasattr(model, "backbone"):
        tokenizer = getattr(model.backbone, "patch_embed", None)

    if tokenizer is None:
        warnings.warn(
            "freeze_pretrained_tokenizer=True but no patch_embed found. Skipping."
        )
        return

    frozen_count = 0
    frozen_params = 0
    for name, param in tokenizer.named_parameters():
        if name in pretrained_param_names:
            param.requires_grad = False
            frozen_count += 1
            frozen_params += param.numel()

    if verbose:
        print(f"\n{'='*60}")
        print("FROZEN PRETRAINED TOKENIZER PARAMETERS")
        print(f"  Frozen {frozen_count} parameter tensors ({frozen_params:,} params)")
        print("  These parameters will NOT receive gradient updates")
        print(f"{'='*60}\n")


def freeze_all_tokenizer_params(model, config, verbose=True):
    """Freeze ALL tokenizer parameters (for use when loading from SSL checkpoint).

    When loading from an SSL checkpoint, all tokenizer params are pretrained,
    so we freeze all of them (unlike the tokenizer-only case where some params
    like channel_embed or adaLN may be newly initialized).

    Parameters
    ----------
    model : nn.Module
        The model containing the tokenizer (SupervisedViT or DINO).
    config : object
        Configuration object (checked for freeze_pretrained_tokenizer flag).
    verbose : bool
        Whether to print freezing information.
    """
    freeze_pretrained_tokenizer = getattr(config, "freeze_pretrained_tokenizer", False)
    if not freeze_pretrained_tokenizer:
        return

    # Find the tokenizer
    tokenizer = None
    if hasattr(model, "student") and hasattr(model.student, "backbone"):
        tokenizer = getattr(model.student.backbone, "patch_embed", None)
    elif hasattr(model, "backbone"):
        tokenizer = getattr(model.backbone, "patch_embed", None)

    if tokenizer is None:
        if verbose:
            warnings.warn(
                "freeze_pretrained_tokenizer=True but no patch_embed found. Skipping."
            )
        return

    # Freeze all tokenizer parameters and collect their names
    frozen_count = 0
    frozen_params = 0
    all_tokenizer_param_names = set()

    for name, param in tokenizer.named_parameters():
        param.requires_grad = False
        frozen_count += 1
        frozen_params += param.numel()
        all_tokenizer_param_names.add(name)

    # Store param names on model for weight norm logging to work correctly
    model._pretrained_tokenizer_param_names = all_tokenizer_param_names

    if verbose:
        print(f"\n{'='*60}")
        print("FROZEN ALL TOKENIZER PARAMETERS (from SSL checkpoint)")
        print(f"  Frozen {frozen_count} parameter tensors ({frozen_params:,} params)")
        print("  These parameters will NOT receive gradient updates")
        print(f"{'='*60}\n")


def initialize_adaln_from_pretrained_layernorm(
    model: nn.Module,
    tokenizer_ckpt_path: str,
    gate_bias: float = 1.0,
    verbose: bool = True,
) -> int:
    """Initialize AdaLN-Zero bias from pretrained LayerNorm affine parameters.

    When switching from standard LayerNorm (pretrained) to AdaLN-Zero, the default
    zero initialization loses the pretrained LayerNorm's learned affine parameters.
    This function sets the AdaLN linear layer's bias so that the default output
    (when the linear layer's weight is zero) reproduces the pretrained LayerNorm
    behavior exactly:

        modulate(new_norm(x), shift, scale) = x * (1 + scale) + shift

    where shift = pretrained bias, scale = pretrained weight - 1.

    Parameters
    ----------
    model : nn.Module
        The model (DINO or SupervisedViT) with AdaLN-enabled tokenizer blocks.
    tokenizer_ckpt_path : str
        Path to the autoencoder checkpoint containing encoder.tokenizer_blocks.{i}.norm1/norm2.
    gate_bias : float, optional
        Initial value for the attention and MLP gates, by default 1.0.
    verbose : bool, optional
        Whether to print diagnostic output, by default True.

    Returns
    -------
    int
        Number of blocks initialized.

    Raises
    ------
    FileNotFoundError
        If the checkpoint file does not exist.
    ValueError
        If no encoder norm weights are found in the checkpoint.
    """
    if not os.path.isfile(tokenizer_ckpt_path):
        raise FileNotFoundError(
            f"Tokenizer checkpoint not found: {tokenizer_ckpt_path}"
        )

    # Load checkpoint
    checkpoint = torch.load(tokenizer_ckpt_path, map_location="cpu", weights_only=False)
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    # Extract pretrained norm weights: encoder.tokenizer_blocks.{i}.norm{1,2}.{weight,bias}
    norm_params = {}
    for key, value in state_dict.items():
        if key.startswith("encoder.tokenizer_blocks.") and ".norm" in key:
            norm_params[key] = value

    if not norm_params:
        raise ValueError(
            f"No encoder.tokenizer_blocks.*.norm* keys found in checkpoint at "
            f"{tokenizer_ckpt_path}. Is this an autoencoder checkpoint?"
        )

    # Find all patch_embed prefixes in the model (student/teacher for DINO, backbone for SupervisedViT)
    model_state_dict = model.state_dict()
    patch_embed_prefixes = set()
    for k in model_state_dict.keys():
        if "patch_embed." in k:
            prefix = k[: k.index("patch_embed.") + len("patch_embed.")]
            patch_embed_prefixes.add(prefix)

    if verbose:
        print(f"\n{'='*60}")
        print("ADALN INITIALIZATION FROM PRETRAINED LAYERNORM")
        print(f"  Checkpoint: {tokenizer_ckpt_path}")
        print(f"  Patch embed prefixes: {sorted(patch_embed_prefixes)}")

    # Determine which blocks have AdaLN by checking the model
    # AdaLN linear layer path: tokenizer_blocks.{i}.adaLN_modulation.adaLN_modulation.1.bias
    blocks_initialized = 0

    # Find block indices from checkpoint norm params
    block_indices = set()
    for key in norm_params:
        # key format: encoder.tokenizer_blocks.{i}.norm{1,2}.{weight,bias}
        parts = key.split(".")
        # parts: ['encoder', 'tokenizer_blocks', '{i}', 'norm1' or 'norm2', 'weight' or 'bias']
        block_idx = int(parts[2])
        block_indices.add(block_idx)

    for block_idx in sorted(block_indices):
        # Read pretrained norm parameters
        norm1_weight_key = f"encoder.tokenizer_blocks.{block_idx}.norm1.weight"
        norm1_bias_key = f"encoder.tokenizer_blocks.{block_idx}.norm1.bias"
        norm2_weight_key = f"encoder.tokenizer_blocks.{block_idx}.norm2.weight"
        norm2_bias_key = f"encoder.tokenizer_blocks.{block_idx}.norm2.bias"

        required_keys = [
            norm1_weight_key,
            norm1_bias_key,
            norm2_weight_key,
            norm2_bias_key,
        ]
        missing = [k for k in required_keys if k not in state_dict]
        if missing:
            if verbose:
                print(f"  Block {block_idx}: SKIPPED (missing keys: {missing})")
            continue

        norm1_weight = state_dict[norm1_weight_key]
        norm1_bias = state_dict[norm1_bias_key]
        norm2_weight = state_dict[norm2_weight_key]
        norm2_bias = state_dict[norm2_bias_key]
        D = norm1_weight.shape[0]

        # Construct the AdaLN bias: [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]
        adaln_bias = torch.zeros(6 * D)
        adaln_bias[0:D] = norm1_bias  # shift_msa = pretrained norm1.bias
        adaln_bias[D : 2 * D] = (
            norm1_weight - 1.0
        )  # scale_msa = pretrained norm1.weight - 1
        adaln_bias[2 * D : 3 * D] = gate_bias
        adaln_bias[3 * D : 4 * D] = norm2_bias  # shift_mlp = pretrained norm2.bias
        adaln_bias[4 * D : 5 * D] = (
            norm2_weight - 1.0
        )  # scale_mlp = pretrained norm2.weight - 1
        adaln_bias[5 * D : 6 * D] = gate_bias

        # Apply to each prefix (student/teacher)
        for prefix in sorted(patch_embed_prefixes):
            adaln_bias_key = f"{prefix}tokenizer_blocks.{block_idx}.adaLN_modulation.adaLN_modulation.1.bias"
            if adaln_bias_key in model_state_dict:
                # Verify shape matches
                if model_state_dict[adaln_bias_key].shape != adaln_bias.shape:
                    raise ValueError(
                        f"Shape mismatch for {adaln_bias_key}: "
                        f"model={model_state_dict[adaln_bias_key].shape}, "
                        f"constructed={adaln_bias.shape}"
                    )
                # Load via state_dict update
                model.load_state_dict({adaln_bias_key: adaln_bias}, strict=False)
                if verbose:
                    print(
                        f"  Block {block_idx} [{prefix}]: initialized AdaLN bias from "
                        f"norm1 (w_mean={norm1_weight.mean():.4f}, b_mean={norm1_bias.mean():.4f}) "
                        f"norm2 (w_mean={norm2_weight.mean():.4f}, b_mean={norm2_bias.mean():.4f})"
                    )
            else:
                if verbose:
                    print(
                        f"  Block {block_idx} [{prefix}]: SKIPPED (no AdaLN at {adaln_bias_key})"
                    )

        blocks_initialized += 1

    if verbose:
        print(
            f"  Total: {blocks_initialized} block(s) initialized across {len(patch_embed_prefixes)} prefix(es)"
        )
        print(f"{'='*60}\n")

    return blocks_initialized
