# Copyright (c) Facebook, Inc. and its affiliates.
# Modified for ChannelMixer: model configuration, training and evaluation utilities.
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
Model utilities for the channel_mixer package.

Contains model configuration loading, multi-crop wrappers, masking generators,
weight loading, gradient utilities, learning rate schedulers, and other
model-related utility functions.

Partially based on DINO code from:
https://github.com/facebookresearch/dino
"""

import json
import math
import os

import yaml
import random
import warnings

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import wandb
from lightning.pytorch.loggers import WandbLogger
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from types import SimpleNamespace
from typing import Any, Dict, List, Optional


def load_model_config(
    config: Optional[Dict[str, Any]] = None, **kwargs: Any
) -> SimpleNamespace:
    """Load model configuration.

    Parameters
    ----------
    config : Optional[Dict[str, Any]], optional
        Configuration source. Can be:
        - None: returns empty config (kwargs only)
        - str: path to a JSON or YAML config file (.json, .yaml, .yml)
        - dict: configuration dictionary
        - SimpleNamespace or other object: extracts attributes via vars()
        By default None
    **kwargs : Any
        Additional arguments to update the configuration

    Returns
    -------
    SimpleNamespace
        Configuration object
    """
    # Handle None config - return empty config that gets updated with kwargs
    if config is None:
        config = {}
    elif isinstance(config, str):
        # Support both JSON and YAML config files
        if config.endswith((".yaml", ".yml")):
            with open(config) as f:
                config = yaml.safe_load(f)
        else:
            config = json.load(open(config))
    elif isinstance(config, DictConfig):
        config = OmegaConf.to_container(config, resolve=True)
    elif isinstance(config, dict):
        config = config.copy()  # Don't mutate the original dict
    else:
        # SimpleNamespace or other object with attributes
        config = vars(config)

    # Update configuration with additional arguments
    for key, value in kwargs.items():
        config[key] = value

    return SimpleNamespace(**config)


def extract_model_config_from_checkpoint(
    checkpoint_path: str,
) -> Dict[str, Any]:
    """Extract architecture-critical configuration from a checkpoint's hyper_parameters.

    This function loads a checkpoint and extracts parameters that affect model
    architecture, ensuring that models created for inference match the training
    configuration. This is crucial for correctly loading weights for:
    - memory tokens
    - tokenizer architecture
    - backbone configuration

    Parameters
    ----------
    checkpoint_path : str
        Path to the checkpoint file (.ckpt)

    Returns
    -------
    Dict[str, Any]
        Dictionary containing architecture-critical parameters:
        - num_memory_tokens
        - num_classes
        - use_proxies
        - use_reconstruction_loss
        - tokenizer_type
        - tokenizer_kwargs
        - arch, image_size, patch_size, drop_path_rate
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Extract hyper_parameters from checkpoint
    hparams = checkpoint.get("hyper_parameters", {})

    # The config namespace is stored inside hyper_parameters
    config = hparams.get("config", None)
    if config is None:
        print("Warning: No config found in checkpoint hyper_parameters")
        return {}

    # Convert config to dict if it's a namespace
    if hasattr(config, "__dict__"):
        config_dict = vars(config)
    else:
        config_dict = dict(config)

    # Architecture-critical parameters to extract
    # These affect model structure and must match for weight loading
    architecture_params = [
        # Memory tokens (ChA-MAEViT style)
        "num_memory_tokens",
        # Classification head
        "num_classes",
        "use_proxies",
        # Reconstruction decoder
        "use_reconstruction_loss",
        # Tokenizer architecture
        "tokenizer_type",
        "tokenizer_kwargs",
        # Backbone
        "arch",
        "image_size",
        "patch_size",
        "drop_path_rate",
    ]

    extracted = {}
    for param in architecture_params:
        # Check both config and top-level hparams (some params stored at both levels)
        if param in config_dict:
            extracted[param] = config_dict[param]
        elif param in hparams:
            extracted[param] = hparams[param]

    # Also extract from top-level hparams (Lightning stores some params here)
    for key in [
        "num_classes",
        "use_proxies",
        "use_reconstruction_loss",
    ]:
        if key in hparams and key not in extracted:
            extracted[key] = hparams[key]

    if extracted.get("tokenizer_type") == "channel_mixer" and not extracted.get(
        "tokenizer_kwargs"
    ):
        warnings.warn(
            "tokenizer_type is 'channel_mixer' but tokenizer_kwargs is missing or empty "
            "in the checkpoint. The model may not be reconstructed correctly."
        )

    print(f"Extracted architecture config from checkpoint:")
    for k, v in extracted.items():
        if k != "tokenizer_kwargs":  # Don't print large nested dicts
            print(f"  {k}: {v}")

    return extracted


def get_idx_crops(x: List[torch.Tensor]) -> torch.Tensor:
    """
    Given a list of tensors x of images/crops, returns the indices at which the crop sizes change.
    This is used to group crops of the same resolution/size for efficient batching.

    Parameters
    ----------
    x : List[torch.Tensor]
        List of tensors corresponding to crops

    Returns
    -------
    torch.Tensor
        1D tensor representing cumulative counts for each crop group
    """
    # convert to list
    if not isinstance(x, list):
        x = [x]
    idx_crops = torch.cumsum(
        torch.unique_consecutive(
            torch.tensor([inp.shape[-1] for inp in x]).to(x[0].device),
            return_counts=True,
        )[1],
        0,
    )
    return idx_crops


class MultiCropWrapper(nn.Module):
    """Wrapper for handling multiple crops with optional encoder pooling.

    This module performs forward passes separately on each resolution input.
    The inputs corresponding to a single resolution are clubbed and a single
    forward pass is run on the same resolution inputs. Hence we do several
    forward passes = number of different resolutions used. We then concatenate
    all the output features and run the head forward on these concatenated features.

    Parameters
    ----------
    backbone : nn.Module
        Backbone network
    head : nn.Module
        Head network
    """

    def __init__(
        self,
        backbone: nn.Module,
        head: nn.Module,
    ) -> None:
        super().__init__()
        # disable layers dedicated to ImageNet labels classification
        backbone.fc, backbone.head = nn.Identity(), nn.Identity()
        self.backbone = backbone
        self.head = head

    def forward(
        self,
        x: torch.Tensor,
        n_real_channels: Optional[torch.Tensor] = None,
        channel_offset: Optional[torch.Tensor] = None,
        return_tokenizer_output: bool = False,
    ) -> torch.Tensor:
        """Forward pass through the network.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor
        n_real_channels : torch.Tensor, optional
            Number of real channels per sample, shape (B,)
        channel_offset : torch.Tensor, optional
            Per-sample offset into channel embedding table, shape (B,)
        return_tokenizer_output : bool, optional
            Whether to cache tokenizer outputs for auxiliary losses.

        Returns
        -------
        torch.Tensor
            Output tensor
        """
        # convert to list
        if not isinstance(x, list):
            x = [x]
        idx_crops = get_idx_crops(x)
        start_idx, output = 0, torch.empty(0).to(x[0].device, dtype=x[0].dtype)
        self._cached_cls_tokens = []
        self._cached_tokenizer_outputs = []
        for end_idx in idx_crops:
            # Prepare kwargs for backbone
            backbone_kwargs = {}
            if n_real_channels is not None:
                # Repeat n_real_channels for concatenated crops
                n_crops = end_idx - start_idx
                n_samples = x[start_idx].shape[0]
                backbone_kwargs["n_real_channels"] = n_real_channels.repeat(n_crops)
            if channel_offset is not None:
                # Repeat channel_offset for concatenated crops
                n_crops = end_idx - start_idx
                backbone_kwargs["channel_offset"] = channel_offset.repeat(n_crops)

            if return_tokenizer_output:
                backbone_kwargs["return_tokenizer_output"] = True

            _out = self.backbone(
                x=torch.cat(x[start_idx:end_idx]),
                **backbone_kwargs,
            )

            n_crops = end_idx - start_idx
            if return_tokenizer_output:
                _out, tokenizer_output = _out
                for crop_tokens in tokenizer_output.chunk(n_crops):
                    self._cached_tokenizer_outputs.append(crop_tokens)

            if isinstance(_out, tuple):
                _out = _out[0]
            # Cache raw CLS tokens for KoLeo reuse
            for crop_cls in _out.chunk(n_crops):
                self._cached_cls_tokens.append(crop_cls)

            # accumulate outputs
            output = torch.cat((output, _out))
            start_idx = end_idx
        # Run the head forward on the concatenated features.
        return self.head(output)


class MAEMultiCropWrapper(MultiCropWrapper):
    """
    Wrapper similar to MultiCropWrapper but only accumulates backbone
    outputs with the same shape, processes each group via self.head, and
    returns a list of processed outputs for each group.
    """

    def forward(
        self,
        x: torch.Tensor,
        n_real_channels: Optional[torch.Tensor] = None,
        channel_offset: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        """Forward pass through the network.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor
        n_real_channels : torch.Tensor, optional
            Number of real channels per sample, shape (B,)
        channel_offset : torch.Tensor, optional
            Per-sample offset into channel embedding table, shape (B,)

        Returns
        -------
        List[torch.Tensor]
            List of output tensors, one per crop-resolution group
        """
        # convert to list
        if not isinstance(x, list):
            x = [x]
        idx_crops = get_idx_crops(x)
        start_idx = 0
        output = []
        for idx, end_idx in enumerate(idx_crops):
            backbone_kwargs = {}
            if n_real_channels is not None:
                n_crops = end_idx - start_idx
                backbone_kwargs["n_real_channels"] = n_real_channels.repeat(n_crops)
            if channel_offset is not None:
                n_crops = end_idx - start_idx
                backbone_kwargs["channel_offset"] = channel_offset.repeat(n_crops)

            cat_x = torch.cat(x[start_idx:end_idx])
            _out = self.backbone(
                x=cat_x,
                **backbone_kwargs,
            )
            # The output is a tuple with XCiT model. See:
            # https://github.com/facebookresearch/xcit/blob/master/xcit.py#L404-L405
            if isinstance(_out, tuple):
                _out = _out[0]
            _out = self.head(_out)
            output.append(_out)
            start_idx = end_idx
        return output


class MaskingGenerator:
    def __init__(
        self,
        input_size,
        num_masking_patches=None,
        min_num_patches=4,
        max_num_patches=None,
        min_aspect=0.3,
        max_aspect=None,
    ):
        if not isinstance(input_size, tuple):
            input_size = (input_size,) * 2
        self.height, self.width = input_size

        self.num_patches = self.height * self.width
        self.num_masking_patches = num_masking_patches

        self.min_num_patches = min_num_patches
        self.max_num_patches = (
            num_masking_patches if max_num_patches is None else max_num_patches
        )

        max_aspect = max_aspect or 1 / min_aspect
        self.log_aspect_ratio = (math.log(min_aspect), math.log(max_aspect))

    def __repr__(self):
        repr_str = "Generator(%d, %d -> [%d ~ %d], max = %d, %.3f ~ %.3f)" % (
            self.height,
            self.width,
            self.min_num_patches,
            self.max_num_patches,
            self.num_masking_patches,
            self.log_aspect_ratio[0],
            self.log_aspect_ratio[1],
        )
        return repr_str

    def get_shape(self):
        return self.height, self.width

    def _mask(self, mask, max_mask_patches, valid_patches_mask=None):
        """Generate rectangular mask blocks.

        Parameters
        ----------
        mask : np.ndarray
            Current mask array to modify
        max_mask_patches : int
            Maximum number of patches to mask
        valid_patches_mask : np.ndarray, optional
            Boolean mask indicating which patches are valid (have non-zero pixels)

        Returns
        -------
        int
            Number of patches actually masked
        """
        delta = 0
        for _ in range(10):
            target_area = random.uniform(self.min_num_patches, max_mask_patches)
            aspect_ratio = math.exp(random.uniform(*self.log_aspect_ratio))
            h = int(round(math.sqrt(target_area * aspect_ratio)))
            w = int(round(math.sqrt(target_area / aspect_ratio)))
            if w < self.width and h < self.height:
                top = random.randint(0, self.height - h)
                left = random.randint(0, self.width - w)

                # Check overlap with existing mask
                num_masked = mask[top : top + h, left : left + w].sum()

                # Only proceed if this would create a valid mask block
                if 0 < h * w - num_masked <= max_mask_patches:
                    for i in range(top, top + h):
                        for j in range(left, left + w):
                            # Only mask patches that are valid (have non-zero pixels) and not already masked
                            if mask[i, j] == 0:
                                if (
                                    valid_patches_mask is None
                                    or valid_patches_mask[i, j]
                                ):
                                    mask[i, j] = 1
                                    delta += 1

                if delta > 0:
                    break
        return delta

    @torch.compiler.disable
    def __call__(self, num_masking_patches=0, valid_patches_mask=None):
        """Generate mask for patches.

        Parameters
        ----------
        num_masking_patches : int
            Number of patches to mask
        valid_patches_mask : np.ndarray, optional
            Boolean mask indicating which patches are valid (have non-zero pixels).
            Should have shape (height, width) matching the patch grid.

        Returns
        -------
        np.ndarray
            Boolean mask array. If valid_patches_mask is provided, returns only
            the mask values for valid patches in flattened form. Otherwise returns
            the full 2D mask.
        """
        mask = np.zeros(shape=self.get_shape(), dtype=bool)
        mask_count = 0

        # If we have a valid patches mask, only try to mask up to the number of valid patches
        if valid_patches_mask is not None:
            max_possible_masks = valid_patches_mask.sum()
            num_masking_patches = min(num_masking_patches, max_possible_masks)

        while mask_count < num_masking_patches:
            max_mask_patches = num_masking_patches - mask_count
            max_mask_patches = min(max_mask_patches, self.max_num_patches)

            delta = self._mask(mask, max_mask_patches, valid_patches_mask)
            if delta == 0:
                break
            else:
                mask_count += delta

        # If valid_patches_mask is provided, return only the mask values for valid patches
        if valid_patches_mask is not None:
            # Return flattened mask containing only valid patches
            return mask[valid_patches_mask]
        else:
            # Return full 2D mask for backward compatibility
            return mask


# =============================================================================
# Wandb Logging Utilities
# =============================================================================


def is_main_process() -> bool:
    """True on rank 0, and when no distributed run has been set up."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    # Before the process group exists, the launcher's environment tells the rank.
    return (
        int(os.environ.get("LOCAL_RANK", "0")) == 0
        and int(os.environ.get("RANK", "0")) == 0
    )


def setup_wandb_logger(args, config, run_name=None, run_tags=None):
    """
    Set up and return a WandbLogger instance, and log config if main process.

    Creates comprehensive tags from both CLI arguments and config parameters.

    Parameters
    ----------
    args : argparse.Namespace
        Command line arguments
    config : SimpleNamespace
        Model configuration
    run_name : str, optional
        Name for the wandb run, by default None
    run_tags : list, optional
        List of tags for the run, by default None

    Returns
    -------
    WandbLogger
        Configured wandb logger instance
    """
    if run_tags is None:
        # Base tags
        run_tags = [
            "channel_mixer",
            "pretrain",
        ]

    # Add dataset name from config file path
    if hasattr(args, "config") and args.config:
        dataset_name = args.config.split("/")[-1].split("_")[0]
        run_tags.append(f"dataset:{dataset_name}")

    # Add CLI argument tags
    if getattr(args, "checkpoint_path", None) and args.checkpoint_path != "auto":
        run_tags.append("resumed")

    # Add key config parameters as tags
    for param in ["arch", "tokenizer_type"]:
        if hasattr(config, param):
            value = getattr(config, param)
            if value is True:
                # Boolean True: add as flag
                run_tags.append(param)
            elif value is not False and value is not None:
                # Non-boolean/non-False: add as key:value
                run_tags.append(f"{param}:{value}")

    # Add tokenizer_kwargs parameters as tags (skip complex nested dicts)
    if hasattr(config, "tokenizer_kwargs"):
        tokenizer_kwargs = config.tokenizer_kwargs
        for key, value in tokenizer_kwargs.items():
            if isinstance(value, dict):
                # For masking config, extract just the strategy name
                target = value.get("_target_", "")
                if target:
                    run_tags.append(f"{key}:{target.rsplit('.', 1)[-1]}")
            elif value is True:
                run_tags.append(key)
            elif value and value not in [False, None, 0, ""]:
                tag = f"{key}:{value}"
                if len(tag) <= 64:
                    run_tags.append(tag)

    # Add selected channels count if applicable
    if hasattr(config, "selected_channels") and config.selected_channels is not None:
        run_tags.append(f"n_channels:{len(config.selected_channels)}")

    wandb_logger = WandbLogger(
        project=args.project_name,
        entity=args.wandb_entity,
        tags=run_tags,
        name=run_name,
        **{"settings": wandb.Settings(init_timeout=240)},
    )

    # Only log config on rank 0 (main process) to avoid AttributeError in DDP
    if args.wandb_entity and is_main_process():
        config_obj = getattr(wandb_logger.experiment, "config", None)
        if (
            config_obj is not None
            and hasattr(config_obj, "update")
            and callable(config_obj.update)
        ):
            config_obj.update(vars(args))
            if hasattr(config, "__dict__"):
                config_obj.update(vars(config), allow_val_change=True)
            else:
                config_obj.update(dict(config), allow_val_change=True)
    return wandb_logger


# =============================================================================
# Feature Extraction Utilities
# =============================================================================


def extract_CLS_tokens(
    model: nn.Module, dataloader: torch.utils.data.DataLoader, partition_name: str
) -> List[np.ndarray]:
    """Extract CLS tokens from a model for a given dataloader.

    This function runs inference on a dataloader and extracts the CLS tokens
    from the model's output, along with any available targets and structural information.

    Parameters
    ----------
    model : torch.nn.Module
        PyTorch model to extract tokens from
    dataloader : torch.utils.data.DataLoader
        DataLoader containing the data to process
    partition_name : str
        Name of the partition (train, val, test) for progress bar

    Returns
    -------
    list
        List containing:
        - features : numpy.ndarray
            Normalized CLS tokens
        - targets : numpy.ndarray, optional
            Target labels if available
        - groups : numpy.ndarray, optional
            Structural group information if available
    """
    CLS_tokens_X, CLS_tokens_y, CLS_dataset_ids = [], [], []

    for batch in tqdm(dataloader, desc=f"Processing {partition_name} partition"):
        # Move batch to the same device as the model
        for key in batch.keys():
            if isinstance(batch[key], torch.Tensor):
                batch[key] = batch[key].to(model.device)

        # Get model output for this batch
        CLS_batch = model(batch)

        # Detach the results and move them to CPU for saving
        CLS_tokens_X.append(CLS_batch.detach().cpu())

        if "label" in batch.keys():
            CLS_tokens_y.append(batch["label"].detach().cpu().numpy())

        if "dataset_id" in batch.keys():
            CLS_dataset_ids.append(batch["dataset_id"].detach().cpu().numpy())

    # Concatenate all CLS tokens into a single array, normalize, and return
    features = torch.cat(CLS_tokens_X, axis=0)
    features = nn.functional.normalize(features, dim=1, p=2).cpu().numpy()
    outputs = [features]

    if CLS_tokens_y:
        outputs.append(np.concatenate(CLS_tokens_y, axis=0))

    if CLS_dataset_ids:
        outputs.append(np.concatenate(CLS_dataset_ids, axis=0))

    return outputs


# =============================================================================
# Weight Loading Utilities
# =============================================================================


def _is_square(number: int) -> bool:
    root = int(math.sqrt(number))
    return root * root == number


def resize_positional_embeddings(model_weights, pretrained_weights):
    """Resize ViT positional embeddings when checkpoint and model grids differ."""
    updated_pretrained = pretrained_weights.copy()
    for key, pretrained_value in pretrained_weights.items():
        if not key.endswith("pos_embed") or key not in model_weights:
            continue

        model_value = model_weights[key]
        if pretrained_value.shape == model_value.shape:
            continue
        if pretrained_value.ndim != 3 or model_value.ndim != 3:
            continue
        if pretrained_value.shape[0] != 1 or model_value.shape[0] != 1:
            continue
        if pretrained_value.shape[2] != model_value.shape[2]:
            continue

        old_tokens = pretrained_value.shape[1]
        new_tokens = model_value.shape[1]
        shared_extra_tokens = None
        max_extra_tokens = min(old_tokens, new_tokens, 16)
        for num_extra_tokens in range(1, max_extra_tokens + 1):
            if _is_square(old_tokens - num_extra_tokens) and _is_square(
                new_tokens - num_extra_tokens
            ):
                shared_extra_tokens = num_extra_tokens
                break

        if shared_extra_tokens is None:
            continue

        old_grid = int(math.sqrt(old_tokens - shared_extra_tokens))
        new_grid = int(math.sqrt(new_tokens - shared_extra_tokens))
        extra_tokens = pretrained_value[:, :shared_extra_tokens]
        patch_tokens = pretrained_value[:, shared_extra_tokens:]
        patch_tokens = patch_tokens.reshape(
            1, old_grid, old_grid, pretrained_value.shape[2]
        ).permute(0, 3, 1, 2)
        patch_tokens = F.interpolate(
            patch_tokens,
            size=(new_grid, new_grid),
            mode="bicubic",
            align_corners=False,
        )
        patch_tokens = patch_tokens.permute(0, 2, 3, 1).reshape(
            1, new_grid * new_grid, pretrained_value.shape[2]
        )
        updated_pretrained[key] = torch.cat((extra_tokens, patch_tokens), dim=1)
        print(
            f"Resized '{key}' from shape {pretrained_value.shape} "
            f"to {updated_pretrained[key].shape}"
        )

    return updated_pretrained


def load_pretrained_weights(
    model: nn.Module,
    pretrained_weights: str,
    checkpoint_key: Optional[str] = "state_dict",
    model_name: Optional[str] = None,
    patch_size: Optional[int] = None,
    **kwargs: Any,
) -> None:
    """Load pretrained weights into a model.

    Parameters
    ----------
    model : torch.nn.Module
        Model to load weights into
    pretrained_weights : str
        Path to pretrained weights file
    checkpoint_key : str, optional
        Key to use for loading checkpoint, by default "state_dict"
    model_name : str, optional
        Unused
    patch_size : int, optional
        Unused
    **kwargs : dict
        Additional keyword arguments

    Raises
    ------
    FileNotFoundError
        If pretrained_weights is not a file
    RuntimeError
        If the checkpoint lacks backbone weights of the model
    """
    if os.path.isfile(pretrained_weights):
        state_dict = torch.load(
            pretrained_weights, map_location="cpu", weights_only=False
        )
        if checkpoint_key is not None and checkpoint_key in state_dict:
            print(f"Take key {checkpoint_key} in provided checkpoint dict")
            state_dict = state_dict[checkpoint_key]

        if type(model).__name__ == "DINO":
            # DINO checkpoints (pretrain=True) have keys like: student.backbone.*
            # DINO for inference (pretrain=False) expects: student.*

            new_state_dict = {}
            for k, v in state_dict.items():
                # Extract student backbone weights and remove 'backbone.' prefix
                if k.startswith("student.backbone."):
                    new_key = k.replace("backbone.", "")  # student.*
                    new_state_dict[new_key] = v
                elif not (k.startswith("teacher") or k.startswith("student.head")):
                    new_state_dict[k] = v

            state_dict = new_state_dict
            print(
                f"Transformed DINO checkpoint: {len(state_dict)} weights for inference"
            )

        elif type(model).__name__ == "SupervisedViT":
            # For SSL (DINO) checkpoints, extract only the student backbone weights
            # SSL checkpoint has: student.backbone.*, student.head.*, teacher.backbone.*, teacher.head.*
            # We need to:
            # 1. Keep only student.backbone.* keys
            # 2. Remove the 'student.' prefix so keys become backbone.*
            ssl_backbone_dict = {}
            for k, v in state_dict.items():
                if k.startswith("student.backbone."):
                    new_key = k.replace("student.", "")  # backbone.*
                    ssl_backbone_dict[new_key] = v

            if ssl_backbone_dict:
                state_dict = ssl_backbone_dict
                print(
                    f"Extracted {len(state_dict)} student backbone weights from SSL checkpoint"
                )
            else:
                # Fallback for non-SSL checkpoints - just remove student. prefix
                state_dict = {
                    k.replace("student.", ""): v for k, v in state_dict.items()
                }
                print(
                    f"Loaded {len(state_dict)} weights (no student.backbone.* keys found)"
                )

        state_dict = resize_positional_embeddings(model.state_dict(), state_dict)

        msg = model.load_state_dict(state_dict, strict=False)
        # Heads and decoders may be new, but a backbone weight that the checkpoint lacks
        # would silently stay at its random initialisation.
        backbone_prefix = "student." if type(model).__name__ == "DINO" else "backbone."
        missing_backbone = [
            k for k in msg.missing_keys if k.startswith(backbone_prefix)
        ]
        if missing_backbone:
            raise RuntimeError(
                f"{pretrained_weights} has no weights for {len(missing_backbone)} backbone "
                f"parameters of the {type(model).__name__} (e.g. {missing_backbone[:3]}): "
                "the model configuration does not match the checkpoint."
            )
        print(
            "Pretrained weights found at {} and loaded with msg: {}".format(
                pretrained_weights, msg
            )
        )
    else:
        raise FileNotFoundError(f"Pretrained weights not found: {pretrained_weights}")


# =============================================================================
# Gradient Utilities
# =============================================================================


def clip_gradients(model: nn.Module, clip: float) -> List[float]:
    """Clip the gradient of each parameter tensor to a maximum L2 norm (as in DINO).

    Parameters
    ----------
    model : torch.nn.Module
        Model whose gradients to clip
    clip : float
        Maximum allowed gradient norm per parameter tensor

    Returns
    -------
    list
        Gradient norm of each parameter tensor before clipping
    """
    norms = []
    for name, p in model.named_parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            norms.append(param_norm.item())
            clip_coef = clip / (param_norm + 1e-6)
            if clip_coef < 1:
                p.grad.data.mul_(clip_coef)
    return norms


def cancel_gradients_last_layer(
    epoch: int, model: nn.Module, freeze_last_layer: int
) -> None:
    """Cancel gradients for the last layer of the model.

    Parameters
    ----------
    epoch : int
        Current training epoch
    model : torch.nn.Module
        Model whose last layer gradients to cancel
    freeze_last_layer : int
        Number of epochs to freeze the last layer
    """
    if epoch >= freeze_last_layer:
        return
    for n, p in model.named_parameters():
        if "last_layer" in n:
            p.grad = None


# =============================================================================
# Datamodule Utilities
# =============================================================================


def get_n_batches_per_epoch(datamodule) -> int:
    """Get the number of batches per epoch without creating a new dataloader.

    This avoids spawning num_workers processes just to compute len(dataloader).
    Instead, computes directly from dataset size and batch size.

    Parameters
    ----------
    datamodule : L.LightningDataModule
        The datamodule containing train_dataset and batch_size attributes.

    Returns
    -------
    int
        Number of batches per epoch (ceiling division).
    """
    return math.ceil(len(datamodule.train_dataset) / datamodule.batch_size)


# =============================================================================
# Learning Rate Schedulers
# =============================================================================


def cosine_scheduler_multi_gpu(
    base_value: float,
    final_value: float,
    epochs: int,
    dataset_size: int,
    world_size: int,
    warmup_epochs: int = 0,
    start_warmup_value: float = 0,
) -> torch.Tensor:
    """Create a cosine learning rate scheduler for multi-GPU training.

    Parameters
    ----------
    base_value : float
        Initial learning rate
    final_value : float
        Final learning rate
    epochs : int
        Number of epochs
    dataset_size : int
        Number of batches per epoch over all GPUs (despite the name)
    world_size : int
        Number of GPUs
    warmup_epochs : int, optional
        Number of warmup epochs, by default 0
    start_warmup_value : float, optional
        Learning rate at start of warmup, by default 0

    Returns
    -------
    torch.Tensor
        Tensor containing learning rate values for each step
    """
    warmup_schedule = torch.tensor([])

    # Steps per epoch on one GPU. We round upward, as we want to make sure that we
    # account for all items in the dataset before beginning a new epoch.
    niter_per_epoch = math.ceil(dataset_size / world_size)

    warmup_iters = niter_per_epoch * warmup_epochs
    if warmup_epochs > 0:
        warmup_schedule = torch.linspace(start_warmup_value, base_value, warmup_iters)

    iters = torch.arange(epochs * niter_per_epoch - warmup_iters)

    schedule = final_value + 0.5 * (base_value - final_value) * (
        1 + torch.cos(torch.pi * iters / len(iters))
    )

    schedule = torch.concatenate((warmup_schedule, schedule))
    assert len(schedule) == epochs * niter_per_epoch
    return schedule


def cosine_scheduler_lightning_wrapper(
    optimizer: torch.optim.Optimizer, schedule: torch.Tensor
) -> torch.optim.lr_scheduler.LambdaLR:
    """Cosine schedule with warmup for PyTorch optimizer.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        Optimizer to wrap with the cosine scheduler
    schedule : torch.Tensor
        Tensor containing the learning rate schedule

    Returns
    -------
    torch.optim.lr_scheduler.LambdaLR
        LambdaLR scheduler that adjusts the learning rate according to the provided schedule
    """
    initial_lr = optimizer.defaults["lr"]
    adjusted_schedule = schedule / initial_lr

    def lr_lambda(step: int) -> float:
        # Clamp step to valid range to handle slight variations in iterations per epoch
        return adjusted_schedule[min(step, len(adjusted_schedule) - 1)]

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# =============================================================================
# Initialization Utilities
# =============================================================================


def _no_grad_trunc_normal_(
    tensor: torch.Tensor, mean: float, std: float, a: float, b: float
) -> torch.Tensor:
    """Initialize tensor with truncated normal distribution without gradient tracking.

    This is an internal function used by trunc_normal_. It implements the
    truncated normal initialization method described in:
    https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor to initialize
    mean : float
        Mean of the normal distribution
    std : float
        Standard deviation of the normal distribution
    a : float
        Lower bound
    b : float
        Upper bound

    Returns
    -------
    torch.Tensor
        Initialized tensor
    """

    # Cut & paste from PyTorch official master until it's in a few official releases - RW
    # Method based on https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    def norm_cdf(x: float) -> float:
        # Computes standard normal cumulative distribution function
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn(
            "mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
            "The distribution of values may be incorrect.",
            stacklevel=2,
        )

    with torch.no_grad():
        # Values are generated by using a truncated uniform distribution and
        # then using the inverse CDF for the normal distribution.
        # Get upper and lower cdf values
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)

        # Uniformly fill tensor with values from [l, u], then translate to
        # [2l-1, 2u-1].
        tensor.uniform_(2 * l - 1, 2 * u - 1)

        # Use inverse cdf transform for normal distribution to get truncated
        # standard normal
        tensor.erfinv_()

        # Transform to proper mean, std
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)

        # Clamp to ensure it's in the proper range
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(
    tensor: torch.Tensor,
    mean: float = 0.0,
    std: float = 1.0,
    a: float = -2.0,
    b: float = 2.0,
) -> torch.Tensor:
    """Truncated normal initialization.

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor to initialize
    mean : float, optional
        Mean of the normal distribution, by default 0.0
    std : float, optional
        Standard deviation of the normal distribution, by default 1.0
    a : float, optional
        Lower bound, by default -2.0
    b : float, optional
        Upper bound, by default 2.0

    Returns
    -------
    torch.Tensor
        Initialized tensor
    """
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


# =============================================================================
# Optimization Utilities
# =============================================================================


def get_params_groups(model: nn.Module) -> List[Dict[str, Any]]:
    """Get parameter groups for optimization with different weight decay.

    Parameters
    ----------
    model : torch.nn.Module
        Model to get parameter groups from

    Returns
    -------
    list
        List of parameter groups with different weight decay settings:
        - First group: Regular parameters with default weight decay
        - Second group: Biases and normalization parameters with zero weight decay
    """
    regularized = []
    not_regularized = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # we do not regularize biases nor Norm parameters
        if name.endswith(".bias") or len(param.shape) == 1:
            not_regularized.append(param)
        else:
            regularized.append(param)
    return [
        {"params": regularized},
        {"params": not_regularized, "weight_decay": 0.0, "no_weight_decay": True},
    ]


def set_weight_decay(optimizer: torch.optim.Optimizer, weight_decay: float) -> None:
    """Set the scheduled weight decay on every parameter group that is regularized.

    Groups marked "no_weight_decay" (biases and normalization weights) keep zero.
    """
    for param_group in optimizer.param_groups:
        if not param_group.get("no_weight_decay", False):
            param_group["weight_decay"] = weight_decay
