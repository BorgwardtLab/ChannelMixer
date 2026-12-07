"""
Hydra configuration utilities for channel_mixer.

This module provides utilities for loading and working with Hydra configurations.
"""

from typing import Optional
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf
from types import SimpleNamespace
import os


def flatten_config(cfg: DictConfig, extraction: bool = False) -> SimpleNamespace:
    """
    Flatten a hierarchical Hydra config into a single namespace.

    This merges the model, data, training and paths sections into the flat
    namespace that the scripts, models and datamodules read their settings from.

    Parameters
    ----------
    cfg : DictConfig
        The full Hydra config with model, data, training, paths sections.
    extraction : bool, optional
        Also merge the extraction section, by default False. Only the extraction
        script wants it: its keys (checkpoint_path, include_labels) would otherwise
        replace the training and data settings of the same name.

    Returns
    -------
    SimpleNamespace
        A flattened config namespace.
    """
    flat = {}

    # Merge all config sections.
    # Note: nested dicts (e.g., tokenizer_kwargs) are preserved as dicts within
    # the flat namespace — only the top-level hierarchy is flattened.
    # When keys collide across sections (e.g., training.checkpoint_path and
    # paths.checkpoint_path), the later section wins, except that a later section's
    # None does not overwrite an earlier section's non-None value.
    # A missing mandatory value (???) is left out of the namespace, so it neither
    # overwrites an earlier section's value nor passes for a set value: the scripts
    # raise for the ones they need.
    sections = ["model", "data", "training", "paths"]
    if extraction:
        sections.append("extraction")
    for section in sections:
        if section in cfg:
            section_dict = OmegaConf.to_container(cfg[section], resolve=True)
            if isinstance(section_dict, dict):
                for k, v in section_dict.items():
                    if OmegaConf.is_missing(cfg[section], k):
                        continue
                    if k not in flat or v is not None:
                        flat[k] = v

    # Also merge top-level keys (CLI +key=value overrides)
    # These take precedence over section values
    reserved_keys = {
        "model",
        "data",
        "training",
        "paths",
        "extraction",
        "hydra",
        "defaults",
    }
    top_level = OmegaConf.to_container(cfg, resolve=True)
    if isinstance(top_level, dict):
        for key, value in top_level.items():
            if (
                key not in reserved_keys
                and not isinstance(value, dict)
                and not OmegaConf.is_missing(cfg, key)
            ):
                flat[key] = value

    # The per-GPU batch size is read under the name batch_size_per_gpu
    if "batch_size" in flat:
        flat["batch_size_per_gpu"] = flat["batch_size"]

    return SimpleNamespace(**flat)


def get_config_path() -> str:
    """Get the path to the conf/ directory."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "conf")


def load_paths(name: Optional[str] = None) -> DictConfig:
    """The paths config conf/paths/<name>, by default the one named by $REPRO_PATHS."""
    name = name or os.environ.get("REPRO_PATHS")
    if not name:
        raise ValueError(
            "Set REPRO_PATHS to your paths config (copy channel_mixer/conf/paths/example.yaml)"
        )
    with initialize_config_dir(config_dir=get_config_path(), version_base=None):
        return compose("config", overrides=[f"paths={name}"]).paths
