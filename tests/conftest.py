"""Pytest configuration and fixtures for channel_mixer tests.

Dataset paths can be configured via (in priority order):
1. Command-line options: --chammi-path, --pbmc-path, --bsccm-path
2. Environment variables: CHAMMI_PATH, PBMC_PATH, BSCCM_PATH
3. Hydra config: --paths-config <name> (loads channel_mixer/conf/paths/<name>.yaml)
4. Fallback to --data-path as parent directory

Example usage:
    # Using Hydra paths config (recommended)
    pytest tests/test_datasets.py --paths-config mycluster

    # Or individual paths
    pytest tests/test_datasets.py --chammi-path /path/to/CHAMMI --bsccm-path /path/to/BSCCM
"""

import os
import pytest
from pathlib import Path


def _load_paths_config(config_name: str) -> dict:
    """Load paths from Hydra config file.

    Parameters
    ----------
    config_name : str
        Config name relative to conf/paths/ (e.g., 'example')

    Returns
    -------
    dict
        Dictionary with base_data_path and dataset_data_paths
    """
    from omegaconf import OmegaConf

    conf_dir = Path(__file__).parent.parent / "channel_mixer" / "conf" / "paths"
    config_path = conf_dir / f"{config_name}.yaml"

    if not config_path.exists():
        raise FileNotFoundError(f"Paths config not found: {config_path}")

    cfg = OmegaConf.load(config_path)
    # Resolve interpolations
    OmegaConf.resolve(cfg)

    return {
        "base_data_path": cfg.get("base_data_path"),
        "dataset_data_paths": dict(cfg.get("dataset_data_paths", {})),
    }


def pytest_addoption(parser):
    """Add custom command-line options for pytest."""
    parser.addoption(
        "--paths-config",
        action="store",
        default=os.environ.get("PATHS_CONFIG", None),
        help="Hydra paths config name under conf/paths (e.g., 'example')",
    )
    parser.addoption(
        "--data-path",
        action="store",
        default=os.environ.get("CHANNEL_MIXER_DATA_PATH", None),
        help="Master path containing all downstream datasets (fallback)",
    )
    parser.addoption(
        "--chammi-path",
        action="store",
        default=os.environ.get("CHAMMI_PATH", None),
        help="Path to CHAMMI dataset (parent of HPA, Allen, CP)",
    )
    parser.addoption(
        "--pbmc-path",
        action="store",
        default=os.environ.get("PBMC_PATH", None),
        help="Path to PBMC dataset (parent of Training, Test)",
    )
    parser.addoption(
        "--bsccm-path",
        action="store",
        default=os.environ.get("BSCCM_PATH", None),
        help="Path to BSCCM dataset",
    )


@pytest.fixture(scope="session")
def paths_config(request):
    """Load paths from Hydra config if specified."""
    config_name = request.config.getoption("--paths-config")
    if config_name:
        return _load_paths_config(config_name)
    return None


@pytest.fixture(scope="session")
def data_path(request, paths_config):
    """Fixture providing the master data path (fallback)."""
    explicit = request.config.getoption("--data-path")
    if explicit:
        return explicit
    if paths_config and paths_config.get("base_data_path"):
        return paths_config["base_data_path"]
    return "/path/to/data"  # placeholder: the dataset tests skip missing data


def _get_dataset_path(
    request, paths_config, data_path, dataset_key, cli_option, default_subdir
):
    """Helper to resolve dataset path from multiple sources."""
    # 1. CLI option takes priority
    explicit = request.config.getoption(cli_option)
    if explicit:
        return explicit

    # 2. Check paths config dataset_data_paths
    if paths_config:
        dataset_paths = paths_config.get("dataset_data_paths", {})
        if dataset_key in dataset_paths:
            return dataset_paths[dataset_key]

    # 3. Fall back to base_data_path + default subdir
    return os.path.join(data_path, default_subdir)


@pytest.fixture(scope="session")
def chammi_path(request, paths_config, data_path):
    """Path to CHAMMI dataset."""
    return _get_dataset_path(
        request, paths_config, data_path, "chammi", "--chammi-path", "CHAMMI"
    )


@pytest.fixture(scope="session")
def pbmc_path(request, paths_config, data_path):
    """Path to PBMC dataset."""
    return _get_dataset_path(
        request, paths_config, data_path, "pbmc", "--pbmc-path", "PBMC"
    )


@pytest.fixture(scope="session")
def bsccm_path(request, paths_config, data_path):
    """Path to BSCCM dataset."""
    return _get_dataset_path(
        request, paths_config, data_path, "bsccm", "--bsccm-path", "BSCCM"
    )
