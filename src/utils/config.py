"""Configuration utilities for Hydra."""

from pathlib import Path
from typing import Any, Dict

from omegaconf import DictConfig, OmegaConf


def save_config(cfg: DictConfig, output_dir: Path) -> None:
    """
    Save the configuration to a YAML file.

    Args:
        cfg: Hydra configuration
        output_dir: Directory to save the configuration
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config.yaml"
    OmegaConf.save(cfg, config_path)


def config_to_dict(cfg: DictConfig) -> Dict[str, Any]:
    """
    Convert Hydra configuration to a regular dictionary.

    Args:
        cfg: Hydra configuration

    Returns:
        Dictionary representation of the configuration
    """
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore
