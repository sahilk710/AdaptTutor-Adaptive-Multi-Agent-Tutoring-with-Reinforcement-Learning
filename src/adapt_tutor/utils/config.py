"""
Configuration manager: loads settings from YAML files.

This keeps all our magic numbers in one place (the config file)
instead of scattered throughout the code. Makes experiments reproducible
and lets us easily try different settings.
"""

from __future__ import annotations

import yaml
from pathlib import Path
from typing import Any


_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent.parent.parent / "config" / "default_config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load configuration from a YAML file."""
    config_path = Path(path) if path else _DEFAULT_CONFIG_PATH

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    return config


def get_nested(config: dict, key_path: str, default: Any = None) -> Any:
    """
    Get a nested config value using dot notation.

    Example: get_nested(config, "ppo.learning_rate") returns config["ppo"]["learning_rate"]
    """
    keys = key_path.split(".")
    current = config
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return default
    return current