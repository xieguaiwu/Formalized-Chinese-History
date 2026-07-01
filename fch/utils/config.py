"""Configuration loader — reads YAML config with environment overrides."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override into base dict."""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            base[key] = _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


class Config:
    """Singleton configuration object loaded from YAML."""

    _instance: Config | None = None
    _data: dict[str, Any]

    def __init__(self, config_path: str | Path | None = None) -> None:
        if config_path is None:
            config_path = Path("configs/default.yaml")
        else:
            config_path = Path(config_path)

        with open(config_path, encoding="utf-8") as f:
            self._data = yaml.safe_load(f)

        # Merge local overrides if present
        local_path = Path("configs/local.yaml")
        if local_path.exists():
            with open(local_path, encoding="utf-8") as f:
                local = yaml.safe_load(f)
            self._data = _deep_merge(self._data, local)

        # Environment variable overrides take highest priority
        self._apply_env_overrides()

    def _apply_env_overrides(self) -> None:
        """Apply environment variable overrides (FCH_* vars)."""
        for key, value in os.environ.items():
            if not key.startswith("FCH_"):
                continue
            parts = key[4:].lower().split("__")
            if len(parts) < 2:
                continue
            # Navigate nested dict
            d = self._data
            for part in parts[:-1]:
                if part not in d:
                    d[part] = {}
                d = d[part]
            # Cast value
            v: Any = value
            if value.lower() in ("true", "false"):
                v = value.lower() == "true"
            elif value.isdigit():
                v = int(value)
            elif value.replace(".", "").isdigit():
                v = float(value)
            d[parts[-1]] = v

    def get(self, *path: str, default: Any = None) -> Any:
        """Get a nested config value, e.g. config.get('nlp', 'model_name')."""
        d = self._data
        for key in path:
            if not isinstance(d, dict) or key not in d:
                return default
            d = d[key]
        return d

    @property
    def data(self) -> dict[str, Any]:
        return self._data


# Module-level singleton
config = Config()
