"""Configuration: a packaged base config layered with a named overlay, deep-merged.

`load_config()` returns the merged mapping as a `Config` (a dict subclass) carrying the
resolved config name on `.name`. Provider details come only from config/env — no secrets
and no network access live here (ADR-0001).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from copy import deepcopy
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml

SECRETS_FILE = "secrets.yaml"


class Config(dict):
    """Resolved, layered configuration: dict access plus the name it was loaded under."""

    def __init__(self, data: Mapping[str, Any], *, name: str) -> None:
        super().__init__(data)
        self.name = name


def deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Merge `overlay` over `base`: nested dicts merge recursively, lists and scalars replace."""
    merged = deepcopy(dict(base))
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def resolve_api_key(
    block: Mapping[str, Any], *, env: Mapping[str, str] | None = None
) -> str | None:
    """Return the API key a config block resolves to: the literal `api_key` wins,
    else the env var named by `api_key_env`. Local secrets stay out of pipeline code
    (ADR-0001): callers never touch this key value directly, only hand it back to
    provider adapters built from config.
    """
    if block.get("api_key"):
        return str(block["api_key"])
    env_name = block.get("api_key_env")
    if not env_name:
        return None
    environment = os.environ if env is None else env
    value = environment.get(str(env_name))
    return value or None


def load_config(name: str = "default", *, config_dir: Path | None = None) -> Config:
    """Load the base config layered with `configs/<name>.yaml` when that overlay file exists.

    No overlay file found is not an error: the base config alone satisfies a config name
    until its overlay is authored. A local `configs/secrets.yaml` (git-ignored, never
    committed) layers last so individual machines can carry raw `api_key` values that
    take precedence over the `api_key_env` indirection.
    """
    base = yaml.safe_load((files("rag_core") / "base.yaml").read_text(encoding="utf-8")) or {}
    overlay_dir = Path(config_dir) if config_dir is not None else Path("configs")
    overlay_file = overlay_dir / f"{name}.yaml"
    data: dict[str, Any] = dict(base)
    if overlay_file.is_file():
        overlay = yaml.safe_load(overlay_file.read_text(encoding="utf-8")) or {}
        data = deep_merge(data, overlay)
    secrets_file = overlay_dir / SECRETS_FILE
    if secrets_file.is_file():
        secrets = yaml.safe_load(secrets_file.read_text(encoding="utf-8")) or {}
        data = deep_merge(data, secrets)
    return Config(data, name=name)
