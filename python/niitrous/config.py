"""Configuration file management (``~/.config/niitrous/settings.json``).

The settings file stores default options as plain JSON and only needs to include the
fields you want to override::

    {
      "orientation": "RAS",
      "validate_orthogonal": false
    }

Search order (first match wins): ``$NIITROUS_CONFIG``,
``$XDG_CONFIG_HOME/niitrous/settings.json``, and ``~/.config/niitrous/settings.json``.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

from . import _core
from ._core import Settings

__all__ = ["path", "load", "save", "init"]


def path() -> Path:
    """Return the resolved path to the settings file (even if it does not exist yet)."""
    return Path(_core.config_path())


def load(file: str | os.PathLike[str] | None = None) -> Settings:
    """Load settings from the configuration file, falling back to built-in defaults if it does not exist.

    Unknown keys in the file are ignored with a warning.
    """
    settings, used_path, _exists, unknown = _core.load_settings(
        os.fspath(file) if file is not None else None
    )
    for key in unknown:
        warnings.warn(f"{used_path}: ignoring unknown setting {key!r}", stacklevel=2)
    return settings


def save(settings: Settings, file: str | os.PathLike[str] | None = None) -> Path:
    """Write ``settings`` to the configuration file (overwriting any existing file) and return its path."""
    return Path(_core.save_settings(settings, os.fspath(file) if file is not None else None))


def init(*, force: bool = False) -> Path:
    """Write a default settings file to disk if one does not already exist."""
    target = path()
    if target.exists() and not force:
        raise FileExistsError(f"{target} already exists (pass force=True to overwrite)")
    return save(Settings(), target)
