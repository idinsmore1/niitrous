"""The settings file, ``~/.config/niitrous/settings.json``.

The file holds your defaults. It is plain JSON and may list only the settings you want
to change::

    {
      "orientation": "RAS",
      "validate_orthogonal": false
    }

Location, first match wins: ``$NIITROUS_CONFIG``, ``$XDG_CONFIG_HOME/niitrous/settings.json``,
``~/.config/niitrous/settings.json``.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

from . import _core
from ._core import Settings

__all__ = ["path", "load", "save", "init"]


def path() -> Path:
    """Where the settings file is (whether or not it exists yet)."""
    return Path(_core.config_path())


def load(file: str | os.PathLike[str] | None = None) -> Settings:
    """Read the settings file. A missing file gives the defaults.

    Settings in the file that niitrous does not know are skipped with a warning.
    """
    settings, used_path, _exists, unknown = _core.load_settings(
        os.fspath(file) if file is not None else None
    )
    for key in unknown:
        warnings.warn(f"{used_path}: ignoring unknown setting {key!r}", stacklevel=2)
    return settings


def save(settings: Settings, file: str | os.PathLike[str] | None = None) -> Path:
    """Write ``settings`` to the settings file, replacing it. Returns the path."""
    return Path(_core.save_settings(settings, os.fspath(file) if file is not None else None))


def init(*, force: bool = False) -> Path:
    """Create the settings file with every setting at its default, ready to edit."""
    target = path()
    if target.exists() and not force:
        raise FileExistsError(f"{target} already exists; pass force=True to overwrite it")
    return save(Settings(), target)
