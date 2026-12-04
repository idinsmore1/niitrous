"""Reading and writing images: the functions around the classes in ``_core``."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ._core import Image

__all__ = ["save"]


def save(image: Image, path: str | os.PathLike[str], **options: Any) -> Path:
    """Write ``image`` to ``path`` and return the path. Same as ``image.save(path)``."""
    return Path(image.save(os.fspath(path), **options))
