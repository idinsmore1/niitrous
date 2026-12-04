"""Reading and writing images: the functions around the classes in ``_core``."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ._core import Image

__all__ = ["save"]


def save(image: Image, path: str | os.PathLike[str], *, dtype: Any = None, **options: Any) -> Path:
    """Write ``image`` to ``path`` and return the path. Same as ``image.save(path)``.

    ``dtype`` stores the voxels as another element type, scaled if they do not fit.
    ``threads=n`` limits the threads compressing and writing.
    """
    return Path(image.save(os.fspath(path), dtype=dtype, **options))
