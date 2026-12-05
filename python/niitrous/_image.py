"""Python wrappers for image I/O helpers backed by ``_core``."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ._core import Image

__all__ = ["save"]


def save(image: Image, path: str | os.PathLike[str], *, dtype: Any = None, **options: Any) -> Path:
    """Save ``image`` to ``path`` and return the written :class:`~pathlib.Path`.

    Equivalent to ``image.save(path, dtype=dtype, **options)``. If ``dtype`` is
    specified, voxel data is cast to that data type and rescaled with slope/intercept
    headers if values do not fit without loss. ``dtype="auto"`` stores the voxels in
    the smallest integer type that holds every value exactly (e.g. whole-number
    ``float64`` labels as ``uint8``), and keeps the stored type when none is smaller.
    ``threads=n`` limits the threads used to compress and write.
    """
    return Path(image.save(os.fspath(path), dtype=dtype, **options))
