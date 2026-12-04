"""Which way voxel axes point, and turning arrays to point another way.

The functions of nibabel's ``orientations`` module, under the same names. An
orientation is a 3x2 integer array, one row per voxel axis: the world axis it runs
along (0 left-right, 1 posterior-anterior, 2 inferior-superior) and its direction
along it (1 or -1). Axis codes are the letters for those directions: ``("R", "A",
"S")`` for an array whose axes point right, forwards and up.

For whole images, ``Image.reorient`` and ``Image.as_closest_canonical`` do the lot.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from . import _core

__all__ = [
    "aff2axcodes",
    "apply_orientation",
    "axcodes",
    "axcodes2ornt",
    "inv_ornt_aff",
    "io_orientation",
    "ornt2axcodes",
    "ornt_transform",
]


def io_orientation(affine: Any) -> np.ndarray:
    """The orientation of an affine's voxel axes."""
    return np.array(_core.io_orientation(affine), dtype=np.intp)


def axcodes(affine: Any) -> tuple[str, str, str]:
    """Letters for the directions an affine's voxel axes point in."""
    return _core.ornt2axcodes(_core.io_orientation(affine))


aff2axcodes = axcodes


def ornt2axcodes(ornt: Any) -> tuple[str, str, str]:
    """Letters for an orientation."""
    return _core.ornt2axcodes(ornt)


def axcodes2ornt(axcodes: str | Iterable[str]) -> np.ndarray:
    """The orientation that letters such as ``"LPS"`` name."""
    return np.array(_core.axcodes2ornt(axcodes), dtype=np.intp)


def ornt_transform(start: Any, end: Any) -> np.ndarray:
    """The orientation that takes an array from ``start`` to ``end``."""
    return np.array(_core.ornt_transform(start, end), dtype=np.intp)


def apply_orientation(array: Any, ornt: Any) -> np.ndarray:
    """Flip and reorder the first three axes of ``array`` as ``ornt`` says."""
    return _core.apply_orientation(array, ornt)


def inv_ornt_aff(ornt: Any, shape: Sequence[int]) -> np.ndarray:
    """The affine from voxels of a reoriented array back to voxels of the original.

    ``shape`` is the original's. A reoriented image has the affine
    ``affine @ inv_ornt_aff(ornt, shape)``.
    """
    return _core.inv_ornt_aff(ornt, list(shape))
