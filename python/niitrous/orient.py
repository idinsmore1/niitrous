"""Voxel axis orientation utilities, compatible with ``nibabel.orientations``.

An orientation is a ``(3, 2)`` integer array with one row per voxel axis:
``[world_axis, direction]``, where ``world_axis`` is 0 (left-right),
1 (posterior-anterior), or 2 (inferior-superior), and ``direction`` is ``1`` or ``-1``.
Axis codes represent those directions as letters—for example, ``("R", "A", "S")`` for
axes pointing right, anterior, and superior.

For full :class:`~niitrous.Image` objects, use ``Image.reorient()`` or
``Image.as_closest_canonical()`` to reorient both the data and affine together.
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
    """Return the orientation array for an affine's voxel axes."""
    return np.array(_core.io_orientation(affine), dtype=np.intp)


def axcodes(affine: Any) -> tuple[str, str, str]:
    """Return the 3-letter axis orientation codes (e.g., ``("R", "A", "S")``) for an affine."""
    return _core.ornt2axcodes(_core.io_orientation(affine))


aff2axcodes = axcodes


def ornt2axcodes(ornt: Any) -> tuple[str, str, str]:
    """Convert an orientation array to 3-letter axis codes."""
    return _core.ornt2axcodes(ornt)


def axcodes2ornt(axcodes: str | Iterable[str]) -> np.ndarray:
    """Convert axis codes (e.g., ``"LPS"`` or ``("L", "P", "S")``) to an orientation array."""
    return np.array(_core.axcodes2ornt(axcodes), dtype=np.intp)


def ornt_transform(start: Any, end: Any) -> np.ndarray:
    """Compute the orientation transform that maps ``start`` to ``end``."""
    return np.array(_core.ornt_transform(start, end), dtype=np.intp)


def apply_orientation(array: Any, ornt: Any) -> np.ndarray:
    """Flip and permute the first three axes of ``array`` according to ``ornt``."""
    return _core.apply_orientation(array, ornt)


def inv_ornt_aff(ornt: Any, shape: Sequence[int]) -> np.ndarray:
    """Return the voxel-to-voxel affine mapping a reoriented array back to the original array.

    ``shape`` is the original array's shape. The reoriented image's affine is
    ``affine @ inv_ornt_aff(ornt, shape)``.
    """
    return _core.inv_ornt_aff(ornt, list(shape))
