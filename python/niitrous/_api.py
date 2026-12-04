"""The three public functions: scan, read, convert."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Union

from . import _core
from . import settings as _settings
from ._core import Settings
from ._types import Report, Series, SeriesResult, Volume

__all__ = ["scan", "read", "convert", "normalize_name"]

#: A directory, a file, or several of either.
Source = Union[str, "os.PathLike[str]", Iterable[Union[str, "os.PathLike[str]"]]]

#: Called as ``progress(done, total)`` each time a series finishes.
Progress = Callable[[int, int], None]


def _sources(src: Source) -> list[str]:
    items = [src] if isinstance(src, (str, os.PathLike)) else list(src)
    if not items:
        raise ValueError("no input given")
    paths = [os.fspath(item) for item in items]
    for path in paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"no such file or directory: {path}")
    return paths


def _progress_bar(done: int, total: int) -> None:
    end = "\n" if done == total else ""
    print(f"\rconverted {done}/{total} series", end=end, file=sys.stderr, flush=True)


def normalize_name(text: str, *, legacy: bool = False) -> str:
    """Make text safe for a file name: ``"Body Ax 1.0"`` becomes ``"body_ax_1.0"``.

    Does what dicom2nifti did to series descriptions (spaces to underscores, accents
    stripped, lower case, punctuation dropped) but keeps periods. ``legacy=True`` drops
    them too, giving dicom2nifti's exact output (``"body_ax_10"``).
    """
    return _core.normalize_name(text, legacy=legacy)


def scan(src: Source, *, settings: Settings | None = None, **options: Any) -> list[Series]:
    """List the DICOM series in ``src`` without converting anything.

    Fast: only headers are read. Each :class:`Series` can then be converted on its own
    with ``series.read()`` or ``series.convert(out)``.
    """
    resolved = _settings.resolve(settings, options)
    return [Series._from_core(raw) for raw in _core.scan(_sources(src), resolved)]


def read(
    src: Source,
    *,
    series: Series | str | None = None,
    settings: Settings | None = None,
    **options: Any,
) -> Volume:
    """Convert one series to an in-memory :class:`Volume`. Nothing is written.

    If ``src`` holds more than one series, pick one with ``series`` (a :class:`Series`
    from :func:`scan`, or a SeriesInstanceUID).

    ``options`` override settings for this call, for example ``orientation="RAS"`` or
    ``strict=False``. See :class:`Settings` for the full list.
    """
    resolved = _settings.resolve(settings, options)
    uid = series.uid if isinstance(series, Series) else series
    return Volume._from_core(_core.read(_sources(src), uid, resolved))


def convert(
    src: Source,
    out: str | os.PathLike[str],
    *,
    naming: str | None = None,
    progress: Progress | bool | None = None,
    settings: Settings | None = None,
    **options: Any,
) -> Report:
    """Convert every series in ``src`` to NIfTI files in the directory ``out``.

    ``out`` can also be the path of one ``.nii`` or ``.nii.gz`` file, when ``src`` holds
    a single series. That name is used as given: it replaces ``naming``, its extension
    decides the compression, and the sidecar and ``.bval`` / ``.bvec`` files go next to
    it under the same name.

    Returns a :class:`Report` with one result per series. By default a series that
    fails is recorded there and the rest still convert; call
    ``report.raise_for_errors()`` or pass ``on_error="raise"`` to stop on failure.

    Next to each ``.nii.gz`` a ``.json`` sidecar holds all DICOM headers
    (``sidecar=False`` to skip it), and diffusion series get ``.bval`` / ``.bvec`` files.

    ``naming`` is the file name template; the default is
    ``"{series_number}_{series_description_normalized}"``.

    ``progress`` is ``True`` for a counter on stderr, or a function called as
    ``progress(done, total)`` each time a series finishes (from a worker thread).

    ``options`` override settings for this call, for example ``orientation="RAS"``,
    ``strict=False`` or ``threads=4``. See :class:`Settings` for the full list.
    """
    if naming is not None:
        options["output_naming"] = naming
    resolved = _settings.resolve(settings, options)
    callback = _progress_bar if progress is True else (progress or None)
    raw = _core.convert(_sources(src), os.fspath(Path(out)), resolved, callback)
    return Report([SeriesResult._from_core(entry) for entry in raw])
