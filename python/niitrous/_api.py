"""Public DICOM conversion API: scan, read, convert, and normalize_name."""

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

#: A file path, directory path, or iterable of paths.
Source = Union[str, "os.PathLike[str]", Iterable[Union[str, "os.PathLike[str]"]]]

#: Callback invoked as ``progress(done, total)`` as each series finishes.
Progress = Callable[[int, int], None]


def _sources(src: Source) -> list[str]:
    items = [src] if isinstance(src, (str, os.PathLike)) else list(src)
    if not items:
        raise ValueError("no input paths provided")
    paths = [os.fspath(item) for item in items]
    for path in paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"no such file or directory: {path}")
    return paths


def _progress_bar(done: int, total: int) -> None:
    end = "\n" if done == total else ""
    print(f"\rconverted {done}/{total} series", end=end, file=sys.stderr, flush=True)


def normalize_name(text: str, *, legacy: bool = False) -> str:
    """Sanitize text for use in a filename (e.g., ``"Body Ax 1.0"`` -> ``"body_ax_1.0"``).

    Matches dicom2nifti's series-description normalization (lowercasing, stripping
    accents, replacing whitespace with underscores, and removing punctuation) while
    preserving periods. Pass ``legacy=True`` to strip periods as well for exact
    dicom2nifti compatibility (``"body_ax_10"``).
    """
    return _core.normalize_name(text, legacy=legacy)


def scan(src: Source, *, settings: Settings | None = None, **options: Any) -> list[Series]:
    """Discover DICOM series in ``src`` without converting pixel data.

    Reads only DICOM headers, so it stays fast even on large studies. Each returned
    :class:`Series` can be converted individually with ``series.read()`` or
    ``series.convert(out)``.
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
    """Convert a single DICOM series into an in-memory :class:`Volume` without writing to disk.

    If ``src`` contains multiple series, select one via ``series`` (either a
    :class:`Series` returned by :func:`scan` or a ``SeriesInstanceUID`` string).

    Keyword ``options`` override settings for this call (for example,
    ``orientation="RAS"`` or ``strict=False``). See :class:`Settings` for all options.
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
    """Convert all DICOM series in ``src`` to NIfTI files in ``out``.

    When ``src`` contains a single series, ``out`` may also be a direct output file
    path (e.g., ``scan.nii`` or ``scan.nii.gz``). In that case, ``out`` overrides
    ``naming``, its extension determines the compression format, and any companion
    sidecar or ``.bval``/``.bvec`` files are written alongside it with the same stem.

    Returns a :class:`Report` containing one :class:`SeriesResult` per series. By
    default, failed series are recorded in the report while remaining series continue
    converting. Call ``report.raise_for_errors()`` or pass ``on_error="raise"`` to
    fail immediately instead. When ``src`` holds only one series, a failure raises
    unless ``on_error="skip"`` is passed explicitly.

    A ``.json`` sidecar containing DICOM metadata is written alongside each NIfTI file
    unless ``sidecar=False``. Diffusion series also produce ``.bval`` and ``.bvec``
    files.

    ``naming`` sets the output filename template (default:
    ``"{series_number}_{series_description_normalized}"``). ``sidecar_naming`` and
    ``reference_naming`` optionally give the ``.json`` sidecar and reference ``.dcm``
    their own template; by default they share the NIfTI file's stem.

    Pass ``progress=True`` to print a progress counter to stderr, or pass a callback
    ``progress(done, total)`` invoked from a worker thread as each series finishes.

    Keyword ``options`` override settings for this call (for example,
    ``orientation="RAS"``, ``strict=False``, or ``threads=4``). See :class:`Settings`
    for all available options.
    """
    if naming is not None:
        options["output_naming"] = naming
    resolved = _settings.resolve(settings, options)
    callback = _progress_bar if progress is True else (progress or None)
    raw = _core.convert(_sources(src), os.fspath(Path(out)), resolved, callback)
    report = Report([SeriesResult._from_core(entry) for entry in raw])
    # Skipping only helps the other series; with just one, a failure would go unnoticed.
    if len(report) == 1 and "on_error" not in options:
        report.raise_for_errors()
    return report
