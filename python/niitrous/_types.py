"""Data classes returned by the public niitrous API."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

import numpy as np

from .exceptions import NiitrousError

if TYPE_CHECKING:
    import nibabel

    from ._core import Image

__all__ = ["Series", "Volume", "SeriesResult", "Report"]

_NIFTI_DTYPES = {
    "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
    "float32", "float64", "complex64", "complex128",
}  # fmt: skip
_EXTENSIONS = {"gzip": ".nii.gz", "zstd": ".nii.zst", "none": ".nii"}

#: Structured NumPy dtype for RGBA color voxels, matching nibabel's NIfTI RGBA layout.
RGBA = np.dtype([("R", "u1"), ("G", "u1"), ("B", "u1"), ("A", "u1")])


@dataclass(frozen=True)
class Series:
    """Metadata for a single DICOM series discovered by :func:`niitrous.scan` (headers only, no pixel data loaded)."""

    uid: str
    number: int | None
    description: str | None
    #: Filename-safe series description with periods preserved (e.g., ``"body_ax_1.0"``).
    description_normalized: str
    protocol_name: str | None
    sequence_name: str | None
    modality: str | None
    #: Detected scanner vendor: ``"siemens"``, ``"ge"``, ``"philips"``, ``"hitachi"``, or ``"generic"``.
    vendor: str
    #: Expected voxel array shape inferred from the DICOM headers.
    shape: tuple[int, ...]
    files: tuple[Path, ...] = field(repr=False)

    @property
    def n_files(self) -> int:
        return len(self.files)

    def read(self, **options: Any) -> Volume:
        """Convert this series to an in-memory :class:`Volume`. Accepts the same keyword options as :func:`niitrous.read`."""
        from ._api import read

        return read(self.files, series=self.uid, **options)

    def convert(self, out: str | os.PathLike[str], **options: Any) -> SeriesResult:
        """Convert this series to NIfTI at ``out``. Accepts the same keyword options as :func:`niitrous.convert`."""
        from ._api import convert

        return convert(self.files, out, **options)[0]

    @classmethod
    def _from_core(cls, raw: dict[str, Any]) -> Series:
        return cls(
            uid=raw["uid"],
            number=raw["number"],
            description=raw["description"],
            description_normalized=raw["description_normalized"],
            protocol_name=raw["protocol_name"],
            sequence_name=raw["sequence_name"],
            modality=raw["modality"],
            vendor=raw["vendor"],
            shape=tuple(raw["shape"]),
            files=tuple(Path(f) for f in raw["files"]),
        )


@dataclass(frozen=True, eq=False, repr=False)
class Volume:
    """A converted series in memory."""

    #: Voxel array with shape ``(x, y, z)`` or ``(x, y, z, t)``. Color images use a
    #: structured dtype with fields ``R``, ``G``, ``B``, and ``A``.
    data: np.ndarray
    #: 4x4 voxel-to-world transform.
    affine: np.ndarray
    #: Diffusion b-values (one per volume), or ``None`` for non-diffusion series.
    bvals: np.ndarray | None = None
    #: Diffusion gradient directions with shape ``(n, 3)`` in acquired image coordinates.
    #: Matches dicom2nifti by remaining unchanged when the volume is reoriented.
    bvecs: np.ndarray | None = None
    #: Sidecar metadata dictionary containing DICOM header elements and conversion details.
    meta: dict[str, Any] = field(default_factory=dict, repr=False)
    #: Repetition time (TR) and echo time (TE) in milliseconds, preserved for the NIfTI header.
    tr_te: tuple[float, float] | None = field(default=None, repr=False)
    #: The DICOM RescaleSlope and RescaleIntercept shared by every slice, or ``None``.
    #: With ``integer_scaling``, :meth:`save` uses them to write fractional ``data`` as
    #: the stored integers with ``scl_slope`` / ``scl_inter``.
    rescale: tuple[float, float] | None = field(default=None, repr=False)
    #: Header-only reference DICOM bytes, populated when ``reference_dicom=True``.
    reference_dicom: bytes | None = field(default=None, repr=False)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.data.shape)

    def __repr__(self) -> str:
        diffusion = "" if self.bvals is None else f", bvals={len(self.bvals)}"
        return f"Volume(shape={self.shape}, dtype={self.data.dtype.name}{diffusion})"

    def save(self, path: str | os.PathLike[str], **options: Any) -> Path:
        """Save this volume to ``path`` and return the written :class:`~pathlib.Path`.

        Compression is inferred from the filename extension (``.nii`` for uncompressed,
        ``.nii.gz`` for gzip, or ``.nii.zst`` for Zstandard). If ``path`` has no NIfTI
        extension, the extension for the active ``compression`` setting is appended. When
        ``sidecar`` is enabled, ``meta`` is written alongside the image as a ``.json``
        file. Diffusion volumes also write ``.bval`` and ``.bvec`` files.

        Keyword ``options`` override settings for this call (e.g., ``gzip_level``,
        ``sidecar``).
        """
        from . import _core
        from . import settings as _settings

        resolved = _settings.resolve(None, options)
        path = Path(path)
        if not path.name.endswith(tuple(_EXTENSIONS.values())):
            path = path.with_name(path.name + _EXTENSIONS[resolved.compression])
        compression = next(c for c, ext in _EXTENSIONS.items() if path.name.endswith(ext))

        data = np.asarray(self.data)
        if data.dtype == RGBA:
            dtype = "rgba"
        elif data.dtype.name in _NIFTI_DTYPES:
            dtype = data.dtype.name
            data = data.astype(data.dtype.newbyteorder("="), copy=False)
        else:
            raise TypeError(f"unsupported NIfTI data type: {data.dtype}")
        affine = np.asarray(self.affine, dtype=np.float64)
        if affine.shape != (4, 4):
            raise ValueError(f"affine must be 4x4, not {affine.shape}")
        _core.write_nifti(
            os.fspath(path),
            data.tobytes(order="F"),
            dtype,
            list(data.shape),
            affine.tolist(),
            self.tr_te,
            compression,
            resolved,
            self.rescale,
        )
        stem = path.name.removesuffix(_EXTENSIONS[compression])
        if resolved.sidecar and self.meta:
            with open(path.with_name(stem + ".json"), "w", encoding="utf-8") as f:
                json.dump(self.meta, f, indent=2, ensure_ascii=False)
        if self.reference_dicom is not None and options.get("reference_dicom", True):
            path.with_name(stem + ".dcm").write_bytes(self.reference_dicom)
        if self.bvals is not None and self.bvecs is not None:
            _core.write_diffusion(
                os.fspath(path.with_name(stem + ".bval")),
                os.fspath(path.with_name(stem + ".bvec")),
                np.asarray(self.bvals, dtype=np.float64).tolist(),
                np.asarray(self.bvecs, dtype=np.float64).reshape(-1, 3).tolist(),
            )
        return path

    @classmethod
    def _from_core(cls, raw: dict[str, Any]) -> Volume:
        data = raw["data"]
        if raw["dtype"] == "rgba":
            data = data.view(RGBA)
        return cls(
            data=data.reshape(raw["shape"], order="F"),
            affine=np.array(raw["affine"], dtype=np.float64),
            bvals=None if raw["bvals"] is None else np.array(raw["bvals"]),
            bvecs=None if raw["bvecs"] is None else np.array(raw["bvecs"]).reshape(-1, 3),
            meta=raw["meta"],
            tr_te=raw["tr_te"],
            rescale=raw["rescale"],
            reference_dicom=raw["reference_dicom"],
        )

    def to_image(self) -> Image:
        """Convert this volume to a :class:`niitrous.Image` with a fresh NIfTI-1 header.

        The returned image shares the underlying NumPy array without copying. Use this
        when you need image-only operations such as ``reorient()``, ``save(dtype=...)``,
        or non-NIfTI output formats.
        """
        from ._core import Image

        return Image(self.data, self.affine)

    def to_nibabel(self) -> nibabel.Nifti1Image:
        """Convert this volume to a :class:`nibabel.Nifti1Image`. Requires ``nibabel`` (``pip install niitrous[nibabel]``)."""
        try:
            import nibabel
        except ImportError as e:
            raise ImportError(
                "to_nibabel() requires nibabel. Install it with: pip install niitrous[nibabel]"
            ) from e
        return nibabel.Nifti1Image(self.data, self.affine)


@dataclass(frozen=True)
class SeriesResult:
    """Conversion result for a single DICOM series."""

    series: Series
    #: Path to the written NIfTI file, or ``None`` if conversion failed.
    path: Path | None = None
    sidecar_path: Path | None = None
    reference_dicom_path: Path | None = None
    bval_path: Path | None = None
    bvec_path: Path | None = None
    #: Exception raised during conversion (a :class:`NiitrousError`), or ``None`` on success.
    error: Exception | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @classmethod
    def _from_core(cls, raw: dict[str, Any]) -> SeriesResult:
        files = raw["outputs"] or {}
        return cls(
            series=Series._from_core(raw["series"]),
            path=files.get("nifti"),
            sidecar_path=files.get("sidecar"),
            reference_dicom_path=files.get("reference_dicom"),
            bval_path=files.get("bval"),
            bvec_path=files.get("bvec"),
            error=raw["error"],
        )


class Report(Sequence[SeriesResult]):
    """Sequence of :class:`SeriesResult` objects returned by :func:`niitrous.convert`."""

    def __init__(self, results: Sequence[SeriesResult]) -> None:
        self._results = tuple(results)

    @overload
    def __getitem__(self, index: int) -> SeriesResult: ...
    @overload
    def __getitem__(self, index: slice) -> Report: ...
    def __getitem__(self, index: int | slice) -> SeriesResult | Report:
        if isinstance(index, slice):
            return Report(self._results[index])
        return self._results[index]

    def __len__(self) -> int:
        return len(self._results)

    def __iter__(self) -> Iterator[SeriesResult]:
        return iter(self._results)

    @property
    def ok(self) -> bool:
        """``True`` if all series converted without errors."""
        return all(r.ok for r in self._results)

    @property
    def succeeded(self) -> Report:
        return Report([r for r in self._results if r.ok])

    @property
    def failed(self) -> Report:
        return Report([r for r in self._results if not r.ok])

    @property
    def paths(self) -> list[Path]:
        """Paths to all NIfTI files successfully written."""
        return [r.path for r in self._results if r.path is not None]

    def raise_for_errors(self) -> Report:
        """Raise an error if any series failed, or return ``self`` for method chaining."""
        failed = self.failed
        if not failed:
            return self
        first = failed[0].error
        assert first is not None
        if len(failed) == 1:
            raise first
        lines = [f"  {r.series.description_normalized or r.series.uid}: {r.error}" for r in failed]
        raise NiitrousError(
            f"{len(failed)} of {len(self)} series failed:\n" + "\n".join(lines)
        ) from first

    def __repr__(self) -> str:
        return f"<Report: {len(self.succeeded)} converted, {len(self.failed)} failed>"
