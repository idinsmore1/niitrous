"""Drop-in replacements for the two main dicom2nifti functions.

To migrate a script, change its import and nothing else::

    # import dicom2nifti
    from niitrous import compat as dicom2nifti

    dicom2nifti.convert_directory(dicom_dir, out_dir)
    dicom2nifti.dicom_series_to_nifti(series_dir, "out.nii.gz")

Signatures, return values, and output filenames match dicom2nifti. New code should use
:func:`niitrous.scan`, :func:`niitrous.read`, and :func:`niitrous.convert`.

dicom2nifti's global ``settings.disable_validate_*()`` toggles have no direct
equivalent here. Instead, set the option in your config file or wrap the call in
``niitrous.settings.override(validate_...=False)``.
"""

from __future__ import annotations

import os
from typing import Any

from ._api import convert, read

__all__ = ["dicom_series_to_nifti", "convert_directory"]

# dicom2nifti strips periods from filenames (see niitrous.normalize_name(legacy=True)).
_LEGACY_NAMING = "{series_number}_{series_description_legacy}"


def _orientation(reorient: bool) -> str:
    return "LAS" if reorient else "native"


def dicom_series_to_nifti(
    original_dicom_directory: str | os.PathLike[str],
    output_file: str | os.PathLike[str] | None = None,
    reorient_nifti: bool = True,
) -> dict[str, Any]:
    """Convert a directory containing a single DICOM series.

    Returns a dictionary matching dicom2nifti's format: ``NII`` (a nibabel image;
    requires ``nibabel``), ``NII_FILE`` if ``output_file`` is provided, and
    ``BVAL``/``BVEC`` (plus ``BVAL_FILE``/``BVEC_FILE``) for diffusion series.
    """
    volume = read(
        original_dicom_directory, orientation=_orientation(reorient_nifti), narrow_dtype=False
    )
    result: dict[str, Any] = {"NII": volume.to_nibabel()}
    if output_file is not None:
        result["NII_FILE"] = os.fspath(
            volume.save(output_file, sidecar=False, integer_scaling=False)
        )
    if volume.bvals is not None:
        result["BVAL"] = volume.bvals
        result["BVEC"] = volume.bvecs
        if output_file is not None:
            base = os.fspath(output_file).removesuffix(".gz").removesuffix(".nii")
            result["BVAL_FILE"] = base + ".bval"
            result["BVEC_FILE"] = base + ".bvec"
    return result


def convert_directory(
    dicom_directory: str | os.PathLike[str],
    output_folder: str | os.PathLike[str],
    compression: bool = True,
    reorient: bool = True,
) -> None:
    """Convert all DICOM series in ``dicom_directory`` into ``output_folder``.

    Matches dicom2nifti's behavior: failed series are silently skipped, no JSON
    sidecars are written, and ``None`` is returned. Use :func:`niitrous.convert`
    for per-series results and error reporting.
    """
    convert(
        dicom_directory,
        output_folder,
        naming=_LEGACY_NAMING,
        compression="gzip" if compression else "none",
        orientation=_orientation(reorient),
        sidecar=False,
        narrow_dtype=False,
        integer_scaling=False,
        on_error="skip",
    )
