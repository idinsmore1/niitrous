"""Exceptions raised by niitrous.

Conversion errors preserve dicom2nifti's error codes on ``.code``, so callers matching
on those strings continue to work.
"""

from __future__ import annotations

from pathlib import Path

__all__ = [
    "NiitrousError",
    "ValidationError",
    "DicomReadError",
    "UnsupportedError",
    "ConfigError",
    "ImageFileError",
    "HeaderError",
]


class NiitrousError(Exception):
    """Base class for all niitrous errors."""

    #: Compatible dicom2nifti error code (e.g., ``"SLICE_INCREMENT_INCONSISTENT"``), or ``None``.
    code: str | None = None

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


class ValidationError(NiitrousError):
    """Raised when a DICOM series fails validation.

    When applicable, ``setting`` names the option that disables the failing check.
    Pass ``<setting>=False`` (or ``strict=False`` to disable all checks) to bypass it.
    """

    def __init__(
        self,
        message: str,
        code: str | None = None,
        setting: str | None = None,
        files: list[str | Path] | None = None,
    ) -> None:
        super().__init__(message, code)
        self.setting = setting
        self.files = [Path(f) for f in files or []]


class DicomReadError(NiitrousError):
    """Raised when no DICOM files are found or a DICOM file cannot be read."""

    def __init__(
        self, message: str, code: str | None = None, path: str | Path | None = None
    ) -> None:
        super().__init__(message, code)
        self.path = Path(path) if path is not None else None


class UnsupportedError(NiitrousError):
    """Raised for valid DICOM data or image operations that niitrous does not support."""


class ConfigError(NiitrousError, ValueError):
    """Raised for an unknown setting, invalid option value, or unreadable config file."""


class ImageFileError(NiitrousError):
    """Raised when an image file has an unsupported format, is truncated, or is corrupted."""


class HeaderError(NiitrousError, ValueError):
    """Raised when a header field is assigned or contains a value disallowed by the file format."""
