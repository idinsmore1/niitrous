"""Exceptions raised by niitrous.

Every conversion error keeps the code string that dicom2nifti used (``.code``), so
code that matched on those strings keeps working.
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

    #: The dicom2nifti error code, e.g. ``"SLICE_INCREMENT_INCONSISTENT"``, if there is one.
    code: str | None = None

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


class ValidationError(NiitrousError):
    """The series failed one of the input checks.

    ``setting`` names the option that turns the check off, when there is one: pass
    ``<setting>=False`` (or ``strict=False`` for all checks) to convert anyway.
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
    """No DICOM files were found, or a file could not be read."""

    def __init__(
        self, message: str, code: str | None = None, path: str | Path | None = None
    ) -> None:
        super().__init__(message, code)
        self.path = Path(path) if path is not None else None


class UnsupportedError(NiitrousError):
    """The data is valid DICOM but of a kind niitrous cannot convert."""


class ConfigError(NiitrousError, ValueError):
    """An unknown setting, an invalid value, or an unreadable settings file."""


class ImageFileError(NiitrousError):
    """The file is not an image niitrous reads, or it is cut short or damaged."""


class HeaderError(NiitrousError, ValueError):
    """A header field was given, or holds, a value its format does not allow."""
