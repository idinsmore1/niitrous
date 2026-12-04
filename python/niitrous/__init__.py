"""niitrous: fast DICOM to NIfTI conversion.

::

    import niitrous as nt

    for series in nt.scan("study/"):          # what is in there?
        print(series)

    volume = nt.read("study/t1/")             # one series, in memory
    report = nt.convert("study/", "out/")     # everything, to files

Defaults come from ``~/.config/niitrous/settings.json`` (see :mod:`niitrous.config`);
any setting can also be passed to a call as a keyword argument.
"""

from . import compat, config, exceptions, settings
from ._api import convert, normalize_name, read, scan
from ._core import HAS_CODECS, HAS_ZSTD, Settings, __version__
from ._types import Report, Series, SeriesResult, Volume
from .exceptions import (
    ConfigError,
    DicomReadError,
    NiitrousError,
    UnsupportedError,
    ValidationError,
)

__all__ = [
    "scan",
    "read",
    "convert",
    "normalize_name",
    "Settings",
    "Series",
    "Volume",
    "SeriesResult",
    "Report",
    "NiitrousError",
    "ValidationError",
    "DicomReadError",
    "UnsupportedError",
    "ConfigError",
    "config",
    "settings",
    "compat",
    "exceptions",
    "HAS_CODECS",
    "HAS_ZSTD",
    "__version__",
]
