"""niitrous: fast DICOM-to-NIfTI conversion and neuroimaging file I/O.

::

    import niitrous as nit

    img = nit.load("scan.nii.gz")              # reads the header immediately; loads voxels lazily
    img.shape, img.affine, img.header["descrip"]
    data = img.numpy()                        # or img.get_fdata(), img.dataobj[...]
    nit.Image(data * 2, img.affine).save("doubled.nii.gz")

    for series in nit.scan("study/"):          # inspect series without converting
        print(series)

    volume = nit.read("study/t1/")             # convert a single series in memory
    report = nit.convert("study/", "out/")     # convert all series to NIfTI files

Defaults are loaded from ``~/.config/niitrous/settings.json`` (see
:mod:`niitrous.config`). Any setting can be overridden per call using keyword arguments.
"""

from . import compat, config, exceptions, orient, settings
from ._api import convert, normalize_name, read, scan
from ._core import (
    HAS_CODECS,
    HAS_ZSTD,
    ArrayProxy,
    Header,
    Image,
    Settings,
    __version__,
    concat,
    four_to_three,
    get_threads,
    load,
    set_threads,
    squeeze,
)
from ._image import save
from ._types import Report, Series, SeriesResult, Volume
from .exceptions import (
    ConfigError,
    DicomReadError,
    HeaderError,
    ImageFileError,
    NiitrousError,
    UnsupportedError,
    ValidationError,
)

__all__ = [
    "load",
    "save",
    "Image",
    "orient",
    "squeeze",
    "concat",
    "four_to_three",
    "set_threads",
    "get_threads",
    "Header",
    "ArrayProxy",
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
    "ImageFileError",
    "HeaderError",
    "config",
    "settings",
    "compat",
    "exceptions",
    "HAS_CODECS",
    "HAS_ZSTD",
    "__version__",
]
