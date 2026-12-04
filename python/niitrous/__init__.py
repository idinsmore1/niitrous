"""niitrous: fast DICOM to NIfTI conversion, and reading and writing the images.

::

    import niitrous as nt

    img = nt.load("scan.nii.gz")              # header now, voxels when asked for
    img.shape, img.affine, img.header["descrip"]
    data = img.numpy()                        # or img.get_fdata(), img.dataobj[...]
    nt.Image(data * 2, img.affine).save("doubled.nii.gz")

    for series in nt.scan("study/"):          # what is in there?
        print(series)

    volume = nt.read("study/t1/")             # one series, in memory
    report = nt.convert("study/", "out/")     # everything, to files

Defaults come from ``~/.config/niitrous/settings.json`` (see :mod:`niitrous.config`);
any setting can also be passed to a call as a keyword argument.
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
