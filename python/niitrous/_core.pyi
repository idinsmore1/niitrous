"""Type stubs for the Rust extension module."""

from collections.abc import Callable
from typing import Any, Literal, final

__version__: str
HAS_CODECS: bool
HAS_ZSTD: bool
DEFAULT_NAMING: str
NAMING_PLACEHOLDERS: list[str]
IDENTIFYING_KEYWORDS: list[str]

@final
class Settings:
    """An immutable set of options.

    ``Settings()`` gives the built-in defaults; ``niitrous.config.load()`` gives the
    defaults with your settings file applied. Derive variations with ``replace``.
    Unknown names and invalid values raise ``ConfigError``.
    """

    # Validation. `strict=False` turns every validate_* check off at once.
    strict: bool
    validate_slicecount: bool
    validate_orientation: bool
    validate_orthogonal: bool
    validate_slice_increment: bool
    validate_instance_number: bool
    validate_multiframe_implicit: bool
    read_force: bool
    # Geometry
    orientation: Literal["LAS", "RAS", "native"]
    resample: bool
    resample_padding: float
    resample_spline_order: int
    # Output
    compression: Literal["gzip", "zstd", "none"]
    gzip_level: int
    gzip_indexed: bool
    zstd_level: int
    output_naming: str
    sidecar: bool
    sidecar_per_instance: bool
    sidecar_exclude: list[str]
    sidecar_deidentify: bool
    # Runtime
    on_error: Literal["skip", "raise"]
    threads: int
    log_level: Literal["off", "error", "warning", "info", "debug"]

    def __init__(self, **settings: Any) -> None: ...
    def replace(self, **settings: Any) -> Settings: ...
    @staticmethod
    def fields() -> list[str]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def to_json(self) -> str: ...

def config_path() -> str: ...
def load_settings(path: str | None = None) -> tuple[Settings, str, bool, list[str]]: ...
def save_settings(settings: Settings, path: str | None = None) -> str: ...
def normalize_name(text: str, *, legacy: bool = False) -> str: ...
def scan(sources: list[str], settings: Settings) -> list[dict[str, Any]]: ...
def read(sources: list[str], series_uid: str | None, settings: Settings) -> dict[str, Any]: ...
def convert(
    sources: list[str],
    out: str,
    settings: Settings,
    progress: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]: ...
def write_nifti(
    path: str,
    data: bytes,
    dtype: str,
    shape: list[int],
    affine: list[list[float]],
    tr_te: tuple[float, float] | None,
    compression: str,
    settings: Settings,
) -> None: ...
def write_diffusion(
    bval_path: str, bvec_path: str, bvals: list[float], bvecs: list[list[float]]
) -> None: ...
def cli_main(argv: list[str]) -> int: ...
