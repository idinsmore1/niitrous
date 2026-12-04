"""Benchmark niitrous vs. dicom2nifti on dicom2nifti's test suite.

    uv sync --group bench
    uv run python bench/bench_vs_legacy.py [--repeat 3] [--filter siemens] [--synthetic 300]
    uv run python bench/bench_vs_legacy.py --scaling [--threads 1,2,4,8,16]
    uv run python bench/bench_vs_legacy.py --sizes

The legacy test cases are tiny (just a few slices per series), so their timings mostly
measure fixed overhead. Pass ``--synthetic N`` to include a generated CT-like series of
N 512x512 slices for a more realistic workload.

Requires the reference checkout at ``legacy/dicom2nifti`` (for test data) and the
``bench`` dependency group (for ``dicom2nifti``). Both tools convert each series to an
LAS-reoriented ``.nii.gz`` file in a temporary directory (dicom2nifti's default).

``--scaling`` benchmarks niitrous across thread counts on two synthetic workloads: a
single large series (intra-series parallelism) and a multi-series study (inter-series
parallelism). ``--sizes`` compares output file size and write time across gzip
compression levels.
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import niitrous as nit

DATA = Path(__file__).resolve().parent.parent / "legacy" / "dicom2nifti" / "tests" / "data"


def cases(pattern: str | None) -> list[Path]:
    found = []
    for truth in sorted(DATA.rglob("*_ground_truth.nii.gz")):
        dicom_dir = truth.with_name(truth.name.removesuffix("_ground_truth.nii.gz"))
        if dicom_dir.is_dir() and (pattern is None or pattern in str(dicom_dir)):
            found.append(dicom_dir)
    return found


def write_synthetic(directory: Path, slices: int, content: str = "walk", series: int = 1) -> None:
    """Write a synthetic 512x512 int16 axial CT series with ``slices`` slices.

    ``content`` may be ``"walk"`` (smooth random walk along each row with no flat
    regions), ``"phantom"`` (CT-like noisy tissue ellipse surrounded by constant air) or
    ``"ct"`` (the phantom as scanners store CT: unsigned, with RescaleIntercept -1024,
    which pydicom and so dicom2nifti turn into float64).
    """
    import numpy as np
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian

    rng = np.random.default_rng(series)
    if content == "walk":
        base = np.cumsum(rng.integers(-3, 4, size=(512, 512)), axis=1).astype(np.int16)
    else:
        y, x = np.mgrid[-256:256, -256:256]
        body = (x / 200) ** 2 + (y / 150) ** 2 < 1
    directory.mkdir(parents=True, exist_ok=True)
    uid = f"1.2.826.0.1.3680043.8.498.9.{series}"
    for k in range(slices):
        if content == "walk":
            pixels = base + k
        else:
            tissue = 40 + rng.normal(0, 12, size=(512, 512))
            pixels = np.where(body, tissue, -1000).astype(np.int16)
            if content == "ct":
                pixels = (pixels.astype(np.int32) + 1024).astype(np.uint16)
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = f"{uid}.{k + 1}"
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.SeriesInstanceUID = uid
        ds.Modality = "CT"
        ds.SeriesNumber = series
        ds.SeriesDescription = f"synthetic {content}"
        ds.InstanceNumber = k + 1
        ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
        ds.ImagePositionPatient = [-128.0, -128.0, float(k)]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.PixelSpacing = [0.5, 0.5]
        ds.SliceThickness = 1.0
        ds.Rows = ds.Columns = 512
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0 if content == "ct" else 1
        if content == "ct":
            ds.RescaleSlope, ds.RescaleIntercept, ds.RescaleType = 1, -1024, "HU"
        ds.PixelData = pixels.tobytes()
        pydicom.dcmwrite(directory / f"{k:04d}.dcm", ds, enforce_file_format=True)


def best_of(repeat: int, run: Callable[[Path], None]) -> float | None:
    """Return the fastest of ``repeat`` runs in seconds, or ``None`` if conversion fails."""
    times = []
    for _ in range(repeat):
        with tempfile.TemporaryDirectory() as tmp:
            start = time.perf_counter()
            try:
                run(Path(tmp))
            except NotImplementedError:
                return None
            except Exception as e:  # a failed conversion is a result, not a crash
                print(f"    {type(e).__name__}: {e}", file=sys.stderr)
                return None
            times.append(time.perf_counter() - start)
    return min(times)


def scaling(threads: list[int], repeat: int) -> None:
    """Benchmark niitrous thread scaling against dicom2nifti on two synthetic workloads."""
    import dicom2nifti

    with tempfile.TemporaryDirectory() as scratch:
        single = Path(scratch) / "single"
        write_synthetic(single, 300)
        study = Path(scratch) / "study"
        for n in range(1, 17):
            write_synthetic(study / f"{n:02d}", 60, series=n)
        workloads = [
            (
                "one series, 300x512x512",
                single,
                lambda out: dicom2nifti.dicom_series_to_nifti(str(single), str(out / "a.nii.gz")),
            ),
            (
                "16 series, 60x512x512 each",
                study,
                lambda out: dicom2nifti.convert_directory(str(study), str(out)),
            ),
        ]
        for name, source, legacy_run in workloads:
            legacy = best_of(repeat, legacy_run)
            print(f"\n{name}")
            print(f"{'':<22} {'ms':>9} {'vs dicom2nifti':>15} {'vs 1 thread':>12}")
            print(f"{'dicom2nifti':<22} {legacy * 1000:9.1f}")
            one = None
            for count in threads:
                ours = best_of(
                    repeat,
                    lambda out: nit.convert(
                        source, out, sidecar=False, orientation="LAS", threads=count
                    ).raise_for_errors(),
                )
                one = one or ours
                label = f"niitrous, {count} thread{'s' if count > 1 else ''}"
                print(f"{label:<22} {ours * 1000:9.1f} {legacy / ours:14.1f}x {one / ours:11.1f}x")


def sizes(repeat: int) -> None:
    """Compare gzip output file size and conversion time across compression levels."""
    import dicom2nifti

    with tempfile.TemporaryDirectory() as scratch:
        for content in ("phantom", "walk", "ct"):
            source = Path(scratch) / content
            write_synthetic(source, 300, content=content)
            rows = []

            def measure(label: str, run: Callable[[Path], None], name: str) -> None:
                seconds = best_of(repeat, run)
                with tempfile.TemporaryDirectory() as tmp:
                    run(Path(tmp))
                    path = Path(tmp) / name
                    rows.append((label, path.stat().st_size, seconds, nit.load(path).dtype))

            def ours(out: Path, **options) -> None:
                nit.convert(source, out / "a.nii.gz", sidecar=False, orientation="LAS", **options)

            raw = 300 * 512 * 512 * 2  # the 16-bit pixels stored in the DICOM files
            measure(
                "dicom2nifti (level 1)",
                lambda out: dicom2nifti.dicom_series_to_nifti(str(source), str(out / "a.nii.gz")),
                "a.nii.gz",
            )
            for level in (1, 6, 9):
                label = f"niitrous, level {level}" + (" (default)" if level == 6 else "")
                measure(label, lambda out, level=level: ours(out, gzip_level=level), "a.nii.gz")
            if content == "ct":
                measure(
                    "niitrous, narrow_dtype=False",
                    lambda out: ours(out, narrow_dtype=False),
                    "a.nii.gz",
                )

            print(f"\n{content}, 300x512x512, 16-bit DICOM pixels: {raw / 1e6:.1f} MB")
            print(f"{'':<30} {'MB':>7} {'of raw':>7} {'ms':>9}  dtype")
            for label, size, seconds, dtype in rows:
                print(
                    f"{label:<30} {size / 1e6:7.1f} {size / raw:6.1%} {seconds * 1000:9.1f}  {dtype}"
                )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--filter", help="run only cases whose path contains this substring")
    parser.add_argument("--synthetic", type=int, metavar="N", help="add a series of N slices")
    parser.add_argument("--scaling", action="store_true", help="benchmark niitrous thread scaling")
    parser.add_argument(
        "--threads",
        default="1,2,4,8,16",
        type=lambda text: [int(n) for n in text.split(",")],
        help="thread counts for --scaling (default: 1,2,4,8,16)",
    )
    parser.add_argument("--sizes", action="store_true", help="compare gzipped output sizes")
    args = parser.parse_args()

    if not DATA.is_dir():
        print(f"test data not found at {DATA} (see Development in README)", file=sys.stderr)
        return 1
    try:
        import dicom2nifti
    except ImportError:
        print("dicom2nifti is not installed. Run `uv sync --group bench`.", file=sys.stderr)
        return 1
    logging.disable(logging.CRITICAL)
    if args.scaling or args.sizes:
        if args.scaling:
            scaling(args.threads, args.repeat)
        if args.sizes:
            sizes(args.repeat)
        return 0

    def fmt(seconds: float | None) -> str:
        return f"{seconds * 1000:9.1f}" if seconds is not None else f"{'n/a':>9}"

    todo = [(str(d.relative_to(DATA)), d) for d in cases(args.filter)]
    scratch = tempfile.TemporaryDirectory()
    if args.synthetic:
        write_synthetic(Path(scratch.name), args.synthetic)
        todo.append((f"synthetic {args.synthetic}x512x512", Path(scratch.name)))

    print(f"{'case':<50} {'legacy ms':>9} {'niitrous ms':>11} {'speedup':>8}")
    for name, dicom_dir in todo:
        legacy = best_of(
            args.repeat,
            lambda out: dicom2nifti.dicom_series_to_nifti(str(dicom_dir), str(out / "a.nii.gz")),
        )
        ours = best_of(
            args.repeat,
            lambda out: nit.convert(
                dicom_dir, out, sidecar=False, orientation="LAS"
            ).raise_for_errors(),
        )
        speedup = f"{legacy / ours:7.1f}x" if legacy and ours else f"{'':>8}"
        print(f"{name:<50} {fmt(legacy)} {fmt(ours):>11} {speedup}")
    scratch.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
