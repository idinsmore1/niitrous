"""Time niitrous against dicom2nifti on dicom2nifti's own test data.

    uv sync --group bench
    uv run python bench/bench_vs_legacy.py [--repeat 3] [--filter siemens] [--synthetic 300]

The test data is tiny (a few slices per series), so those timings are mostly fixed
overhead. `--synthetic N` adds a generated CT-like series of N 512x512 slices, which is
closer to real use.

Needs the reference checkout at legacy/dicom2nifti (for the data) and the `bench`
dependency group (for dicom2nifti itself). Both tools convert each series directory to a
.nii.gz in a temporary directory, LAS-reoriented, which is what dicom2nifti does by
default.
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import niitrous as nt

DATA = Path(__file__).resolve().parent.parent / "legacy" / "dicom2nifti" / "tests" / "data"


def cases(pattern: str | None) -> list[Path]:
    found = []
    for truth in sorted(DATA.rglob("*_ground_truth.nii.gz")):
        dicom_dir = truth.with_name(truth.name.removesuffix("_ground_truth.nii.gz"))
        if dicom_dir.is_dir() and (pattern is None or pattern in str(dicom_dir)):
            found.append(dicom_dir)
    return found


def write_synthetic(directory: Path, slices: int) -> None:
    """A 512x512 axial series of `slices` slices with smooth-ish int16 content."""
    import numpy as np
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian

    rng = np.random.default_rng(0)
    base = np.cumsum(rng.integers(-3, 4, size=(512, 512)), axis=1).astype(np.int16)
    for k in range(slices):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = f"1.2.826.0.1.3680043.8.498.9.{k + 1}"
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.SeriesInstanceUID = "1.2.826.0.1.3680043.8.498.9"
        ds.Modality = "CT"
        ds.SeriesNumber = 1
        ds.SeriesDescription = "synthetic"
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
        ds.PixelRepresentation = 1
        ds.PixelData = (base + k).tobytes()
        pydicom.dcmwrite(directory / f"{k:04d}.dcm", ds, enforce_file_format=True)


def best_of(repeat: int, run: Callable[[Path], None]) -> float | None:
    """Fastest of `repeat` runs in seconds, or None if the tool cannot convert the case."""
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--filter", help="only cases whose path contains this text")
    parser.add_argument("--synthetic", type=int, metavar="N", help="add a series of N slices")
    args = parser.parse_args()

    if not DATA.is_dir():
        print(f"no test data at {DATA}; see README (Development)", file=sys.stderr)
        return 1
    try:
        import dicom2nifti
    except ImportError:
        print("dicom2nifti is not installed; run `uv sync --group bench`", file=sys.stderr)
        return 1
    logging.disable(logging.CRITICAL)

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
            lambda out: nt.convert(
                dicom_dir, out, sidecar=False, orientation="LAS"
            ).raise_for_errors(),
        )
        speedup = f"{legacy / ours:7.1f}x" if legacy and ours else f"{'':>8}"
        print(f"{name:<50} {fmt(legacy)} {fmt(ours):>11} {speedup}")
    scratch.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
