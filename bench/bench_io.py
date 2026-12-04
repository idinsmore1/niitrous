"""Benchmark niitrous vs. nibabel for neuroimaging file I/O.

    uv sync --group bench
    uv run python bench/bench_io.py [--shape 256 256 200 4] [--repeat 3] [--dtype int16]

Generates a synthetic volume and writes it in four common layouts: uncompressed,
single-member gzip (standard), indexed multi-member gzip (niitrous default), and
Zstandard. Each layout is benchmarked on:

- ``header``: opening the file and reading shape and affine without loading voxels
- ``load``: reading the full voxel array in its stored dtype
- ``fdata``: reading and scaling the full array as float32
- ``slice``: reading a single axial slice from the last volume
- ``save``: writing the array back to disk in the same layout

Reported times are the best of ``--repeat`` warm-cache runs. Nibabel's slice timings do
not use ``indexed_gzip`` unless it is installed separately.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

import niitrous as nit


def best(repeat: int, run: Callable[[], object]) -> float:
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return min(times)


def volume(shape: tuple[int, ...], dtype: str) -> np.ndarray:
    """Generate smooth synthetic voxel data with realistic compressibility."""
    rng = np.random.default_rng(0)
    steps = rng.integers(-3, 4, size=shape, dtype=np.int16)
    return np.cumsum(steps, axis=0, dtype=np.int64).astype(dtype)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shape", type=int, nargs="+", default=[256, 256, 160, 4])
    parser.add_argument("--dtype", default="int16")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    try:
        import nibabel
    except ImportError:
        print("nibabel is not installed. Run `uv sync --group bench`.", file=sys.stderr)
        return 1

    shape = tuple(args.shape)
    data = volume(shape, args.dtype)
    affine = np.diag([1.0, 1.0, 1.2, 1.0])
    index = (slice(None), slice(None), shape[2] // 2) + tuple(n - 1 for n in shape[3:])
    megabytes = data.nbytes / 2**20
    print(f"{shape} {args.dtype}, {megabytes:.0f} MiB; best of {args.repeat}\n")

    layouts: list[tuple[str, str, dict[str, object]]] = [
        ("uncompressed", "plain.nii", {}),
        ("gzip (one member)", "single.nii.gz", {"gzip_indexed": False}),
        ("gzip (indexed)", "indexed.nii.gz", {"gzip_indexed": True}),
    ]
    if nit.HAS_ZSTD:
        layouts.append(("zstd", "z.nii.zst", {}))

    header = f"{'layout':<20}{'step':<8}{'nibabel':>10}{'niitrous':>10}{'speedup':>9}{'MiB/s':>8}"
    with tempfile.TemporaryDirectory() as tmp:
        for label, name, options in layouts:
            path = Path(tmp) / name
            image = nit.Image(data, affine)
            image.save(path, **options)
            out = Path(tmp) / f"out-{name}"
            reference = nibabel.Nifti1Image(data, affine)

            def nib_header(path: Path = path) -> object:
                loaded = nibabel.load(path)
                return loaded.shape, loaded.affine

            def nt_header(path: Path = path) -> object:
                loaded = nit.load(path)
                return loaded.shape, loaded.affine

            steps: list[tuple[str, Callable[[], object], Callable[[], object]]] = [
                ("header", nib_header, nt_header),
                (
                    "load",
                    lambda path=path: np.asarray(nibabel.load(path).dataobj),
                    lambda path=path: nit.load(path).numpy(),
                ),
                (
                    "fdata",
                    lambda path=path: nibabel.load(path).get_fdata(dtype=np.float32),
                    lambda path=path: nit.load(path).get_fdata(dtype=np.float32),
                ),
                (
                    "slice",
                    lambda path=path: nibabel.load(path).dataobj[index],
                    lambda path=path: nit.load(path).dataobj[index],
                ),
                (
                    "save",
                    lambda out=out: nibabel.save(reference, out),
                    lambda out=out, options=options: image.save(out, **options),
                ),
            ]
            print(header)
            for step, theirs, ours in steps:
                try:
                    slow = best(args.repeat, theirs)
                except Exception as error:  # noqa: BLE001 - e.g. no zstd support in nibabel
                    print(f"{label:<20}{step:<8}  nibabel failed: {error}")
                    continue
                fast = best(args.repeat, ours)
                rate = f"{megabytes / fast:>8.0f}" if step in ("load", "fdata", "save") else ""
                print(
                    f"{label:<20}{step:<8}{slow * 1e3:>8.1f}ms{fast * 1e3:>8.1f}ms"
                    f"{slow / fast:>8.1f}x{rate}"
                )
            print(f"{'':<20}{'size':<8}{path.stat().st_size / 2**20:>8.1f} MiB\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
