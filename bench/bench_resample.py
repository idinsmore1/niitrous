"""Benchmark niitrous resampling against SimpleITK, and compare label results.

    uv sync --group bench
    uv run python bench/bench_resample.py [--shape 256 256 160] [--labels 24] [--repeat 3]

A synthetic CT-like volume (1 x 1 x 2.5 mm, int16) and a label map of random ellipsoids
are resampled in memory to finer, coarser and isotropic voxels.

- Timing: best of ``--repeat`` runs, both libraries on all cores, arrays already loaded.
- Image agreement, compared in float32 (ITK truncates integer results where niitrous
  rounds): the largest difference from SimpleITK for linear and cubic, the share of
  equal voxels for nearest (the two differ where a position is exactly half-way
  between voxels and rounding error decides).
- Label agreement: for each niitrous mode against SimpleITK's NearestNeighbor,
  LabelLinear and LabelGaussian, the share of voxels with the same label and the mean
  Dice over labels.

Only voxels at or before the last input voxel centre are compared: past it ITK writes
zeros and niitrous extends the edge.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable

import numpy as np

import niitrous as nit

OLD = (1.0, 1.0, 2.5)
SPACINGS = [(1.0, 1.0, 1.0), (0.7, 0.7, 1.25), (1.5, 1.5, 1.5), (2.0, 2.0, 5.0)]


def best(repeat: int, run: Callable[[], object]) -> tuple[float, object]:
    times, result = [], None
    for _ in range(repeat):
        start = time.perf_counter()
        result = run()
        times.append(time.perf_counter() - start)
    return min(times), result


def volume(shape: tuple[int, ...]) -> np.ndarray:
    rng = np.random.default_rng(0)
    steps = rng.integers(-30, 31, size=shape).astype(np.float32)
    out = (np.cumsum(steps, axis=0) + rng.normal(0, 20, shape)).astype(np.int16)
    return np.asfortranarray(out)  # the order niitrous loads images in


def label_map(shape: tuple[int, ...], count: int) -> np.ndarray:
    rng = np.random.default_rng(1)
    out = np.zeros(shape, np.uint8)
    grid = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in shape], indexing="ij")
    for label in range(1, count + 1):
        centre = [rng.uniform(0.15 * n, 0.85 * n) for n in shape]
        radii = [rng.uniform(0.05 * n, 0.2 * n) for n in shape]
        inside = sum(((g - c) / r) ** 2 for g, c, r in zip(grid, centre, radii)) < 1
        out[inside] = label
    return np.asfortranarray(out)


def dice(a: np.ndarray, b: np.ndarray, count: int) -> float:
    scores = []
    for label in range(1, count + 1):
        x, y = a == label, b == label
        if x.any() or y.any():
            scores.append(2 * (x & y).sum() / (x.sum() + y.sum()))
    return float(np.mean(scores))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shape", type=int, nargs=3, default=[256, 256, 160])
    parser.add_argument("--labels", type=int, default=24)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    try:
        import SimpleITK as sitk
    except ImportError:
        print("SimpleITK is not installed. Run `uv sync --group bench`.", file=sys.stderr)
        return 1
    shape = tuple(args.shape)

    def to_sitk(array):
        image = sitk.GetImageFromArray(np.ascontiguousarray(array.T))
        image.SetSpacing(OLD)
        return image

    def reference(image, new, interpolator):
        size = [max(1, int(np.floor(n * o / s + 0.5))) for n, o, s in zip(shape, OLD, new)]
        return sitk.Resample(
            image, size, sitk.Transform(), interpolator, image.GetOrigin(), new,
            image.GetDirection(), 0, image.GetPixelID(),
        )  # fmt: skip

    def inside(new, out_shape):
        return np.ix_(*[
            np.arange(o) * (s / d) <= n - 1 for o, s, d, n in zip(out_shape, new, OLD, shape)
        ])  # fmt: skip

    affine = np.diag([*OLD, 1.0])
    ct = volume(shape)
    ct_float = ct.astype(np.float32)
    ours_ct, ours_float = nit.Image(ct, affine), nit.Image(ct_float, affine)
    theirs_ct, theirs_float = to_sitk(ct), to_sitk(ct_float)
    modes = {
        "nearest": sitk.sitkNearestNeighbor,
        "linear": sitk.sitkLinear,
        "cubic": sitk.sitkBSpline,
    }
    print(f"niitrous {nit.__version__}, SimpleITK {sitk.Version_VersionString()}")
    print(f"image {shape} int16, {OLD} mm, {nit.get_threads() or 'all'} threads\n")
    print(f"{'spacing':<18}{'mode':<9}{'niitrous':>10}{'SimpleITK':>11}{'speedup':>9}  agreement")
    for new in SPACINGS:
        for mode, interpolator in modes.items():
            fast, _ = best(args.repeat, lambda: ours_ct.resample(new, mode))
            slow, _ = best(args.repeat, lambda: reference(theirs_ct, new, interpolator))
            out = ours_float.resample(new, mode).numpy()
            wanted = sitk.GetArrayFromImage(reference(theirs_float, new, interpolator)).T
            at = inside(new, out.shape)
            if mode == "nearest":
                agreement = f"{(out[at] == wanted[at]).mean():.2%} same"
            else:
                agreement = f"max diff {np.abs(out[at] - wanted[at]).max():.2g}"
            print(
                f"{str(new):<18}{mode:<9}{fast * 1e3:>8.1f}ms{slow * 1e3:>9.1f}ms"
                f"{slow / fast:>8.1f}x  {agreement}"
            )

    labels = label_map(shape, args.labels)
    ours_labels, theirs_labels = nit.Image(labels, affine), to_sitk(labels)
    references = {
        "NearestNeighbor": sitk.sitkNearestNeighbor,
        "LabelLinear": getattr(sitk, "sitkLabelLinear", None),
        "LabelGaussian": sitk.sitkLabelGaussian,
    }
    print(f"\nlabels {shape} uint8, {args.labels} labels\n")
    for new in SPACINGS:
        theirs = {}
        print(f"{new}")
        for name, interpolator in references.items():
            if interpolator is None:
                continue
            slow, out = best(args.repeat, lambda: reference(theirs_labels, new, interpolator))
            theirs[name] = sitk.GetArrayFromImage(out).T
            print(f"  SimpleITK {name:<17}{slow * 1e3:>8.1f}ms")
        for mode in modes:
            fast, out = best(args.repeat, lambda: ours_labels.resample(new, mode, is_label=True))
            out = out.numpy()
            at = inside(new, out.shape)
            agreement = "  ".join(
                f"{name}: {(out[at] == ref[at]).mean():.4%} same, Dice {dice(out[at], ref[at], args.labels):.4f}"
                for name, ref in theirs.items()
            )
            print(f"  niitrous  {mode:<17}{fast * 1e3:>8.1f}ms  {agreement}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
