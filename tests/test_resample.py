"""Resampling to new voxel sizes, checked against SimpleITK's ResampleImageFilter."""

from __future__ import annotations

import numpy as np
import pytest

import niitrous as nit

sitk = pytest.importorskip("SimpleITK")

SHAPE = (40, 33, 27)
OLD = (0.8, 1.1, 2.5)
# Isotropic, upsampled, downsampled, and one axis only.
SPACINGS = [(1.0, 1.0, 1.0), (0.5, 0.6, 1.3), (2.3, 1.7, 4.1), (0.8, 1.1, 1.25)]
MODES = {
    "nearest": sitk.sitkNearestNeighbor,
    "linear": sitk.sitkLinear,
    "cubic": sitk.sitkBSpline,
}


def reference(array, new, interpolator):
    """SimpleITK on the grid niitrous makes: same origin, round(n * old / new) voxels."""
    image = sitk.GetImageFromArray(np.ascontiguousarray(array.T))
    image.SetSpacing(OLD)
    size = [max(1, int(np.floor(n * o / s + 0.5))) for n, o, s in zip(array.shape, OLD, new)]
    out = sitk.Resample(
        image, size, sitk.Transform(), interpolator, image.GetOrigin(), new,
        image.GetDirection(), 0, image.GetPixelID(),
    )  # fmt: skip
    return sitk.GetArrayFromImage(out).T


def resampled(array, new, mode, **options):
    return nit.Image(array, np.diag([*OLD, 1.0])).resample(new, mode, **options)


def inside(new, out_shape):
    """Output voxels at or before the last input voxel centre. Past it (up to half a
    voxel, when upsampling) ITK writes zeros and niitrous extends the edge."""
    return np.ix_(*[
        np.arange(o) * (s / d) <= n - 1 for o, s, d, n in zip(out_shape, new, OLD, SHAPE)
    ])  # fmt: skip


def labels():
    """A few ellipsoids, some touching, on background."""
    out = np.zeros(SHAPE, np.uint8)
    x, y, z = np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij")
    blobs = [((12, 12, 10), 8), ((25, 18, 14), 9), ((20, 25, 8), 6), ((30, 10, 20), 5)]
    for label, (c, radius) in enumerate(blobs, 1):
        inside_blob = (x - c[0]) ** 2 + (y - c[1]) ** 2 + ((z - c[2]) * 2) ** 2 < radius**2
        out[inside_blob] = label * 40
    return out


@pytest.mark.parametrize("new", SPACINGS)
@pytest.mark.parametrize("mode", MODES)
def test_float_images_match_simpleitk(new, mode):
    array = np.random.default_rng(0).normal(100, 30, SHAPE).astype(np.float32)
    image = resampled(array, new, mode)
    wanted = reference(array, new, MODES[mode])
    assert image.shape == wanted.shape
    assert image.numpy().dtype == np.float32
    assert np.allclose(image.zooms, new)
    assert np.allclose(image.affine[:3, 3], 0)
    at = inside(new, image.shape)
    assert np.allclose(image.numpy()[at], wanted[at], rtol=0, atol=1e-3 if mode != "nearest" else 0)


@pytest.mark.parametrize("dtype", ["int16", "uint8", "float64"])
@pytest.mark.parametrize("mode", ["linear", "cubic"])
def test_other_types_match_simpleitk(dtype, mode):
    rng = np.random.default_rng(1)
    array = rng.integers(0, 255, SHAPE).astype(dtype)
    new = (0.5, 1.7, 1.3)
    out = resampled(array, new, mode).numpy()
    assert out.dtype == array.dtype
    at = inside(new, out.shape)
    # In float, to compare before either side rounds: ITK truncates, niitrous rounds.
    wanted = reference(array.astype(np.float64), new, MODES[mode])[at]
    if dtype == "float64":
        # ITK starts its B-spline prefilter from a sum cut off at 1e-10.
        assert np.allclose(out[at], wanted, rtol=0, atol=1e-6)
    else:
        # Rounded to the nearest integer and kept in range (cubic overshoots).
        info = np.iinfo(dtype)
        assert np.abs(out[at] - np.clip(wanted, info.min, info.max)).max() <= 0.5 + 1e-3


@pytest.mark.parametrize("new", SPACINGS)
def test_labels_match_simpleitk(new):
    array = labels()
    values = set(np.unique(array))
    nearest = resampled(array, new, "nearest", is_label=True).numpy()
    assert np.array_equal(nearest, resampled(array, new, "nearest").numpy())
    at = inside(new, nearest.shape)
    assert np.array_equal(nearest[at], reference(array, new, sitk.sitkNearestNeighbor)[at])
    for mode in ["linear", "cubic"]:
        out = resampled(array, new, mode, is_label=True).numpy()
        assert out.dtype == np.uint8 and set(np.unique(out)) <= values
    if not hasattr(sitk, "sitkLabelLinear"):
        pytest.skip("this SimpleITK has no sitkLabelLinear")
    # The same rule. The voxels that differ are exact ties between two labels (common
    # when a spacing is halved): niitrous takes the lower label, ITK usually does.
    linear = resampled(array, new, "linear", is_label=True).numpy()
    assert (linear[at] != reference(array, new, sitk.sitkLabelLinear)[at]).mean() < 2e-3


def test_edges_extend_and_the_last_axis_is_kept():
    array = np.random.default_rng(2).normal(size=(6, 5, 4, 3)).astype(np.float32)
    image = nit.Image(array, np.diag([1.0, 1.0, 2.0, 1.0])).resample(1.0)
    assert image.shape == (6, 5, 8, 3)
    out = image.numpy()
    assert np.array_equal(out[:, :, ::2], array)
    assert np.array_equal(out[:, :, 7], array[:, :, 3])  # past the last centre
    assert np.allclose(out[:, :, 1], (array[:, :, 0] + array[:, :, 1]) / 2)


def test_bad_arguments():
    image = nit.Image(np.zeros((4, 4, 4), np.int16), np.eye(4))
    with pytest.raises(nit.NiitrousError):
        image.resample(1.0, "quintic")
    with pytest.raises(nit.NiitrousError):
        image.resample(0.0)
    with pytest.raises(ValueError):
        image.resample((1.0, 2.0))
    with pytest.raises(nit.NiitrousError):
        nit.Image(np.zeros((4, 4), np.int16), np.eye(4)).resample(1.0)


def test_results_stay_in_rust_until_asked_for(tmp_path):
    array = np.random.default_rng(3).integers(0, 1000, (12, 10, 8)).astype(np.int16)
    affine = np.diag([-1.0, 1.0, 2.0, 1.0])
    source = nit.Image(array, affine)  # a numpy array from the user is still accepted
    source.save(tmp_path / "in.nii.gz")

    # Step by step through numpy, and chained from the file without it: the same.
    step = nit.Image(source.reorient("RAS").numpy(), source.reorient("RAS").affine)
    wanted = step.resample(1.0, "cubic").numpy()
    chained = nit.load(tmp_path / "in.nii.gz").reorient("RAS").resample(1.0, "cubic")
    assert chained.in_memory and chained.shape == wanted.shape
    assert chained.dtype == np.int16 and "in memory" in repr(chained)
    chained.save(tmp_path / "out.nii.gz")
    assert np.array_equal(nit.load(tmp_path / "out.nii.gz").numpy(), wanted)

    # Asked for, the voxels become one numpy array that the image then keeps.
    data = chained.dataobj
    assert isinstance(data, np.ndarray) and data is chained.dataobj is chained.numpy()
    assert np.array_equal(data, wanted)
    data[:] = 7
    assert np.all(chained.resample(2.0, "nearest").numpy() == 7)
    chained.save(tmp_path / "edited.nii.gz")
    assert np.all(nit.load(tmp_path / "edited.nii.gz").numpy() == 7)

    # An image made from another's result does not see later edits to it.
    first = source.resample(1.0)
    second = first.reorient("LAS")
    first.dataobj[:] = 0
    assert second.numpy().any() and np.array_equal(source.numpy(), array)
    assert np.array_equal(first.get_fdata(), np.zeros(first.shape))


def test_orientation_codes_survive(tmp_path):
    nibabel = pytest.importorskip("nibabel")
    affine = np.array([[0, 0, 2.5, -40], [-0.8, 0, 0, 90], [0, -1.1, 0, 60], [0, 0, 0, 1.0]])
    image = nibabel.Nifti1Image(np.zeros((8, 9, 10), np.int16), affine)
    image.set_sform(affine, 1)
    image.set_qform(affine, 1)
    nibabel.save(image, tmp_path / "scanner.nii")
    nit.load(tmp_path / "scanner.nii").resample((1.6, 1.1, 5.0)).save(tmp_path / "out.nii")
    out = nibabel.load(tmp_path / "out.nii")
    wanted = affine @ np.diag([2.0, 1.0, 2.0, 1.0])
    for form, code in [out.get_sform(coded=True), out.get_qform(coded=True)]:
        assert code == 1 and np.allclose(form, wanted, atol=1e-5)
    assert out.shape == (4, 9, 5)


def test_a_grid_too_large_is_an_error():
    image = nit.Image(np.zeros((64, 64, 64), np.int16), np.eye(4))
    for mode in MODES:
        with pytest.raises(nit.NiitrousError, match="memory"):
            image.resample(0.002, mode)
