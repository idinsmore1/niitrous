"""Orientations and whole-image functions, checked against nibabel."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

import niitrous as nit
from niitrous import orient

nibabel = pytest.importorskip("nibabel")
from nibabel import orientations as nio  # noqa: E402

DATA = Path(nibabel.__file__).parent / "tests" / "data"
ALL_CODES = [
    "".join(codes)
    for letters in itertools.permutations(["LR", "PA", "IS"])
    for codes in itertools.product(*letters)
]


def affines():
    rng = np.random.default_rng(11)
    yield np.eye(4)
    for codes in ALL_CODES:
        ornt = nio.axcodes2ornt(codes)
        affine = nio.inv_ornt_aff(ornt, (5, 6, 7)) @ np.diag([2.0, 3.0, 4.0, 1.0])
        yield affine
        # The same axes, tilted and sheared a little.
        noisy = affine.copy()
        noisy[:3, :3] += rng.normal(0, 0.15, (3, 3))
        yield noisy


def test_io_orientation_and_axcodes():
    for affine in affines():
        assert np.array_equal(orient.io_orientation(affine), nio.io_orientation(affine))
        assert orient.axcodes(affine) == nio.aff2axcodes(affine)
    assert orient.aff2axcodes(np.eye(4)) == ("R", "A", "S")
    with pytest.raises(nit.UnsupportedError):
        orient.io_orientation(np.zeros((4, 4)))


def test_codes_and_transforms():
    assert len(ALL_CODES) == 48
    for codes in ALL_CODES:
        ours = orient.axcodes2ornt(codes)
        assert np.array_equal(ours, nio.axcodes2ornt(codes))
        assert orient.ornt2axcodes(ours) == tuple(codes) == nio.ornt2axcodes(ours)
        assert np.array_equal(orient.axcodes2ornt(tuple(codes)), ours)
    for start, end in itertools.product(ALL_CODES[::5], ALL_CODES[::7]):
        a, b = nio.axcodes2ornt(start), nio.axcodes2ornt(end)
        assert np.array_equal(orient.ornt_transform(a, b), nio.ornt_transform(a, b))
        assert np.array_equal(orient.inv_ornt_aff(a, (3, 4, 5)), nio.inv_ornt_aff(a, (3, 4, 5)))
    for bad in ("RA", "RLS", "XYZ"):
        with pytest.raises(nit.UnsupportedError):
            orient.axcodes2ornt(bad)
    with pytest.raises(ValueError, match=r"\(3, 2\) array"):
        orient.ornt2axcodes([[0, 1], [1, 1]])
    with pytest.raises(nit.UnsupportedError):
        orient.ornt_transform([[0, 1], [0, 1], [1, 1]], nio.axcodes2ornt("RAS"))


@pytest.mark.parametrize("dtype", ["uint8", "int16", "float32", "float64", "complex64"])
def test_apply_orientation(dtype):
    rng = np.random.default_rng(5)
    for shape in [(3, 4, 5), (3, 4, 5, 2)]:
        array = rng.integers(0, 200, shape).astype(dtype)
        for codes in ALL_CODES[::3]:
            ornt = nio.axcodes2ornt(codes)
            ours = orient.apply_orientation(array, ornt)
            assert ours.dtype == array.dtype
            assert np.array_equal(ours, nio.apply_orientation(array, ornt)), codes
    with pytest.raises(nit.UnsupportedError):
        orient.apply_orientation(np.zeros((2, 3)), nio.axcodes2ornt("RAS"))


@pytest.mark.parametrize(
    "name", ["anatomical.nii", "functional.nii", "example4d.nii.gz", "standard.nii.gz", "test.mgz"]
)
def test_reorient_images(tmp_path, name):
    expected = nibabel.load(DATA / name)
    image = nit.load(DATA / name)
    assert image.axcodes == nibabel.aff2axcodes(expected.affine)

    canonical = image.as_closest_canonical()
    theirs = nibabel.as_closest_canonical(expected)
    assert canonical.in_memory and canonical.shape == theirs.shape
    assert np.allclose(canonical.affine, theirs.affine)
    assert np.array_equal(canonical.numpy(), np.asarray(theirs.dataobj))
    assert canonical.axcodes == ("R", "A", "S")
    assert np.allclose(canonical.header.zooms[:3], theirs.header.get_zooms()[:3], atol=1e-5)
    assert np.allclose(image.reorient().affine, theirs.affine)

    for codes in ("LPS", "SAR", ("P", "I", "L")):
        ornt = nio.ornt_transform(nio.io_orientation(expected.affine), nio.axcodes2ornt(codes))
        theirs = expected.as_reoriented(ornt)
        ours = image.reorient(codes)
        assert ours.axcodes == tuple(codes)
        assert np.allclose(ours.affine, theirs.affine)
        assert np.array_equal(ours.numpy(), np.asarray(theirs.dataobj))

    # Reoriented image saved by niitrous matches nibabel's output when reloaded.
    suffix = ".mgz" if name.endswith(".mgz") else ".nii.gz"
    theirs = expected.as_reoriented(
        nio.ornt_transform(nio.io_orientation(expected.affine), nio.axcodes2ornt("LPS"))
    )
    loaded = nibabel.load(image.reorient("LPS").save(tmp_path / f"lps{suffix}"))
    assert np.allclose(loaded.affine, theirs.affine, atol=1e-4)
    assert np.allclose(loaded.get_fdata(), theirs.get_fdata())
    assert np.allclose(loaded.header.get_zooms(), theirs.header.get_zooms(), atol=1e-5)
    with pytest.raises(nit.UnsupportedError):
        image.reorient("RAX")


def test_enforce_diag():
    affine = np.eye(4)
    affine[0, 1] = 0.1
    image = nit.Image(np.zeros((2, 3, 4), np.int16), affine)
    assert image.as_closest_canonical().shape == (2, 3, 4)
    with pytest.raises(nit.UnsupportedError, match="diagonal"):
        image.as_closest_canonical(enforce_diag=True)
    assert nit.Image(np.zeros((2, 3, 4)), np.eye(4)).as_closest_canonical(True).axcodes == ("R", "A", "S")


def test_squeeze_concat_split():
    rng = np.random.default_rng(2)
    data = rng.integers(0, 100, (3, 4, 5, 1, 1)).astype(np.int16)
    affine = np.diag([2.0, 3.0, 4.0, 1.0])
    squeezed = nit.squeeze(nit.Image(data, affine))
    theirs = nibabel.squeeze_image(nibabel.Nifti1Image(data, affine))
    assert squeezed.shape == theirs.shape == (3, 4, 5)
    assert np.array_equal(squeezed.numpy(), np.asarray(theirs.dataobj))
    assert nit.squeeze(nit.Image(data[..., 0, 0][:, :1, :1], affine)).shape == (3, 1, 1)

    volumes = [rng.integers(0, 100, (3, 4, 5)).astype(np.int16) for _ in range(3)]
    ours = nit.concat([nit.Image(v, affine) for v in volumes])
    theirs = nibabel.concat_images([nibabel.Nifti1Image(v, affine) for v in volumes])
    assert ours.shape == theirs.shape == (3, 4, 5, 3)
    assert np.array_equal(ours.numpy(), np.asarray(theirs.dataobj))
    assert np.array_equal(ours.affine, affine)
    for axis in (0, 1, 2, -1):
        ours = nit.concat([nit.Image(v, affine) for v in volumes], axis=axis)
        theirs = nibabel.concat_images([nibabel.Nifti1Image(v, affine) for v in volumes], axis=axis)
        assert np.array_equal(ours.numpy(), np.asarray(theirs.dataobj)), axis

    parts = nit.four_to_three(nit.concat([nit.Image(v, affine) for v in volumes]))
    assert len(parts) == 3 and all(p.shape == (3, 4, 5) for p in parts)
    assert all(np.array_equal(p.numpy(), v) for p, v in zip(parts, volumes, strict=True))

    other = nit.Image(volumes[0], np.eye(4))
    with pytest.raises(nit.UnsupportedError, match="affine"):
        nit.concat([nit.Image(volumes[0], affine), other])
    assert nit.concat([nit.Image(volumes[0], affine), other], check_affines=False).shape == (3, 4, 5, 2)
    with pytest.raises(nit.UnsupportedError):
        nit.four_to_three(other)
    with pytest.raises(ValueError, match="out of bounds"):
        nit.concat([other, other], axis=3)
    # From files, lazily loaded.
    lazy = nit.load(DATA / "example4d.nii.gz")
    parts = nit.four_to_three(lazy)
    assert np.array_equal(nit.concat(parts).numpy(), lazy.numpy())
