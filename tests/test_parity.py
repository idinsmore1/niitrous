"""niitrous output against dicom2nifti, on dicom2nifti's own test data.

Two references:

- the ground-truth NIfTI files stored next to the test data. Some are older than the
  current dicom2nifti code and no longer match it; those are listed in ``STALE``.
- dicom2nifti itself, run on the same input, when it is installed
  (``uv sync --group bench``).
"""

from __future__ import annotations

import numpy as np
import pytest

import niitrous as nit
from conftest import LEGACY_DATA, parity_cases


def read(*args, **kwargs) -> nit.Volume:
    """``nit.read`` with dicom2nifti's element types, which these tests compare against."""
    return nit.read(*args, narrow_dtype=False, **kwargs)

nibabel = pytest.importorskip("nibabel")

#: Stored ground truth that current dicom2nifti no longer reproduces.
STALE = {
    # Slices are stored in the opposite order; the reoriented file agrees.
    ("ge/anatomical/001", "native"),
    ("ge/anatomical/001_implicit", "native"),
}

#: Where niitrous deliberately gives no b-values and dicom2nifti does: it takes any
#: implicit-VR GE 4D series for diffusion data, this fMRI series included.
NOT_DIFFUSION = {"ge/fmri/001_implicit"}

#: Inputs dicom2nifti's own tests convert with a validation switched off.
OPTIONS = {
    "failing/slicecount/001": {"validate_slicecount": False},
    "failing/sliceincrement/002": {"resample": True},
    "ge/anatomical/001_single_slice": {"validate_slicecount": False},
}


def _params():
    for dicom_dir, truth in parity_cases():
        name = dicom_dir.relative_to(LEGACY_DATA).as_posix()
        if OPTIONS.get(name, {}).get("resample"):
            continue  # compared in test_resampling, with its own rules
        yield pytest.param(name, dicom_dir, truth, id=name)


CASES = list(_params())
pytestmark = pytest.mark.skipif(not CASES, reason="legacy/dicom2nifti checkout not present")


def _assert_same(volume: nit.Volume, image) -> None:
    expected = np.asanyarray(image.dataobj)
    if expected.ndim == 4 and expected.shape[3] == 1 and volume.data.ndim == 3:
        # dicom2nifti keeps a time axis of length one for enhanced Philips files.
        expected = expected[..., 0]
    assert volume.data.shape == expected.shape
    assert volume.data.dtype == expected.dtype
    assert np.array_equal(volume.data, expected)
    assert np.allclose(volume.affine, image.affine, atol=1e-4)


def _assert_same_diffusion(volume: nit.Volume, bvals, bvecs) -> None:
    """``bvals`` and ``bvecs`` (shape ``(n, 3)``) are the reference; None if there is none."""
    if bvals is None:
        assert volume.bvals is None and volume.bvecs is None
        return
    assert volume.bvals is not None and volume.bvecs is not None
    assert volume.bvecs.shape == (volume.shape[3], 3)
    assert np.allclose(volume.bvals, bvals)
    assert np.allclose(volume.bvecs, bvecs)


@pytest.mark.parametrize("orientation", ["native", "LAS"])
@pytest.mark.parametrize(("name", "dicom_dir", "truth"), CASES)
def test_ground_truth(name, dicom_dir, truth, orientation):
    if orientation == "LAS":
        truth = truth.with_name(truth.name.replace("_ground_truth", "_ground_truth_reoriented"))
        if not truth.is_file():
            pytest.skip("no reoriented ground truth for this case")
    volume = read(dicom_dir, orientation=orientation, **OPTIONS.get(name, {}))
    if (name, orientation) in STALE:
        pytest.skip("stored ground truth is out of date; see test_live_dicom2nifti")
    _assert_same(volume, nibabel.load(truth))
    # The .bval/.bvec files sit next to the native ground truth and serve both.
    stem = truth.name.replace("_reoriented", "").removesuffix(".nii.gz")
    bval, bvec = truth.with_name(stem + ".bval"), truth.with_name(stem + ".bvec")
    if bval.is_file() and name not in NOT_DIFFUSION:
        _assert_same_diffusion(volume, np.loadtxt(bval), np.loadtxt(bvec).T)
    else:
        _assert_same_diffusion(volume, None, None)


@pytest.mark.parametrize("reorient", [False, True], ids=["native", "LAS"])
@pytest.mark.parametrize(("name", "dicom_dir", "truth"), CASES)
def test_live_dicom2nifti(name, dicom_dir, truth, reorient, tmp_path):
    dicom2nifti = pytest.importorskip("dicom2nifti")
    import dicom2nifti.settings as legacy_settings

    volume = read(
        dicom_dir, orientation="LAS" if reorient else "native", **OPTIONS.get(name, {})
    )
    try:
        if "validate_slicecount" in OPTIONS.get(name, {}):
            legacy_settings.disable_validate_slicecount()
        output = tmp_path / "legacy.nii.gz"
        legacy = dicom2nifti.dicom_series_to_nifti(
            str(dicom_dir), str(output), reorient_nifti=reorient
        )
    finally:
        legacy_settings.enable_validate_slicecount()
    _assert_same(volume, nibabel.load(output))
    if name in NOT_DIFFUSION:
        assert legacy["BVAL"].tolist() == [0, 0]
        legacy = {}
    _assert_same_diffusion(volume, legacy.get("BVAL"), legacy.get("BVEC"))


# The other checks each input also fails are switched off, as in dicom2nifti's tests.
@pytest.mark.parametrize(
    ("name", "code", "off"),
    [
        ("failing/slicecount/001", "TOO_FEW_SLICES/LOCALIZER", []),
        ("failing/sliceincrement/001", "SLICE_INCREMENT_INCONSISTENT", []),
        ("failing/gantrytilting/001", "NON_CUBICAL_IMAGE/GANTRY_TILT", []),
        # Every slice of this one is dropped as a localizer before the orientation check
        # is reached, in dicom2nifti as well.
        (
            "failing/sliceorientation/001",
            "TOO_FEW_SLICES/LOCALIZER",
            ["validate_slicecount", "validate_orthogonal", "validate_slice_increment"],
        ),
    ],
)
def test_validation_failures(name, code, off):
    with pytest.raises(nit.ValidationError) as raised:
        read(LEGACY_DATA / name, **dict.fromkeys(off, False))
    assert raised.value.code == code
    # Each check has a switch, and the error names it.
    assert raised.value.setting in nit.Settings.fields()


def test_gantry_tilt_converts_when_allowed():
    volume = read(LEGACY_DATA / "failing/gantrytilting/001", validate_orthogonal=False)
    assert volume.data.ndim == 3


def test_not_a_volume():
    with pytest.raises(nit.NiitrousError) as raised:
        read(LEGACY_DATA / "failing/notavolume/001", validate_orthogonal=False)
    assert raised.value.code == "NOT_A_VOLUME"


@pytest.mark.parametrize("name", ["siemens/dti/001", "siemens/dti_classic/001_implicit"])
def test_diffusion_files(name, tmp_path):
    dicom_dir = LEGACY_DATA / name
    truth_bval = np.loadtxt(f"{dicom_dir}_ground_truth.bval")
    truth_bvec = np.loadtxt(f"{dicom_dir}_ground_truth.bvec")

    [result] = nit.convert(dicom_dir, tmp_path / "out")
    assert result.ok
    assert result.bval_path == result.path.with_name(result.path.name.replace(".nii.gz", ".bval"))
    assert result.bvec_path == result.path.with_name(result.path.name.replace(".nii.gz", ".bvec"))
    assert np.allclose(np.loadtxt(result.bval_path), truth_bval)
    assert np.allclose(np.loadtxt(result.bvec_path), truth_bvec)
    # Whole b-values are written without a decimal point, as dicom2nifti wrote them.
    assert result.bval_path.read_text() == "0 1000\n"

    read(dicom_dir).save(tmp_path / "saved.nii.gz")
    assert np.allclose(np.loadtxt(tmp_path / "saved.bval"), truth_bval)
    assert np.allclose(np.loadtxt(tmp_path / "saved.bvec"), truth_bvec)


def test_series_without_diffusion_write_no_bval(tmp_path):
    [result] = nit.convert(LEGACY_DATA / "siemens/fmri/001", tmp_path / "out")
    assert result.ok and result.bval_path is None and result.bvec_path is None
    assert sorted(p.suffix for p in (tmp_path / "out").iterdir()) == [".gz", ".json"]


#: Inputs that need resampling, with the checks to switch off to get there.
RESAMPLED = {
    "failing/gantrytilting/001": ["validate_orthogonal"],
    "failing/sliceincrement/002": ["validate_orthogonal", "validate_slice_increment"],
}


def _assert_resampled_like(volume: nit.Volume, image, padding: float, atol: float = 1e-6) -> None:
    """Check that grid and values match the reference, allowing differences on the outer
    faces where dicom2nifti inconsistently pads due to floating-point rounding while
    niitrous keeps the voxels."""
    expected = np.asanyarray(image.dataobj)
    assert volume.data.shape == expected.shape
    if atol < 1:
        assert volume.data.dtype == expected.dtype
    assert np.allclose(volume.affine, image.affine, atol=1e-4)
    differs = ~np.isclose(volume.data, expected, rtol=1e-9, atol=atol)
    assert np.all(expected[differs] == padding)
    assert not np.any(volume.data[differs] == padding)
    # At most the two faces of the slice stack.
    assert differs.sum() <= 2 * volume.shape[0] * volume.shape[1]


@pytest.mark.parametrize("order", [0, 1, 3])
@pytest.mark.parametrize("padding", [0, -1000])
@pytest.mark.parametrize("name", RESAMPLED)
def test_resampling_like_dicom2nifti(name, padding, order, tmp_path):
    dicom2nifti = pytest.importorskip("dicom2nifti")
    import dicom2nifti.settings as legacy_settings

    off = RESAMPLED[name]
    volume = read(
        LEGACY_DATA / name,
        orientation="LAS",
        resample=True,
        resample_spline_order=order,
        resample_padding=padding,
        **dict.fromkeys(off, False),
    )
    try:
        for check in off:
            getattr(legacy_settings, f"disable_{check}")()
        legacy_settings.enable_resampling()
        legacy_settings.set_resample_spline_interpolation_order(order)
        legacy_settings.set_resample_padding(padding)
        output = tmp_path / "legacy.nii.gz"
        dicom2nifti.dicom_series_to_nifti(str(LEGACY_DATA / name), str(output))
    finally:
        legacy_settings.disable_resampling()
        legacy_settings.set_resample_spline_interpolation_order(0)
        legacy_settings.set_resample_padding(0)
        for check in off:
            getattr(legacy_settings, f"enable_{check}")()
    _assert_resampled_like(volume, nibabel.load(output), padding)


def test_resampling_ground_truth():
    """The stored result of dicom2nifti's own (disabled) resampling test."""
    name = "failing/sliceincrement/002"
    volume = read(
        LEGACY_DATA / name,
        orientation="LAS",
        resample=True,
        resample_spline_order=1,
        resample_padding=0,
        **dict.fromkeys(RESAMPLED[name], False),
    )
    truth = nibabel.load(LEGACY_DATA / f"{name}_ground_truth.nii.gz")
    # The stored file holds the interpolated values as int16; dicom2nifti now keeps
    # them as float64, as niitrous does.
    _assert_resampled_like(volume, truth, 0, atol=1)


def test_resampling_needs_the_checks_off():
    # With the checks on, the tilt is reported, not silently resampled away.
    with pytest.raises(nit.ValidationError) as raised:
        read(LEGACY_DATA / "failing/gantrytilting/001", resample=True)
    assert raised.value.code == "NON_CUBICAL_IMAGE/GANTRY_TILT"


@pytest.mark.parametrize(("name", "dicom_dir", "truth"), CASES)
def test_ras_is_nibabel_canonical(name, dicom_dir, truth):
    """The default RAS output is what nibabel's ``as_closest_canonical`` gives, so
    readers that reorient to RAS (nnU-Net's ``NibabelIOWithReorient``) change nothing."""
    options = OPTIONS.get(name, {})
    ras = read(dicom_dir, **options)
    assert nibabel.aff2axcodes(ras.affine) == ("R", "A", "S")

    # Already canonical: nibabel leaves it alone.
    image = nibabel.Nifti1Image(ras.data, ras.affine)
    assert nibabel.as_closest_canonical(image) is image

    # And it is the canonical form of the volume as acquired.
    native = read(dicom_dir, orientation="native", **options)
    canonical = nibabel.as_closest_canonical(nibabel.Nifti1Image(native.data, native.affine))
    assert np.array_equal(ras.data, np.asanyarray(canonical.dataobj))
    assert np.allclose(ras.affine, canonical.affine, atol=1e-6)
