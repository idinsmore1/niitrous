"""niitrous output against dicom2nifti, on dicom2nifti's own test data.

Two references:

- the ground-truth NIfTI files stored next to the test data. Some are older than the
  current dicom2nifti code and no longer match it; those are listed in ``STALE``.
- dicom2nifti itself, run on the same input, when it is installed
  (``uv sync --group bench``).

Series kinds that are not ported yet are expected to raise ``NotImplementedError``;
``xfail_strict`` turns an unexpected pass into a failure, so each kind must be taken out
of ``NOT_PORTED`` as its code path lands.
"""

from __future__ import annotations

import numpy as np
import pytest

import niitrous as nt
from conftest import LEGACY_DATA, parity_cases

nibabel = pytest.importorskip("nibabel")

#: Still to port: resampling, which the one sliceincrement case with a ground truth needs.
NOT_PORTED = ("failing/sliceincrement/002",)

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
    "failing/sliceincrement/002": {
        "validate_orthogonal": False,
        "validate_slice_increment": False,
        "resample": True,
        "resample_padding": 0,
        "resample_spline_order": 1,
    },
    "ge/anatomical/001_single_slice": {"validate_slicecount": False},
}


def _params():
    for dicom_dir, truth in parity_cases():
        name = dicom_dir.relative_to(LEGACY_DATA).as_posix()
        marks = []
        if name.startswith(NOT_PORTED):
            marks.append(pytest.mark.xfail(raises=NotImplementedError, reason="not ported yet"))
        yield pytest.param(name, dicom_dir, truth, id=name, marks=marks)


CASES = list(_params())
pytestmark = pytest.mark.skipif(not CASES, reason="legacy/dicom2nifti checkout not present")


def _assert_same(volume: nt.Volume, image) -> None:
    expected = np.asanyarray(image.dataobj)
    if expected.ndim == 4 and expected.shape[3] == 1 and volume.data.ndim == 3:
        # dicom2nifti keeps a time axis of length one for enhanced Philips files.
        expected = expected[..., 0]
    assert volume.data.shape == expected.shape
    assert volume.data.dtype == expected.dtype
    assert np.array_equal(volume.data, expected)
    assert np.allclose(volume.affine, image.affine, atol=1e-4)


def _assert_same_diffusion(volume: nt.Volume, bvals, bvecs) -> None:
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
    volume = nt.read(dicom_dir, orientation=orientation, **OPTIONS.get(name, {}))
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

    volume = nt.read(
        dicom_dir, orientation="LAS" if reorient else "native", **OPTIONS.get(name, {})
    )
    if OPTIONS.get(name, {}).get("resample"):
        pytest.skip("dicom2nifti's own test of this case is disabled as unreliable")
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
    with pytest.raises(nt.ValidationError) as raised:
        nt.read(LEGACY_DATA / name, **dict.fromkeys(off, False))
    assert raised.value.code == code
    # Each check has a switch, and the error names it.
    assert raised.value.setting in nt.Settings.fields()


def test_gantry_tilt_converts_when_allowed():
    volume = nt.read(LEGACY_DATA / "failing/gantrytilting/001", validate_orthogonal=False)
    assert volume.data.ndim == 3


def test_not_a_volume():
    with pytest.raises(nt.NiitrousError) as raised:
        nt.read(LEGACY_DATA / "failing/notavolume/001", validate_orthogonal=False)
    assert raised.value.code == "NOT_A_VOLUME"


@pytest.mark.parametrize("name", ["siemens/dti/001", "siemens/dti_classic/001_implicit"])
def test_diffusion_files(name, tmp_path):
    dicom_dir = LEGACY_DATA / name
    truth_bval = np.loadtxt(f"{dicom_dir}_ground_truth.bval")
    truth_bvec = np.loadtxt(f"{dicom_dir}_ground_truth.bvec")

    [result] = nt.convert(dicom_dir, tmp_path / "out")
    assert result.ok
    assert result.bval_path == result.path.with_name(result.path.name.replace(".nii.gz", ".bval"))
    assert result.bvec_path == result.path.with_name(result.path.name.replace(".nii.gz", ".bvec"))
    assert np.allclose(np.loadtxt(result.bval_path), truth_bval)
    assert np.allclose(np.loadtxt(result.bvec_path), truth_bvec)
    # Whole b-values are written without a decimal point, as dicom2nifti wrote them.
    assert result.bval_path.read_text() == "0 1000\n"

    nt.read(dicom_dir).save(tmp_path / "saved.nii.gz")
    assert np.allclose(np.loadtxt(tmp_path / "saved.bval"), truth_bval)
    assert np.allclose(np.loadtxt(tmp_path / "saved.bvec"), truth_bvec)


def test_series_without_diffusion_write_no_bval(tmp_path):
    [result] = nt.convert(LEGACY_DATA / "siemens/fmri/001", tmp_path / "out")
    assert result.ok and result.bval_path is None and result.bvec_path is None
    assert sorted(p.suffix for p in (tmp_path / "out").iterdir()) == [".gz", ".json"]
