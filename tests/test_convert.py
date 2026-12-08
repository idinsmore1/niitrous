"""End-to-end conversion of a small synthetic series whose voxels and geometry are known."""

from __future__ import annotations

import json

import numpy as np
import pytest

import niitrous as nit
from conftest import write_series
from niitrous import compat

pytest.importorskip("pydicom")

SLICES, ROWS, COLUMNS = 5, 6, 4


def expected_native() -> np.ndarray:
    pixels = np.arange(SLICES * ROWS * COLUMNS, dtype=np.uint16).reshape(SLICES, ROWS, COLUMNS)
    return pixels.transpose(2, 1, 0)  # (x, y, z)


# DICOM positions are LPS; NIfTI is RAS, so x and y change sign.
NATIVE_AFFINE = np.array([
    [-0.5, 0, 0, -10],
    [0, -0.75, 0, -20],
    [0, 0, 2, 30],
    [0, 0, 0, 1],
])


def test_scan(series_dir):
    [series] = nit.scan(series_dir)
    assert series.description == "Body Ax 1.0"
    assert series.description_normalized == "body_ax_1.0"
    assert (series.number, series.modality, series.vendor) == (7, "MR", "generic")
    assert series.shape == (COLUMNS, ROWS, SLICES)
    assert series.n_files == SLICES


def test_read_native(series_dir):
    volume = nit.read(series_dir, orientation="native")
    # Stored as uint16, but every value fits in uint8.
    assert volume.data.dtype == np.uint8
    assert np.array_equal(volume.data, expected_native())
    assert np.allclose(volume.affine, NATIVE_AFFINE)
    assert volume.tr_te == (2000.0, 30.0)
    assert repr(volume) == "Volume(shape=(4, 6, 5), dtype=uint8)"


def test_narrow_dtype(series_dir):
    kept = nit.read(series_dir, orientation="native", narrow_dtype=False)
    assert kept.data.dtype == np.uint16
    assert np.array_equal(kept.data, expected_native())


def test_read_reoriented(series_dir):
    # Native is already left-to-right in x; LAS needs y flipped, RAS x as well.
    las = nit.read(series_dir, orientation="LAS")
    assert np.array_equal(las.data, expected_native()[:, ::-1, :])
    assert np.allclose(las.affine, [
        [-0.5, 0, 0, -10],
        [0, 0.75, 0, -20 - 0.75 * (ROWS - 1)],
        [0, 0, 2, 30],
        [0, 0, 0, 1],
    ])
    ras = nit.read(series_dir)  # the default
    assert np.array_equal(ras.data, expected_native()[::-1, ::-1, :])
    assert np.allclose(np.diag(ras.affine), [0.5, 0.75, 2, 1])
    assert np.allclose(ras.affine[:3, 3], [-10 - 0.5 * (COLUMNS - 1), -20 - 0.75 * (ROWS - 1), 30])


def test_rescale_gives_floats(tmp_path):
    pixels = write_series(tmp_path / "d", rescale=(0.5, -10.0))
    volume = nit.read(tmp_path / "d", orientation="native")
    assert volume.data.dtype == np.float64
    assert np.array_equal(volume.data, pixels.transpose(2, 1, 0) * 0.5 - 10.0)


def test_fractional_rescale_is_stored_as_integers_with_a_slope(tmp_path):
    nibabel = pytest.importorskip("nibabel")
    pixels = write_series(tmp_path / "d", rescale=(0.5, -10.0))
    volume = nit.read(tmp_path / "d", orientation="native")
    assert volume.data.dtype == np.float64  # in memory: the rescaled values
    assert volume.rescale == (0.5, -10.0)
    expected = pixels.transpose(2, 1, 0) * 0.5 - 10.0
    [result] = nit.convert(tmp_path / "d", tmp_path / "out", orientation="native")
    for path in (result.path, volume.save(tmp_path / "v.nii.gz")):
        image = nit.load(path)
        assert image.dtype == np.uint8  # the stored integers, 0 to 119
        assert (image.header["scl_slope"], image.header["scl_inter"]) == (0.5, -10.0)
        assert np.array_equal(image.numpy(scaled=False), pixels.transpose(2, 1, 0))
        assert np.array_equal(image.numpy(), expected)
        assert np.array_equal(nibabel.load(path).get_fdata(), expected)
    floats = volume.save(tmp_path / "f.nii.gz", integer_scaling=False)
    assert nit.load(floats).dtype == np.float64
    [result] = nit.convert(tmp_path / "d", tmp_path / "f", integer_scaling=False)
    assert nit.load(result.path).dtype == np.float64


def test_whole_number_rescale_is_stored_as_integers(tmp_path):
    # CT-style rescaling: pydicom gives float64, every value a whole number.
    pixels = write_series(tmp_path / "d", rescale=(1.0, -1024.0))
    expected = pixels.transpose(2, 1, 0).astype(np.int64) - 1024
    volume = nit.read(tmp_path / "d", orientation="native")
    assert volume.data.dtype == np.int16
    assert np.array_equal(volume.data, expected)
    [result] = nit.convert(tmp_path / "d", tmp_path / "out")
    assert nit.load(result.path).dtype == np.int16
    legacy = nit.read(tmp_path / "d", orientation="native", narrow_dtype=False)
    assert legacy.data.dtype == np.float64
    assert np.array_equal(legacy.data, expected)
    # Whole-number rescaling is never written as integers with a slope: with
    # narrowing off, the file keeps dicom2nifti's float64.
    [kept] = nit.convert(tmp_path / "d", tmp_path / "kept", narrow_dtype=False)
    image = nit.load(kept.path)
    assert image.dtype == np.float64
    assert (image.header["scl_slope"], image.header["scl_inter"]) == (1.0, 0.0)


def test_too_few_slices(tmp_path):
    write_series(tmp_path / "d", slices=3)
    with pytest.raises(nit.ValidationError) as raised:
        nit.read(tmp_path / "d")
    error = raised.value
    assert error.code == "TOO_FEW_SLICES/LOCALIZER"
    assert error.setting == "validate_slicecount"
    assert "validate_slicecount" in str(error) and len(error.files) == 3
    assert nit.read(tmp_path / "d", validate_slicecount=False).shape == (COLUMNS, ROWS, 3)
    assert nit.read(tmp_path / "d", strict=False).shape == (COLUMNS, ROWS, 3)


def test_missing_slice(tmp_path):
    write_series(tmp_path / "d", slices=6, skip_slice=3)
    with pytest.raises(nit.ValidationError) as raised:
        nit.read(tmp_path / "d")
    assert raised.value.code == "SLICE_INCREMENT_INCONSISTENT"
    assert raised.value.setting == "validate_slice_increment"


def test_several_series_need_a_choice(tmp_path):
    write_series(tmp_path / "a", uid="1.2.826.0.1.3680043.8.498.1")
    write_series(tmp_path / "b", uid="1.2.826.0.1.3680043.8.498.2", description="Sag T2")
    series = nit.scan(tmp_path)
    assert sorted(s.description_normalized for s in series) == ["body_ax_1.0", "sag_t2"]
    with pytest.raises(nit.UnsupportedError, match="Specify one with `series_uid`"):
        nit.read(tmp_path)
    assert nit.read(tmp_path, series=series[0]).shape == (COLUMNS, ROWS, SLICES)
    assert nit.read(tmp_path, series=series[1].uid).shape == (COLUMNS, ROWS, SLICES)
    assert series[0].read().shape == (COLUMNS, ROWS, SLICES)


def test_convert_writes_nifti_and_sidecar(series_dir, tmp_path):
    nibabel = pytest.importorskip("nibabel")
    calls = []
    report = nit.convert(series_dir, tmp_path / "out", progress=lambda *a: calls.append(a))
    assert report.ok and len(report) == 1 and calls == [(1, 1)]
    [result] = report
    assert result.path == tmp_path / "out" / "7_body_ax_1.0.nii.gz"
    assert result.sidecar_path == tmp_path / "out" / "7_body_ax_1.0.json"

    image = nibabel.load(result.path)
    assert np.array_equal(np.asanyarray(image.dataobj), expected_native()[::-1, ::-1, :])
    assert image.header["pixdim"][4] == 2.0  # TR, in seconds
    assert image.header["sform_code"] == 2

    sidecar = json.loads(result.sidecar_path.read_text())
    assert sidecar["series_description_normalized"] == "body_ax_1.0"
    assert sidecar["niitrous"]["orientation"] == "RAS"
    assert sidecar["niitrous"]["shape"] == [COLUMNS, ROWS, SLICES]
    assert sidecar["niitrous"]["n_files"] == SLICES
    # Constant headers once, varying ones as a list in slice order.
    assert sidecar["dicom"]["SeriesDescription"] == "Body Ax 1.0"
    assert sidecar["dicom"]["PatientName"] == "Doe^Jane"
    assert sidecar["dicom"]["PixelSpacing"] == [0.75, 0.5]
    assert sidecar["dicom_per_instance"]["InstanceNumber"] == [1, 2, 3, 4, 5]
    assert sidecar["dicom_per_instance"]["ImagePositionPatient"][4] == [10.0, 20.0, 38.0]
    assert "PixelData" not in sidecar["dicom"] and "PixelData" not in sidecar["dicom_per_instance"]


def test_convert_options(series_dir, tmp_path):
    report = nit.convert(
        series_dir,
        tmp_path / "out",
        naming="{modality}_{series_uid}",
        compression="none",
        sidecar_deidentify=True,
        sidecar_exclude=["Manufacturer"],
        sidecar_per_instance=False,
    )
    [result] = report
    assert result.path.name == "mr_1.2.826.0.1.3680043.8.498.1.nii"
    sidecar = json.loads(result.sidecar_path.read_text())
    assert "PatientName" not in sidecar["dicom"] and "PatientID" not in sidecar["dicom"]
    assert "Manufacturer" not in sidecar["dicom"]
    assert "dicom_per_instance" not in sidecar

    [bare] = nit.convert(series_dir, tmp_path / "bare", sidecar=False)
    assert bare.sidecar_path is None
    assert [p.name for p in (tmp_path / "bare").iterdir()] == ["7_body_ax_1.0.nii.gz"]


def test_convert_reports_failures_per_series(tmp_path):
    write_series(tmp_path / "in" / "good")
    write_series(tmp_path / "in" / "bad", uid="1.2.826.0.1.3680043.8.498.2", slices=2, description="Scout")
    report = nit.convert(tmp_path / "in", tmp_path / "out")
    assert not report.ok and len(report.succeeded) == 1 and len(report.failed) == 1
    assert isinstance(report.failed[0].error, nit.ValidationError)
    assert report.failed[0].path is None
    assert report.paths == [tmp_path / "out" / "7_body_ax_1.0.nii.gz"]
    with pytest.raises(nit.ValidationError):
        report.raise_for_errors()
    with pytest.raises(nit.ValidationError):
        nit.convert(tmp_path / "in", tmp_path / "out2", on_error="raise")


def test_convert_raises_when_the_only_series_fails(tmp_path):
    write_series(tmp_path / "in", slices=2, description="Scout")
    with pytest.raises(nit.ValidationError):
        nit.convert(tmp_path / "in", tmp_path / "out")
    report = nit.convert(tmp_path / "in", tmp_path / "out", on_error="skip")
    assert not report.ok and len(report.failed) == 1


def test_same_name_series_do_not_overwrite_each_other(tmp_path):
    write_series(tmp_path / "in" / "a")
    write_series(tmp_path / "in" / "b", uid="1.2.826.0.1.3680043.8.498.2")
    report = nit.convert(tmp_path / "in", tmp_path / "out", sidecar=False)
    assert sorted(p.name for p in report.paths) == [
        "7_body_ax_1.0.nii.gz",
        "7_body_ax_1.0_2.nii.gz",
    ]


def test_progress_errors_propagate(series_dir, tmp_path):
    def boom(done, total):
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        nit.convert(series_dir, tmp_path / "out", progress=boom)


def test_volume_save_round_trip(series_dir, tmp_path):
    nibabel = pytest.importorskip("nibabel")
    volume = nit.read(series_dir)
    path = volume.save(tmp_path / "saved")
    assert path == tmp_path / "saved.nii.gz"
    assert json.loads((tmp_path / "saved.json").read_text()) == volume.meta
    image = nibabel.load(path)
    assert np.array_equal(np.asanyarray(image.dataobj), volume.data)
    assert np.allclose(image.affine, volume.affine)

    plain = volume.save(tmp_path / "plain.nii", sidecar=False)
    assert plain.read_bytes()[:4] == (348).to_bytes(4, "little")
    assert not (tmp_path / "plain.json").exists()

    # A volume built by hand, in C order and a different dtype, saves too.
    made = nit.Volume(data=np.arange(24, dtype=np.float32).reshape(2, 3, 4), affine=np.eye(4))
    loaded = nibabel.load(made.save(tmp_path / "made.nii.gz"))
    assert np.array_equal(np.asanyarray(loaded.dataobj), made.data)
    # Every element type NIfTI stores, and both gzip layouts, read back in nibabel.
    for dtype in ("int64", "uint64", "complex64", "complex128"):
        values = (np.arange(8).reshape(2, 2, 2) * (1 + 2j if "complex" in dtype else 3)).astype(dtype)
        for indexed in (True, False):
            written = nit.Volume(data=values, affine=np.eye(4)).save(
                tmp_path / f"{dtype}-{indexed}.nii.gz", gzip_indexed=indexed
            )
            loaded = nibabel.load(written)
            assert loaded.get_data_dtype() == values.dtype
            assert np.array_equal(np.asanyarray(loaded.dataobj), values)
    with pytest.raises(TypeError, match="float16"):
        nit.Volume(data=np.zeros((2, 2, 2), dtype=np.float16), affine=np.eye(4)).save(tmp_path / "c")


def test_indexed_gzip_is_ordinary_gzip(tmp_path):
    """The default `.nii.gz` layout is many gzip members; other tools read it as one file."""
    import gzip
    import subprocess

    nibabel = pytest.importorskip("nibabel")
    # Larger than one 1 MiB block, so the file has several members.
    data = (np.arange(160 * 160 * 60, dtype=np.int32) % 4099).astype(np.int16).reshape(160, 160, 60)
    volume = nit.Volume(data=data, affine=np.diag([2.0, 2.0, 3.0, 1.0]))
    indexed = volume.save(tmp_path / "indexed.nii.gz")
    single = volume.save(tmp_path / "single.nii.gz", gzip_indexed=False)
    plain = volume.save(tmp_path / "plain.nii")

    raw = indexed.read_bytes()
    assert raw.count(b"\x1f\x8b\x08\x04") >= 3 and raw[12:14] == b"NT"
    assert single.read_bytes()[:4] == b"\x1f\x8b\x08\x00"
    assert gzip.decompress(raw) == gzip.decompress(single.read_bytes()) == plain.read_bytes()
    for path in (indexed, single):
        loaded = nibabel.load(path)
        assert np.array_equal(np.asanyarray(loaded.dataobj), data)
        assert np.allclose(loaded.affine, volume.affine)
    system = subprocess.run(["gzip", "-dc", indexed], capture_output=True, check=False)
    if system.returncode == 0:  # no gzip on some Windows runners
        assert system.stdout == plain.read_bytes()


@pytest.mark.skipif(not nit.HAS_ZSTD, reason="built without zstd")
def test_zstd_output(tmp_path):
    nibabel = pytest.importorskip("nibabel")
    data = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    volume = nit.Volume(data=data, affine=np.eye(4))
    named = volume.save(tmp_path / "named.nii.zst")
    by_setting = volume.save(tmp_path / "setting", compression="zstd", zstd_level=19)
    assert by_setting.name == "setting.nii.zst"
    for path in (named, by_setting):
        assert path.read_bytes()[:4] == b"\x28\xb5\x2f\xfd"
        try:
            loaded = nibabel.load(path)
        except Exception as error:  # nibabel needs Python 3.14 or backports.zstd for .zst
            pytest.skip(f"nibabel cannot read zstd here: {error}")
        assert np.array_equal(np.asanyarray(loaded.dataobj), data)


def test_compat(series_dir, tmp_path):
    pytest.importorskip("nibabel")
    result = compat.dicom_series_to_nifti(series_dir, tmp_path / "x.nii.gz", reorient_nifti=False)
    assert result["NII_FILE"] == str(tmp_path / "x.nii.gz")
    assert np.array_equal(np.asanyarray(result["NII"].dataobj), expected_native())
    assert not (tmp_path / "x.json").exists()

    assert compat.convert_directory(series_dir, tmp_path / "out") is None
    # dicom2nifti's file names: periods dropped.
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["7_body_ax_10.nii.gz"]


def test_resampling_a_tilted_series(tmp_path):
    pixels = write_series(tmp_path / "d", tilt=0.75)  # one row per slice
    with pytest.raises(nit.ValidationError) as raised:
        nit.read(tmp_path / "d")
    assert raised.value.code == "NON_CUBICAL_IMAGE/GANTRY_TILT"

    tilted = nit.read(tmp_path / "d", validate_orthogonal=False)
    assert tilted.shape == (COLUMNS, ROWS, SLICES)
    assert tilted.affine[1, 2] != 0  # sheared: z steps also move along y

    volume = nit.read(tmp_path / "d", validate_orthogonal=False, resample=True, resample_padding=9999)
    assert volume.data.dtype == np.uint16
    # The grid is orthogonal again and still RAS.
    off_diagonal = volume.affine[:3, :3] - np.diag(np.diag(volume.affine[:3, :3]))
    assert np.allclose(off_diagonal, 0)
    assert volume.affine[0, 0] > 0 and volume.affine[1, 1] > 0 and volume.affine[2, 2] > 0
    # Resampling extends the y dimension to fit the tilted stack, padding empty corners.
    assert volume.shape[0] == COLUMNS and volume.shape[1] > ROWS
    assert (volume.data == 9999).any()
    # Nearest-neighbor resampling introduces no new intensity values.
    assert set(np.unique(volume.data)) <= set(pixels.ravel()) | {9999}
    assert volume.meta["niitrous"]["shape"] == list(volume.shape)


def test_resampling_fills_a_missing_slice(tmp_path):
    pixels = write_series(tmp_path / "d", slices=6, skip_slice=3)
    options = {"validate_slice_increment": False, "resample": True}

    # Without resampling, the gap is ignored and the five slices are stacked as if evenly spaced.
    assert nit.read(tmp_path / "d", validate_slice_increment=False).shape == (COLUMNS, ROWS, 5)

    # With resampling, linear interpolation fills the missing slice with the mean of its
    # two neighbors, recovering the exact original values for this linear ramp.
    volume = nit.read(tmp_path / "d", resample_spline_order=1, **options)
    assert volume.shape == (COLUMNS, ROWS, 6)
    assert np.allclose(np.diag(volume.affine), [0.5, 0.75, 2, 1])
    assert np.array_equal(volume.data, pixels.transpose(2, 1, 0)[::-1, ::-1, :])

    # Nearest-neighbor resampling duplicates an adjacent slice into the gap instead.
    nearest = nit.read(tmp_path / "d", **options)
    assert np.array_equal(nearest.data[:, :, [0, 1, 2, 4, 5]], volume.data[:, :, [0, 1, 2, 4, 5]])
    assert not np.array_equal(nearest.data[:, :, 3], volume.data[:, :, 3])


def test_convert_to_a_file_path(series_dir, tmp_path):
    nibabel = pytest.importorskip("nibabel")
    out = tmp_path / "new" / "dir" / "scan.nii.gz"
    # Use the exact output path, ignoring the naming template.
    [result] = nit.convert(series_dir, out, naming="{series_uid}")
    assert result.path == out and out.is_file()
    assert result.sidecar_path == out.with_name("scan.json") and result.sidecar_path.is_file()
    assert sorted(p.name for p in out.parent.iterdir()) == ["scan.json", "scan.nii.gz"]
    assert nibabel.load(out).shape == (COLUMNS, ROWS, SLICES)


def test_convert_file_path_extension_sets_compression(series_dir, tmp_path):
    plain = tmp_path / "scan.nii"
    [result] = nit.convert(series_dir, plain, sidecar=False)  # gzip is the default
    assert result.path == plain
    assert plain.read_bytes()[:4] == (348).to_bytes(4, "little")  # not gzipped

    packed = tmp_path / "scan.nii.gz"
    nit.convert(series_dir, packed, sidecar=False, compression="none")
    assert packed.read_bytes()[:2] == b"\x1f\x8b"


def test_convert_file_path_needs_one_series(tmp_path):
    write_series(tmp_path / "in" / "a", uid="1.2.3.1")
    write_series(tmp_path / "in" / "b", uid="1.2.3.2")
    with pytest.raises(nit.UnsupportedError, match="contains 2 series"):
        nit.convert(tmp_path / "in", tmp_path / "scan.nii.gz")
    assert not (tmp_path / "scan.nii.gz").exists()


def test_convert_to_a_directory_named_like_a_file(series_dir, tmp_path):
    out = tmp_path / "odd.nii"
    out.mkdir()
    [result] = nit.convert(series_dir, out)
    assert result.path == out / "7_body_ax_1.0.nii.gz"


def test_reference_dicom_convert_and_volume_save(series_dir, tmp_path):
    import pydicom

    # Disabled by default.
    [default_res] = nit.convert(series_dir, tmp_path / "default")
    assert default_res.reference_dicom_path is None
    assert not (tmp_path / "default" / "7_body_ax_1.0.dcm").exists()

    # Enabled via convert(): writes <stem>.dcm next to NIfTI and JSON.
    [res] = nit.convert(series_dir, tmp_path / "out", reference_dicom=True)
    assert res.reference_dicom_path == tmp_path / "out" / "7_body_ax_1.0.dcm"
    assert res.reference_dicom_path.is_file()

    ds = pydicom.dcmread(res.reference_dicom_path)
    assert ds.file_meta.TransferSyntaxUID == pydicom.uid.ExplicitVRLittleEndian
    assert "PixelData" not in ds
    assert ds.SeriesDescription == "Body Ax 1.0"
    assert ds.PatientName == "Doe^Jane"
    assert ds.Modality == "MR"

    # Single-file output path matches the stem too.
    single = tmp_path / "single" / "sub-01_T1w.nii.gz"
    [single_res] = nit.convert(series_dir, single, reference_dicom=True)
    assert single_res.reference_dicom_path == single.with_name("sub-01_T1w.dcm")
    assert single_res.reference_dicom_path.is_file()

    # Honors sidecar_deidentify and sidecar_exclude.
    [deid_res] = nit.convert(
        series_dir,
        tmp_path / "deid",
        reference_dicom=True,
        sidecar_deidentify=True,
        sidecar_exclude=["SeriesDescription"],
    )
    deid_ds = pydicom.dcmread(deid_res.reference_dicom_path)
    assert "PatientName" not in deid_ds and "PatientID" not in deid_ds
    assert "SeriesDescription" not in deid_ds
    assert deid_ds.Modality == "MR"

    # In-memory read() + Volume.save().
    assert nit.read(series_dir).reference_dicom is None
    vol = nit.read(series_dir, reference_dicom=True)
    assert isinstance(vol.reference_dicom, bytes) and len(vol.reference_dicom) > 0
    saved = vol.save(tmp_path / "vol_scan.nii.gz")
    ref_path = saved.with_name("vol_scan.dcm")
    assert ref_path.is_file()
    assert pydicom.dcmread(ref_path).SeriesDescription == "Body Ax 1.0"

    # Can suppress writing it on save() even if populated on Volume.
    vol.save(tmp_path / "vol_no_ref.nii.gz", reference_dicom=False)
    assert not (tmp_path / "vol_no_ref.dcm").exists()


def test_sidecar_and_reference_naming(series_dir, tmp_path):
    [res] = nit.convert(
        series_dir,
        tmp_path / "out",
        reference_dicom=True,
        sidecar_naming="meta_{series_number}",
        reference_naming="ref",
    )
    assert res.path == tmp_path / "out" / "7_body_ax_1.0.nii.gz"
    assert res.sidecar_path == tmp_path / "out" / "meta_7.json"
    assert res.reference_dicom_path == tmp_path / "out" / "ref.dcm"
    assert res.sidecar_path.is_file() and res.reference_dicom_path.is_file()

    with pytest.raises(nit.ConfigError, match="sidecar_naming"):
        nit.convert(series_dir, tmp_path / "bad", sidecar_naming="{nope}")
