"""The API surface: argument checking, result classes and the command line. Conversions
themselves are in test_convert.py and test_parity.py."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path

import numpy as np
import pytest

import niitrous as nit
from niitrous import compat
from niitrous._types import Report, Series, SeriesResult, Volume


@pytest.fixture
def dicom_dir(tmp_path) -> Path:
    d = tmp_path / "dicoms"
    d.mkdir()
    return d


def test_version_and_codecs():
    assert nit.__version__ == importlib.metadata.version("niitrous")
    assert nit.HAS_CODECS is True


@pytest.mark.parametrize("call", [
    lambda d, o: nit.scan(d),
    lambda d, o: nit.read(d),
    lambda d, o: nit.convert(d, o),
    lambda d, o: compat.dicom_series_to_nifti(d, o / "x.nii.gz"),
])
def test_directory_without_dicom_files(dicom_dir, tmp_path, call):
    (dicom_dir / "notes.txt").write_text("not a DICOM file")
    with pytest.raises(nit.DicomReadError) as raised:
        call(dicom_dir, tmp_path / "out")
    assert raised.value.code == "NO_DICOM_FILES_FOUND"


def test_unreadable_files_are_reported_not_silently_skipped(series_dir, capfd):
    (series_dir / "empty.dcm").write_bytes(b"")
    (series_dir / "notes.dcm").write_text("not a DICOM file\n" * 20)
    # Cut a slice just before ImagePositionPatient: dicom-rs reads that as a complete,
    # geometry-less object, so only the image SOP class gives the truncation away.
    whole = next(series_dir.glob("slice_*.dcm")).read_bytes()
    (series_dir / "truncated.dcm").write_bytes(whole[: whole.index(b"\x20\x00\x32\x00")])

    assert len(nit.scan(series_dir)) == 1
    err = capfd.readouterr().err
    assert "empty.dcm: empty file" in err
    assert "notes.dcm: not DICOM (no DICM marker)" in err
    assert "truncated.dcm: image header incomplete" in err

    nit.scan(series_dir, log_level="error")
    assert capfd.readouterr().err == ""

    with pytest.raises(nit.DicomReadError, match="empty file"):
        nit.scan(series_dir / "empty.dcm")


def test_missing_input_is_reported_before_anything_else(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope"):
        nit.convert(tmp_path / "nope", tmp_path / "out")
    with pytest.raises(ValueError, match="no input"):
        nit.scan([])


def test_bad_options_fail_before_conversion(dicom_dir, tmp_path):
    with pytest.raises(nit.ConfigError, match="unknown setting `reorient`"):
        nit.convert(dicom_dir, tmp_path / "out", reorient=True)
    with pytest.raises(nit.ConfigError, match="`output_naming`"):
        nit.convert(dicom_dir, tmp_path / "out", naming="{series_description}")
    with pytest.raises(nit.ConfigError, match="`orientation`"):
        nit.read(dicom_dir, orientation="sideways")


def test_exception_hierarchy():
    for cls in (nit.ValidationError, nit.DicomReadError, nit.UnsupportedError, nit.ConfigError):
        assert issubclass(cls, nit.NiitrousError)
    e = nit.ValidationError("msg", "SLICE_INCREMENT_INCONSISTENT", "validate_slice_increment", ["a.dcm"])
    assert (e.code, e.setting, e.files) == (
        "SLICE_INCREMENT_INCONSISTENT", "validate_slice_increment", [Path("a.dcm")],
    )


def _series(uid: str = "1.2.3") -> Series:
    return Series._from_core({
        "uid": uid, "number": 4, "description": "Body Ax 1.0",
        "description_normalized": "body_ax_1.0", "protocol_name": None, "sequence_name": None,
        "modality": "CT", "vendor": "generic", "shape": [2, 2, 2], "files": ["a.dcm", "b.dcm"],
    })


def test_series():
    s = _series()
    assert s.n_files == 2 and s.shape == (2, 2, 2) and s.files[0] == Path("a.dcm")
    assert "files" not in repr(s)


def test_report():
    ok = SeriesResult(_series("1"), path=Path("out/1.nii.gz"))
    bad = SeriesResult(_series("2"), error=nit.ValidationError("too few", "TOO_FEW_SLICES/LOCALIZER"))
    report = Report([ok, bad])
    assert len(report) == 2 and report[0] is ok and list(report) == [ok, bad]
    assert not report.ok and report.paths == [Path("out/1.nii.gz")]
    assert list(report.succeeded) == [ok] and list(report.failed) == [bad]
    assert repr(report) == "<Report: 1 converted, 1 failed>"
    with pytest.raises(nit.ValidationError, match="too few"):
        report.raise_for_errors()
    with pytest.raises(nit.NiitrousError, match="2 of 3 series failed"):
        Report([ok, bad, bad]).raise_for_errors()
    assert report.succeeded.raise_for_errors().ok


def test_volume_to_nibabel():
    pytest.importorskip("nibabel")
    volume = Volume(data=np.zeros((2, 3, 4), dtype=np.int16), affine=np.eye(4))
    image = volume.to_nibabel()
    assert volume.shape == (2, 3, 4) and image.shape == (2, 3, 4)
    assert np.array_equal(image.affine, np.eye(4))


def test_volume_to_image(tmp_path):
    import niitrous as nit

    data = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    affine = np.diag([-2.0, 2.0, 3.0, 1.0])
    image = Volume(data=data, affine=affine).to_image()
    assert isinstance(image, nit.Image) and image.axcodes == ("L", "A", "S")
    assert np.array_equal(image.dataobj, data) and np.array_equal(image.affine, affine)
    back = nit.load(image.reorient("RAS").save(tmp_path / "v.mgz", dtype="int16"))
    assert back.header.format == "mgh" and np.array_equal(back.numpy(), data[::-1])


def test_cli_info(tmp_path, capfd):
    import json

    import niitrous as nit
    from niitrous.cli import main

    path = nit.Image(np.zeros((2, 3, 4), np.float32), np.diag([2.0, 2.0, 2.5, 1.0])).save(
        tmp_path / "x.nii.gz", dtype="int16"
    )
    assert main(["info", str(path)]) == 0
    out = capfd.readouterr().out
    assert "shape        2 x 3 x 4" in out and "orientation  RAS" in out and "nifti1" in out
    assert main(["info", str(path), "--json", "--header"]) == 0
    described = json.loads(capfd.readouterr().out)
    assert described["dtype"] == "int16" and described["zooms"] == [2.0, 2.0, 2.5]
    assert described["header"]["datatype"] == 4 and described["compression"] == "gzip (indexed)"
    assert main(["info", str(tmp_path / "missing.nii")]) == 1
    assert "error" in capfd.readouterr().err


def test_cli(settings_file, capfd):
    from niitrous.cli import main

    assert main(["config", "path"]) == 0
    assert capfd.readouterr().out.strip() == str(settings_file)
    assert main(["config", "init"]) == 0 and settings_file.exists()
    assert main(["config", "init"]) == 1
    assert "already exists" in capfd.readouterr().err
    assert main(["config", "show"]) == 0
    assert '"orientation": "RAS"' in capfd.readouterr().out
    assert main(["convert", "in"]) == 2
    assert main(["scan", "in", "--set", "nope=1"]) == 1
    assert "unknown setting `nope`" in capfd.readouterr().err
    assert main(["--version"]) == 0
