"""Analyze, SPM and MGH images, checked against nibabel."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

import niitrous as nit

nibabel = pytest.importorskip("nibabel")
pytest.importorskip("scipy")  # nibabel reads and writes SPM `.mat` files with it

from nibabel.freesurfer.mghformat import MGHHeader, MGHImage  # noqa: E402

DATA = Path(nibabel.__file__).parent / "tests" / "data"
AFFINE = np.array([[0, -2.0, 0, 30], [3.0, 0, 0, -20], [0, 0, 4.0, 10], [0, 0, 0, 1]])
ANALYZE = {
    "analyze": nibabel.AnalyzeImage,
    "spm99": nibabel.Spm99AnalyzeImage,
    "spm2": nibabel.Spm2AnalyzeImage,
}


def values(dtype, shape=(4, 5, 6)):
    rng = np.random.default_rng(7)
    return rng.integers(0, 100, shape).astype(dtype)


def same_fields(header, expected, skip=()):
    for name in expected.keys():  # noqa: SIM118 - a nibabel header is not a dict
        if name in skip:
            continue
        theirs = np.asarray(expected[name])
        if theirs.dtype.kind == "S":
            assert header[name] == theirs.item().split(b"\x00")[0].decode("latin-1"), name
        else:
            assert np.allclose(header[name], theirs.ravel().astype(float), equal_nan=True), name


@pytest.mark.parametrize("flavor", list(ANALYZE))
@pytest.mark.parametrize("dtype", ["uint8", "int16", "int32", "float32", "float64"])
@pytest.mark.parametrize("endian", ["<", ">"])
def test_reads_analyze_written_by_nibabel(tmp_path, flavor, dtype, endian):
    data = values(dtype)
    cls = ANALYZE[flavor]
    header = cls.header_class(endianness=endian)
    header.set_data_dtype(np.dtype(dtype).type)
    path = tmp_path / "x.img"
    cls(data, AFFINE, header).to_filename(path)
    expected = nibabel.load(path)

    for name in (path, path.with_suffix(".hdr")):
        image = nit.load(name)
        assert image.header.format == "spm2" and image.header.endianness == endian
        assert image.shape == expected.shape and image.dtype == np.dtype(dtype)
        assert np.allclose(image.affine, expected.affine)
        assert image.zooms == expected.header.get_zooms()
        assert np.array_equal(image.numpy(), np.asarray(expected.dataobj))
        assert np.array_equal(image.numpy(scaled=False), expected.dataobj.get_unscaled())
        assert np.array_equal(image.dataobj[1:3, ::2, -1], np.asarray(expected.dataobj)[1:3, ::2, -1])
    raw = nibabel.Spm2AnalyzeHeader.from_fileobj(open(path.with_suffix(".hdr"), "rb"))  # noqa: SIM115
    same_fields(image.header, raw)
    assert image.header.to_bytes() == raw.binaryblock
    assert np.allclose(image.header.best_affine(), raw.get_best_affine())


@pytest.mark.parametrize("flavor", list(ANALYZE))
@pytest.mark.parametrize("name", ["y.img", "y.hdr.gz"])
def test_nibabel_reads_analyze_written_by_niitrous(tmp_path, flavor, name):
    data = values("int16")
    image = nit.Image(data, AFFINE, nit.Header(flavor))
    assert image.header.format == flavor
    path = image.save(tmp_path / name)
    loaded = nibabel.load(path)
    assert np.array_equal(np.asarray(loaded.dataobj), data)
    assert loaded.get_data_dtype() == np.int16
    assert loaded.header.get_zooms() == (3.0, 2.0, 4.0)
    if flavor == "analyze":
        # No `.mat` file, so only the voxel sizes survive, as in nibabel.
        assert not (tmp_path / "y.mat").exists()
        reference = nibabel.AnalyzeImage(data, AFFINE)
        reference.to_filename(tmp_path / "ref.img")
        assert np.allclose(loaded.affine, nibabel.load(tmp_path / "ref.img").affine)
    else:
        assert np.allclose(loaded.affine, AFFINE)
    assert np.allclose(nit.load(path).affine, loaded.affine)


def test_analyze_scaling_and_types(tmp_path):
    data = np.random.default_rng(1).normal(10, 4, (3, 4, 5)).astype(np.float32)
    path = nit.Image(data, AFFINE, nit.Header("spm2")).save(tmp_path / "s.img", dtype="int16")
    loaded = nibabel.load(path)
    assert loaded.get_data_dtype() == np.int16
    assert np.abs(loaded.get_fdata() - data).max() < 1e-3
    assert np.array_equal(nit.load(path).get_fdata(), loaded.get_fdata())

    with pytest.raises(nit.UnsupportedError, match="scaling"):
        nit.Image(data, AFFINE, nit.Header("analyze")).save(tmp_path / "a.img", dtype="int16")
    with pytest.raises(nit.UnsupportedError, match="uint16"):
        nit.Image(values("uint16"), AFFINE, nit.Header("spm2")).save(tmp_path / "u.img")
    # A NIfTI header and an Analyze name make a NIfTI pair.
    pair = nit.Image(values("uint16"), AFFINE).save(tmp_path / "n.img")
    assert nit.load(pair).header.format == "nifti1"
    assert isinstance(nibabel.load(pair), nibabel.Nifti1Pair)


def test_analyze_header():
    raw = (DATA / "analyze.hdr").read_bytes()
    header = nit.Header.from_bytes(raw)
    expected = nibabel.Spm2AnalyzeHeader.from_fileobj(open(DATA / "analyze.hdr", "rb"))  # noqa: SIM115
    assert header.format == "spm2" and header.endianness == expected.endianness
    same_fields(header, expected)
    assert header.shape == expected.get_data_shape()
    assert header.dtype == expected.get_data_dtype().newbyteorder("=")
    assert np.allclose(header.best_affine(), expected.get_best_affine())
    slope, inter = expected.get_slope_inter()
    assert header.slope_inter == (None if slope is None else (slope, inter))

    for flavor, cls in ANALYZE.items():
        ours, theirs = nit.Header(flavor), cls.header_class()
        assert ours.to_bytes() == theirs.binaryblock, flavor
        assert ours.keys() == list(theirs.keys()), flavor
    with pytest.raises(nit.HeaderError, match="NIfTI"):
        header.get_qform()
    with pytest.raises(KeyError):
        header["quatern_b"]
    header["origin"] = [3, 4, 5, 0, 0]
    expected["origin"] = [3, 4, 5, 0, 0]
    assert np.allclose(header.best_affine(), expected.get_best_affine())


def test_reads_mgz():
    path = DATA / "test.mgz"
    expected = nibabel.load(path)
    image = nit.load(path)
    assert image.header.format == "mgh" and image.header.endianness == ">"
    assert image.shape == expected.shape and image.dtype == expected.get_data_dtype().newbyteorder("=")
    assert np.allclose(image.affine, expected.affine)
    assert np.allclose(image.header.zooms, expected.header.get_zooms())
    assert np.array_equal(image.numpy(), np.asarray(expected.dataobj))
    assert np.array_equal(image.get_fdata(), expected.get_fdata())
    assert np.array_equal(image.dataobj[1, ::-1, 2:], np.asarray(expected.dataobj)[1, ::-1, 2:])
    same_fields(image.header, expected.header)
    assert image.header.slope_inter is None
    plain = gzip.decompress(path.read_bytes())
    assert image.header.to_bytes() == plain[:284]
    assert nit.Header.from_bytes(plain[:284]).format == "mgh"


@pytest.mark.parametrize("dtype", ["uint8", "int16", "int32", "float32"])
@pytest.mark.parametrize("shape", [(4, 5, 6), (4, 5, 6, 3)])
@pytest.mark.parametrize("suffix", [".mgh", ".mgz"])
def test_mgh_both_ways(tmp_path, dtype, shape, suffix):
    data = values(dtype, shape)
    header = MGHHeader()
    header.set_data_shape(shape)
    header.set_data_dtype(np.dtype(dtype).type)
    if len(shape) == 4:
        header.set_zooms((1, 1, 1, 2.5))
    theirs = tmp_path / f"theirs{suffix}"
    MGHImage(data, AFFINE, header).to_filename(theirs)
    expected = nibabel.load(theirs)
    image = nit.load(theirs)
    assert image.shape == shape and image.dtype == np.dtype(dtype)
    assert np.array_equal(image.numpy(), data)
    assert np.allclose(image.affine, expected.affine)
    assert np.allclose(image.header.zooms, expected.header.get_zooms())
    same_fields(image.header, expected.header)

    ours = nit.Image(data, AFFINE, nit.Header("mgh"))
    if len(shape) == 4:
        ours.header["tr"] = 2.5
    path = ours.save(tmp_path / f"ours{suffix}")
    loaded = nibabel.load(path)
    assert isinstance(loaded, MGHImage)
    assert loaded.get_data_dtype() == np.dtype(dtype).newbyteorder(">")
    assert np.array_equal(np.asarray(loaded.dataobj), data)
    assert np.allclose(loaded.affine, AFFINE, atol=1e-5)
    assert np.allclose(loaded.header.get_zooms(), expected.header.get_zooms())
    # Round-tripping an MGH/MGZ file preserves the exact bytes.
    copy = nit.load(theirs).save(tmp_path / "copy.mgh")
    plain = gzip.decompress(theirs.read_bytes()) if suffix == ".mgz" else theirs.read_bytes()
    assert copy.read_bytes() == plain[: len(copy.read_bytes())]


def test_conversions(tmp_path):
    source = nit.load(DATA / "anatomical.nii")
    expected = nibabel.load(DATA / "anatomical.nii")
    data = np.asarray(expected.dataobj)

    mgz = source.save(tmp_path / "a.mgz")
    loaded = nibabel.load(mgz)
    assert np.array_equal(np.asarray(loaded.dataobj), data)
    assert np.allclose(loaded.affine, expected.affine, atol=1e-4)
    assert np.allclose(loaded.header.get_zooms(), expected.header.get_zooms(), atol=1e-6)

    back = nit.load(mgz).save(tmp_path / "b.nii.gz")
    loaded = nibabel.load(back)
    assert isinstance(loaded, nibabel.Nifti1Image)
    assert np.array_equal(np.asarray(loaded.dataobj), data)
    assert np.allclose(loaded.affine, expected.affine, atol=1e-4)

    header = source.header.convert("spm2")
    assert header.format == "spm2" and header.shape == source.shape
    assert header["descrip"] == source.header["descrip"]
    assert source.header.convert("nifti2")["sizeof_hdr"] == 540
    assert source.header.convert("nifti1") == source.header
    with pytest.raises(nit.HeaderError):
        source.header.convert("minc")
    with pytest.raises(nit.UnsupportedError):
        nit.Image(np.zeros((2, 2, 2)), np.eye(4)).save(tmp_path / "f64.mgz")
    path = nit.Image(np.ones((2, 2, 2)), np.eye(4)).save(tmp_path / "f32.mgz", dtype="float32")
    assert nibabel.load(path).get_data_dtype() == np.dtype(">f4")
