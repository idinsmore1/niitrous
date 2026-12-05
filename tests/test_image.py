"""Reading and writing images, checked against nibabel."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

import niitrous as nit

nibabel = pytest.importorskip("nibabel")

DATA = Path(nibabel.__file__).parent / "tests" / "data"
NIFTI_FILES = [
    "anatomical.nii",
    "functional.nii",
    "example4d.nii.gz",
    "example_nifti2.nii.gz",
    "standard.nii.gz",
    "reoriented_anat_moved.nii",
    "resampled_anat_moved.nii",
    "row_major.dconn.nii",
]


def reference(path):
    """The file as a plain NIfTI image in nibabel, whatever else it may also be."""
    for cls in (nibabel.Nifti1Image, nibabel.Nifti2Image):
        try:
            return cls.from_filename(path)
        except Exception:  # noqa: PERF203 - the wrong class for this file
            continue
    raise AssertionError(f"nibabel cannot read {path}")


def same_field(ours, theirs):
    theirs = np.asarray(theirs)
    if theirs.dtype.kind == "S":
        return ours == theirs.item().split(b"\x00")[0].decode("latin-1")
    return np.allclose(np.asarray(ours, dtype=np.float64), theirs.astype(np.float64), equal_nan=True)


# nibabel moves these out of a loaded image's header and into its array proxy, leaving
# zero and NaN behind; niitrous keeps what the file says. The proxies are compared.
MOVED_TO_PROXY = ("vox_offset", "scl_slope", "scl_inter")


def assert_same_header(header, expected, skip=()):
    for name in expected.keys():  # noqa: SIM118 - a nibabel header is not a dict
        if name in ("unused_str", "eol_check") or name in skip:
            continue
        assert name in header, name
        assert same_field(header[name], expected[name]), (name, header[name], expected[name])
    assert header.shape == expected.get_data_shape()
    assert header.dtype == expected.get_data_dtype().newbyteorder("=")
    assert np.allclose(header.zooms, expected.get_zooms())
    assert np.allclose(header.get_sform(), expected.get_sform(), atol=1e-6)
    assert np.allclose(header.get_qform(), expected.get_qform(), atol=1e-5)
    assert np.allclose(header.best_affine(), expected.get_best_affine(), atol=1e-5)
    if "scl_slope" not in skip:
        slope, inter = expected.get_slope_inter()
        assert header.slope_inter == (None if slope is None else (slope, inter))
    assert header.units == expected.get_xyzt_units()
    assert header.endianness == expected.endianness


@pytest.mark.parametrize("name", NIFTI_FILES)
def test_reads_what_nibabel_reads(name):
    path = DATA / name
    if not path.exists():
        pytest.skip(f"this nibabel has no {name}")
    expected = reference(path)
    image = nit.load(path)

    assert not image.in_memory
    assert image.shape == expected.shape
    assert image.ndim == expected.ndim
    assert image.dtype == expected.get_data_dtype().newbyteorder("=")
    assert np.allclose(image.affine, expected.affine, atol=1e-5)
    assert image.header.format == ("nifti2" if isinstance(expected, nibabel.Nifti2Image) else "nifti1")
    assert_same_header(image.header, expected.header, skip=MOVED_TO_PROXY)
    assert [code for code, _ in image.extensions] == [e.get_code() for e in expected.header.extensions]

    stored = expected.dataobj.get_unscaled()
    unscaled = image.numpy(scaled=False)
    assert unscaled.dtype == stored.dtype.newbyteorder("=") and unscaled.flags.f_contiguous
    assert np.array_equal(unscaled, stored, equal_nan=True)
    assert np.array_equal(image.dataobj.unscaled(), stored, equal_nan=True)

    scaled = np.asarray(expected.dataobj)
    for ours in (image.numpy(), np.asarray(image.dataobj)):
        assert ours.dtype == scaled.dtype.newbyteorder("=")
        assert np.array_equal(ours, scaled, equal_nan=True)
    assert np.array_equal(image.get_fdata(), expected.get_fdata(), equal_nan=True)
    single = image.get_fdata(dtype=np.float32)
    assert single.dtype == np.float32
    assert np.array_equal(single, expected.get_fdata(dtype=np.float32), equal_nan=True)
    assert np.array_equal(image.numpy(np.int32), scaled.astype(np.int32))

    proxy = image.dataobj
    assert proxy.is_proxy and proxy.shape == expected.shape and proxy.ndim == expected.ndim
    assert proxy.offset == expected.dataobj.offset
    assert (proxy.slope, proxy.inter) == (expected.dataobj.slope, expected.dataobj.inter)
    index = tuple(slice(None, None, 2) if axis == 0 else n // 2 for axis, n in enumerate(expected.shape))
    assert np.array_equal(proxy[index], scaled[index], equal_nan=True)


@pytest.mark.parametrize("name", ["nifti1.hdr", "nifti2.hdr", "anatomical.nii", "example4d.nii.gz", "example_nifti2.nii.gz"])
def test_header_bytes(name):
    path = DATA / name
    import gzip

    raw = gzip.decompress(path.read_bytes()) if name.endswith(".gz") else path.read_bytes()
    second = "2" in name
    if name.endswith(".hdr"):
        cls = nibabel.nifti2.Nifti2PairHeader if second else nibabel.nifti1.Nifti1PairHeader
    else:
        cls = nibabel.Nifti2Header if second else nibabel.Nifti1Header
    expected = cls(raw[: 540 if second else 348], check=False)
    header = nit.Header.from_bytes(raw)
    assert_same_header(header, expected)
    # Unchanged, it writes the bytes it was read from.
    assert header.to_bytes() == expected.binaryblock
    assert header.copy() == header and header.copy() is not header


DTYPES = ["uint8", "int8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
          "float32", "float64", "complex64", "complex128"]  # fmt: skip


def values(dtype, shape):
    rng = np.random.default_rng(len(shape) * 100 + len(dtype))
    dtype = np.dtype(dtype)
    if dtype.kind in "iu":
        info = np.iinfo(dtype)
        return rng.integers(info.min, info.max, size=shape, dtype=dtype, endpoint=True)
    data = rng.normal(scale=1000, size=shape)
    if dtype.kind == "c":
        data = data + 1j * rng.normal(size=shape)
    return data.astype(dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_reads_files_nibabel_writes(dtype, tmp_path):
    affine = np.array([[0, -2, 0, 10], [1.5, 0, 0, -20], [0, 0, 3, 30], [0, 0, 0, 1.0]])
    cases = itertools.product(["<", ">"], [".nii", ".nii.gz", ".hdr"], [None, (0.25, -7.0)], [(5,), (3, 4, 5), (2, 3, 4, 5)])
    for n, (order, extension, scaling, shape) in enumerate(cases):
        for cls in (nibabel.Nifti1Image, nibabel.Nifti2Image) if n % 3 == 0 else (nibabel.Nifti1Image,):
            if extension == ".hdr":
                cls = {nibabel.Nifti1Image: nibabel.Nifti1Pair, nibabel.Nifti2Image: nibabel.Nifti2Pair}[cls]
            data = values(dtype, shape)
            header = cls.header_class(endianness=order)
            header.set_data_dtype(np.dtype(dtype).newbyteorder(order))
            written = cls(data, affine, header)
            path = tmp_path / f"{n}-{cls.__name__}{extension}"
            # `ArrayProxy` scaling without nibabel recomputing it: write, then patch the header.
            written.to_filename(path)
            if scaling is not None and np.dtype(dtype).kind != "c":
                expected = cls.from_filename(path)
                raw = expected.dataobj.get_unscaled()
                expected.header.set_slope_inter(*scaling)
                expected = cls(nibabel.arrayproxy.ArrayProxy(None, (raw.shape, raw.dtype, 0, *scaling)), affine, expected.header)
                expected = cls(np.asarray(raw), affine, expected.header)
                expected.header.set_slope_inter(*scaling)
                with open(path, "rb") as f:
                    head = bytearray(f.read())
                if extension != ".nii.gz":
                    block = bytearray(expected.header.binaryblock)
                    slope_at = 112 if "1" in cls.__name__ else 176
                    width = 4 if "1" in cls.__name__ else 8
                    packed = np.array(scaling, dtype=np.dtype(f"f{width}").newbyteorder(order)).tobytes()
                    head[slope_at : slope_at + 2 * width] = packed
                    del block
                    path.write_bytes(head)
            expected = cls.from_filename(path)
            image = nit.load(path)
            assert image.header.endianness == order
            assert image.shape == shape and image.dtype == np.dtype(dtype)
            assert np.allclose(image.affine, affine)
            assert np.array_equal(image.numpy(scaled=False), expected.dataobj.get_unscaled())
            assert np.array_equal(image.numpy(), np.asarray(expected.dataobj))
            if np.dtype(dtype).kind == "c":
                # nibabel before 5.5 drops the imaginary part in `get_fdata`; niitrous keeps it.
                assert np.array_equal(image.get_fdata(), np.asarray(expected.dataobj))
            else:
                assert np.array_equal(image.get_fdata(), expected.get_fdata())


@pytest.mark.parametrize("dtype", DTYPES)
def test_nibabel_reads_files_niitrous_writes(dtype, tmp_path):
    affine = np.array([[0, -2, 0, 10], [1.5, 0, 0, -20], [0, 0, 3, 30], [0, 0, 0, 1.0]])
    names = ["a.nii", "a.nii.gz", "b.hdr", "c.img.gz"] + (["a.nii.zst"] if nit.HAS_ZSTD else [])
    for shape, name in itertools.product([(5,), (3, 4, 5), (2, 3, 4, 5)], names):
        data = values(dtype, shape)
        for image in (nit.Image(data, affine), nit.Image(data, affine, nit.Header(2))):
            path = tmp_path / name
            assert nit.save(image, path) == path
            try:
                loaded = nibabel.load(path)
            except Exception as error:
                if name.endswith(".zst"):
                    pytest.skip(f"nibabel cannot read zstd here: {error}")
                raise
            assert type(loaded).__name__.startswith("Nifti2" if image.header.format == "nifti2" else "Nifti1")
            assert loaded.shape == shape and loaded.get_data_dtype() == np.dtype(dtype)
            assert np.array_equal(np.asarray(loaded.dataobj), data)
            assert np.allclose(loaded.affine, affine)
            assert np.allclose(loaded.header.get_zooms()[:3], [1.5, 2, 3][: len(shape)] + [1] * max(0, 3 - 3))
            again = nit.load(path)
            assert np.array_equal(again.numpy(), data) and again.dtype == data.dtype


def test_color(tmp_path):
    rgb = np.dtype([("R", "u1"), ("G", "u1"), ("B", "u1")])
    data = np.zeros((2, 3, 4), dtype=rgb)
    data["R"], data["G"], data["B"] = 1, np.arange(4), 200
    path = nit.save(nit.Image(data, np.eye(4)), tmp_path / "rgb.nii.gz")
    loaded = nibabel.load(path)
    assert loaded.get_data_dtype() == rgb and np.array_equal(np.asarray(loaded.dataobj), data)
    again = nit.load(path)
    assert again.dtype == rgb and np.array_equal(again.numpy(), data)
    with pytest.raises(nit.UnsupportedError, match="color"):
        again.get_fdata()


def test_image_from_array(tmp_path):
    data = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    image = nit.Image(data)
    assert image.in_memory and image.shape == (2, 3, 4) and image.dtype == np.int16
    assert np.array_equal(image.affine, np.eye(4)) and image.zooms == (1.0, 1.0, 1.0)
    assert image.dataobj is image.numpy() and np.shares_memory(image.numpy(), data)
    assert image.get_fdata().dtype == np.float64
    assert "in memory" in repr(image) and "nifti1" in repr(image)
    assert (image.header["sform_code"], image.header["qform_code"]) == (2, 0)

    # The affine is the image's; the header follows it on saving.
    image.affine[0, 3] = 12.5
    image.header["descrip"] = "made by hand"
    image.header.set_units("mm", "sec")
    image.extensions = [(6, b"a comment")]
    path = nit.save(image, tmp_path / "x.nii.gz")
    loaded = nibabel.load(path)
    assert loaded.affine[0, 3] == 12.5
    assert loaded.header["descrip"].item() == b"made by hand"
    assert loaded.header.get_xyzt_units() == ("mm", "sec")
    assert [(e.get_code(), e.get_content()) for e in loaded.header.extensions] == [(6, b"a comment")]

    again = nit.load(path)
    assert not again.in_memory and "on disk" in repr(again) and again.path == path
    assert again.extensions == [(6, b"a comment")]
    again.load_data()
    assert again.in_memory and np.array_equal(again.dataobj, data)
    again.dataobj = data.astype(np.float32) * 0.5
    again.affine = np.diag([2.0, 2.0, 2.0, 1.0])
    reread = nibabel.load(nit.save(again, tmp_path / "y.nii"))
    assert reread.get_data_dtype() == np.float32 and np.array_equal(reread.get_fdata(), data * 0.5)
    assert np.array_equal(reread.affine, np.diag([2.0, 2.0, 2.0, 1.0]))
    assert reread.header["descrip"].item() == b"made by hand"

    for bad in (np.zeros((2, 2), dtype=np.float16), np.zeros((2, 2), dtype=bool), np.array(["a"])):
        with pytest.raises(TypeError, match="cannot store"):
            nit.Image(bad)
    with pytest.raises(ValueError, match="4x4"):
        nit.Image(data, np.eye(3))


def test_lazy_copy_keeps_stored_values(tmp_path):
    """Saving an image that was only loaded copies the stored integers and their scaling."""
    stored = np.arange(-12, 12, dtype=np.int16).reshape(2, 3, 4)
    source = nibabel.Nifti1Image(stored, np.eye(4))
    source.header.set_slope_inter(0.1, 3.0)
    path = tmp_path / "scaled.nii"
    source.to_filename(path)
    raw = bytearray(path.read_bytes())
    raw[112:120] = np.array([0.1, 3.0], dtype="<f4").tobytes()
    path.write_bytes(raw)

    image = nit.load(path)
    assert image.header.slope_inter == pytest.approx((0.1, 3.0))
    assert image.numpy().dtype == np.float64
    copy = nibabel.load(nit.save(image, tmp_path / "copy.nii.gz"))
    assert np.array_equal(copy.dataobj.get_unscaled(), stored)
    assert (copy.dataobj.slope, copy.dataobj.inter) == pytest.approx((0.1, 3.0))
    assert np.array_equal(copy.get_fdata(), nibabel.load(path).get_fdata())


def test_header_fields():
    header = nit.Header()
    assert header.format == "nifti1" and nit.Header(2).format == "nifti2"
    assert header["sizeof_hdr"] == 348 and nit.Header(2)["sizeof_hdr"] == 540
    assert set(header.keys()) == set(header.to_dict())
    header["pixdim"] = [1, 2, 3, 4, 1, 1, 1, 1]
    header["cal_max"] = np.float32(2.5)
    header["intent_code"] = np.int16(1001)
    header["aux_file"] = b"aux"
    assert (header["cal_max"], header["intent_code"], header["aux_file"]) == (2.5, 1001, "aux")
    affine = np.array([[0, 0, 2.0, 1], [0, 3.0, 0, 2], [-4.0, 0, 0, 3], [0, 0, 0, 1]])
    header.set_qform(affine, "scanner")
    header.set_sform(affine)
    assert (header["qform_code"], header["sform_code"]) == (1, 2)
    assert np.allclose(header.get_qform(), affine, atol=1e-6) and np.array_equal(header.get_sform(), affine)
    reference = nibabel.Nifti1Header()
    reference.set_qform(affine, "scanner")
    for name in ("quatern_b", "quatern_c", "quatern_d", "qoffset_x", "pixdim"):
        assert np.allclose(header[name], reference[name], atol=1e-6), name
    assert nit.Header().get_qform(coded=True) is None

    with pytest.raises(KeyError):
        header["nope"]
    with pytest.raises(KeyError):
        header["nope"] = 1
    with pytest.raises(nit.HeaderError, match="does not fit"):
        header["descrip"] = "x" * 81
    with pytest.raises(nit.HeaderError, match="xform code"):
        header.set_sform(affine, "nowhere")
    with pytest.raises(ValueError, match="not a header format"):
        nit.Header(3)
    with pytest.raises(AttributeError):
        header.descrip = "typo-proof"


def test_bad_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        nit.load(tmp_path / "missing.nii")
    empty = tmp_path / "empty.nii"
    empty.write_bytes(b"")
    with pytest.raises(nit.ImageFileError, match="empty"):
        nit.load(empty)
    junk = tmp_path / "junk.nii.gz"
    junk.write_bytes(b"not an image at all" * 100)
    with pytest.raises(nit.ImageFileError, match="not a file format"):
        nit.load(junk)
    good = nit.save(nit.Image(np.zeros((4, 4, 4), dtype=np.int16)), tmp_path / "good.nii")
    short = tmp_path / "short.nii"
    short.write_bytes(good.read_bytes()[:-10])
    with pytest.raises(nit.ImageFileError, match="needs 128"):
        nit.load(short)
    with pytest.raises(nit.ImageFileError, match="extension"):
        nit.save(nit.Image(np.zeros((2, 2))), tmp_path / "x.png")


SLICES = [
    np.s_[...],
    np.s_[3],
    np.s_[-1],
    np.s_[:, 2],
    np.s_[..., 1],
    np.s_[1:4, ::2],
    np.s_[::-1],
    np.s_[::-2, ::-1, 1],
    np.s_[2:2],
    np.s_[5:1:-2, ..., 0],
    np.s_[np.int64(2), :, np.int32(1)],
    np.s_[1, 2, 0],
    np.s_[:, None],
    np.s_[[0, 2]],
]


@pytest.mark.parametrize("name", ["functional.nii", "example4d.nii.gz", "standard.nii.gz"])
def test_slices(name):
    proxy = nit.load(DATA / name).dataobj
    whole = np.asarray(nibabel.load(DATA / name).dataobj)
    for index in SLICES:
        ours = proxy[index]
        assert np.array_equal(ours, whole[index]), index
        assert np.shape(ours) == whole[index].shape and ours.dtype == whole.dtype, index
    assert np.isscalar(proxy[(0,) * whole.ndim])
    with pytest.raises(IndexError):
        proxy[whole.shape[0]]
    with pytest.raises(IndexError):
        proxy[(0,) * (whole.ndim + 1)]


@pytest.mark.parametrize("suffix", [".nii", ".nii.gz", ".nii.zst"])
def test_slices_of_scaled_files(tmp_path, suffix):
    data = values("int16", (9, 8, 7, 3))
    reference = nibabel.Nifti1Image(data, np.eye(4))
    reference.header.set_slope_inter(0.25, -3)
    plain = tmp_path / "x.nii"
    nibabel.save(reference, plain)
    path = tmp_path / f"y{suffix}"
    nit.load(plain).save(path)  # indexed gzip, zstd, or as it was
    proxy = nit.load(path).dataobj
    whole = data * 0.25 - 3
    for index in SLICES:
        assert np.array_equal(proxy[index], whole[index]), index


@pytest.mark.parametrize("dtype", ["int16", "uint8", "int32", "uint16"])
def test_save_as_another_dtype(tmp_path, dtype):
    rng = np.random.default_rng(3)
    data = rng.normal(40, 15, (6, 5, 4)).astype(np.float32)
    path = tmp_path / "scaled.nii.gz"
    nit.Image(data, np.eye(4)).save(path, dtype=dtype)
    theirs = nibabel.load(path)
    assert theirs.get_data_dtype() == np.dtype(dtype)
    slope, inter = theirs.dataobj.slope, theirs.dataobj.inter
    assert np.abs(theirs.get_fdata() - data).max() <= abs(slope) * 0.51

    # nibabel's own choice of scaling, for comparison.
    reference = nibabel.Nifti1Image(data, np.eye(4))
    reference.set_data_dtype(dtype)
    nibabel.save(reference, tmp_path / "ref.nii")
    ref = nibabel.load(tmp_path / "ref.nii").dataobj
    ref_slope, ref_inter = ref.slope, ref.inter
    assert np.isclose(slope, ref_slope, rtol=1e-5) and np.isclose(inter, ref_inter, rtol=1e-5, atol=1e-5)

    ours = nit.load(path)
    assert ours.dtype == np.dtype(dtype) and ours.dataobj.slope == slope
    assert np.array_equal(ours.get_fdata(), theirs.get_fdata())


def test_save_dtype_without_scaling(tmp_path):
    whole = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    path = nit.save(nit.Image(whole, np.eye(4)), tmp_path / "w.nii", dtype=np.uint8)
    theirs = nibabel.load(path)
    assert theirs.get_data_dtype() == np.uint8 and (theirs.dataobj.slope, theirs.dataobj.inter) == (1, 0)
    assert np.array_equal(np.asarray(theirs.dataobj), whole)

    wide = np.array([[[0, 70000]]], dtype=np.int32)
    theirs = nibabel.load(nit.save(nit.Image(wide, np.eye(4)), tmp_path / "f.nii", dtype="float32"))
    assert theirs.get_data_dtype() == np.float32 and np.array_equal(np.asarray(theirs.dataobj), wide)

    # A file on disk is rescaled only if its type changes.
    again = nit.save(nit.load(path), tmp_path / "v.nii", dtype="int16")
    assert np.array_equal(np.asarray(nibabel.load(again).dataobj), whole)
    with pytest.raises(nit.UnsupportedError):
        nit.Image(np.zeros((2, 2, 2), np.complex64), np.eye(4)).save(tmp_path / "c.nii", dtype="int16")


def test_save_dtype_auto(tmp_path):
    labels = (np.arange(60) % 5).astype(np.float64).reshape(3, 4, 5)
    path = nit.save(nit.Image(labels, np.eye(4)), tmp_path / "l.nii.gz", dtype="auto")
    assert nibabel.load(path).get_data_dtype() == np.uint8
    assert np.array_equal(nibabel.load(path).get_fdata(), labels)

    # Scaled values decide: int16 stored with slope 0.5 has fractions, so it stays int16.
    raw = nibabel.Nifti1Image(np.arange(60, dtype=np.int16).reshape(3, 4, 5), np.eye(4))
    raw.header.set_slope_inter(0.5, -10)
    nibabel.save(raw, tmp_path / "s.nii")
    kept = nit.save(nit.load(tmp_path / "s.nii"), tmp_path / "s2.nii", dtype="auto")
    assert nibabel.load(kept).get_data_dtype() == np.int16
    assert np.array_equal(nibabel.load(kept).get_fdata(), nibabel.load(tmp_path / "s.nii").get_fdata())

    # A lazy whole-number file narrows too; data with fractions keeps its type.
    narrowed = nit.save(nit.load(tmp_path / "l.nii.gz"), tmp_path / "l2.nii", dtype="auto")
    assert nibabel.load(narrowed).get_data_dtype() == np.uint8
    frac = nit.save(nit.Image(labels + 0.5, np.eye(4)), tmp_path / "f.nii", dtype="auto")
    assert nibabel.load(frac).get_data_dtype() == np.float64


def test_thread_limits(tmp_path):
    data = np.arange(64 * 64 * 32, dtype=np.int16).reshape(64, 64, 32)
    image = nit.Image(data, np.eye(4))
    default = nit.get_threads()
    assert default >= 1
    for threads in (1, 3):
        path = tmp_path / f"t{threads}.nii.gz"
        image.save(path, threads=threads)
        loaded = nit.load(path)
        assert np.array_equal(loaded.numpy(threads=threads), data)
        assert np.array_equal(loaded.get_fdata(threads=threads), data)
    try:
        nit.set_threads(2)
        assert nit.get_threads() == 2
        assert np.array_equal(nit.load(tmp_path / "t1.nii.gz").numpy(), data)
    finally:
        nit.set_threads(0)
    assert nit.get_threads() == default
