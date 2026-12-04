from __future__ import annotations

from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
LEGACY = REPO / "legacy" / "dicom2nifti"
LEGACY_DATA = LEGACY / "tests" / "data"


@pytest.fixture(autouse=True)
def settings_file(tmp_path, monkeypatch) -> Path:
    """Point niitrous at a settings file inside the test's tmp dir, so tests never read
    or write the real ~/.config/niitrous/settings.json. The file does not exist yet."""
    path = tmp_path / "config" / "niitrous" / "settings.json"
    monkeypatch.setenv("NIITROUS_CONFIG", str(path))
    return path


def parity_cases() -> list[tuple[Path, Path]]:
    """Return ``(dicom_dir, ground_truth_nifti)`` pairs from dicom2nifti's test data."""
    if not LEGACY_DATA.is_dir():
        return []
    cases = []
    for truth in sorted(LEGACY_DATA.rglob("*_ground_truth.nii.gz")):
        dicom_dir = truth.with_name(truth.name.removesuffix("_ground_truth.nii.gz"))
        if dicom_dir.is_dir():
            cases.append((dicom_dir, truth))
    return cases


def write_series(
    directory: Path,
    *,
    slices: int = 5,
    rows: int = 6,
    columns: int = 4,
    description: str = "Body Ax 1.0",
    uid: str = "1.2.826.0.1.3680043.8.498.1",
    skip_slice: int | None = None,
    rescale: tuple[float, float] | None = None,
    tilt: float = 0.0,
):
    """Write a synthetic axial MR series with pydicom and return its ``(slices, rows, columns)`` pixel array.

    Slice ``k`` is positioned at ``z = 30 + 2k`` mm with top-left voxel ``(10, 20)`` in
    LPS coordinates, column spacing 0.5 mm, and row spacing 0.75 mm. ``skip_slice``
    omits one slice index to create a gap. ``rescale`` sets ``(slope, intercept)``.
    ``tilt`` shifts each slice along y by that many millimeters per slice to simulate
    a tilted CT gantry.
    """
    import numpy as np
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage

    directory.mkdir(parents=True, exist_ok=True)
    pixels = np.arange(slices * rows * columns, dtype=np.uint16).reshape(slices, rows, columns)
    for k in range(slices):
        if k == skip_slice:
            continue
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = MRImageStorage
        meta.MediaStorageSOPInstanceUID = f"{uid}.{k + 1}"
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = MRImageStorage
        ds.SOPInstanceUID = f"{uid}.{k + 1}"
        ds.SeriesInstanceUID = uid
        ds.StudyInstanceUID = "1.2.826.0.1.3680043.8.498.0"
        ds.Modality = "MR"
        ds.Manufacturer = "Acme Imaging"
        ds.PatientName = "Doe^Jane"
        ds.PatientID = "12345"
        ds.SeriesNumber = 7
        ds.SeriesDescription = description
        ds.InstanceNumber = k + 1
        ds.ImageType = ["ORIGINAL", "PRIMARY"]
        ds.ImagePositionPatient = [10.0, 20.0 + tilt * k, 30.0 + 2.0 * k]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.PixelSpacing = [0.75, 0.5]
        ds.SliceThickness = 2.0
        ds.RepetitionTime = 2000.0
        ds.EchoTime = 30.0
        ds.Rows, ds.Columns = rows, columns
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        if rescale is not None:
            ds.RescaleSlope, ds.RescaleIntercept = rescale
        ds.PixelData = pixels[k].tobytes()
        # Write slices out of spatial order so conversion must sort them.
        pydicom.dcmwrite(directory / f"slice_{(k * 3) % slices}_{k}.dcm", ds, enforce_file_format=True)
    return pixels


@pytest.fixture
def series_dir(tmp_path) -> Path:
    """Directory containing a single synthetic DICOM series (see :func:`write_series`)."""
    pytest.importorskip("pydicom")
    directory = tmp_path / "dicoms"
    write_series(directory)
    return directory
