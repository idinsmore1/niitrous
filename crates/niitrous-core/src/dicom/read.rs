//! Finding and reading DICOM files.
//!
//! Ports `common.is_dicom_file`, `common.read_dicom_directory`,
//! `common.is_valid_imaging_dicom`, `common.is_multiframe_dicom` and the grouping by
//! SeriesInstanceUID in `convert_dir.convert_directory`.
//!
//! Unlike the original, files are read in place (no temporary copy), headers are read
//! in parallel, and pixel data is read only for the series being converted.

use std::io::Read;
use std::path::{Path, PathBuf};

use dicom_core::dictionary::UidDictionary;
use dicom_core::{Tag, VR};
use dicom_dictionary_std::{StandardSopClassDictionary, tags};
use dicom_object::{DefaultDicomObject, InMemDicomObject, OpenFileOptions};
use rayon::prelude::*;

use crate::error::{Error, Result};

const ENHANCED_CT: &str = "1.2.840.10008.5.1.4.1.1.2.1";
const ENHANCED_MR: &str = "1.2.840.10008.5.1.4.1.1.4.1";
/// Philips private "slice number MR", used to tell time points apart.
const PHILIPS_STACK_POSITION: Tag = Tag(0x2001, 0x100A);

/// The header values the conversion logic needs, pulled out of a DICOM object once.
#[derive(Debug, Clone, Default)]
pub struct Header {
    pub path: PathBuf,
    pub series_uid: Option<String>,
    pub series_number: Option<i64>,
    pub series_description: Option<String>,
    pub protocol_name: Option<String>,
    pub sequence_name: Option<String>,
    pub modality: Option<String>,
    pub manufacturer: Option<String>,
    pub instance_number: Option<i64>,
    /// ImageOrientationPatient: row direction then column direction.
    pub orientation: Option<[f64; 6]>,
    /// ImagePositionPatient.
    pub position: Option<[f64; 3]>,
    pub pixel_spacing: Option<[f64; 2]>,
    pub slice_thickness: Option<f64>,
    pub image_type: Vec<String>,
    pub rows: usize,
    pub columns: usize,
    pub frames: usize,
    pub photometric: Option<String>,
    pub repetition_time: Option<f64>,
    pub echo_time: Option<f64>,
    pub has_acquisition_matrix: bool,
    pub philips_stack_position: Option<i64>,
    /// Enhanced (multiframe) object, as `common.is_multiframe_dicom` decides it.
    pub multiframe: bool,
}

/// A DICOM file read in full, with its extracted header.
#[derive(Debug, Clone)]
pub struct Instance {
    pub header: Header,
    pub obj: DefaultDicomObject,
}

pub fn text(obj: &InMemDicomObject, tag: Tag) -> Option<String> {
    let value = obj.get(tag)?.to_str().ok()?;
    let trimmed = value.trim_matches(|c: char| c.is_whitespace() || c == '\0');
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

pub fn floats(obj: &InMemDicomObject, tag: Tag) -> Option<Vec<f64>> {
    obj.get(tag)?.to_multi_float64().ok()
}

pub fn float(obj: &InMemDicomObject, tag: Tag) -> Option<f64> {
    floats(obj, tag)?.first().copied()
}

pub fn int(obj: &InMemDicomObject, tag: Tag) -> Option<i64> {
    let element = obj.get(tag)?;
    // A private element read with implicit VR has no known type and arrives as bytes;
    // the integers looked up here are then text (`common.get_is_value`).
    if matches!(element.vr(), VR::UN | VR::OB) {
        let bytes = element.to_bytes().ok()?;
        let digits: String = String::from_utf8_lossy(&bytes)
            .chars()
            .filter(|c| !c.is_whitespace() && *c != '\0')
            .collect();
        return digits.parse().ok();
    }
    element
        .to_int::<i64>()
        .ok()
        .or_else(|| text(obj, tag)?.replace(' ', "").parse().ok())
}

/// The items of a sequence element; empty if absent or not a sequence.
pub fn items(obj: &InMemDicomObject, tag: Tag) -> &[InMemDicomObject] {
    obj.get(tag).and_then(|e| e.items()).unwrap_or(&[])
}

/// The first item of a sequence element.
pub fn first_item(obj: &InMemDicomObject, tag: Tag) -> Option<&InMemDicomObject> {
    items(obj, tag).first()
}

fn fixed<const N: usize>(values: Option<Vec<f64>>) -> Option<[f64; N]> {
    values?.get(..N)?.try_into().ok()
}

impl Header {
    pub fn from_object(path: &Path, obj: &DefaultDicomObject) -> Self {
        let sop_class = obj
            .meta()
            .media_storage_sop_class_uid
            .trim_matches(['\0', ' ']);
        let multiframe = sop_class == ENHANCED_CT
            || sop_class == ENHANCED_MR
            || items(obj, tags::SHARED_FUNCTIONAL_GROUPS_SEQUENCE).len() > 1
            || items(obj, tags::PER_FRAME_FUNCTIONAL_GROUPS_SEQUENCE).len() > 1;
        let count = |tag| int(obj, tag).and_then(|n| usize::try_from(n).ok());
        Self {
            path: path.to_owned(),
            series_uid: text(obj, tags::SERIES_INSTANCE_UID),
            series_number: int(obj, tags::SERIES_NUMBER),
            series_description: text(obj, tags::SERIES_DESCRIPTION),
            protocol_name: text(obj, tags::PROTOCOL_NAME),
            sequence_name: text(obj, tags::SEQUENCE_NAME),
            modality: text(obj, tags::MODALITY),
            manufacturer: text(obj, tags::MANUFACTURER),
            instance_number: int(obj, tags::INSTANCE_NUMBER),
            orientation: fixed(floats(obj, tags::IMAGE_ORIENTATION_PATIENT)),
            position: fixed(floats(obj, tags::IMAGE_POSITION_PATIENT)),
            pixel_spacing: fixed(floats(obj, tags::PIXEL_SPACING)),
            slice_thickness: float(obj, tags::SLICE_THICKNESS),
            image_type: obj
                .get(tags::IMAGE_TYPE)
                .and_then(|e| e.to_multi_str().ok())
                .map(|v| v.iter().map(|s| s.trim().to_owned()).collect())
                .unwrap_or_default(),
            rows: count(tags::ROWS).unwrap_or(0),
            columns: count(tags::COLUMNS).unwrap_or(0),
            frames: count(tags::NUMBER_OF_FRAMES).unwrap_or(1).max(1),
            photometric: text(obj, tags::PHOTOMETRIC_INTERPRETATION),
            repetition_time: float(obj, tags::REPETITION_TIME),
            echo_time: float(obj, tags::ECHO_TIME),
            has_acquisition_matrix: obj.get(tags::ACQUISITION_MATRIX).is_some(),
            philips_stack_position: int(obj, PHILIPS_STACK_POSITION),
            multiframe,
        }
    }

    /// `common.is_valid_imaging_dicom`: enhanced objects pass; classic ones need a series,
    /// an instance number and image geometry.
    pub fn is_valid_imaging(&self) -> bool {
        self.multiframe
            || (self.series_uid.is_some()
                && self.instance_number.is_some()
                && self.orientation.is_some()
                && self.position.is_some())
    }
}

/// Every regular file under `sources`, directories walked recursively, in sorted order
/// so results do not depend on directory listing order.
pub fn collect_files(sources: &[PathBuf]) -> Result<Vec<PathBuf>> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)?
            .map(|e| e.map(|e| e.path()))
            .collect::<Result<_, _>>()?;
        entries.sort();
        for path in entries {
            // `metadata` follows symlinks, like `os.walk` does for files.
            match std::fs::metadata(&path) {
                Ok(m) if m.is_dir() => walk(&path, out)?,
                Ok(m) if m.is_file() => out.push(path),
                _ => {}
            }
        }
        Ok(())
    }

    let mut files = Vec::new();
    for source in sources {
        let metadata = std::fs::metadata(source).map_err(|e| Error::DicomRead {
            code: "NO_DICOM_FILES_FOUND",
            message: format!("cannot read {}: {e}", source.display()),
            path: Some(source.clone()),
        })?;
        if metadata.is_dir() {
            walk(source, &mut files)?;
        } else {
            files.push(source.clone());
        }
    }
    Ok(files)
}

/// `common.is_dicom_file`: the `DICM` marker after the 128-byte preamble. With `force`,
/// files without the marker are attempted anyway. `Err` says why the file was rejected.
fn check_dicom_marker(path: &Path) -> std::result::Result<(), String> {
    let mut buffer = [0u8; 132];
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let read = file.read(&mut buffer).map_err(|e| e.to_string())?;
    match read {
        0 => Err("empty file".into()),
        // `read` may return short on its own; retry for the rest.
        _ if read < 132 && file.read_exact(&mut buffer[read..]).is_err() => {
            Err("too short to be DICOM".into())
        }
        _ if &buffer[128..] != b"DICM" => Err("not DICOM (no DICM marker)".into()),
        _ => Ok(()),
    }
}

fn open(path: &Path) -> Result<DefaultDicomObject> {
    OpenFileOptions::new()
        .open_file(path)
        .map_err(|e| Error::DicomRead {
            code: "MISSING_DICOM_FILES",
            message: format!("cannot read {}: {e}", path.display()),
            path: Some(path.to_owned()),
        })
}

/// A file left out by [`read_headers`], and why.
#[derive(Debug)]
pub struct Skipped {
    pub path: PathBuf,
    pub reason: String,
    /// Valid DICOM that is just not an image (structured reports, presentation states):
    /// expected in study folders, unlike unreadable files.
    pub non_imaging: bool,
}

/// Reads the headers of all imaging DICOM files among `files`, in parallel and in the
/// given order. Files that are not DICOM, cannot be parsed or lack image geometry are
/// skipped, as dicom2nifti does when organizing a directory, and returned with the reason.
pub fn read_headers(files: &[PathBuf], force: bool) -> (Vec<Header>, Vec<Skipped>) {
    let results: Vec<std::result::Result<Header, Skipped>> = files
        .par_iter()
        .map(|path| {
            let skip = |reason: String, non_imaging| Skipped {
                path: path.clone(),
                reason,
                non_imaging,
            };
            if !force {
                check_dicom_marker(path).map_err(|r| skip(r, false))?;
            }
            let obj = OpenFileOptions::new()
                .read_until(tags::PIXEL_DATA)
                .open_file(path)
                .map_err(|e| skip(e.to_string(), false))?;
            let header = Header::from_object(path, &obj);
            if header.is_valid_imaging() {
                return Ok(header);
            }
            // dicom-rs ends a data set quietly at EOF between elements, so a header cut
            // short parses as a partial object; an image SOP class without geometry
            // points to that rather than to a genuinely non-image object.
            let sop_class = obj.meta().media_storage_sop_class_uid();
            let is_image = StandardSopClassDictionary
                .by_uid(sop_class)
                .is_some_and(|e| e.name.contains("Image Storage"));
            Err(if is_image {
                skip(
                    "image header incomplete (truncated?): no series UID, instance \
                     number or slice geometry"
                        .into(),
                    false,
                )
            } else {
                skip(
                    format!("not an image (SOP class {sop_class}); nothing to convert"),
                    true,
                )
            })
        })
        .collect();
    let mut headers = Vec::new();
    let mut skipped = Vec::new();
    for result in results {
        match result {
            Ok(h) => headers.push(h),
            Err(s) => skipped.push(s),
        }
    }
    (headers, skipped)
}

/// Reads the given files in full, in parallel, keeping their order.
pub fn read_instances(files: &[PathBuf]) -> Result<Vec<Instance>> {
    files
        .par_iter()
        .map(|path| {
            let obj = open(path)?;
            Ok(Instance {
                header: Header::from_object(path, &obj),
                obj,
            })
        })
        .collect()
}
