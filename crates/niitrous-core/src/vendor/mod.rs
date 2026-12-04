//! Vendor detection and vendor-specific conversion paths.
//!
//! Ports `convert_dicom._get_vendor` and the `convert_<vendor>.py` modules.

use serde::{Deserialize, Serialize};

pub mod ge;
pub mod generic;
pub mod hitachi;
pub mod philips;
pub mod siemens;

/// Which conversion path a series takes. Checked in dicom2nifti's order: Siemens, GE,
/// Philips, Hitachi, and generic otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Vendor {
    Generic,
    Siemens,
    Ge,
    Philips,
    Hitachi,
}

impl Vendor {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Generic => "generic",
            Self::Siemens => "siemens",
            Self::Ge => "ge",
            Self::Philips => "philips",
            Self::Hitachi => "hitachi",
        }
    }
}

use crate::config::Settings;
use crate::dicom::read::{Header, Instance};
use crate::dicom::sort;
use crate::error::{Error, Result, ValidationCode, ValidationError};
use generic::Converted;

impl Vendor {
    /// `convert_dicom._get_vendor`: the vendor paths apply to MR only; everything else
    /// is generic.
    pub fn detect(header: &Header) -> Self {
        let (Some(manufacturer), Some(modality)) = (&header.manufacturer, &header.modality) else {
            return Self::Generic;
        };
        if !modality.eq_ignore_ascii_case("MR") {
            return Self::Generic;
        }
        let manufacturer = manufacturer.to_uppercase();
        if manufacturer.contains("SIEMENS") {
            Self::Siemens
        } else if manufacturer.contains("GE MEDICAL SYSTEMS") {
            Self::Ge
        } else if manufacturer.contains("PHILIPS") {
            Self::Philips
        } else if manufacturer.contains("HITACHI") {
            Self::Hitachi
        } else {
            Self::Generic
        }
    }
}

/// `convert_dicom.dicom_array_to_nifti` up to reorientation: picks the vendor path and
/// converts the series in acquisition orientation.
///
/// Anatomical data from every vendor goes through the generic path, as in dicom2nifti.
/// The vendor-specific 4D layouts (Siemens mosaic and classic 4D, GE 4D, Philips 4D)
/// are detected here and reported as not implemented.
pub fn convert(instances: Vec<Instance>, settings: &Settings) -> Result<Converted> {
    let first = instances.first().ok_or_else(|| Error::DicomRead {
        code: "NO_DICOM_FILES_FOUND",
        message: "no DICOM files to convert".into(),
        path: None,
    })?;
    if !first.header.multiframe && first.header.orientation.is_none() {
        return Err(ValidationError::new(ValidationCode::NonImagingDicomFiles).into());
    }
    let vendor = Vendor::detect(&first.header);
    if vendor == Vendor::Generic {
        return generic::convert(instances, settings);
    }

    // Every vendor path starts with the same clean-up and fails on an empty series.
    let instances =
        generic::remove_localizers_by_orientation(generic::remove_non_volume_slices(instances));
    let Some(first) = instances.first() else {
        return Err(ValidationError::new(ValidationCode::TooFewSlices).into());
    };
    let multiframe = first.header.multiframe;
    let stack_count =
        |instances: &[Instance]| Ok::<_, Error>(sort::stack_indices(instances)?.len());

    match vendor {
        Vendor::Generic | Vendor::Hitachi => {}
        Vendor::Ge => {
            if stack_count(&instances)? > 1 {
                return Err(Error::NotImplemented("GE 4D (fMRI/DTI) conversion"));
            }
        }
        Vendor::Siemens => {
            let mosaic = first.header.image_type.iter().any(|t| t == "MOSAIC")
                && first.header.has_acquisition_matrix;
            if mosaic {
                return Err(Error::NotImplemented("Siemens mosaic conversion"));
            }
            if multiframe {
                return generic::convert_multiframe(instances, settings);
            }
            if stack_count(&instances)? > 1 {
                return Err(Error::NotImplemented(
                    "Siemens classic 4D (fMRI/DTI) conversion",
                ));
            }
        }
        Vendor::Philips => {
            if multiframe {
                if generic::multiframe_stack_count(&first.obj).0 > 1 {
                    return Err(Error::NotImplemented("Philips multiframe 4D conversion"));
                }
                return generic::convert_multiframe(instances, settings);
            }
            if first.header.philips_stack_position.is_some()
                && philips::time_point_count(&instances)? > 1
            {
                return Err(Error::NotImplemented("Philips 4D (fMRI/DTI) conversion"));
            }
        }
    }
    generic::convert(instances, settings)
}
