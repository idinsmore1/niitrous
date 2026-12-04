//! Error types.
//!
//! Every error keeps the legacy dicom2nifti code string (`.code()`), so scripts that
//! matched on those strings can still do so, and adds a readable message that names
//! the setting which relaxes the check.

use std::path::PathBuf;

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// A check on the input series that failed. Each maps to a legacy
/// `ConversionValidationError` code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValidationCode {
    TooFewSlices,
    ImageOrientationInconsistent,
    NonCubicalImage,
    SliceIncrementInconsistent,
    InstanceNumberInconsistent,
    ImplicitVrEnhancedDicom,
    NonImagingDicomFiles,
    InconsistentAcquisitionNumbers,
}

impl ValidationCode {
    pub const ALL: [ValidationCode; 8] = [
        Self::TooFewSlices,
        Self::ImageOrientationInconsistent,
        Self::NonCubicalImage,
        Self::SliceIncrementInconsistent,
        Self::InstanceNumberInconsistent,
        Self::ImplicitVrEnhancedDicom,
        Self::NonImagingDicomFiles,
        Self::InconsistentAcquisitionNumbers,
    ];

    /// The code string dicom2nifti raised for this failure.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TooFewSlices => "TOO_FEW_SLICES/LOCALIZER",
            Self::ImageOrientationInconsistent => "IMAGE_ORIENTATION_INCONSISTENT",
            Self::NonCubicalImage => "NON_CUBICAL_IMAGE/GANTRY_TILT",
            Self::SliceIncrementInconsistent => "SLICE_INCREMENT_INCONSISTENT",
            Self::InstanceNumberInconsistent => "INSTANCE_NUMBER_INCONSISTENT",
            Self::ImplicitVrEnhancedDicom => "IMPLICIT_VR_ENHANCED_DICOM",
            Self::NonImagingDicomFiles => "NON_IMAGING_DICOM_FILES",
            Self::InconsistentAcquisitionNumbers => "INCONSISTENT_ACQUISITION_NUMBERS",
        }
    }

    /// The settings field that turns this check off, if there is one.
    pub fn setting(self) -> Option<&'static str> {
        match self {
            Self::TooFewSlices => Some("validate_slicecount"),
            Self::ImageOrientationInconsistent => Some("validate_orientation"),
            Self::NonCubicalImage => Some("validate_orthogonal"),
            Self::SliceIncrementInconsistent => Some("validate_slice_increment"),
            Self::InstanceNumberInconsistent => Some("validate_instance_number"),
            Self::ImplicitVrEnhancedDicom => Some("validate_multiframe_implicit"),
            Self::NonImagingDicomFiles | Self::InconsistentAcquisitionNumbers => None,
        }
    }

    fn summary(self) -> &'static str {
        match self {
            Self::TooFewSlices => "the series has fewer than 4 slices (probably a localizer)",
            Self::ImageOrientationInconsistent => "the slices do not all have the same orientation",
            Self::NonCubicalImage => "the volume is not orthogonal (gantry tilt?)",
            Self::SliceIncrementInconsistent => "the spacing between slices is not constant",
            Self::InstanceNumberInconsistent => "instance numbers do not follow slice position",
            Self::ImplicitVrEnhancedDicom => "enhanced multiframe DICOM with implicit VR",
            Self::NonImagingDicomFiles => "the files contain no image geometry",
            Self::InconsistentAcquisitionNumbers => "the stacks have different numbers of slices",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ValidationError {
    pub code: ValidationCode,
    /// Extra detail about this particular failure; may be empty.
    pub detail: String,
    /// The files that triggered the failure, when known.
    pub files: Vec<PathBuf>,
}

impl ValidationError {
    pub fn new(code: ValidationCode) -> Self {
        Self {
            code,
            detail: String::new(),
            files: Vec::new(),
        }
    }

    pub fn with_detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = detail.into();
        self
    }

    pub fn with_files(mut self, files: Vec<PathBuf>) -> Self {
        self.files = files;
        self
    }
}

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code.as_str(), self.code.summary())?;
        if !self.detail.is_empty() {
            write!(f, " ({})", self.detail)?;
        }
        if let Some(setting) = self.code.setting() {
            write!(
                f,
                ". To convert anyway, set `{setting}` (or `strict`) to false"
            )?;
        }
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Validation(ValidationError),

    /// Legacy codes: `NO_DICOM_FILES_FOUND`, `MISSING_DICOM_FILES`.
    #[error("{code}: {message}")]
    DicomRead {
        code: &'static str,
        message: String,
        path: Option<PathBuf>,
    },

    /// Legacy codes: `UNSUPPORTED_DATA`, `MOSAIC_TYPE_NOT_SUPPORTED`, `NOT_A_VOLUME`.
    #[error("{code}: {message}")]
    Unsupported { code: &'static str, message: String },

    #[error("invalid settings: {0}")]
    Config(String),

    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error("{0} is not implemented yet")]
    NotImplemented(&'static str),
}

impl Error {
    /// The legacy dicom2nifti code string, where one exists.
    pub fn code(&self) -> Option<&'static str> {
        match self {
            Self::Validation(v) => Some(v.code.as_str()),
            Self::DicomRead { code, .. } | Self::Unsupported { code, .. } => Some(code),
            _ => None,
        }
    }
}

impl From<niitrous_io::Error> for Error {
    fn from(e: niitrous_io::Error) -> Self {
        match e {
            niitrous_io::Error::Unsupported { code, message } => {
                Self::Unsupported { code, message }
            }
            niitrous_io::Error::Header(message) | niitrous_io::Error::Format(message) => {
                Self::Unsupported {
                    code: "INVALID_IMAGE",
                    message,
                }
            }
            niitrous_io::Error::Io(e) => Self::Io(e),
        }
    }
}

impl From<ValidationError> for Error {
    fn from(e: ValidationError) -> Self {
        Self::Validation(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Settings;

    #[test]
    fn every_relaxing_setting_is_a_real_settings_field() {
        let fields = Settings::field_names();
        for code in ValidationCode::ALL {
            if let Some(setting) = code.setting() {
                assert!(
                    fields.iter().any(|f| f == setting),
                    "{setting} is not a Settings field"
                );
            }
        }
    }

    #[test]
    fn message_names_the_fix() {
        let e = ValidationError::new(ValidationCode::NonCubicalImage);
        let msg = e.to_string();
        assert!(msg.starts_with("NON_CUBICAL_IMAGE/GANTRY_TILT"));
        assert!(msg.contains("`validate_orthogonal`"));
    }
}
