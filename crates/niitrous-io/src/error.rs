//! Errors raised by the image layer.

pub type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Data this crate cannot represent or process. `code` is the legacy dicom2nifti
    /// code string where one applies.
    #[error("{code}: {message}")]
    Unsupported { code: &'static str, message: String },

    #[error(transparent)]
    Io(#[from] std::io::Error),
}
