//! Errors raised by the image layer.

pub type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Data this crate cannot represent or process. `code` is the legacy dicom2nifti
    /// code string where one applies.
    #[error("{code}: {message}")]
    Unsupported { code: &'static str, message: String },

    /// A header field contains a value disallowed by the format.
    #[error("invalid header: {0}")]
    Header(String),

    /// The file is truncated or not in a supported image format.
    #[error("{0}")]
    Format(String),

    #[error(transparent)]
    Io(#[from] std::io::Error),
}

impl Error {
    pub(crate) fn header(message: impl Into<String>) -> Self {
        Self::Header(message.into())
    }

    pub(crate) fn format(message: impl Into<String>) -> Self {
        Self::Format(message.into())
    }

    pub(crate) fn unsupported(message: impl Into<String>) -> Self {
        Self::Unsupported {
            code: "UNSUPPORTED_DATA",
            message: message.into(),
        }
    }
}
