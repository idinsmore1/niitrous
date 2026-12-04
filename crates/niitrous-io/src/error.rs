//! Errors raised by the image layer.

pub type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Data this crate cannot represent or process. `code` is the legacy dicom2nifti
    /// code string where one applies.
    #[error("{code}: {message}")]
    Unsupported { code: &'static str, message: String },

    /// A header field holds something the format does not allow.
    #[error("invalid header: {0}")]
    Header(String),

    /// The file is not an image this crate reads, or is cut short.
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
