//! Mapping Rust errors to the classes in `niitrous.exceptions`.

use niitrous_core::Error;
use pyo3::exceptions::{PyNotImplementedError, PyOSError};
use pyo3::prelude::*;

/// Raises the matching class from `niitrous.exceptions`.
pub(crate) fn to_pyerr(py: Python<'_>, error: Error) -> PyErr {
    let message = error.to_string();
    let code = error.code();
    let build = || -> PyResult<PyErr> {
        let exceptions = py.import("niitrous.exceptions")?;
        let instance = match &error {
            Error::Validation(v) => exceptions.getattr("ValidationError")?.call1((
                message.as_str(),
                code,
                v.code.setting(),
                v.files.clone(),
            ))?,
            Error::DicomRead { path, .. } => exceptions.getattr("DicomReadError")?.call1((
                message.as_str(),
                code,
                path.clone(),
            ))?,
            Error::Unsupported { .. } => exceptions
                .getattr("UnsupportedError")?
                .call1((message.as_str(), code))?,
            Error::Config(_) => exceptions
                .getattr("ConfigError")?
                .call1((message.as_str(),))?,
            Error::Io(e) => return Ok(PyOSError::new_err(e.to_string())),
            Error::NotImplemented(_) => return Ok(PyNotImplementedError::new_err(message.clone())),
        };
        Ok(PyErr::from_value(instance))
    };
    build().unwrap_or_else(|e| e)
}

/// Raises the matching class for an error from the image layer.
pub(crate) fn io_err(py: Python<'_>, error: niitrous_io::Error) -> PyErr {
    let class = match &error {
        niitrous_io::Error::Header(_) => "HeaderError",
        niitrous_io::Error::Format(_) => "ImageFileError",
        niitrous_io::Error::Unsupported { .. } => "UnsupportedError",
        // The builtin for the kind of failure: FileNotFoundError, PermissionError, ...
        niitrous_io::Error::Io(_) => {
            let niitrous_io::Error::Io(e) = error else {
                unreachable!()
            };
            return PyErr::from(e);
        }
    };
    let message = error.to_string();
    let build = || -> PyResult<PyErr> {
        let instance = py
            .import("niitrous.exceptions")?
            .getattr(class)?
            .call1((message.as_str(),))?;
        Ok(PyErr::from_value(instance))
    };
    build().unwrap_or_else(|e| e)
}
