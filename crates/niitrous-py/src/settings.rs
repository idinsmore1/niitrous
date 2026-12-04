//! `Settings` and the settings file.

use std::path::PathBuf;

use niitrous_core::config::{self, Settings};
use pyo3::exceptions::PyAttributeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use serde_json::Value;

use crate::errors::to_pyerr;
use crate::util::{json_to_py, kwargs_to_map};

/// An immutable set of options. Build one with keyword arguments, or derive one from
/// another with `replace`. Unknown names and invalid values raise `ConfigError`.
#[pyclass(name = "Settings", module = "niitrous", frozen)]
#[derive(Clone)]
pub(crate) struct PySettings {
    pub(crate) inner: Settings,
}

#[pymethods]
impl PySettings {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(py: Python<'_>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self {
            inner: Settings::default(),
        }
        .replace(py, kwargs)
    }

    /// A copy with the given settings changed.
    #[pyo3(signature = (**kwargs))]
    fn replace(&self, py: Python<'_>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let overrides = kwargs_to_map(py, kwargs)?;
        let inner = self
            .inner
            .with_overrides(&overrides)
            .map_err(|e| to_pyerr(py, e))?;
        Ok(Self { inner })
    }

    /// The names of all settings.
    #[staticmethod]
    fn fields() -> Vec<String> {
        Settings::field_names()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_to_py(py, &Value::Object(self.inner.to_map()))
    }

    fn to_json(&self) -> String {
        self.inner.to_json_pretty()
    }

    fn __getattr__<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        match self.inner.to_map().get(name) {
            Some(value) => json_to_py(py, value),
            None => Err(PyAttributeError::new_err(format!(
                "Settings has no attribute '{name}'"
            ))),
        }
    }

    fn __dir__(&self) -> Vec<String> {
        let mut names = Settings::field_names();
        names.extend(["replace", "fields", "to_dict", "to_json"].map(String::from));
        names
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|o| o.get().inner == self.inner)
    }

    fn __setattr__(&self, name: &str, _value: &Bound<'_, PyAny>) -> PyResult<()> {
        Err(PyAttributeError::new_err(format!(
            "Settings is immutable. Use settings.replace({name}=...) to create a modified copy."
        )))
    }

    /// Shows only the settings that differ from the built-in defaults.
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let default = Settings::default().to_map();
        let mut changed = Vec::new();
        for (key, value) in &self.inner.to_map() {
            if default.get(key) != Some(value) {
                changed.push(format!("{key}={}", json_to_py(py, value)?.repr()?));
            }
        }
        Ok(format!("Settings({})", changed.join(", ")))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let restore = py
            .import("niitrous._core")?
            .getattr("_settings_from_json")?;
        PyTuple::new(
            py,
            [
                restore.into_any(),
                PyTuple::new(py, [slf.get().to_json()])?.into_any(),
            ],
        )
    }
}

#[pyfunction]
pub(crate) fn _settings_from_json(py: Python<'_>, text: &str) -> PyResult<PySettings> {
    let (inner, _) = Settings::from_json_str(text).map_err(|e| to_pyerr(py, e))?;
    Ok(PySettings { inner })
}

/// The path of the settings file.
#[pyfunction]
pub(crate) fn config_path(py: Python<'_>) -> PyResult<PathBuf> {
    config::config_path().map_err(|e| to_pyerr(py, e))
}

/// Returns `(settings, path, exists, unknown_keys)`.
#[pyfunction]
#[pyo3(signature = (path=None))]
pub(crate) fn load_settings(
    py: Python<'_>,
    path: Option<PathBuf>,
) -> PyResult<(PySettings, PathBuf, bool, Vec<String>)> {
    let loaded = match path {
        Some(path) => Settings::load_from(&path),
        None => Settings::load(),
    }
    .map_err(|e| to_pyerr(py, e))?;
    Ok((
        PySettings {
            inner: loaded.settings,
        },
        loaded.path,
        loaded.exists,
        loaded.unknown_keys,
    ))
}

/// Writes the settings file and returns its path.
#[pyfunction]
#[pyo3(signature = (settings, path=None))]
pub(crate) fn save_settings(
    py: Python<'_>,
    settings: &PySettings,
    path: Option<PathBuf>,
) -> PyResult<PathBuf> {
    let path = match path {
        Some(path) => path,
        None => config::config_path().map_err(|e| to_pyerr(py, e))?,
    };
    settings.inner.save_to(&path).map_err(|e| to_pyerr(py, e))?;
    Ok(path)
}
