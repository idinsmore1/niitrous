//! `niitrous._core`: the Python extension module.
//!
//! Kept thin on purpose. The Python package (`python/niitrous`) owns the public API,
//! the result classes and the exception classes; this module moves data across the
//! boundary and releases the GIL around the Rust work.

use std::path::PathBuf;

use std::sync::Mutex;

use niitrous_core::config::{self, Compression, Settings};
use niitrous_core::nifti::write::{self, Image};
use niitrous_core::result::rgba_into_bytes;
use niitrous_core::{DType, Error, VoxelData, naming};
use numpy::IntoPyArray;
use pyo3::exceptions::{
    PyAttributeError, PyNotImplementedError, PyOSError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use serde_json::{Map, Value};

/// Raises the matching class from `niitrous.exceptions`.
fn to_pyerr(py: Python<'_>, error: Error) -> PyErr {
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

fn json_to_py<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
    py.import("json")?
        .call_method1("loads", (value.to_string(),))
}

/// Keyword arguments as a JSON object, via Python's own `json` module so that anything
/// not representable in a settings file is a `TypeError`.
fn kwargs_to_map(
    py: Python<'_>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Map<String, Value>> {
    let Some(kwargs) = kwargs else {
        return Ok(Map::new());
    };
    let text: String = py
        .import("json")?
        .call_method1("dumps", (kwargs,))?
        .extract()?;
    match serde_json::from_str(&text) {
        Ok(Value::Object(map)) => Ok(map),
        _ => Err(PyTypeError::new_err(
            "settings must be given as keyword arguments",
        )),
    }
}

/// An immutable set of options. Build one with keyword arguments, or derive one from
/// another with `replace`. Unknown names and invalid values raise `ConfigError`.
#[pyclass(name = "Settings", module = "niitrous", frozen)]
#[derive(Clone)]
struct PySettings {
    inner: Settings,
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
                "Settings has no setting '{name}'"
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
            "Settings is immutable; use settings.replace({name}=...) to get a changed copy"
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
fn _settings_from_json(py: Python<'_>, text: &str) -> PyResult<PySettings> {
    let (inner, _) = Settings::from_json_str(text).map_err(|e| to_pyerr(py, e))?;
    Ok(PySettings { inner })
}

/// The path of the settings file.
#[pyfunction]
fn config_path(py: Python<'_>) -> PyResult<PathBuf> {
    config::config_path().map_err(|e| to_pyerr(py, e))
}

/// Returns `(settings, path, exists, unknown_keys)`.
#[pyfunction]
#[pyo3(signature = (path=None))]
fn load_settings(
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
fn save_settings(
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

/// Normalizes text for use in a file name. With `legacy=True`, periods are dropped,
/// exactly as dicom2nifti did.
#[pyfunction]
#[pyo3(signature = (text, *, legacy=false))]
fn normalize_name(text: &str, legacy: bool) -> String {
    if legacy {
        naming::normalize_legacy(text)
    } else {
        naming::normalize(text)
    }
}

#[pyfunction]
fn scan(py: Python<'_>, sources: Vec<PathBuf>, settings: &PySettings) -> PyResult<Py<PyAny>> {
    let settings = settings.inner.clone();
    let series = py
        .detach(|| niitrous_core::scan(&sources, &settings))
        .map_err(|e| to_pyerr(py, e))?;
    let value = serde_json::to_value(series).expect("series serialize");
    Ok(json_to_py(py, &value)?.unbind())
}

/// The voxel buffer as a flat numpy array that takes ownership of it: no copy. Colour
/// data comes out as bytes, four per voxel.
fn voxels_to_numpy(py: Python<'_>, data: VoxelData) -> Bound<'_, PyAny> {
    match data {
        VoxelData::I8(v) => v.into_pyarray(py).into_any(),
        VoxelData::U8(v) => v.into_pyarray(py).into_any(),
        VoxelData::I16(v) => v.into_pyarray(py).into_any(),
        VoxelData::U16(v) => v.into_pyarray(py).into_any(),
        VoxelData::I32(v) => v.into_pyarray(py).into_any(),
        VoxelData::U32(v) => v.into_pyarray(py).into_any(),
        VoxelData::F32(v) => v.into_pyarray(py).into_any(),
        VoxelData::F64(v) => v.into_pyarray(py).into_any(),
        VoxelData::Rgba(v) => rgba_into_bytes(v).into_pyarray(py).into_any(),
    }
}

/// Returns a dict: `data` (flat, Fortran order), `dtype`, `shape`, `affine` (4 rows),
/// `tr_te`, `bvals`, `bvecs`, `meta`. The Python side reshapes and wraps it in a `Volume`.
#[pyfunction]
#[pyo3(signature = (sources, series_uid, settings))]
fn read<'py>(
    py: Python<'py>,
    sources: Vec<PathBuf>,
    series_uid: Option<String>,
    settings: &PySettings,
) -> PyResult<Bound<'py, PyDict>> {
    let settings = settings.inner.clone();
    let volume = py
        .detach(|| niitrous_core::read(&sources, series_uid.as_deref(), &settings))
        .map_err(|e| to_pyerr(py, e))?;
    let meta = serde_json::to_value(&volume.meta).expect("sidecar serializes");
    let out = PyDict::new(py);
    out.set_item("dtype", volume.data.dtype().name())?;
    out.set_item("data", voxels_to_numpy(py, volume.data))?;
    out.set_item("shape", volume.shape)?;
    out.set_item("affine", volume.affine.map(|row| row.to_vec()).to_vec())?;
    out.set_item("tr_te", volume.tr_te)?;
    out.set_item("bvals", volume.bvals)?;
    out.set_item(
        "bvecs",
        volume
            .bvecs
            .map(|vectors| vectors.iter().map(|v| v.to_vec()).collect::<Vec<_>>()),
    )?;
    out.set_item("meta", json_to_py(py, &meta)?)?;
    Ok(out)
}

/// Returns one dict per series: `series`, `outputs` (or None) and `error` (an exception
/// instance, or None). `progress(done, total)` is called as each series finishes.
#[pyfunction]
#[pyo3(signature = (sources, out, settings, progress=None))]
fn convert<'py>(
    py: Python<'py>,
    sources: Vec<PathBuf>,
    out: PathBuf,
    settings: &PySettings,
    progress: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    let settings = settings.inner.clone();
    // The first exception raised by the callback; it stops further calls and is
    // re-raised once the conversion has finished.
    let callback_error: Mutex<Option<PyErr>> = Mutex::new(None);
    let report = |done: usize, total: usize| {
        let Some(callback) = &progress else { return };
        let mut failed = callback_error.lock().unwrap_or_else(|e| e.into_inner());
        if failed.is_none() {
            *failed = Python::attach(|py| callback.call1(py, (done, total)).err());
        }
    };
    let outcomes = py
        .detach(|| niitrous_core::convert_with_progress(&sources, &out, &settings, &report))
        .map_err(|e| to_pyerr(py, e))?;
    if let Some(error) = callback_error
        .into_inner()
        .unwrap_or_else(|e| e.into_inner())
    {
        return Err(error);
    }
    let results = PyList::empty(py);
    for outcome in outcomes {
        let entry = PyDict::new(py);
        let series = serde_json::to_value(&outcome.series).expect("series serializes");
        entry.set_item("series", json_to_py(py, &series)?)?;
        match outcome.result {
            Ok(outputs) => {
                let files = PyDict::new(py);
                files.set_item("nifti", outputs.nifti)?;
                files.set_item("sidecar", outputs.sidecar)?;
                files.set_item("bval", outputs.bval)?;
                files.set_item("bvec", outputs.bvec)?;
                entry.set_item("outputs", files)?;
                entry.set_item("error", py.None())?;
            }
            Err(error) => {
                entry.set_item("outputs", py.None())?;
                entry.set_item("error", to_pyerr(py, error).into_value(py))?;
            }
        }
        results.append(entry)?;
    }
    Ok(results)
}

/// Writes one NIfTI file. `data` is the voxel bytes in Fortran order and native byte
/// order; `dtype` is a numpy name or `"rgba"`.
#[pyfunction]
#[pyo3(signature = (path, data, dtype, shape, affine, tr_te, gzip, gzip_level))]
#[allow(clippy::too_many_arguments)]
fn write_nifti(
    py: Python<'_>,
    path: PathBuf,
    data: &[u8],
    dtype: &str,
    shape: Vec<usize>,
    affine: [[f64; 4]; 4],
    tr_te: Option<(f64, f64)>,
    gzip: bool,
    gzip_level: u8,
) -> PyResult<()> {
    let dtype = DType::from_name(dtype)
        .ok_or_else(|| PyTypeError::new_err(format!("cannot store {dtype} data in NIfTI")))?;
    if shape.iter().product::<usize>() * dtype.size() != data.len() {
        return Err(PyValueError::new_err(
            "the data size does not match the shape",
        ));
    }
    let image = Image {
        dtype,
        bytes: data,
        shape: &shape,
        affine: &affine,
        tr_te,
    };
    let compression = if gzip {
        Compression::Gzip
    } else {
        Compression::None
    };
    py.detach(|| write::write(&path, &image, compression, gzip_level))
        .map_err(|e| to_pyerr(py, e))
}

/// Writes FSL-style `.bval` and `.bvec` files.
#[pyfunction]
fn write_diffusion(
    py: Python<'_>,
    bval_path: PathBuf,
    bvec_path: PathBuf,
    bvals: Vec<f64>,
    bvecs: Vec<[f64; 3]>,
) -> PyResult<()> {
    write::write_bval(&bval_path, &bvals)
        .and_then(|()| write::write_bvec(&bvec_path, &bvecs))
        .map_err(|e| to_pyerr(py, e))
}

/// Runs the `niitrous` command line; returns the exit status.
#[pyfunction]
fn cli_main(py: Python<'_>, argv: Vec<String>) -> u8 {
    py.detach(|| niitrous_cli::run_status(argv))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", niitrous_core::VERSION)?;
    m.add("HAS_CODECS", niitrous_core::HAS_CODECS)?;
    m.add("DEFAULT_NAMING", naming::DEFAULT_TEMPLATE)?;
    m.add("NAMING_PLACEHOLDERS", naming::PLACEHOLDERS.to_vec())?;
    m.add(
        "IDENTIFYING_KEYWORDS",
        niitrous_core::sidecar::IDENTIFYING_KEYWORDS.to_vec(),
    )?;
    m.add_class::<PySettings>()?;
    m.add_function(wrap_pyfunction!(_settings_from_json, m)?)?;
    m.add_function(wrap_pyfunction!(config_path, m)?)?;
    m.add_function(wrap_pyfunction!(load_settings, m)?)?;
    m.add_function(wrap_pyfunction!(save_settings, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_name, m)?)?;
    m.add_function(wrap_pyfunction!(scan, m)?)?;
    m.add_function(wrap_pyfunction!(read, m)?)?;
    m.add_function(wrap_pyfunction!(convert, m)?)?;
    m.add_function(wrap_pyfunction!(write_nifti, m)?)?;
    m.add_function(wrap_pyfunction!(write_diffusion, m)?)?;
    m.add_function(wrap_pyfunction!(cli_main, m)?)?;
    Ok(())
}
