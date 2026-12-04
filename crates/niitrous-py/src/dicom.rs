//! DICOM conversion: `scan`, `read`, `convert`.

use std::path::PathBuf;
use std::sync::Mutex;

use niitrous_core::naming;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use crate::array::voxels_to_numpy;
use crate::errors::to_pyerr;
use crate::settings::PySettings;
use crate::util::json_to_py;

/// Normalizes text for use in a file name. With `legacy=True`, periods are dropped,
/// exactly as dicom2nifti did.
#[pyfunction]
#[pyo3(signature = (text, *, legacy=false))]
pub(crate) fn normalize_name(text: &str, legacy: bool) -> String {
    if legacy {
        naming::normalize_legacy(text)
    } else {
        naming::normalize(text)
    }
}

#[pyfunction]
pub(crate) fn scan(
    py: Python<'_>,
    sources: Vec<PathBuf>,
    settings: &PySettings,
) -> PyResult<Py<PyAny>> {
    let settings = settings.inner.clone();
    let series = py
        .detach(|| niitrous_core::scan(&sources, &settings))
        .map_err(|e| to_pyerr(py, e))?;
    let value = serde_json::to_value(series).expect("series serialize");
    Ok(json_to_py(py, &value)?.unbind())
}

/// Returns a dict: `data` (flat, Fortran order), `dtype`, `shape`, `affine` (4 rows),
/// `tr_te`, `bvals`, `bvecs`, `meta`. The Python side reshapes and wraps it in a `Volume`.
#[pyfunction]
#[pyo3(signature = (sources, series_uid, settings))]
pub(crate) fn read<'py>(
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
    out.set_item("rescale", volume.rescale)?;
    out.set_item("bvals", volume.bvals)?;
    out.set_item(
        "bvecs",
        volume
            .bvecs
            .map(|vectors| vectors.iter().map(|v| v.to_vec()).collect::<Vec<_>>()),
    )?;
    out.set_item("meta", json_to_py(py, &meta)?)?;
    out.set_item(
        "reference_dicom",
        volume
            .reference_dicom
            .as_deref()
            .map(|bytes| PyBytes::new(py, bytes)),
    )?;
    Ok(out)
}

/// Returns one dict per series: `series`, `outputs` (or None) and `error` (an exception
/// instance, or None). `progress(done, total)` is called as each series finishes.
#[pyfunction]
#[pyo3(signature = (sources, out, settings, progress=None))]
pub(crate) fn convert<'py>(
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
                files.set_item("reference_dicom", outputs.reference_dicom)?;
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
