//! Image files and voxel arrays.

use std::path::PathBuf;

use niitrous_core::dicom::pixels;
use niitrous_io::nifti::write::{self, Image};
use niitrous_io::{Compression, DType, WriteOptions};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::errors::to_pyerr;
use crate::settings::PySettings;

/// Writes one NIfTI file. `data` is the voxel bytes in Fortran order and native byte
/// order; `dtype` is a numpy name, `"rgb"` or `"rgba"`; `compression` is `"gzip"`,
/// `"zstd"` or `"none"`, and the levels come from `settings`. With `rescale` and the
/// `integer_scaling` setting, fractional data that `rescale` made from integers is
/// written as those integers with `scl_slope` / `scl_inter`.
#[pyfunction]
#[pyo3(signature = (path, data, dtype, shape, affine, tr_te, compression, settings, rescale=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_nifti(
    py: Python<'_>,
    path: PathBuf,
    data: &[u8],
    dtype: &str,
    shape: Vec<usize>,
    affine: [[f64; 4]; 4],
    tr_te: Option<(f64, f64)>,
    compression: &str,
    settings: &PySettings,
    rescale: Option<(f64, f64)>,
) -> PyResult<()> {
    let dtype = DType::from_name(dtype)
        .ok_or_else(|| PyTypeError::new_err(format!("cannot store {dtype} data in NIfTI")))?;
    let expected = shape.iter().product::<usize>() * dtype.size();
    if expected != data.len() {
        return Err(PyValueError::new_err(format!(
            "data size ({} bytes) does not match shape {shape:?} ({expected} bytes)",
            data.len()
        )));
    }
    let enabled = settings.inner.integer_scaling;
    let packed = rescale.filter(|_| enabled).and_then(|_| {
        pixels::with_float_bytes(dtype, data, |floats| {
            pixels::pack_for_write(floats, rescale, enabled)
        })
        .flatten()
    });
    let (dtype, bytes, scaling) = match &packed {
        Some((stored, scaling)) => (stored.dtype(), stored.as_bytes(), Some(*scaling)),
        None => (dtype, data, None),
    };
    let image = Image {
        dtype,
        bytes,
        shape: &shape,
        affine: &affine,
        tr_te,
        scaling,
    };
    let compression = match compression {
        "gzip" => Compression::Gzip,
        "zstd" => Compression::Zstd,
        "none" => Compression::None,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown compression '{other}'"
            )));
        }
    };
    let options = WriteOptions {
        compression,
        ..settings.inner.write_options()
    };
    py.detach(|| write::write(&path, &image, &options))
        .map_err(|e| to_pyerr(py, e.into()))
}

/// Writes FSL-style `.bval` and `.bvec` files.
#[pyfunction]
pub(crate) fn write_diffusion(
    py: Python<'_>,
    bval_path: PathBuf,
    bvec_path: PathBuf,
    bvals: Vec<f64>,
    bvecs: Vec<[f64; 3]>,
) -> PyResult<()> {
    write::write_bval(&bval_path, &bvals)
        .and_then(|()| write::write_bvec(&bvec_path, &bvecs))
        .map_err(|e| to_pyerr(py, e.into()))
}
