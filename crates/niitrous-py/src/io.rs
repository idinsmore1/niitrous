//! Image files and voxel arrays.

use std::path::PathBuf;

use niitrous_io::dtype::{complex_into_parts, rgb_into_bytes, rgba_into_bytes};
use niitrous_io::nifti::write::{self, Image};
use niitrous_io::{Compression, DType, VoxelData, WriteOptions};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::errors::to_pyerr;
use crate::settings::PySettings;

/// The voxel buffer as a flat numpy array that takes ownership of it: no copy. Colour
/// data comes out as bytes, three or four per voxel, and complex data as floats, two
/// per voxel.
pub(crate) fn voxels_to_numpy(py: Python<'_>, data: VoxelData) -> Bound<'_, PyAny> {
    match data {
        VoxelData::I8(v) => v.into_pyarray(py).into_any(),
        VoxelData::U8(v) => v.into_pyarray(py).into_any(),
        VoxelData::I16(v) => v.into_pyarray(py).into_any(),
        VoxelData::U16(v) => v.into_pyarray(py).into_any(),
        VoxelData::I32(v) => v.into_pyarray(py).into_any(),
        VoxelData::U32(v) => v.into_pyarray(py).into_any(),
        VoxelData::F32(v) => v.into_pyarray(py).into_any(),
        VoxelData::F64(v) => v.into_pyarray(py).into_any(),
        VoxelData::I64(v) => v.into_pyarray(py).into_any(),
        VoxelData::U64(v) => v.into_pyarray(py).into_any(),
        VoxelData::C64(v) => complex_into_parts(v).into_pyarray(py).into_any(),
        VoxelData::C128(v) => complex_into_parts(v).into_pyarray(py).into_any(),
        VoxelData::Rgb(v) => rgb_into_bytes(v).into_pyarray(py).into_any(),
        VoxelData::Rgba(v) => rgba_into_bytes(v).into_pyarray(py).into_any(),
    }
}

/// Writes one NIfTI file. `data` is the voxel bytes in Fortran order and native byte
/// order; `dtype` is a numpy name, `"rgb"` or `"rgba"`; `compression` is `"gzip"`,
/// `"zstd"` or `"none"`, and the levels come from `settings`.
#[pyfunction]
#[pyo3(signature = (path, data, dtype, shape, affine, tr_te, compression, settings))]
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
