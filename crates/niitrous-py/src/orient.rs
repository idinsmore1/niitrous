//! Orientation and whole-image functions for Python: `niitrous.orient` and
//! `niitrous.squeeze`, `concat`, `four_to_three`.

use niitrous_io::orient::{self, AxisOrnt, Ornt};
use niitrous_io::{Image, funcs};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::array::{array_to_voxels, voxels_to_array};
use crate::errors::io_err;
use crate::image::{PyImage, affine_from_py, affine_to_py};

/// Rows of `(axis, direction)`, direction 1 or -1, as nibabel writes orientations.
type Rows = Vec<(i64, i64)>;

fn to_rows(ornt: &Ornt) -> Rows {
    ornt.iter()
        .map(|entry| (entry.axis as i64, if entry.flip { -1 } else { 1 }))
        .collect()
}

fn from_rows(rows: &Bound<'_, PyAny>) -> PyResult<Ornt> {
    let invalid = || {
        PyValueError::new_err(
            "an orientation is three rows of (axis, direction), with axes 0, 1 and 2 and \
             directions 1 or -1",
        )
    };
    // Whole numbers, whether they come as ints or as the floats nibabel uses.
    let rows: Vec<Vec<f64>> = rows
        .call_method0("tolist")
        .unwrap_or_else(|_| rows.clone())
        .extract()
        .map_err(|_| invalid())?;
    if rows.len() != 3 {
        return Err(invalid());
    }
    let mut ornt = orient::CANONICAL;
    for (entry, row) in ornt.iter_mut().zip(&rows) {
        let &[axis, direction] = row.as_slice() else {
            return Err(invalid());
        };
        if ![0.0, 1.0, 2.0].contains(&axis) || direction.abs() != 1.0 {
            return Err(invalid());
        }
        *entry = AxisOrnt {
            axis: axis as usize,
            flip: direction < 0.0,
        };
    }
    Ok(ornt)
}

fn codes_from_py(codes: &Bound<'_, PyAny>) -> PyResult<String> {
    match codes.extract::<String>() {
        Ok(codes) => Ok(codes),
        Err(_) => Ok(codes.extract::<Vec<String>>()?.concat()),
    }
}

#[pyfunction]
pub(crate) fn io_orientation(py: Python<'_>, affine: &Bound<'_, PyAny>) -> PyResult<Rows> {
    let ornt = orient::io_orientation(&affine_from_py(affine)?).map_err(|e| io_err(py, e))?;
    Ok(to_rows(&ornt))
}

#[pyfunction]
pub(crate) fn ornt_transform(
    py: Python<'_>,
    start: &Bound<'_, PyAny>,
    end: &Bound<'_, PyAny>,
) -> PyResult<Rows> {
    let transform =
        orient::ornt_transform(&from_rows(start)?, &from_rows(end)?).map_err(|e| io_err(py, e))?;
    Ok(to_rows(&transform))
}

#[pyfunction]
pub(crate) fn ornt2axcodes<'py>(
    py: Python<'py>,
    ornt: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let codes = orient::ornt_to_axcodes(&from_rows(ornt)?);
    PyTuple::new(py, codes.chars().map(String::from).collect::<Vec<_>>())
}

#[pyfunction]
pub(crate) fn axcodes2ornt(py: Python<'_>, axcodes: &Bound<'_, PyAny>) -> PyResult<Rows> {
    let ornt = orient::axcodes_to_ornt(&codes_from_py(axcodes)?).map_err(|e| io_err(py, e))?;
    Ok(to_rows(&ornt))
}

#[pyfunction]
pub(crate) fn inv_ornt_aff<'py>(
    py: Python<'py>,
    ornt: &Bound<'py, PyAny>,
    shape: Vec<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    affine_to_py(py, &orient::inv_ornt_aff(&from_rows(ornt)?, &shape))
}

#[pyfunction]
pub(crate) fn apply_orientation<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    ornt: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ornt = from_rows(ornt)?;
    let (data, shape) = array_to_voxels(py, array)?;
    let (data, shape) = py
        .detach(|| orient::apply_orientation(&data, &shape, &ornt))
        .map_err(|e| io_err(py, e))?;
    voxels_to_array(py, data, &shape)
}

/// `image` without its trailing axes of length one, down to three axes.
#[pyfunction]
pub(crate) fn squeeze(py: Python<'_>, image: &Bound<'_, PyImage>) -> PyResult<PyImage> {
    let image = image.borrow().to_image(py)?;
    let squeezed = py
        .detach(|| funcs::squeeze(&image))
        .map_err(|e| io_err(py, e))?;
    PyImage::from_image(py, squeezed, None)
}

/// One image from several: stacked along a new last axis, or joined along `axis`.
/// With `check_affines`, the images must share an affine.
#[pyfunction]
#[pyo3(signature = (images, axis=None, check_affines=true))]
pub(crate) fn concat(
    py: Python<'_>,
    images: Vec<Bound<'_, PyImage>>,
    axis: Option<isize>,
    check_affines: bool,
) -> PyResult<PyImage> {
    let images: Vec<Image> = images
        .iter()
        .map(|image| image.borrow().to_image(py))
        .collect::<PyResult<_>>()?;
    let ndim = images.first().map_or(0, Image::ndim) as isize;
    let axis = match axis {
        Some(axis) if axis < -ndim || axis >= ndim => {
            return Err(PyValueError::new_err(format!(
                "axis {axis} is out of range for images of {ndim} dimensions"
            )));
        }
        Some(axis) if axis < 0 => Some((axis + ndim) as usize),
        Some(axis) => Some(axis as usize),
        None => None,
    };
    let joined = py
        .detach(|| {
            let refs: Vec<&Image> = images.iter().collect();
            funcs::concat(&refs, axis, check_affines)
        })
        .map_err(|e| io_err(py, e))?;
    PyImage::from_image(py, joined, None)
}

/// The volumes of a four-dimensional image, as three-dimensional images.
#[pyfunction]
pub(crate) fn four_to_three(py: Python<'_>, image: &Bound<'_, PyImage>) -> PyResult<Vec<PyImage>> {
    let image = image.borrow().to_image(py)?;
    let volumes = py
        .detach(|| funcs::four_to_three(&image))
        .map_err(|e| io_err(py, e))?;
    volumes
        .into_iter()
        .map(|volume| PyImage::from_image(py, volume, None))
        .collect()
}
