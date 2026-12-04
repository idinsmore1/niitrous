//! Voxel buffers to and from numpy arrays.

use niitrous_io::dtype::{complex_into_parts, rgb_into_bytes, rgba_into_bytes};
use niitrous_io::{DType, VoxelData};
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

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

/// The numpy dtype of an element type. Colour is a structured dtype with fields `R`,
/// `G`, `B` and, for RGBA, `A`, as in nibabel.
pub(crate) fn numpy_dtype<'py>(py: Python<'py>, dtype: DType) -> PyResult<Bound<'py, PyAny>> {
    let numpy = py.import("numpy")?;
    let channels = match dtype {
        DType::Rgb => "RGB",
        DType::Rgba => "RGBA",
        other => return numpy.call_method1("dtype", (other.name(),)),
    };
    let fields = PyList::empty(py);
    for channel in channels.chars() {
        fields.append((channel.to_string(), "u1"))?;
    }
    numpy.call_method1("dtype", (fields,))
}

/// The element type of a numpy dtype, if NIfTI can store it.
pub(crate) fn dtype_of(dtype: &Bound<'_, PyAny>) -> PyResult<DType> {
    let names = dtype.getattr("names")?;
    if !names.is_none() {
        let names: Vec<String> = names.extract()?;
        let size: usize = dtype.getattr("itemsize")?.extract()?;
        match (names.join("").as_str(), size) {
            ("RGB", 3) => return Ok(DType::Rgb),
            ("RGBA", 4) => return Ok(DType::Rgba),
            _ => {}
        }
    }
    let name: String = dtype.getattr("name")?.extract()?;
    DType::from_name(&name)
        .filter(|d| !d.is_colour())
        .ok_or_else(|| PyTypeError::new_err(format!("cannot store {name} data in an image")))
}

/// The voxel buffer as a numpy array of `shape`, taking ownership: no copy.
pub(crate) fn voxels_to_array<'py>(
    py: Python<'py>,
    data: VoxelData,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let dtype = data.dtype();
    let mut array = voxels_to_numpy(py, data);
    if dtype.is_complex() || dtype.is_colour() {
        array = array.call_method1("view", (numpy_dtype(py, dtype)?,))?;
    }
    let order = PyDict::new(py);
    order.set_item("order", "F")?;
    array.call_method("reshape", (PyTuple::new(py, shape)?,), Some(&order))
}

/// An array's voxels in Fortran order, and its shape. Any array-like is accepted; the
/// values are copied once.
pub(crate) fn array_to_voxels(
    py: Python<'_>,
    array: &Bound<'_, PyAny>,
) -> PyResult<(VoxelData, Vec<usize>)> {
    let numpy = py.import("numpy")?;
    let mut array = numpy.call_method1("asfortranarray", (array,))?;
    let dtype = dtype_of(&array.getattr("dtype")?)?;
    let native: bool = array.getattr("dtype")?.getattr("isnative")?.extract()?;
    if !native {
        let swapped = array
            .getattr("dtype")?
            .call_method1("newbyteorder", ("=",))?;
        array = array.call_method1("astype", (swapped,))?;
    }
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    macro_rules! direct {
        ($($variant:ident: $t:ty),*) => {
            match dtype {
                $(DType::$variant => {
                    if let Ok(typed) = array.cast::<PyArrayDyn<$t>>() {
                        if let Ok(slice) = typed.readonly().as_slice() {
                            return Ok((VoxelData::$variant(slice.to_vec()), shape));
                        }
                    }
                })*
                _ => {}
            }
        };
    }
    direct!(I8: i8, U8: u8, I16: i16, U16: u16, I32: i32, U32: u32, I64: i64, U64: u64, F32: f32, F64: f64);
    // Complex, colour, and anything not laid out contiguously: through bytes.
    let order = PyDict::new(py);
    order.set_item("order", "F")?;
    let bytes = array.call_method("tobytes", (), Some(&order))?;
    let bytes = bytes.cast::<PyBytes>()?;
    let data = VoxelData::from_bytes(dtype, bytes.as_bytes())
        .ok_or_else(|| PyTypeError::new_err("the array's size does not match its type"))?;
    Ok((data, shape))
}
