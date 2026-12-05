//! `Image`, `Header` and `ArrayProxy`: images as Python sees them.
//!
//! Unlike the DICOM side, these classes are defined here rather than in the Python
//! package, so the same types serve Rust and Python.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use niitrous_io::affine::Affine;
use niitrous_io::header::nifti::{XFORM_CODES, xform_code};
use niitrous_io::header::{NiftiHeader, Value};
use niitrous_io::proxy::Slicer;
use niitrous_io::{ArrayProxy, DType, Data, Extension, Header, Image, VoxelData};
use pyo3::exceptions::{PyIndexError, PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use pyo3::types::{PyBool, PyBytes, PyDict, PyEllipsis, PyList, PySlice, PyTuple};

use crate::array::{array_to_voxels, dtype_of, numpy_dtype, voxels_to_array};
use crate::errors::io_err;
use crate::settings::PySettings;

pub(crate) fn affine_to_py<'py>(py: Python<'py>, affine: &Affine) -> PyResult<Bound<'py, PyAny>> {
    let rows: Vec<Vec<f64>> = affine.iter().map(|row| row.to_vec()).collect();
    py.import("numpy")?.call_method1("array", (rows, "float64"))
}

pub(crate) fn affine_from_py(value: &Bound<'_, PyAny>) -> PyResult<Affine> {
    let array = value
        .py()
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?;
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    if shape != [4, 4] {
        return Err(PyValueError::new_err(format!(
            "affine must be a 4x4 matrix, got shape {shape:?}"
        )));
    }
    array.call_method0("tolist")?.extract()
}

fn value_to_py<'py>(py: Python<'py>, value: Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match value {
        Value::Int(x) => x.into_pyobject(py)?.into_any(),
        Value::Float(x) => x.into_pyobject(py)?.into_any(),
        Value::Text(x) => x.into_pyobject(py)?.into_any(),
        Value::Ints(x) => x.into_pyobject(py)?.into_any(),
        Value::Floats(x) => x.into_pyobject(py)?.into_any(),
    })
}

fn value_from_py(value: &Bound<'_, PyAny>) -> PyResult<Value> {
    if let Ok(text) = value.extract::<String>() {
        return Ok(Value::Text(text));
    }
    if let Ok(bytes) = value.cast::<PyBytes>() {
        return Ok(Value::Text(
            bytes.as_bytes().iter().map(|&b| b as char).collect(),
        ));
    }
    if let Ok(x) = value.extract::<i64>() {
        return Ok(Value::Int(x));
    }
    if let Ok(x) = value.extract::<f64>() {
        return Ok(Value::Float(x));
    }
    if let Ok(x) = value.extract::<Vec<i64>>() {
        return Ok(Value::Ints(x));
    }
    if let Ok(x) = value.extract::<Vec<f64>>() {
        return Ok(Value::Floats(x));
    }
    Err(PyTypeError::new_err(
        "header field values must be a string, number, or sequence of numbers",
    ))
}

/// An xform code from its number or its name.
fn code_from_py(py: Python<'_>, code: Option<&Bound<'_, PyAny>>, current: i32) -> PyResult<i32> {
    let Some(code) = code.filter(|c| !c.is_none()) else {
        // As nibabel: keep a code that is set, otherwise `aligned`.
        return Ok(if current != 0 { current } else { 2 });
    };
    let found = match code.extract::<String>() {
        Ok(name) => xform_code(&name),
        Err(_) => {
            let number: i32 = code.extract()?;
            XFORM_CODES
                .iter()
                .any(|(c, _)| *c == number)
                .then_some(number)
        }
    };
    found.ok_or_else(|| {
        let names: Vec<&str> = XFORM_CODES.iter().map(|(_, n)| *n).collect();
        io_err(
            py,
            niitrous_io::Error::Header(format!(
                "invalid xform code {}: expected one of {names:?} or an integer from 0 to 5",
                code.repr().map(|r| r.to_string()).unwrap_or_default()
            )),
        )
    })
}

/// An image header. Fields are read and set by their standard names:
/// `header["descrip"]`, `header["pixdim"] = [...]`.
#[pyclass(name = "Header", module = "niitrous")]
#[derive(Clone)]
pub(crate) struct PyHeader {
    pub(crate) inner: Header,
}

impl PyHeader {
    fn not_nifti(&self, py: Python<'_>) -> PyErr {
        io_err(
            py,
            niitrous_io::Error::Header(format!(
                "{} headers do not have qform, sform, or units (NIfTI only)",
                self.inner.format()
            )),
        )
    }

    fn nifti(&self, py: Python<'_>) -> PyResult<&NiftiHeader> {
        self.inner.as_nifti().ok_or_else(|| self.not_nifti(py))
    }

    fn nifti_mut(&mut self, py: Python<'_>) -> PyResult<&mut NiftiHeader> {
        let error = self.not_nifti(py);
        self.inner.as_nifti_mut().ok_or(error)
    }
}

#[pymethods]
impl PyHeader {
    /// An empty header. `format` is `"nifti1"` (the default), `"nifti2"`, `"analyze"`,
    /// `"spm99"`, `"spm2"` or `"mgh"`; 1 and 2 also mean the NIfTI versions.
    #[new]
    #[pyo3(signature = (format=None))]
    fn new(py: Python<'_>, format: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let name = match format.filter(|f| !f.is_none()) {
            None => "nifti1".to_owned(),
            Some(format) => match format.extract::<String>() {
                Ok(name) => name,
                Err(_) => format!("nifti{}", format.extract::<i64>()?),
            },
        };
        Ok(Self {
            inner: Header::new(&name).map_err(|e| io_err(py, e))?,
        })
    }

    /// Parse raw header bytes, detecting the format automatically. Analyze headers are
    /// read as SPM2.
    #[staticmethod]
    fn from_bytes(py: Python<'_>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: Header::from_bytes(data).map_err(|e| io_err(py, e))?,
        })
    }

    /// The header as file bytes.
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.inner.to_bytes().map_err(|e| io_err(py, e))?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn copy(&self) -> Self {
        self.clone()
    }

    /// Convert this header to another format, preserving shape, dtype, voxel sizes,
    /// scaling, description, and the affine (as supported by the target format).
    fn convert(&self, py: Python<'_>, format: &str) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.convert(format).map_err(|e| io_err(py, e))?,
        })
    }

    /// `"nifti1"`, `"nifti2"`, `"analyze"`, `"spm99"`, `"spm2"` or `"mgh"`.
    #[getter]
    fn format(&self) -> &'static str {
        self.inner.format()
    }

    /// Byte order of the file the header came from: `"<"` or `">"`.
    #[getter]
    fn endianness(&self) -> &'static str {
        self.inner.endian().symbol()
    }

    fn keys(&self) -> Vec<&'static str> {
        self.inner.fields()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for name in self.inner.fields() {
            if let Some(value) = self.inner.get(name) {
                out.set_item(name, value_to_py(py, value)?)?;
            }
        }
        Ok(out)
    }

    fn __contains__(&self, name: &str) -> bool {
        self.inner.get(name).is_some()
    }

    fn __getitem__<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        match self.inner.get(name) {
            Some(value) => value_to_py(py, value),
            None => Err(PyKeyError::new_err(name.to_owned())),
        }
    }

    fn __setitem__(
        &mut self,
        py: Python<'_>,
        name: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let value = value_from_py(value)?;
        if self.inner.get(name).is_none() {
            return Err(PyKeyError::new_err(name.to_owned()));
        }
        self.inner.set(name, &value).map_err(|e| io_err(py, e))
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|o| o.borrow().inner == self.inner)
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(format!(
            "Header(format={}, shape={:?}, dtype={}, zooms={:?})",
            self.inner.format(),
            self.inner.shape().unwrap_or_default(),
            self.inner.dtype().map_or("unsupported", DType::name),
            self.inner.zooms()
        ))
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.shape().map_err(|e| io_err(py, e))?)
    }

    /// Element type of the stored voxels, as a numpy dtype.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        numpy_dtype(py, self.inner.dtype().map_err(|e| io_err(py, e))?)
    }

    /// Voxel sizes, one per dimension.
    #[getter]
    fn zooms<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.zooms())
    }

    fn set_zooms(&mut self, py: Python<'_>, zooms: Vec<f64>) -> PyResult<()> {
        self.inner.set_zooms(&zooms).map_err(|e| io_err(py, e))
    }

    /// `(slope, inter)` applied to stored values on reading, or `None`.
    #[getter]
    fn slope_inter(&self, py: Python<'_>) -> PyResult<Option<(f64, f64)>> {
        self.inner.slope_inter().map_err(|e| io_err(py, e))
    }

    #[pyo3(signature = (slope=None, inter=None))]
    fn set_slope_inter(
        &mut self,
        py: Python<'_>,
        slope: Option<f64>,
        inter: Option<f64>,
    ) -> PyResult<()> {
        self.inner
            .set_slope_inter(slope.map(|slope| (slope, inter.unwrap_or(0.0))))
            .map_err(|e| io_err(py, e))
    }

    /// Units of the spatial and time axes, by name. NIfTI only.
    #[getter]
    fn units(&self, py: Python<'_>) -> PyResult<(&'static str, &'static str)> {
        Ok(self.nifti(py)?.units())
    }

    #[pyo3(signature = (space="unknown", time="unknown"))]
    fn set_units(&mut self, py: Python<'_>, space: &str, time: &str) -> PyResult<()> {
        self.nifti_mut(py)?
            .set_units(space, time)
            .map_err(|e| io_err(py, e))
    }

    /// Return the qform affine (NIfTI only). When `coded=True`, returns `None` if
    /// `qform_code` is unknown (0).
    #[pyo3(signature = (coded=false))]
    fn get_qform<'py>(&self, py: Python<'py>, coded: bool) -> PyResult<Option<Bound<'py, PyAny>>> {
        let nifti = self.nifti(py)?;
        if coded && nifti.qform_code == 0 {
            return Ok(None);
        }
        affine_to_py(py, &nifti.qform()).map(Some)
    }

    /// Return the sform affine (NIfTI only). When `coded=True`, returns `None` if
    /// `sform_code` is unknown (0).
    #[pyo3(signature = (coded=false))]
    fn get_sform<'py>(&self, py: Python<'py>, coded: bool) -> PyResult<Option<Bound<'py, PyAny>>> {
        let nifti = self.nifti(py)?;
        if coded && nifti.sform_code == 0 {
            return Ok(None);
        }
        affine_to_py(py, &nifti.sform()).map(Some)
    }

    /// Store an affine in the qform (dropping any shear). `code` may be a name (e.g.,
    /// `"scanner"`) or an integer; if omitted, preserves any existing nonzero code or
    /// defaults to `"aligned"`.
    #[pyo3(signature = (affine, code=None))]
    fn set_qform(
        &mut self,
        py: Python<'_>,
        affine: &Bound<'_, PyAny>,
        code: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let code = code_from_py(py, code, self.nifti(py)?.qform_code)?;
        self.nifti_mut(py)?
            .set_qform(&affine_from_py(affine)?, code);
        Ok(())
    }

    #[pyo3(signature = (affine, code=None))]
    fn set_sform(
        &mut self,
        py: Python<'_>,
        affine: &Bound<'_, PyAny>,
        code: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let code = code_from_py(py, code, self.nifti(py)?.sform_code)?;
        self.nifti_mut(py)?
            .set_sform(&affine_from_py(affine)?, code);
        Ok(())
    }

    /// Return the best available affine for this header (for NIfTI: sform, then qform,
    /// then a fallback derived from shape and voxel sizes).
    fn best_affine<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        affine_to_py(py, &self.inner.best_affine())
    }
}

/// A numpy dtype argument as an element type; `None` stays `None`.
fn wanted_dtype<'py>(
    py: Python<'py>,
    dtype: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    match dtype.filter(|d| !d.is_none()) {
        Some(dtype) => py
            .import("numpy")?
            .call_method1("dtype", (dtype,))
            .map(Some),
        None => Ok(None),
    }
}

/// Reads a proxy into a numpy array. Float dtypes are produced directly, in one pass
/// over the file's bytes; any other dtype is a cast of the scaled array.
fn read_proxy<'py>(
    py: Python<'py>,
    proxy: &ArrayProxy,
    dtype: Option<&Bound<'py, PyAny>>,
    scaled: bool,
    threads: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let dtype = wanted_dtype(py, dtype)?;
    let name: Option<String> = match &dtype {
        Some(d) => Some(d.getattr("name")?.extract()?),
        None => None,
    };
    let complex = proxy.dtype().is_complex();
    let direct = match (name.as_deref(), complex) {
        (Some("float64"), false) | (Some("complex128"), true) => Some(false),
        (Some("float32"), false) | (Some("complex64"), true) => Some(true),
        _ => None,
    };
    let data: VoxelData = py
        .detach(|| {
            niitrous_io::pool::install(threads, || match (scaled, direct) {
                (false, _) => proxy.read_unscaled(),
                (true, Some(single)) => proxy.read_float(single),
                (true, None) => proxy.read(),
            })?
        })
        .map_err(|e| io_err(py, e))?;
    let array = voxels_to_array(py, data, proxy.shape())?;
    match dtype {
        Some(dtype) if !array.getattr("dtype")?.eq(&dtype)? => {
            let kwargs = PyDict::new(py);
            kwargs.set_item("copy", false)?;
            array.call_method("astype", (dtype,), Some(&kwargs))
        }
        _ => Ok(array),
    }
}

/// A key of integers, slices and at most one ellipsis as one slicer per axis, so that
/// only what it selects is read. `None` for any other kind of key.
fn slicers(key: &Bound<'_, PyAny>, shape: &[usize]) -> PyResult<Option<Vec<Slicer>>> {
    let items: Vec<Bound<'_, PyAny>> = match key.cast::<PyTuple>() {
        Ok(tuple) => tuple.iter().collect(),
        Err(_) => vec![key.clone()],
    };
    let is_ellipsis = |item: &Bound<'_, PyAny>| item.is_instance_of::<PyEllipsis>();
    let given = items.iter().filter(|item| !is_ellipsis(item)).count();
    if items.len() - given > 1 {
        return Ok(None);
    }
    if given > shape.len() {
        return Err(PyIndexError::new_err(format!(
            "too many indices for array: array is {}-dimensional, but {given} were indexed",
            shape.len()
        )));
    }
    let mut out = Vec::with_capacity(shape.len());
    for item in &items {
        if is_ellipsis(item) {
            let skipped = shape.len() - given;
            out.extend(
                shape[out.len()..out.len() + skipped]
                    .iter()
                    .map(|&n| Slicer::full(n)),
            );
            continue;
        }
        let axis = out.len();
        let len = shape[axis];
        if let Ok(slice) = item.cast::<PySlice>() {
            let Ok(indices) = slice.indices(len as isize) else {
                return Ok(None);
            };
            out.push(if indices.slicelength == 0 {
                Slicer::Range {
                    start: 0,
                    step: 1,
                    count: 0,
                }
            } else {
                Slicer::Range {
                    start: indices.start as usize,
                    step: indices.step,
                    count: indices.slicelength,
                }
            });
        } else if !item.is_instance_of::<PyBool>() && item.hasattr("__index__")? {
            let Ok(index) = item
                .call_method0("__index__")
                .and_then(|i| i.extract::<isize>())
            else {
                return Ok(None);
            };
            let wrapped = if index < 0 {
                index + len as isize
            } else {
                index
            };
            if wrapped < 0 || wrapped >= len as isize {
                return Err(PyIndexError::new_err(format!(
                    "index {index} is out of bounds for axis {axis} with size {len}"
                )));
            }
            out.push(Slicer::Index(wrapped as usize));
        } else {
            return Ok(None);
        }
    }
    let rest = out.len();
    out.extend(shape[rest..].iter().map(|&n| Slicer::full(n)));
    Ok(Some(out))
}

/// An array still in its file. `numpy.asarray(proxy)` reads it, applying the header's
/// scaling; indexing reads it too.
#[pyclass(name = "ArrayProxy", module = "niitrous", frozen)]
pub(crate) struct PyArrayProxy {
    inner: ArrayProxy,
}

#[pymethods]
impl PyArrayProxy {
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.shape())
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.inner.shape().len()
    }

    /// Element type as stored in the file.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        numpy_dtype(py, self.inner.dtype())
    }

    #[getter]
    fn slope(&self) -> f64 {
        self.inner.slope()
    }

    #[getter]
    fn inter(&self) -> f64 {
        self.inner.inter()
    }

    /// Where the data starts in the uncompressed file.
    #[getter]
    fn offset(&self) -> u64 {
        self.inner.offset()
    }

    /// Whether a read can start anywhere in the file at the same cost: true for
    /// uncompressed files and for gzip files written by niitrous.
    #[getter]
    fn seekable(&self) -> bool {
        self.inner.source().is_seekable()
    }

    #[getter]
    fn is_proxy(&self) -> bool {
        true
    }

    /// The stored values, without scaling.
    fn unscaled<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        read_proxy(py, &self.inner, None, false, 0)
    }

    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if copy == Some(false) {
            return Err(PyValueError::new_err(
                "cannot return a zero-copy array from ArrayProxy; data must be read from disk",
            ));
        }
        read_proxy(py, &self.inner, dtype, true, 0)
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let Some(slicers) = slicers(key, self.inner.shape())? else {
            // Masks, index arrays, new axes: numpy's business, on the whole array.
            return read_proxy(py, &self.inner, None, true, 0)?.get_item(key);
        };
        let (data, shape) = py
            .detach(|| self.inner.read_slice(&slicers))
            .map_err(|e| io_err(py, e))?;
        let array = voxels_to_array(py, data, &shape)?;
        if shape.is_empty() {
            // Every axis indexed: a scalar, as numpy gives.
            return array.get_item(PyTuple::empty(py));
        }
        Ok(array)
    }

    fn __len__(&self) -> usize {
        self.inner.shape().first().copied().unwrap_or(0)
    }

    fn __repr__(&self) -> String {
        format!(
            "ArrayProxy(shape={:?}, dtype={}, slope={}, inter={})",
            self.inner.shape(),
            self.inner.dtype().name(),
            self.inner.slope(),
            self.inner.inter()
        )
    }
}

enum Voxels {
    Lazy(ArrayProxy),
    Array(Py<PyAny>),
    /// The result of an operation, still in Rust: it becomes a numpy array the first
    /// time Python asks for one, and until then is passed on without copying.
    Rust(Arc<VoxelData>, Vec<usize>),
}

/// The voxels as Python sees them.
enum View<'py> {
    Lazy(ArrayProxy),
    Array(Bound<'py, PyAny>),
}

/// A neuroimaging volume combining voxel data, a 4x4 affine transform, and a header.
///
/// `Image(data, affine)` wraps an in-memory array, while `niitrous.load(path)` loads
/// lazily from disk.
#[pyclass(name = "Image", module = "niitrous")]
pub(crate) struct PyImage {
    header: Py<PyHeader>,
    affine: Py<PyAny>,
    voxels: Mutex<Voxels>,
    extensions: Vec<Extension>,
    path: Option<PathBuf>,
}

impl PyImage {
    pub(crate) fn from_image(
        py: Python<'_>,
        image: Image,
        path: Option<PathBuf>,
    ) -> PyResult<Self> {
        let voxels = match (image.proxy(), image.shared()) {
            (Some(proxy), _) => Voxels::Lazy(proxy.clone()),
            (None, Some(data)) => Voxels::Rust(data, image.shape().to_vec()),
            (None, None) => unreachable!("an image is in its file or in memory"),
        };
        Ok(Self {
            affine: affine_to_py(py, &image.affine)?.unbind(),
            header: Py::new(
                py,
                PyHeader {
                    inner: image.header,
                },
            )?,
            voxels: Mutex::new(voxels),
            extensions: image.extensions,
            path,
        })
    }

    /// The voxel state. Waiting for it lets other Python threads run.
    fn state(&self, py: Python<'_>) -> MutexGuard<'_, Voxels> {
        self.voxels
            .lock_py_attached(py)
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The voxels for Python: voxels still held in Rust become a numpy array here,
    /// moved if nothing else holds them, and stay one.
    fn view<'py>(&self, py: Python<'py>) -> PyResult<View<'py>> {
        let mut state = self.state(py);
        if matches!(*state, Voxels::Rust(..)) {
            let taken = std::mem::replace(&mut *state, Voxels::Array(py.None()));
            let Voxels::Rust(data, shape) = taken else {
                unreachable!("checked above")
            };
            let data = Arc::try_unwrap(data).unwrap_or_else(|d| (*d).clone());
            *state = Voxels::Array(voxels_to_array(py, data, &shape)?.unbind());
        }
        Ok(match &*state {
            Voxels::Lazy(proxy) => View::Lazy(proxy.clone()),
            Voxels::Array(array) => View::Array(array.bind(py).clone()),
            Voxels::Rust(..) => unreachable!("turned into an array above"),
        })
    }

    /// The image as the Rust layer holds it. A numpy array is copied; voxels held in
    /// Rust are shared.
    pub(crate) fn to_image(&self, py: Python<'_>) -> PyResult<Image> {
        let header = self.header.borrow(py).inner.clone();
        let affine = affine_from_py(self.affine.bind(py))?;
        let extensions = self.extensions.clone();
        match &*self.state(py) {
            Voxels::Lazy(proxy) => Ok(Image::lazy(header, affine, proxy.clone(), extensions)),
            Voxels::Array(array) => {
                let (data, shape) = array_to_voxels(py, array.bind(py))?;
                Image::from_parts(header, affine, data, &shape, extensions)
                    .map_err(|e| io_err(py, e))
            }
            Voxels::Rust(data, shape) => {
                Image::from_shared(header, affine, Arc::clone(data), shape, extensions)
                    .map_err(|e| io_err(py, e))
            }
        }
    }

    fn shape_vec(&self, py: Python<'_>) -> PyResult<Vec<usize>> {
        match &*self.state(py) {
            Voxels::Lazy(proxy) => Ok(proxy.shape().to_vec()),
            Voxels::Array(array) => array.bind(py).getattr("shape")?.extract(),
            Voxels::Rust(_, shape) => Ok(shape.clone()),
        }
    }
}

#[pymethods]
impl PyImage {
    /// `data` is any array; `affine` a 4x4 matrix, by default the header's or the
    /// identity; `header` a `Header` to start from, by default a new NIfTI-1 one.
    #[new]
    #[pyo3(signature = (data, affine=None, header=None))]
    fn new(
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        affine: Option<&Bound<'_, PyAny>>,
        header: Option<&Bound<'_, PyHeader>>,
    ) -> PyResult<Self> {
        let array = py.import("numpy")?.call_method1("asarray", (data,))?;
        let dtype = dtype_of(&array.getattr("dtype")?)?;
        let shape: Vec<usize> = array.getattr("shape")?.extract()?;
        let given = affine
            .filter(|a| !a.is_none())
            .map(affine_from_py)
            .transpose()?;
        let (header, affine) = match header {
            Some(header) => {
                let mut header = header.borrow().clone();
                header.inner.set_shape(&shape).map_err(|e| io_err(py, e))?;
                // A type the format has no code for is settled on saving, where
                // another can be asked for.
                let _ = header.inner.set_dtype(dtype);
                let affine = given.unwrap_or_else(|| header.inner.best_affine());
                (header, affine)
            }
            None => {
                let affine = given.unwrap_or(niitrous_io::affine::IDENTITY);
                let nifti =
                    NiftiHeader::for_image(&shape, dtype, &affine).map_err(|e| io_err(py, e))?;
                (
                    PyHeader {
                        inner: Header::Nifti(nifti),
                    },
                    affine,
                )
            }
        };
        Ok(Self {
            header: Py::new(py, header)?,
            affine: affine_to_py(py, &affine)?.unbind(),
            voxels: Mutex::new(Voxels::Array(array.unbind())),
            extensions: Vec::new(),
            path: None,
        })
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.shape_vec(py)?)
    }

    #[getter]
    fn ndim(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.shape_vec(py)?.len())
    }

    /// Element type of the voxels as stored: on disk for an image still in its file.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &*self.state(py) {
            Voxels::Lazy(proxy) => numpy_dtype(py, proxy.dtype()),
            Voxels::Array(array) => array.bind(py).getattr("dtype"),
            Voxels::Rust(data, _) => numpy_dtype(py, data.dtype()),
        }
    }

    /// The 4x4 voxel-to-world matrix. Written to the header on saving.
    #[getter]
    fn get_affine<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.affine.bind(py).clone()
    }

    #[setter]
    fn set_affine(&mut self, py: Python<'_>, affine: &Bound<'_, PyAny>) -> PyResult<()> {
        self.affine = affine_to_py(py, &affine_from_py(affine)?)?.unbind();
        Ok(())
    }

    #[getter]
    fn get_header(&self, py: Python<'_>) -> Py<PyHeader> {
        self.header.clone_ref(py)
    }

    /// Voxel sizes of the spatial axes, from the affine.
    #[getter]
    fn zooms<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let affine = affine_from_py(self.affine.bind(py))?;
        PyTuple::new(py, niitrous_io::affine::voxel_sizes(&affine))
    }

    /// Voxel data: an `ArrayProxy` if still lazy on disk, or the in-memory NumPy array.
    #[getter]
    fn dataobj<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(match self.view(py)? {
            View::Lazy(inner) => Bound::new(py, PyArrayProxy { inner })?.into_any(),
            View::Array(array) => array,
        })
    }

    #[setter]
    fn set_dataobj(&mut self, py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<()> {
        let array = py.import("numpy")?.call_method1("asarray", (data,))?;
        dtype_of(&array.getattr("dtype")?)?;
        *self.state(py) = Voxels::Array(array.unbind());
        Ok(())
    }

    /// Whether the voxels are in memory rather than in the file.
    #[getter]
    fn in_memory(&self, py: Python<'_>) -> bool {
        !matches!(*self.state(py), Voxels::Lazy(_))
    }

    /// The file the image was loaded from.
    #[getter]
    fn path(&self) -> Option<PathBuf> {
        self.path.clone()
    }

    /// Header extensions as `(code, content)` pairs.
    #[getter]
    fn get_extensions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for extension in &self.extensions {
            out.append((extension.code, PyBytes::new(py, extension.trimmed())))?;
        }
        Ok(out)
    }

    #[setter]
    fn set_extensions(&mut self, extensions: Vec<(i32, Vec<u8>)>) {
        self.extensions = extensions
            .into_iter()
            .map(|(code, content)| Extension::new(code, content))
            .collect();
    }

    /// The voxels as a numpy array.
    ///
    /// With `scaled` (the default) the header's scaling is applied, giving `float64`
    /// where there is one and the stored type where there is not. `dtype` asks for
    /// another type; `float32` and `float64` are produced directly from the file.
    /// Nothing is cached: each call reads the file again. `threads` limits the threads
    /// reading and decompressing (default: `niitrous.set_threads`, else all cores).
    #[pyo3(signature = (dtype=None, *, scaled=true, threads=None))]
    fn numpy<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        scaled: bool,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        match self.view(py)? {
            View::Lazy(proxy) => read_proxy(py, &proxy, dtype, scaled, threads.unwrap_or(0)),
            View::Array(array) => match wanted_dtype(py, dtype)? {
                Some(dtype) => py.import("numpy")?.call_method1("asarray", (array, dtype)),
                None => Ok(array),
            },
        }
    }

    /// The voxels as floating point, scaled: `numpy(dtype)` for a float `dtype`.
    #[pyo3(signature = (dtype=None, *, threads=None))]
    fn get_fdata<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let numpy = py.import("numpy")?;
        let dtype = match wanted_dtype(py, dtype)? {
            Some(dtype) => dtype,
            None => numpy.call_method1("dtype", ("float64",))?,
        };
        let kind: String = dtype.getattr("kind")?.extract()?;
        if kind != "f" && kind != "c" {
            return Err(PyValueError::new_err(format!(
                "get_fdata() requires a floating-point dtype, got {dtype}"
            )));
        }
        let complex = self.dtype(py)?.getattr("kind")?.extract::<String>()? == "c";
        // Complex data stays complex, at the precision asked for.
        let dtype = if complex && kind == "f" {
            let size: usize = dtype.getattr("itemsize")?.extract()?;
            numpy.call_method1(
                "dtype",
                (if size <= 4 { "complex64" } else { "complex128" },),
            )?
        } else {
            dtype
        };
        self.numpy(py, Some(&dtype), true, threads)
    }

    /// Reads the voxels into memory, scaled, so later access does not touch the file.
    #[pyo3(signature = (*, threads=None))]
    fn load_data(&mut self, py: Python<'_>, threads: Option<usize>) -> PyResult<()> {
        if let View::Lazy(proxy) = self.view(py)? {
            let array = read_proxy(py, &proxy, None, true, threads.unwrap_or(0))?;
            *self.state(py) = Voxels::Array(array.unbind());
        }
        Ok(())
    }

    /// Writes the image to `path`. The extension chooses the format (`.nii`, or `.hdr`
    /// / `.img` for a pair) and the suffix the compression (`.gz`, `.zst`, none).
    /// `options` override settings for this call (`gzip_level`, `gzip_indexed`, ...).
    /// `threads=n` limits the threads compressing and writing.
    ///
    /// An image still in its file is copied without rescaling; an array is written in
    /// its own element type.
    ///
    /// `dtype` stores the voxels as another element type. Values that do not fit it
    /// (floats written as integers, integers written narrower) are scaled, and the
    /// header gets the slope and intercept that undo it on reading. `dtype="auto"`
    /// picks the smallest integer type that holds every (scaled) value exactly, and
    /// keeps the stored type when none is smaller.
    #[pyo3(signature = (path, *, dtype=None, **options))]
    fn save(
        &self,
        py: Python<'_>,
        path: PathBuf,
        dtype: Option<&Bound<'_, PyAny>>,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PathBuf> {
        let auto = dtype.is_some_and(|d| d.extract::<String>().is_ok_and(|s| s == "auto"));
        let dtype = match dtype {
            Some(dtype) if !auto => Some(dtype_of(
                &py.import("numpy")?.call_method1("dtype", (dtype,))?,
            )?),
            _ => None,
        };
        let resolved = py.import("niitrous.settings")?.call_method1(
            "resolve",
            (
                py.None(),
                options.cloned().unwrap_or_else(|| PyDict::new(py)),
            ),
        )?;
        let write_options = resolved.cast::<PySettings>()?.get().inner.write_options();
        let mut image = self.to_image(py)?;
        py.detach(|| {
            let dtype = if auto { narrowest(&mut image)? } else { dtype };
            niitrous_io::formats::save_as(&image, &path, &write_options, dtype)
        })
        .map_err(|e| io_err(py, e))?;
        Ok(path)
    }

    /// 3-letter axis orientation codes (e.g., `('R', 'A', 'S')`).
    #[getter]
    fn axcodes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let affine = affine_from_py(self.affine.bind(py))?;
        let codes = niitrous_io::orient::axcodes(&affine).map_err(|e| io_err(py, e))?;
        PyTuple::new(py, codes.chars().map(String::from).collect::<Vec<_>>())
    }

    /// Return a copy reoriented to match `axcodes` (e.g., `"RAS"`, `"LPS"`, or a
    /// 3-element sequence). Preserves world coordinates and loads voxel data into memory.
    #[pyo3(signature = (axcodes=None))]
    fn reorient(&self, py: Python<'_>, axcodes: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let codes = match axcodes.filter(|a| !a.is_none()) {
            None => "RAS".to_owned(),
            Some(codes) => match codes.extract::<String>() {
                Ok(codes) => codes,
                Err(_) => codes.extract::<Vec<String>>()?.concat(),
            },
        };
        let image = self.to_image(py)?;
        let image = py
            .detach(|| image.reorient(&codes))
            .map_err(|e| io_err(py, e))?;
        Self::from_image(py, image, None)
    }

    /// Return a copy resampled to new voxel sizes in mm (one number, or one per
    /// spatial axis), on the same axes and with voxel 0 where it was.
    /// `interpolation` is `"nearest"`, `"linear"` or `"cubic"` (B-spline). With
    /// `is_label=True` the values are labels: linear and cubic then pick, per voxel,
    /// the label with the most interpolation weight instead of blending values.
    #[pyo3(signature = (spacing, interpolation="linear", *, is_label=false))]
    fn resample(
        &self,
        py: Python<'_>,
        spacing: &Bound<'_, PyAny>,
        interpolation: &str,
        is_label: bool,
    ) -> PyResult<Self> {
        let spacing = match spacing.extract::<f64>() {
            Ok(one) => [one; 3],
            Err(_) => spacing
                .extract::<[f64; 3]>()
                .map_err(|_| PyValueError::new_err("spacing must be a number or three numbers"))?,
        };
        let interpolation: niitrous_io::Interpolation =
            interpolation.parse().map_err(|e| io_err(py, e))?;
        let image = self.to_image(py)?;
        let image = py
            .detach(|| image.resample(spacing, interpolation, is_label))
            .map_err(|e| io_err(py, e))?;
        Self::from_image(py, image, None)
    }

    /// Return a copy reoriented as close to RAS+ as axis flips and permutations allow.
    /// If `enforce_diag=True`, raises an error if the resulting affine still has
    /// off-diagonal rotation.
    #[pyo3(signature = (enforce_diag=false))]
    fn as_closest_canonical(&self, py: Python<'_>, enforce_diag: bool) -> PyResult<Self> {
        let image = self.to_image(py)?;
        let image = py
            .detach(|| image.as_closest_canonical(enforce_diag))
            .map_err(|e| io_err(py, e))?;
        Self::from_image(py, image, None)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let dtype: String = self
            .dtype(py)?
            .getattr("name")
            .and_then(|n| n.extract())
            .unwrap_or_else(|_| "color".to_owned());
        Ok(format!(
            "Image(shape={:?}, dtype={dtype}, format={}, {})",
            self.shape_vec(py)?,
            self.header.borrow(py).inner.format(),
            if self.in_memory(py) {
                "in memory"
            } else {
                "on disk"
            }
        ))
    }
}

/// Limits the threads that image reading, decompression, writing and DICOM conversion
/// use when a call does not say; 0 means one per core.
#[pyfunction]
pub(crate) fn set_threads(threads: usize) {
    niitrous_io::pool::set_threads(threads);
}

/// The number of threads image I/O and conversion use by default.
#[pyfunction]
pub(crate) fn get_threads() -> usize {
    niitrous_io::pool::effective_threads(0)
}

/// Load a neuroimaging file lazily, reading only the header until voxel data is accessed.
#[pyfunction]
pub(crate) fn load(py: Python<'_>, path: PathBuf) -> PyResult<PyImage> {
    let image = py
        .detach(|| Image::load(&path))
        .map_err(|e| io_err(py, e))?;
    PyImage::from_image(py, image, Some(path))
}

/// The smallest integer type holding every value of `image` exactly, when it is smaller
/// than the stored type (`save(dtype="auto")`). A lazy image that narrows keeps the
/// values read here, so the file is read once; one that does not stays lazy and is
/// copied from its file unchanged.
fn narrowest(image: &mut Image) -> niitrous_io::Result<Option<DType>> {
    let stored = image.dtype().size();
    let smaller = |data: &VoxelData| {
        niitrous_core::dicom::pixels::narrowest(data).filter(|d| d.size() < stored)
    };
    let data = match image.data() {
        Data::Loaded(data) => return Ok(smaller(data)),
        Data::Lazy(proxy) => proxy.read()?,
    };
    let found = smaller(&data);
    if found.is_some() {
        let shape = image.shape().to_vec();
        image.set_data(data, &shape)?;
    }
    Ok(found)
}
