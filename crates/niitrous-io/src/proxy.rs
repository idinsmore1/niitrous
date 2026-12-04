//! Voxel data that stays in its file until it is asked for.
//!
//! Ports `arrayproxy.ArrayProxy`: where in a file an array lies, how it is stored, and
//! the scaling that turns stored values into real ones. Nothing is read until one of
//! the `read` methods is called, and nothing is cached.

use std::sync::Arc;

use crate::compress::Source;
use crate::dtype::{DType, VoxelData};
use crate::error::{Error, Result};
use crate::scaling;

/// An array stored in a file.
#[derive(Debug, Clone)]
pub struct ArrayProxy {
    source: Arc<Source>,
    dtype: DType,
    shape: Vec<usize>,
    offset: u64,
    /// The file's byte order is not this machine's.
    swap: bool,
    slope: f64,
    inter: f64,
}

impl ArrayProxy {
    /// `scaling` is `(slope, inter)`, or `None` if stored values are the real ones.
    pub fn new(
        source: Arc<Source>,
        dtype: DType,
        shape: Vec<usize>,
        offset: u64,
        swap: bool,
        scaling: Option<(f64, f64)>,
    ) -> Result<Self> {
        let (slope, inter) = scaling.unwrap_or((1.0, 0.0));
        let proxy = Self {
            source,
            dtype,
            shape,
            offset,
            swap,
            slope,
            inter,
        };
        let bytes = proxy.byte_len()?;
        if let Some(len) = proxy.source.uncompressed_len() {
            if proxy.offset + bytes > len {
                return Err(Error::format(format!(
                    "{}: the file holds {} bytes of data, but shape {:?} of {} needs {bytes}",
                    proxy.source.path().display(),
                    len.saturating_sub(proxy.offset),
                    proxy.shape,
                    dtype.name()
                )));
            }
        }
        Ok(proxy)
    }

    pub fn source(&self) -> &Arc<Source> {
        &self.source
    }

    /// Element type as stored.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn offset(&self) -> u64 {
        self.offset
    }

    pub fn swapped(&self) -> bool {
        self.swap
    }

    pub fn slope(&self) -> f64 {
        self.slope
    }

    pub fn inter(&self) -> f64 {
        self.inter
    }

    /// Whether reading applies a scaling.
    pub fn is_scaled(&self) -> bool {
        !scaling::is_identity(self.slope, self.inter)
    }

    /// Element type [`ArrayProxy::read`] gives: the stored type, or double precision
    /// when a scaling applies.
    pub fn scaled_dtype(&self) -> DType {
        match (self.is_scaled(), self.dtype.is_complex()) {
            (false, _) => self.dtype,
            (true, false) => DType::F64,
            (true, true) => DType::C128,
        }
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn byte_len(&self) -> Result<u64> {
        self.shape
            .iter()
            .try_fold(self.dtype.size() as u64, |total, &n| {
                total.checked_mul(n as u64)
            })
            .ok_or_else(|| Error::format(format!("shape {:?} is too large", self.shape)))
    }

    pub(crate) fn read_error(&self, error: std::io::Error) -> Error {
        if error.kind() == std::io::ErrorKind::UnexpectedEof {
            Error::format(format!(
                "{}: the file ends before the image data does",
                self.source.path().display()
            ))
        } else {
            Error::Io(error)
        }
    }

    /// The stored values, in this machine's byte order, without scaling
    /// (`get_unscaled`).
    pub fn read_unscaled(&self) -> Result<VoxelData> {
        let mut data = VoxelData::zeros(self.dtype, self.len());
        self.source
            .read_at(self.offset, data.as_bytes_mut())
            .map_err(|e| self.read_error(e))?;
        if self.swap {
            data.byteswap();
        }
        Ok(data)
    }

    /// The array as nibabel's `np.asarray(img.dataobj)` gives it: the stored values if
    /// there is no scaling, else scaled, in double precision.
    pub fn read(&self) -> Result<VoxelData> {
        if self.is_scaled() {
            self.read_float(false)
        } else {
            self.read_unscaled()
        }
    }

    /// The array as floating point, scaled (`get_fdata`): `float64`, or `float32` with
    /// `single`. Complex data stays complex.
    pub fn read_float(&self, single: bool) -> Result<VoxelData> {
        let wanted = match (self.dtype.is_complex(), single) {
            (false, false) => DType::F64,
            (false, true) => DType::F32,
            (true, false) => DType::C128,
            (true, true) => DType::C64,
        };
        if !self.is_scaled() && self.dtype == wanted {
            return self.read_unscaled();
        }
        let mut bytes = vec![0u8; self.byte_len()? as usize];
        self.source
            .read_at(self.offset, &mut bytes)
            .map_err(|e| self.read_error(e))?;
        scaling::to_float(
            &bytes, self.dtype, self.swap, self.slope, self.inter, single,
        )
    }
}
