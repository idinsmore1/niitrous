//! What the public functions return.

use std::path::PathBuf;

use serde::Serialize;

use crate::dicom::sort::Affine;
use crate::error::Error;
use crate::naming::NameFields;
use crate::sidecar::Sidecar;
use crate::vendor::Vendor;

/// One DICOM series found by [`crate::scan`], described from its headers alone.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Series {
    pub uid: String,
    pub number: Option<i64>,
    pub description: Option<String>,
    /// See [`crate::naming::normalize`].
    pub description_normalized: String,
    pub protocol_name: Option<String>,
    pub sequence_name: Option<String>,
    pub modality: Option<String>,
    pub vendor: Vendor,
    /// Array shape expected from the headers: `[columns, rows, slices]`. The converted
    /// volume can differ (localizers removed, time points split out).
    pub shape: Vec<usize>,
    pub files: Vec<PathBuf>,
}

impl Series {
    pub fn name_fields(&self) -> NameFields {
        NameFields {
            series_number: self.number,
            series_description: self.description.clone(),
            series_uid: self.uid.clone(),
            protocol_name: self.protocol_name.clone(),
            sequence_name: self.sequence_name.clone(),
            modality: self.modality.clone(),
        }
    }
}

/// Element type of a volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
    /// Colour: red, green, blue, alpha bytes per voxel.
    Rgba,
}

impl DType {
    /// The numpy name; `rgba` for colour.
    pub fn name(self) -> &'static str {
        match self {
            Self::I8 => "int8",
            Self::U8 => "uint8",
            Self::I16 => "int16",
            Self::U16 => "uint16",
            Self::I32 => "int32",
            Self::U32 => "uint32",
            Self::F32 => "float32",
            Self::F64 => "float64",
            Self::Rgba => "rgba",
        }
    }

    /// The inverse of [`DType::name`].
    pub fn from_name(name: &str) -> Option<Self> {
        use DType::*;
        [I8, U8, I16, U16, I32, U32, F32, F64, Rgba]
            .into_iter()
            .find(|d| d.name() == name)
    }

    /// Bytes per voxel.
    pub fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 | Self::Rgba => 4,
            Self::F64 => 8,
        }
    }

    /// `numpy.promote_types`: the smallest type that holds both. The one departure is
    /// uint32 with a signed type, which numpy sends to int64 and this sends to float64.
    pub fn promote(self, other: Self) -> Self {
        use DType::*;
        if self == other {
            return self;
        }
        let describe = |d: DType| match d {
            U8 => (false, 8),
            I8 => (true, 8),
            U16 => (false, 16),
            I16 => (true, 16),
            U32 => (false, 32),
            I32 => (true, 32),
            F32 | F64 | Rgba => (true, 64),
        };
        let is_float = |d: DType| matches!(d, F32 | F64);
        if self == Rgba || other == Rgba || self == F64 || other == F64 {
            return if self == Rgba || other == Rgba {
                Rgba
            } else {
                F64
            };
        }
        if is_float(self) || is_float(other) {
            let integer = if is_float(self) { other } else { self };
            return if describe(integer).1 <= 16 { F32 } else { F64 };
        }
        let ((signed_a, bits_a), (signed_b, bits_b)) = (describe(self), describe(other));
        let sized = |signed: bool, bits: u32| match (signed, bits) {
            (false, 8) => U8,
            (false, 16) => U16,
            (false, 32) => U32,
            (true, 8) => I8,
            (true, 16) => I16,
            (true, 32) => I32,
            _ => F64,
        };
        if signed_a == signed_b {
            return sized(signed_a, bits_a.max(bits_b));
        }
        let (unsigned_bits, signed_bits) = if signed_a {
            (bits_b, bits_a)
        } else {
            (bits_a, bits_b)
        };
        if signed_bits > unsigned_bits {
            sized(true, signed_bits)
        } else {
            sized(true, unsigned_bits * 2)
        }
    }
}

/// Voxel values as one flat buffer in NIfTI (Fortran) order: the first axis varies
/// fastest. For a volume in acquisition order that is simply the slices one after
/// another, each row by row.
#[derive(Debug, Clone, PartialEq)]
pub enum VoxelData {
    I8(Vec<i8>),
    U8(Vec<u8>),
    I16(Vec<i16>),
    U16(Vec<u16>),
    I32(Vec<i32>),
    U32(Vec<u32>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    Rgba(Vec<[u8; 4]>),
}

/// Colour voxels as a flat `r, g, b, a, r, ...` byte vector, without copying.
pub fn rgba_into_bytes(voxels: Vec<[u8; 4]>) -> Vec<u8> {
    bytemuck::allocation::cast_vec(voxels)
}

/// Runs the same expression on whichever vector a [`VoxelData`] holds.
#[macro_export]
macro_rules! each_voxel_type {
    ($value:expr, $v:ident => $body:expr) => {
        match $value {
            $crate::result::VoxelData::I8($v) => $body,
            $crate::result::VoxelData::U8($v) => $body,
            $crate::result::VoxelData::I16($v) => $body,
            $crate::result::VoxelData::U16($v) => $body,
            $crate::result::VoxelData::I32($v) => $body,
            $crate::result::VoxelData::U32($v) => $body,
            $crate::result::VoxelData::F32($v) => $body,
            $crate::result::VoxelData::F64($v) => $body,
            $crate::result::VoxelData::Rgba($v) => $body,
        }
    };
}

/// Like [`each_voxel_type`], but rebuilds the same variant from the expression's result.
#[macro_export]
macro_rules! map_voxel_type {
    ($value:expr, $v:ident => $body:expr) => {
        match $value {
            $crate::result::VoxelData::I8($v) => $crate::result::VoxelData::I8($body),
            $crate::result::VoxelData::U8($v) => $crate::result::VoxelData::U8($body),
            $crate::result::VoxelData::I16($v) => $crate::result::VoxelData::I16($body),
            $crate::result::VoxelData::U16($v) => $crate::result::VoxelData::U16($body),
            $crate::result::VoxelData::I32($v) => $crate::result::VoxelData::I32($body),
            $crate::result::VoxelData::U32($v) => $crate::result::VoxelData::U32($body),
            $crate::result::VoxelData::F32($v) => $crate::result::VoxelData::F32($body),
            $crate::result::VoxelData::F64($v) => $crate::result::VoxelData::F64($body),
            $crate::result::VoxelData::Rgba($v) => $crate::result::VoxelData::Rgba($body),
        }
    };
}

macro_rules! cast_numeric {
    ($source:expr, $to:expr) => {
        match $to {
            DType::I8 => VoxelData::I8($source.iter().map(|&x| x as i8).collect()),
            DType::U8 => VoxelData::U8($source.iter().map(|&x| x as u8).collect()),
            DType::I16 => VoxelData::I16($source.iter().map(|&x| x as i16).collect()),
            DType::U16 => VoxelData::U16($source.iter().map(|&x| x as u16).collect()),
            DType::I32 => VoxelData::I32($source.iter().map(|&x| x as i32).collect()),
            DType::U32 => VoxelData::U32($source.iter().map(|&x| x as u32).collect()),
            DType::F32 => VoxelData::F32($source.iter().map(|&x| x as f32).collect()),
            DType::F64 => VoxelData::F64($source.iter().map(|&x| x as f64).collect()),
            DType::Rgba => unreachable!("numeric data is never cast to colour"),
        }
    };
}

impl VoxelData {
    pub fn dtype(&self) -> DType {
        match self {
            Self::I8(_) => DType::I8,
            Self::U8(_) => DType::U8,
            Self::I16(_) => DType::I16,
            Self::U16(_) => DType::U16,
            Self::I32(_) => DType::I32,
            Self::U32(_) => DType::U32,
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
            Self::Rgba(_) => DType::Rgba,
        }
    }

    pub fn len(&self) -> usize {
        each_voxel_type!(self, v => v.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The buffer as bytes in native byte order.
    pub fn as_bytes(&self) -> &[u8] {
        each_voxel_type!(self, v => bytemuck::cast_slice(v.as_slice()))
    }

    /// A zero-filled buffer of `len` elements.
    pub fn zeros(dtype: DType, len: usize) -> Self {
        match dtype {
            DType::I8 => Self::I8(vec![0; len]),
            DType::U8 => Self::U8(vec![0; len]),
            DType::I16 => Self::I16(vec![0; len]),
            DType::U16 => Self::U16(vec![0; len]),
            DType::I32 => Self::I32(vec![0; len]),
            DType::U32 => Self::U32(vec![0; len]),
            DType::F32 => Self::F32(vec![0.0; len]),
            DType::F64 => Self::F64(vec![0.0; len]),
            DType::Rgba => Self::Rgba(vec![[0; 4]; len]),
        }
    }

    /// Converts element-wise, as numpy's `astype` does. Colour data is returned as is.
    pub fn cast(self, to: DType) -> Self {
        if self.dtype() == to {
            return self;
        }
        match &self {
            Self::I8(v) => cast_numeric!(v, to),
            Self::U8(v) => cast_numeric!(v, to),
            Self::I16(v) => cast_numeric!(v, to),
            Self::U16(v) => cast_numeric!(v, to),
            Self::I32(v) => cast_numeric!(v, to),
            Self::U32(v) => cast_numeric!(v, to),
            Self::F32(v) => cast_numeric!(v, to),
            Self::F64(v) => cast_numeric!(v, to),
            Self::Rgba(_) => self,
        }
    }

    /// Copies `source` into this buffer starting at element `offset`. Both must hold the
    /// same type.
    pub fn write_at(&mut self, offset: usize, source: &Self) {
        macro_rules! copy {
            ($($variant:ident),*) => {
                match (self, source) {
                    $((Self::$variant(to), Self::$variant(from)) => {
                        to[offset..offset + from.len()].copy_from_slice(from)
                    })*
                    _ => panic!("write_at needs matching voxel types"),
                }
            };
        }
        copy!(I8, U8, I16, U16, I32, U32, F32, F64, Rgba);
    }
}

/// Diffusion weighting, one entry per volume of a 4D series.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Diffusion {
    /// B-values in s/mm².
    pub bvals: Vec<f64>,
    /// Unit gradient directions; zero for unweighted volumes.
    pub bvecs: Vec<[f64; 3]>,
}

/// A converted series held in memory.
#[derive(Debug, Clone, PartialEq)]
pub struct Volume {
    pub data: VoxelData,
    /// `[x, y, z]` or `[x, y, z, t]`; `data` is in Fortran order over these axes.
    pub shape: Vec<usize>,
    /// Voxel-to-world transform (RAS millimetres), row-major.
    pub affine: Affine,
    /// Diffusion b-values, one per volume; `None` for non-diffusion data.
    pub bvals: Option<Vec<f64>>,
    /// Diffusion gradient directions, one per volume.
    pub bvecs: Option<Vec<[f64; 3]>>,
    /// Repetition and echo time in milliseconds, written to the NIfTI header.
    pub tr_te: Option<(f64, f64)>,
    pub meta: Sidecar,
}

/// The files written for one series.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Outputs {
    pub nifti: PathBuf,
    pub sidecar: Option<PathBuf>,
    pub bval: Option<PathBuf>,
    pub bvec: Option<PathBuf>,
}

/// How converting one series went. [`crate::convert`] returns one per series, so a
/// failure in one series never hides the others.
#[derive(Debug)]
pub struct SeriesOutcome {
    pub series: Series,
    pub result: Result<Outputs, Error>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promotion_follows_numpy() {
        use DType::*;
        for (a, b, expected) in [
            (U8, U8, U8),
            (U8, U16, U16),
            (I8, I16, I16),
            (U8, I8, I16),
            (U16, I16, I32),
            (U16, I32, I32),
            (U8, I32, I32),
            (U32, I16, F64),
            (I16, F32, F32),
            (U16, F32, F32),
            (I32, F32, F64),
            (U16, F64, F64),
            (F32, F64, F64),
        ] {
            assert_eq!(a.promote(b), expected, "{a:?} + {b:?}");
            assert_eq!(b.promote(a), expected, "{b:?} + {a:?}");
        }
    }

    #[test]
    fn cast_and_write() {
        let data = VoxelData::U16(vec![1, 2, 65535]).cast(DType::F64);
        assert_eq!(data, VoxelData::F64(vec![1.0, 2.0, 65535.0]));
        let mut buffer = VoxelData::zeros(DType::I16, 4);
        buffer.write_at(2, &VoxelData::I16(vec![7, -8]));
        assert_eq!(buffer, VoxelData::I16(vec![0, 0, 7, -8]));
        assert_eq!(buffer.as_bytes().len(), 8);
    }
}
