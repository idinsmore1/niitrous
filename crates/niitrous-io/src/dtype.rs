//! Element types and voxel buffers.
//!
//! The types are the ones NIfTI, Analyze and MGH files store (nibabel's
//! `data_type_codes`), less the extended-precision floats, which Rust has no type for.

use rayon::prelude::*;

/// Element type of a volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
    /// Complex: real and imaginary parts as two `f32`.
    C64,
    /// Complex: real and imaginary parts as two `f64`.
    C128,
    /// Color: red, green, blue bytes per voxel.
    Rgb,
    /// Color: red, green, blue, alpha bytes per voxel.
    Rgba,
}

impl DType {
    pub const ALL: [DType; 14] = [
        Self::I8,
        Self::U8,
        Self::I16,
        Self::U16,
        Self::I32,
        Self::U32,
        Self::I64,
        Self::U64,
        Self::F32,
        Self::F64,
        Self::C64,
        Self::C128,
        Self::Rgb,
        Self::Rgba,
    ];

    /// Returns the NumPy dtype name (or `rgb` / `rgba` for color types).
    pub fn name(self) -> &'static str {
        match self {
            Self::I8 => "int8",
            Self::U8 => "uint8",
            Self::I16 => "int16",
            Self::U16 => "uint16",
            Self::I32 => "int32",
            Self::U32 => "uint32",
            Self::I64 => "int64",
            Self::U64 => "uint64",
            Self::F32 => "float32",
            Self::F64 => "float64",
            Self::C64 => "complex64",
            Self::C128 => "complex128",
            Self::Rgb => "rgb",
            Self::Rgba => "rgba",
        }
    }

    /// The inverse of [`DType::name`].
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|d| d.name() == name)
    }

    /// Bytes per voxel.
    pub fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::Rgb => 3,
            Self::I32 | Self::U32 | Self::F32 | Self::Rgba => 4,
            Self::I64 | Self::U64 | Self::F64 | Self::C64 => 8,
            Self::C128 => 16,
        }
    }

    /// Bytes per scalar component: what a byte swap reverses.
    pub fn component_size(self) -> usize {
        match self {
            Self::C64 => 4,
            Self::C128 => 8,
            Self::Rgb | Self::Rgba => 1,
            other => other.size(),
        }
    }

    pub fn is_integer(self) -> bool {
        self.integer().is_some()
    }

    pub fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    pub fn is_complex(self) -> bool {
        matches!(self, Self::C64 | Self::C128)
    }

    pub fn is_colour(self) -> bool {
        matches!(self, Self::Rgb | Self::Rgba)
    }

    /// `(signed, bits)` of an integer type.
    fn integer(self) -> Option<(bool, u32)> {
        Some(match self {
            Self::U8 => (false, 8),
            Self::I8 => (true, 8),
            Self::U16 => (false, 16),
            Self::I16 => (true, 16),
            Self::U32 => (false, 32),
            Self::I32 => (true, 32),
            Self::U64 => (false, 64),
            Self::I64 => (true, 64),
            _ => return None,
        })
    }

    /// `numpy.promote_types`: the smallest type that holds both. The one departure is
    /// uint32 with a signed type of 32 bits or fewer, which numpy sends to int64 and
    /// this sends to float64. Color types always take precedence.
    pub fn promote(self, other: Self) -> Self {
        use DType::*;
        if self == other {
            return self;
        }
        for colour in [Rgba, Rgb] {
            if self == colour || other == colour {
                return colour;
            }
        }
        // Whether a type fits in single precision next to a float32.
        let single = |d: DType| match d {
            F32 | C64 => true,
            F64 | C128 => false,
            d => d.integer().is_some_and(|(_, bits)| bits <= 16),
        };
        if self.is_complex() || other.is_complex() {
            return if single(self) && single(other) {
                C64
            } else {
                C128
            };
        }
        if self.is_float() || other.is_float() {
            return if single(self) && single(other) {
                F32
            } else {
                F64
            };
        }
        let (Some((signed_a, bits_a)), Some((signed_b, bits_b))) =
            (self.integer(), other.integer())
        else {
            unreachable!("only integers are left")
        };
        let sized = |signed: bool, bits: u32| match (signed, bits) {
            (false, 8) => U8,
            (false, 16) => U16,
            (false, 32) => U32,
            (false, 64) => U64,
            (true, 8) => I8,
            (true, 16) => I16,
            (true, 32) => I32,
            (true, 64) => I64,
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
        } else if unsigned_bits >= 32 {
            F64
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
    I64(Vec<i64>),
    U64(Vec<u64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    C64(Vec<[f32; 2]>),
    C128(Vec<[f64; 2]>),
    Rgb(Vec<[u8; 3]>),
    Rgba(Vec<[u8; 4]>),
}

/// Color voxels as a flat `r, g, b, a, r, ...` byte vector, without copying.
pub fn rgba_into_bytes(voxels: Vec<[u8; 4]>) -> Vec<u8> {
    bytemuck::allocation::cast_vec(voxels)
}

/// Color voxels as a flat `r, g, b, r, ...` byte vector, without copying.
pub fn rgb_into_bytes(voxels: Vec<[u8; 3]>) -> Vec<u8> {
    bytemuck::allocation::cast_vec(voxels)
}

/// Complex voxels as a flat `re, im, re, ...` vector, without copying.
pub fn complex_into_parts<T: bytemuck::Pod>(voxels: Vec<[T; 2]>) -> Vec<T> {
    bytemuck::allocation::cast_vec(voxels)
}

/// Runs the same expression on whichever vector a [`VoxelData`] holds.
#[macro_export]
macro_rules! each_voxel_type {
    ($value:expr, $v:ident => $body:expr) => {
        match $value {
            $crate::dtype::VoxelData::I8($v) => $body,
            $crate::dtype::VoxelData::U8($v) => $body,
            $crate::dtype::VoxelData::I16($v) => $body,
            $crate::dtype::VoxelData::U16($v) => $body,
            $crate::dtype::VoxelData::I32($v) => $body,
            $crate::dtype::VoxelData::U32($v) => $body,
            $crate::dtype::VoxelData::I64($v) => $body,
            $crate::dtype::VoxelData::U64($v) => $body,
            $crate::dtype::VoxelData::F32($v) => $body,
            $crate::dtype::VoxelData::F64($v) => $body,
            $crate::dtype::VoxelData::C64($v) => $body,
            $crate::dtype::VoxelData::C128($v) => $body,
            $crate::dtype::VoxelData::Rgb($v) => $body,
            $crate::dtype::VoxelData::Rgba($v) => $body,
        }
    };
}

/// Like [`each_voxel_type`], but rebuilds the same variant from the expression's result.
#[macro_export]
macro_rules! map_voxel_type {
    ($value:expr, $v:ident => $body:expr) => {
        match $value {
            $crate::dtype::VoxelData::I8($v) => $crate::dtype::VoxelData::I8($body),
            $crate::dtype::VoxelData::U8($v) => $crate::dtype::VoxelData::U8($body),
            $crate::dtype::VoxelData::I16($v) => $crate::dtype::VoxelData::I16($body),
            $crate::dtype::VoxelData::U16($v) => $crate::dtype::VoxelData::U16($body),
            $crate::dtype::VoxelData::I32($v) => $crate::dtype::VoxelData::I32($body),
            $crate::dtype::VoxelData::U32($v) => $crate::dtype::VoxelData::U32($body),
            $crate::dtype::VoxelData::I64($v) => $crate::dtype::VoxelData::I64($body),
            $crate::dtype::VoxelData::U64($v) => $crate::dtype::VoxelData::U64($body),
            $crate::dtype::VoxelData::F32($v) => $crate::dtype::VoxelData::F32($body),
            $crate::dtype::VoxelData::F64($v) => $crate::dtype::VoxelData::F64($body),
            $crate::dtype::VoxelData::C64($v) => $crate::dtype::VoxelData::C64($body),
            $crate::dtype::VoxelData::C128($v) => $crate::dtype::VoxelData::C128($body),
            $crate::dtype::VoxelData::Rgb($v) => $crate::dtype::VoxelData::Rgb($body),
            $crate::dtype::VoxelData::Rgba($v) => $crate::dtype::VoxelData::Rgba($body),
        }
    };
}

/// Real numbers to any type, as numpy's `astype` does; complex targets get a zero
/// imaginary part.
macro_rules! cast_real {
    ($source:expr, $to:expr) => {
        match $to {
            DType::I8 => VoxelData::I8($source.iter().map(|&x| x as i8).collect()),
            DType::U8 => VoxelData::U8($source.iter().map(|&x| x as u8).collect()),
            DType::I16 => VoxelData::I16($source.iter().map(|&x| x as i16).collect()),
            DType::U16 => VoxelData::U16($source.iter().map(|&x| x as u16).collect()),
            DType::I32 => VoxelData::I32($source.iter().map(|&x| x as i32).collect()),
            DType::U32 => VoxelData::U32($source.iter().map(|&x| x as u32).collect()),
            DType::I64 => VoxelData::I64($source.iter().map(|&x| x as i64).collect()),
            DType::U64 => VoxelData::U64($source.iter().map(|&x| x as u64).collect()),
            DType::F32 => VoxelData::F32($source.iter().map(|&x| x as f32).collect()),
            DType::F64 => VoxelData::F64($source.iter().map(|&x| x as f64).collect()),
            DType::C64 => VoxelData::C64($source.iter().map(|&x| [x as f32, 0.0]).collect()),
            DType::C128 => VoxelData::C128($source.iter().map(|&x| [x as f64, 0.0]).collect()),
            DType::Rgb | DType::Rgba => unreachable!("numeric data is never cast to color"),
        }
    };
}

/// Elements per parallel task when a whole buffer is rewritten in place.
const PARALLEL_CHUNK: usize = 1 << 16;

impl VoxelData {
    pub fn dtype(&self) -> DType {
        match self {
            Self::I8(_) => DType::I8,
            Self::U8(_) => DType::U8,
            Self::I16(_) => DType::I16,
            Self::U16(_) => DType::U16,
            Self::I32(_) => DType::I32,
            Self::U32(_) => DType::U32,
            Self::I64(_) => DType::I64,
            Self::U64(_) => DType::U64,
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
            Self::C64(_) => DType::C64,
            Self::C128(_) => DType::C128,
            Self::Rgb(_) => DType::Rgb,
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

    /// The buffer as writable bytes, for reading a file straight into it.
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        each_voxel_type!(self, v => bytemuck::cast_slice_mut(v.as_mut_slice()))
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
            DType::I64 => Self::I64(vec![0; len]),
            DType::U64 => Self::U64(vec![0; len]),
            DType::F32 => Self::F32(vec![0.0; len]),
            DType::F64 => Self::F64(vec![0.0; len]),
            DType::C64 => Self::C64(vec![[0.0; 2]; len]),
            DType::C128 => Self::C128(vec![[0.0; 2]; len]),
            DType::Rgb => Self::Rgb(vec![[0; 3]; len]),
            DType::Rgba => Self::Rgba(vec![[0; 4]; len]),
        }
    }

    /// A buffer holding a copy of `bytes`, taken as native-order elements of `dtype`.
    /// `None` when the length is not a whole number of elements.
    pub fn from_bytes(dtype: DType, bytes: &[u8]) -> Option<Self> {
        if bytes.len() % dtype.size() != 0 {
            return None;
        }
        let mut data = Self::zeros(dtype, bytes.len() / dtype.size());
        data.as_bytes_mut().copy_from_slice(bytes);
        Some(data)
    }

    /// Reverses the byte order of every scalar in place, on all cores. Turns data read
    /// from a file of the other endianness into native values, and back.
    pub fn byteswap(&mut self) {
        let width = self.dtype().component_size();
        if width == 1 {
            return;
        }
        self.as_bytes_mut()
            .par_chunks_mut(PARALLEL_CHUNK * width)
            .for_each(|block| {
                for scalar in block.chunks_exact_mut(width) {
                    scalar.reverse();
                }
            });
    }

    /// Converts element-wise, as numpy's `astype` does: real to complex gets a zero
    /// imaginary part, complex to real keeps the real part. Color data is returned as
    /// is, and so is anything cast to a color type.
    pub fn cast(self, to: DType) -> Self {
        if self.dtype() == to || to.is_colour() || self.dtype().is_colour() {
            return self;
        }
        match &self {
            Self::I8(v) => cast_real!(v, to),
            Self::U8(v) => cast_real!(v, to),
            Self::I16(v) => cast_real!(v, to),
            Self::U16(v) => cast_real!(v, to),
            Self::I32(v) => cast_real!(v, to),
            Self::U32(v) => cast_real!(v, to),
            Self::I64(v) => cast_real!(v, to),
            Self::U64(v) => cast_real!(v, to),
            Self::F32(v) => cast_real!(v, to),
            Self::F64(v) => cast_real!(v, to),
            Self::C64(v) => match to {
                DType::C128 => Self::C128(v.iter().map(|c| [c[0] as f64, c[1] as f64]).collect()),
                _ => Self::F32(v.iter().map(|c| c[0]).collect()).cast(to),
            },
            Self::C128(v) => match to {
                DType::C64 => Self::C64(v.iter().map(|c| [c[0] as f32, c[1] as f32]).collect()),
                _ => Self::F64(v.iter().map(|c| c[0]).collect()).cast(to),
            },
            Self::Rgb(_) | Self::Rgba(_) => unreachable!("color is returned above"),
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
        copy!(
            I8, U8, I16, U16, I32, U32, I64, U64, F32, F64, C64, C128, Rgb, Rgba
        );
    }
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
            (U32, I64, I64),
            (U64, I8, F64),
            (U32, U64, U64),
            (I16, F32, F32),
            (U16, F32, F32),
            (I32, F32, F64),
            (I64, F32, F64),
            (U16, F64, F64),
            (F32, F64, F64),
            (F32, C64, C64),
            (I16, C64, C64),
            (I32, C64, C128),
            (F64, C64, C128),
            (C64, C128, C128),
            (Rgb, I16, Rgb),
            (Rgb, Rgba, Rgba),
        ] {
            assert_eq!(a.promote(b), expected, "{a:?} + {b:?}");
            assert_eq!(b.promote(a), expected, "{b:?} + {a:?}");
        }
    }

    #[test]
    fn names_round_trip() {
        for dtype in DType::ALL {
            assert_eq!(DType::from_name(dtype.name()), Some(dtype));
            assert_eq!(
                VoxelData::zeros(dtype, 3).as_bytes().len(),
                3 * dtype.size()
            );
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

    #[test]
    fn complex_casts() {
        let complex = VoxelData::I16(vec![3, -4]).cast(DType::C64);
        assert_eq!(complex, VoxelData::C64(vec![[3.0, 0.0], [-4.0, 0.0]]));
        let wide = VoxelData::C64(vec![[1.5, 2.5]]).cast(DType::C128);
        assert_eq!(wide, VoxelData::C128(vec![[1.5, 2.5]]));
        assert_eq!(wide.cast(DType::I32), VoxelData::I32(vec![1]));
        let colour = VoxelData::Rgb(vec![[1, 2, 3]]);
        assert_eq!(colour.clone().cast(DType::F32), colour);
    }

    #[test]
    fn byteswap_reverses_each_scalar() {
        let mut data = VoxelData::I16(vec![0x0102, 0x0304]);
        data.byteswap();
        assert_eq!(data, VoxelData::I16(vec![0x0201, 0x0403]));
        let mut complex = VoxelData::from_bytes(DType::C64, &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        complex.byteswap();
        assert_eq!(complex.as_bytes(), &[4, 3, 2, 1, 8, 7, 6, 5]);
        let mut colour = VoxelData::Rgb(vec![[1, 2, 3]]);
        colour.byteswap();
        assert_eq!(colour, VoxelData::Rgb(vec![[1, 2, 3]]));
        let mut floats = VoxelData::F64(vec![1.0, -2.5]);
        floats.byteswap();
        floats.byteswap();
        assert_eq!(floats, VoxelData::F64(vec![1.0, -2.5]));
        assert!(VoxelData::from_bytes(DType::I32, &[0; 5]).is_none());
    }
}
