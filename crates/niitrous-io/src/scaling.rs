//! Turning stored voxel values into the numbers they stand for.
//!
//! Ports `volumeutils.apply_read_scaling` and the float conversion in
//! `ArrayProxy._get_scaled` / `DataobjImage.get_fdata`: `value * slope + inter`,
//! computed in double precision. Decoding the file's bytes, swapping their byte order,
//! scaling and narrowing to the wanted float type happen in one pass over the data, on
//! all cores, rather than as four whole-array steps.

use rayon::prelude::*;

use crate::dtype::{DType, VoxelData};
use crate::error::{Error, Result};

/// Elements per parallel task. Even, so complex pairs are never split.
const CHUNK: usize = 1 << 16;

/// Whether `slope` and `inter` leave values as they are. nibabel skips scaling, and
/// keeps the stored type, exactly then.
pub fn is_identity(slope: f64, inter: f64) -> bool {
    slope == 1.0 && inter == 0.0
}

/// A scalar as stored in a file.
trait Stored: Copy {
    const SIZE: usize;
    /// Decodes native-order bytes; `swap` for the other byte order.
    fn decode(bytes: &[u8], swap: bool) -> f64;
}

macro_rules! stored {
    ($($t:ty),*) => {$(
        impl Stored for $t {
            const SIZE: usize = size_of::<$t>();
            #[inline(always)]
            fn decode(bytes: &[u8], swap: bool) -> f64 {
                let mut raw = [0u8; size_of::<$t>()];
                raw.copy_from_slice(bytes);
                if swap {
                    raw.reverse();
                }
                <$t>::from_ne_bytes(raw) as f64
            }
        }
    )*};
}
stored!(i8, u8, i16, u16, i32, u32, i64, u64, f32, f64);

/// A float type handed to the caller.
trait Float: Copy + Send + Sync + bytemuck::Pod {
    fn from_f64(value: f64) -> Self;
}

impl Float for f32 {
    #[inline(always)]
    fn from_f64(value: f64) -> Self {
        value as f32
    }
}

impl Float for f64 {
    #[inline(always)]
    fn from_f64(value: f64) -> Self {
        value
    }
}

/// One float per stored scalar. With `complex`, scalars alternate real and imaginary
/// parts, and the intercept applies to the real ones only.
fn convert<T: Stored, O: Float>(
    bytes: &[u8],
    swap: bool,
    slope: f64,
    inter: f64,
    complex: bool,
) -> Vec<O> {
    let mut out = vec![O::from_f64(0.0); bytes.len() / T::SIZE];
    // As numpy does it: no multiplication by one and no addition of zero, so that
    // infinities and signed zeros come through untouched.
    let (scale, shift) = (slope != 1.0, inter != 0.0);
    out.par_chunks_mut(CHUNK)
        .zip(bytes.par_chunks(CHUNK * T::SIZE))
        .for_each(|(out, bytes)| {
            for (i, (value, raw)) in out.iter_mut().zip(bytes.chunks_exact(T::SIZE)).enumerate() {
                let mut x = T::decode(raw, swap);
                if scale {
                    x *= slope;
                }
                if shift && !(complex && i % 2 == 1) {
                    x += inter;
                }
                *value = O::from_f64(x);
            }
        });
    out
}

fn pairs<O: Float>(parts: Vec<O>) -> Vec<[O; 2]> {
    bytemuck::allocation::try_cast_vec(parts)
        .unwrap_or_else(|(_, parts)| parts.chunks_exact(2).map(|c| [c[0], c[1]]).collect())
}

/// Voxel values as floats: `bytes` holds elements of `dtype` as stored in the file,
/// byte-swapped relative to this machine if `swap`, and each becomes
/// `value * slope + inter`.
///
/// The result is `float64`, or `float32` with `single`, which is the double-precision
/// result rounded, as `get_fdata(dtype=np.float32)` gives. Complex data stays complex
/// (`complex128` or `complex64`); the intercept is added to the real part. Colour data
/// cannot be scaled.
pub fn to_float(
    bytes: &[u8],
    dtype: DType,
    swap: bool,
    slope: f64,
    inter: f64,
    single: bool,
) -> Result<VoxelData> {
    if dtype.is_colour() {
        return Err(Error::Unsupported {
            code: "UNSUPPORTED_DATA",
            message: "colour voxels cannot be converted to floating point".to_owned(),
        });
    }
    if bytes.len() % dtype.size() != 0 {
        return Err(Error::Unsupported {
            code: "UNSUPPORTED_DATA",
            message: format!(
                "{} bytes are not a whole number of {} voxels",
                bytes.len(),
                dtype.name()
            ),
        });
    }
    let complex = dtype.is_complex();
    macro_rules! run {
        ($t:ty) => {
            match (complex, single) {
                (false, false) => {
                    VoxelData::F64(convert::<$t, f64>(bytes, swap, slope, inter, false))
                }
                (false, true) => {
                    VoxelData::F32(convert::<$t, f32>(bytes, swap, slope, inter, false))
                }
                (true, false) => {
                    VoxelData::C128(pairs(convert::<$t, f64>(bytes, swap, slope, inter, true)))
                }
                (true, true) => {
                    VoxelData::C64(pairs(convert::<$t, f32>(bytes, swap, slope, inter, true)))
                }
            }
        };
    }
    Ok(match dtype {
        DType::I8 => run!(i8),
        DType::U8 => run!(u8),
        DType::I16 => run!(i16),
        DType::U16 => run!(u16),
        DType::I32 => run!(i32),
        DType::U32 => run!(u32),
        DType::I64 => run!(i64),
        DType::U64 => run!(u64),
        DType::F32 | DType::C64 => run!(f32),
        DType::F64 | DType::C128 => run!(f64),
        DType::Rgb | DType::Rgba => unreachable!("colour is refused above"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integers_scale_in_double_precision() {
        let stored = VoxelData::I16(vec![-2, 0, 3, i16::MAX]);
        let scaled = to_float(stored.as_bytes(), DType::I16, false, 0.1, 5.0, false).unwrap();
        let expected: Vec<f64> = [-2.0, 0.0, 3.0, 32767.0]
            .iter()
            .map(|x| x * 0.1 + 5.0)
            .collect();
        assert_eq!(scaled, VoxelData::F64(expected.clone()));
        let single = to_float(stored.as_bytes(), DType::I16, false, 0.1, 5.0, true).unwrap();
        assert_eq!(
            single,
            VoxelData::F32(expected.iter().map(|&x| x as f32).collect())
        );
    }

    #[test]
    fn swapped_bytes_are_decoded() {
        let mut stored = VoxelData::F32(vec![1.5, -2.25]);
        stored.byteswap();
        let back = to_float(stored.as_bytes(), DType::F32, true, 1.0, 0.0, false).unwrap();
        assert_eq!(back, VoxelData::F64(vec![1.5, -2.25]));
        let mut wide = VoxelData::U64(vec![u64::MAX, 7]);
        wide.byteswap();
        let back = to_float(wide.as_bytes(), DType::U64, true, 2.0, 0.0, false).unwrap();
        assert_eq!(back, VoxelData::F64(vec![u64::MAX as f64 * 2.0, 14.0]));
    }

    #[test]
    fn identity_keeps_special_values() {
        let stored = VoxelData::F64(vec![f64::INFINITY, -0.0, f64::NAN]);
        let VoxelData::F64(out) =
            to_float(stored.as_bytes(), DType::F64, false, 1.0, 0.0, false).unwrap()
        else {
            panic!()
        };
        assert!(out[0].is_infinite() && out[1].is_sign_negative() && out[2].is_nan());
        assert!(is_identity(1.0, 0.0) && !is_identity(1.0, 0.5) && !is_identity(f64::NAN, 0.0));
    }

    #[test]
    fn complex_intercept_is_real() {
        let stored = VoxelData::C64(vec![[1.0, 2.0], [-3.0, 0.5]]);
        let scaled = to_float(stored.as_bytes(), DType::C64, false, 2.0, 10.0, false).unwrap();
        assert_eq!(scaled, VoxelData::C128(vec![[12.0, 4.0], [4.0, 1.0]]));
        let single = to_float(stored.as_bytes(), DType::C64, false, 2.0, 10.0, true).unwrap();
        assert_eq!(single, VoxelData::C64(vec![[12.0, 4.0], [4.0, 1.0]]));
    }

    #[test]
    fn many_chunks_and_bad_input() {
        let values: Vec<u16> = (0..(3 * CHUNK + 5) as u32)
            .map(|i| (i % 65536) as u16)
            .collect();
        let stored = VoxelData::U16(values.clone());
        let VoxelData::F32(out) =
            to_float(stored.as_bytes(), DType::U16, false, 0.5, -1.0, true).unwrap()
        else {
            panic!()
        };
        assert_eq!(out.len(), values.len());
        assert!(
            out.iter()
                .zip(&values)
                .all(|(o, &v)| *o == (f64::from(v) * 0.5 - 1.0) as f32)
        );
        assert!(to_float(&[0; 4], DType::Rgba, false, 1.0, 0.0, false).is_err());
        assert!(to_float(&[0; 3], DType::I16, false, 1.0, 0.0, false).is_err());
    }
}
