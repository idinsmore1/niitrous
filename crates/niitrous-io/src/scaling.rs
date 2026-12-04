//! Turning stored voxel values into the numbers they stand for.
//!
//! Ports `volumeutils.apply_read_scaling` and the float conversion in
//! `ArrayProxy._get_scaled` / `DataobjImage.get_fdata`: `value * slope + inter`,
//! computed in double precision. Decoding the file's bytes, swapping their byte order,
//! scaling and narrowing to the wanted float type happen in one pass over the data, on
//! all cores, rather than as four whole-array steps.
//!
//! [`to_stored`] goes the other way, for writing values as another element type. It
//! ports `arraywriters.SlopeInterArrayWriter` and the scaling in
//! `volumeutils.array_to_file`.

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

/// Values ready to be written, and the scaling that turns them back into the values
/// they came from. `None` means they are those values.
#[derive(Debug, Clone, PartialEq)]
pub struct Scaled {
    pub data: VoxelData,
    pub scaling: Option<(f64, f64)>,
}

fn cannot_store(message: String) -> Error {
    Error::Unsupported {
        code: "UNSUPPORTED_DATA",
        message,
    }
}

/// The limits of an integer type, and those limits as the nearest `float32` values
/// inside them (`casting.shared_range`): slope and intercept are `float32` in a file.
fn integer_range(dtype: DType) -> ((f64, f64), (f64, f64)) {
    let (low, high) = match dtype {
        DType::I8 => (i8::MIN as f64, i8::MAX as f64),
        DType::U8 => (0.0, u8::MAX as f64),
        DType::I16 => (i16::MIN as f64, i16::MAX as f64),
        DType::U16 => (0.0, u16::MAX as f64),
        DType::I32 => (i32::MIN as f64, i32::MAX as f64),
        DType::U32 => (0.0, u32::MAX as f64),
        DType::I64 => (i64::MIN as f64, i64::MAX as f64),
        DType::U64 => (0.0, u64::MAX as f64),
        _ => unreachable!("not an integer type"),
    };
    // `high` of the wide types is one more than a power of two short of exact, and
    // rounds up; the largest float32 inside the type is one step below that.
    let bits = dtype.size() as i32 * 8 - i32::from(low < 0.0);
    let shared_high = if bits > 24 {
        2f64.powi(bits) - 2f64.powi(bits - 24)
    } else {
        high
    };
    ((low, high), (low, shared_high))
}

/// The largest `float32` that is not above `value` (`casting.floor_exact`).
fn floor_single(value: f64) -> f64 {
    let single = value as f32;
    if f64::from(single) > value {
        // The float32 one step down (`f32::next_down`, which is newer than the MSRV).
        let bits = single.to_bits();
        f64::from(if single > 0.0 {
            f32::from_bits(bits - 1)
        } else if single == 0.0 {
            -f32::from_bits(1)
        } else {
            f32::from_bits(bits + 1)
        })
    } else {
        f64::from(single)
    }
}

/// What a pass over the values finds.
#[derive(Clone, Copy)]
struct Survey {
    low: f64,
    high: f64,
    nan: bool,
    infinite: bool,
    integral: bool,
}

fn survey(values: &[f64]) -> Survey {
    let empty = Survey {
        low: f64::INFINITY,
        high: f64::NEG_INFINITY,
        nan: false,
        infinite: false,
        integral: true,
    };
    values
        .par_chunks(CHUNK)
        .map(|chunk| {
            chunk.iter().fold(empty, |mut s, &v| {
                if v.is_finite() {
                    s.low = s.low.min(v);
                    s.high = s.high.max(v);
                    s.integral &= v.trunc() == v;
                } else if v.is_nan() {
                    s.nan = true;
                } else {
                    s.infinite = true;
                }
                s
            })
        })
        .reduce(
            || empty,
            |a, b| Survey {
                low: a.low.min(b.low),
                high: a.high.max(b.high),
                nan: a.nan || b.nan,
                infinite: a.infinite || b.infinite,
                integral: a.integral && b.integral,
            },
        )
}

/// `SlopeInterArrayWriter._range_scale`: slope and intercept that spread the values
/// from `low` to `high` over the whole of an integer type.
fn range_scale(low: f64, high: f64, shared: (f64, f64), nan: bool) -> Result<(f64, f64)> {
    if low == high {
        return Ok((1.0, low));
    }
    let (out_low, out_high) = shared;
    let mut slope = (high - low) / (out_high - out_low);
    // An unsigned type is most precise near zero: put the smaller end there.
    let mut inter = if out_low == 0.0 && high.abs() < low.abs() {
        slope = -slope;
        high
    } else {
        low - out_low * slope
    };
    slope = f64::from(slope as f32);
    inter = f64::from(inter as f32);
    if !slope.is_finite() || !inter.is_finite() || slope == 0.0 {
        return Err(cannot_store(format!(
            "values from {low} to {high} cannot be scaled into the file's element type"
        )));
    }
    // NaN is written as the stored value of zero, which must exist.
    if nan && (low == 0.0 || high == 0.0) {
        let fill = -inter / slope;
        if fill.round_ties_even() < out_low || fill.round_ties_even() > out_high {
            inter = f64::from((-fill.clamp(out_low, out_high) * slope) as f32);
        }
    }
    Ok((slope, inter))
}

/// `data` as elements of `dtype`, for writing.
///
/// As in nibabel, complex, float and wide-enough integer targets take the values as
/// they are; integers that do not fit get an intercept if that is enough, else a slope
/// too; and floats written as integers are spread over the integer range, with NaN
/// stored as the value that reads back as zero and infinities as the finite extremes.
///
/// Unlike nibabel, floats that are whole numbers within the integer type's range are
/// stored exactly, unscaled.
pub fn to_stored(data: &VoxelData, dtype: DType) -> Result<Scaled> {
    let from = data.dtype();
    let plain = |data: VoxelData| Scaled {
        data,
        scaling: None,
    };
    if from == dtype {
        return Ok(plain(data.clone()));
    }
    if from.is_colour() || dtype.is_colour() {
        return Err(cannot_store(format!(
            "{} voxels cannot be written as {}",
            from.name(),
            dtype.name()
        )));
    }
    if dtype.is_complex() {
        return Ok(plain(data.clone().cast(dtype)));
    }
    if from.is_complex() {
        return Err(cannot_store(format!(
            "complex voxels cannot be written as {}",
            dtype.name()
        )));
    }
    if dtype.is_float() {
        return Ok(plain(data.clone().cast(dtype)));
    }

    let ((type_low, type_high), shared) = integer_range(dtype);
    let VoxelData::F64(values) = data.clone().cast(DType::F64) else {
        unreachable!("cast to F64 yields F64")
    };
    let found = survey(&values);
    let fits = found.low >= type_low && found.high <= type_high;
    let (slope, inter) = if found.low > found.high {
        // Nothing finite: everything is written as zero.
        (1.0, 0.0)
    } else if from.is_integer() {
        if fits {
            return Ok(plain(data.clone().cast(dtype)));
        }
        integer_scale(found.low, found.high, shared)?
    } else if fits && found.integral && !found.infinite {
        (1.0, 0.0)
    } else {
        let (low, high) = if found.nan {
            (found.low.min(0.0), found.high.max(0.0))
        } else {
            (found.low, found.high)
        };
        range_scale(low, high, shared, found.nan)?
    };

    let (low, high) = if found.low > found.high {
        (0.0, 0.0)
    } else {
        (found.low, found.high)
    };
    let nan_fill = (-inter / slope)
        .round_ties_even()
        .clamp(type_low, type_high);
    let stored: Vec<f64> = values
        .par_iter()
        .map(|&v| {
            if v.is_nan() {
                nan_fill
            } else {
                ((v.clamp(low, high) - inter) / slope)
                    .round_ties_even()
                    .clamp(type_low, type_high)
            }
        })
        .collect();
    Ok(Scaled {
        data: VoxelData::F64(stored).cast(dtype),
        scaling: (!is_identity(slope, inter)).then_some((slope, inter)),
    })
}

/// `SlopeInterArrayWriter._iu2iu`: integers into a narrower integer type.
fn integer_scale(low: f64, high: f64, shared: (f64, f64)) -> Result<(f64, f64)> {
    let (out_low, out_high) = shared;
    if high - low <= out_high - out_low {
        // An offset may be enough: the minimum to zero for an unsigned type, the
        // midpoint to zero for a signed one.
        let inter = if out_low == 0.0 {
            floor_single(low)
        } else {
            floor_single(low + ((high - low) / 2.0).ceil())
        };
        if high - inter <= out_high && low - inter >= out_low {
            return Ok((1.0, inter));
        }
    }
    if out_low == 0.0 && high <= 0.0 && -low <= out_high {
        return Ok((-1.0, 0.0));
    }
    range_scale(low, high, shared, false)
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

    #[test]
    fn storing_without_scaling_when_values_fit() {
        let ints = VoxelData::I32(vec![-5, 0, 300]);
        let stored = to_stored(&ints, DType::I16).unwrap();
        assert_eq!(
            (stored.data, stored.scaling),
            (VoxelData::I16(vec![-5, 0, 300]), None)
        );
        let whole = VoxelData::F64(vec![0.0, 3.0, 255.0]);
        let stored = to_stored(&whole, DType::U8).unwrap();
        assert_eq!(
            (stored.data, stored.scaling),
            (VoxelData::U8(vec![0, 3, 255]), None)
        );
        let stored = to_stored(&ints, DType::F32).unwrap();
        assert_eq!(stored.data, VoxelData::F32(vec![-5.0, 0.0, 300.0]));
        assert!(to_stored(&VoxelData::C64(vec![[1.0, 2.0]]), DType::F32).is_err());
        assert!(to_stored(&ints, DType::Rgb).is_err());
    }

    #[test]
    fn integers_get_an_offset_or_a_slope() {
        // nibabel's doctest: uint8 [0, 255] into int8 is slope 1, inter 128.
        let stored = to_stored(&VoxelData::U8(vec![0, 255]), DType::I8).unwrap();
        assert_eq!(stored.scaling, Some((1.0, 128.0)));
        assert_eq!(stored.data, VoxelData::I8(vec![-128, 127]));
        let stored = to_stored(&VoxelData::I16(vec![-200, -1]), DType::U8).unwrap();
        assert_eq!(stored.scaling, Some((1.0, -200.0)));
        let stored = to_stored(&VoxelData::I32(vec![0, 100_000]), DType::U8).unwrap();
        let (slope, inter) = stored.scaling.unwrap();
        assert!((slope - 100_000.0 / 255.0).abs() < 1e-3 && inter == 0.0);
        assert_eq!(stored.data, VoxelData::U8(vec![0, 255]));
    }

    #[test]
    fn floats_spread_over_the_integer_range() {
        let values: Vec<f64> = (0..1000)
            .map(|i| (i as f64 * 0.37).sin() * 12.5 + 3.0)
            .collect();
        let (low, high) = values
            .iter()
            .fold((f64::MAX, f64::MIN), |(l, h), &v| (l.min(v), h.max(v)));
        for dtype in [DType::I16, DType::U8, DType::U16, DType::I32] {
            let stored = to_stored(&VoxelData::F64(values.clone()), dtype).unwrap();
            let (slope, inter) = stored.scaling.unwrap();
            let VoxelData::F64(back) =
                to_float(stored.data.as_bytes(), dtype, false, slope, inter, false).unwrap()
            else {
                panic!()
            };
            let tolerance = slope.abs() * 0.51 + (high - low) * 1e-6;
            for (a, b) in values.iter().zip(&back) {
                assert!(
                    (a - b).abs() <= tolerance,
                    "{dtype:?}: {a} came back as {b}"
                );
            }
        }
    }

    #[test]
    fn non_finite_floats() {
        let values = VoxelData::F32(vec![f32::NAN, -2.0, 6.0, f32::INFINITY, f32::NEG_INFINITY]);
        let stored = to_stored(&values, DType::I16).unwrap();
        let (slope, inter) = stored.scaling.unwrap();
        let VoxelData::I16(raw) = stored.data else {
            panic!()
        };
        let back: Vec<f64> = raw.iter().map(|&v| f64::from(v) * slope + inter).collect();
        assert!(
            back[0].abs() < 1e-3,
            "NaN reads back as zero, got {}",
            back[0]
        );
        assert!((back[1] + 2.0).abs() < 1e-3 && (back[2] - 6.0).abs() < 1e-3);
        assert!((back[3] - 6.0).abs() < 1e-3 && (back[4] + 2.0).abs() < 1e-3);
        let nothing = to_stored(&VoxelData::F32(vec![f32::NAN; 3]), DType::U8).unwrap();
        assert_eq!(
            (nothing.data, nothing.scaling),
            (VoxelData::U8(vec![0; 3]), None)
        );
        let one = to_stored(&VoxelData::F32(vec![2.5; 3]), DType::U8).unwrap();
        assert_eq!(
            (one.data, one.scaling),
            (VoxelData::U8(vec![0; 3]), Some((1.0, 2.5)))
        );
    }
}
