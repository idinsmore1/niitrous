//! Decoding pixel data and applying the stored-value transforms.
//!
//! Ports `common.get_volume_pixeldata`, `_get_slice_pixeldata`, `apply_scaling` (which
//! is pydicom's `apply_modality_lut`), `do_scaling`, and `get_numpy_type`.

use dicom_dictionary_std::tags;
use dicom_object::DefaultDicomObject;
use dicom_pixeldata::{PixelDecoder, PixelRepresentation, PlanarConfiguration};
use rayon::prelude::*;

use super::read::{Instance, float, int, items};
use crate::error::{Error, Result};
use crate::result::{DType, VoxelData};

fn unsupported(message: impl Into<String>) -> Error {
    Error::Unsupported {
        code: "UNSUPPORTED_DATA",
        message: message.into(),
    }
}

/// The stored pixel values of one file: `frames * rows * columns` elements, row by row,
/// in the integer type the file declares. Color images are returned as RGBA.
#[derive(Debug, Clone, PartialEq)]
pub struct Decoded {
    pub rows: usize,
    pub columns: usize,
    pub frames: usize,
    pub data: VoxelData,
}

impl Decoded {
    pub fn frame_len(&self) -> usize {
        self.rows * self.columns
    }
}

/// Decodes the pixel data of a file, decompressing if needed. No rescaling is applied.
pub fn decode(obj: &DefaultDicomObject) -> Result<Decoded> {
    let decoded = obj.decode_pixel_data().map_err(|e| {
        let syntax = obj.meta().transfer_syntax();
        unsupported(format!(
            "cannot decode pixel data (transfer syntax {syntax}): {e}"
        ))
    })?;
    let rows = decoded.rows() as usize;
    let columns = decoded.columns() as usize;
    let frames = decoded.number_of_frames() as usize;
    let samples = decoded.samples_per_pixel() as usize;
    let signed = decoded.pixel_representation() == PixelRepresentation::Signed;
    let bits = decoded.bits_allocated();
    let bytes = decoded.data();
    let pixels = frames * rows * columns;

    let data = match (samples, bits, signed) {
        (1, 8, false) => VoxelData::U8(bytes.to_vec()),
        (1, 8, true) => VoxelData::I8(bytemuck::pod_collect_to_vec(bytes)),
        (1, 16, false) => VoxelData::U16(bytemuck::pod_collect_to_vec(bytes)),
        (1, 16, true) => VoxelData::I16(bytemuck::pod_collect_to_vec(bytes)),
        (1, 32, false) => VoxelData::U32(bytemuck::pod_collect_to_vec(bytes)),
        (1, 32, true) => VoxelData::I32(bytemuck::pod_collect_to_vec(bytes)),
        (3, 8, false) if bytes.len() == pixels * 3 => {
            let frame_len = rows * columns;
            let planar = decoded.planar_configuration() == PlanarConfiguration::PixelFirst;
            let rgba = (0..pixels).map(|i| {
                if planar {
                    // Each frame stores all red, then all green, then all blue.
                    let (frame, pixel) = (i / frame_len, i % frame_len);
                    let base = frame * frame_len * 3 + pixel;
                    [
                        bytes[base],
                        bytes[base + frame_len],
                        bytes[base + 2 * frame_len],
                        255,
                    ]
                } else {
                    [bytes[3 * i], bytes[3 * i + 1], bytes[3 * i + 2], 255]
                }
            });
            VoxelData::Rgba(rgba.collect())
        }
        _ => {
            return Err(unsupported(format!(
                "{samples} samples per pixel with {bits} bits allocated"
            )));
        }
    };
    if data.len() != pixels {
        return Err(unsupported(format!(
            "pixel data contains {} values, expected {frames}x{rows}x{columns}",
            data.len()
        )));
    }
    Ok(Decoded {
        rows,
        columns,
        frames,
        data,
    })
}

/// Sign-extends values whose stored bits are fewer than the allocated bits. Without
/// this, a negative 12-bit value in a 16-bit word reads as a large positive number.
fn sign_extend(data: &mut VoxelData, high_bit: u32) {
    macro_rules! extend {
        ($values:expr, $t:ty) => {{
            let max: $t = ((1i64 << high_bit) - 1) as $t;
            for value in $values.iter_mut().filter(|v| **v > max) {
                *value |= !max;
            }
        }};
    }
    match data {
        VoxelData::I8(v) => extend!(v, i8),
        VoxelData::I16(v) => extend!(v, i16),
        VoxelData::I32(v) => extend!(v, i32),
        _ => {}
    }
}

/// `_get_slice_pixeldata`: stored values of a single-frame file, sign-corrected, then
/// rescaled as pydicom's `apply_modality_lut` does: when RescaleSlope and
/// RescaleIntercept are both present the result is float64.
pub fn slice_pixels(instance: &Instance) -> Result<Decoded> {
    let obj = &instance.obj;
    let mut decoded = decode(obj)?;

    let get = |tag| int(obj, tag);
    if let (Some(allocated), Some(stored), Some(high_bit), Some(1)) = (
        get(tags::BITS_ALLOCATED),
        get(tags::BITS_STORED),
        get(tags::HIGH_BIT),
        get(tags::PIXEL_REPRESENTATION),
    ) {
        if allocated != stored && high_bit == stored - 1 && (0..63).contains(&high_bit) {
            sign_extend(&mut decoded.data, high_bit as u32);
        }
    }

    if !items(obj, tags::MODALITY_LUT_SEQUENCE).is_empty() {
        return Err(unsupported("ModalityLUTSequence is not supported"));
    }
    if decoded.data.dtype() != DType::Rgba {
        let has = |tag| obj.get(tag).is_some();
        if has(tags::RESCALE_SLOPE) && has(tags::RESCALE_INTERCEPT) {
            let slope = float(obj, tags::RESCALE_SLOPE)
                .ok_or_else(|| unsupported("RescaleSlope is not a number"))?;
            let intercept = float(obj, tags::RESCALE_INTERCEPT)
                .ok_or_else(|| unsupported("RescaleIntercept is not a number"))?;
            let VoxelData::F64(mut values) = decoded.data.cast(DType::F64) else {
                unreachable!("cast to F64 yields F64")
            };
            for value in &mut values {
                *value = *value * slope + intercept;
            }
            decoded.data = VoxelData::F64(values);
        }
    }
    Ok(decoded)
}

/// `common.get_volume_pixeldata`: the slices, in the order given, as one block of shape
/// `[columns, rows, slices]`. Slices are decoded in parallel and brought to a common
/// type.
pub fn volume_pixels(slices: &[Instance]) -> Result<(VoxelData, [usize; 3])> {
    let decoded: Vec<Decoded> = slices.par_iter().map(slice_pixels).collect::<Result<_>>()?;
    let first = decoded.first().ok_or_else(|| unsupported("no slices"))?;
    let (rows, columns) = (first.rows, first.columns);
    let mut dtype = first.data.dtype();
    for slice in &decoded {
        if (slice.rows, slice.columns, slice.frames) != (rows, columns, 1) {
            return Err(unsupported("slices have different dimensions"));
        }
        dtype = dtype.promote(slice.data.dtype());
    }
    let frame_len = rows * columns;
    let mut volume = VoxelData::zeros(dtype, frame_len * decoded.len());
    for (index, slice) in decoded.into_iter().enumerate() {
        volume.write_at(index * frame_len, &slice.data.cast(dtype));
    }
    Ok((volume, [columns, rows, slices.len()]))
}

/// `common.do_scaling` with the standard (non-private) slope and intercept: integer
/// factors keep the data integer, in the smallest type that holds the result; anything
/// else gives float32.
pub fn do_scaling(data: VoxelData, slope: f64, intercept: f64) -> VoxelData {
    let integral = slope.trunc() == slope && intercept.trunc() == intercept;
    let is_float = matches!(data.dtype(), DType::F32 | DType::F64);
    if is_float || !integral {
        // Float data keeps its type; integer data with fractional factors becomes float32.
        let target = if is_float { data.dtype() } else { DType::F32 };
        return match data.cast(target) {
            VoxelData::F32(mut v) => {
                // numpy multiplies a float32 array by a Python float in float32.
                v.iter_mut()
                    .for_each(|x| *x = *x * slope as f32 + intercept as f32);
                VoxelData::F32(v)
            }
            VoxelData::F64(mut v) => {
                v.iter_mut().for_each(|x| *x = *x * slope + intercept);
                VoxelData::F64(v)
            }
            other => other,
        };
    }

    let (slope, intercept) = (slope as i64, intercept as i64);
    let VoxelData::F64(values) = data.clone().cast(DType::F64) else {
        unreachable!()
    };
    let (low, high) = values
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    let (low, high) = (low as i64, high as i64);
    let minimum = low
        .min(low * slope + intercept)
        .min(high * slope + intercept);
    let maximum = high
        .max(minimum * slope + intercept)
        .max(high * slope + intercept);
    let dtype = smallest_integer(minimum, maximum).unwrap_or(DType::F32);
    macro_rules! scale {
        ($v:expr, $t:ty) => {
            $v.iter_mut()
                .for_each(|x| *x = (*x as i64).wrapping_mul(slope).wrapping_add(intercept) as $t)
        };
    }
    let mut data = data.cast(dtype);
    match &mut data {
        VoxelData::I8(v) => scale!(v, i8),
        VoxelData::U8(v) => scale!(v, u8),
        VoxelData::I16(v) => scale!(v, i16),
        VoxelData::U16(v) => scale!(v, u16),
        VoxelData::I32(v) => scale!(v, i32),
        VoxelData::U32(v) => scale!(v, u32),
        VoxelData::F32(v) => {
            v.iter_mut()
                .for_each(|x| *x = *x * slope as f32 + intercept as f32);
        }
        // `dtype` above is never one of the remaining types.
        _ => {}
    }
    data
}

/// The smallest integer type of at most 32 bits that holds every value from `minimum`
/// to `maximum`: unsigned when nothing is negative, as `common.do_scaling` chooses.
fn smallest_integer(minimum: i64, maximum: i64) -> Option<DType> {
    if minimum < 0 {
        match maximum.max(-(minimum + 1)) {
            m if m < 1 << 7 => Some(DType::I8),
            m if m < 1 << 15 => Some(DType::I16),
            m if m < 1 << 31 => Some(DType::I32),
            _ => None,
        }
    } else {
        match maximum {
            m if m < 1 << 8 => Some(DType::U8),
            m if m < 1 << 16 => Some(DType::U16),
            m if m < 1 << 32 => Some(DType::U32),
            _ => None,
        }
    }
}

/// Stores `data` in a smaller type when one holds every value exactly: whole-number
/// floats become integers, and integers move to a narrower integer type. Data with a
/// fraction, NaN or infinity, complex and colour data, and data that no smaller type
/// holds come back unchanged.
pub fn narrow(data: VoxelData) -> VoxelData {
    match narrowest(&data) {
        Some(dtype) if dtype.size() < data.dtype().size() => data.cast(dtype),
        _ => data,
    }
}

/// The smallest integer type that holds every value of `data` exactly, or None when
/// some value is not a whole number (or NaN or infinite), the data is complex or
/// colour, or no integer type up to 32 bits holds the range.
pub fn narrowest(data: &VoxelData) -> Option<DType> {
    // The range as whole numbers, or None when some value is not one.
    fn whole_range(values: impl ParallelIterator<Item = f64>) -> Option<(i64, i64)> {
        let (low, high, whole) = values
            .fold(
                || (f64::INFINITY, f64::NEG_INFINITY, true),
                |(lo, hi, whole), x| (lo.min(x), hi.max(x), whole && x.fract() == 0.0),
            )
            .reduce(
                || (f64::INFINITY, f64::NEG_INFINITY, true),
                |a, b| (a.0.min(b.0), a.1.max(b.1), a.2 && b.2),
            );
        // `fract` of an infinity is NaN, so `whole` is false for NaN and infinities.
        // Anything beyond 2^53 is too wide for 32 bits anyway.
        (whole && low <= high && low.abs() < 9.0e15 && high.abs() < 9.0e15)
            .then_some((low as i64, high as i64))
    }
    fn int_range<T: Copy + Into<i128> + Send + Sync>(values: &[T]) -> Option<(i64, i64)> {
        let (low, high) = values
            .par_iter()
            .map(|&x| {
                let x: i128 = x.into();
                (x, x)
            })
            .reduce(
                || (i128::MAX, i128::MIN),
                |a, b| (a.0.min(b.0), a.1.max(b.1)),
            );
        (low <= high).then(|| {
            let clamp = |x: i128| x.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
            (clamp(low), clamp(high))
        })
    }
    let range = match data {
        VoxelData::I8(v) => int_range(v),
        VoxelData::U8(v) => int_range(v),
        VoxelData::I16(v) => int_range(v),
        VoxelData::U16(v) => int_range(v),
        VoxelData::I32(v) => int_range(v),
        VoxelData::U32(v) => int_range(v),
        VoxelData::I64(v) => int_range(v),
        VoxelData::U64(v) => int_range(v),
        VoxelData::F32(v) => whole_range(v.par_iter().map(|&x| f64::from(x))),
        VoxelData::F64(v) => whole_range(v.par_iter().copied()),
        _ => None,
    };
    range.and_then(|(low, high)| smallest_integer(low, high))
}

/// The RescaleSlope and RescaleIntercept shared by every slice and frame of
/// `instances` that has them, or `None` when they differ or none has them.
pub fn uniform_rescale(instances: &[Instance]) -> Option<(f64, f64)> {
    let mut found = None;
    let mut same = |obj: &dicom_object::InMemDicomObject| match (
        float(obj, tags::RESCALE_SLOPE),
        float(obj, tags::RESCALE_INTERCEPT),
    ) {
        (Some(slope), Some(intercept)) => {
            *found.get_or_insert((slope, intercept)) == (slope, intercept)
        }
        _ => true,
    };
    for instance in instances {
        let obj = &instance.obj;
        if !same(obj) {
            return None;
        }
        let groups = items(obj, tags::PER_FRAME_FUNCTIONAL_GROUPS_SEQUENCE)
            .iter()
            .chain(items(obj, tags::SHARED_FUNCTIONAL_GROUPS_SEQUENCE));
        for group in groups {
            if !items(group, tags::PIXEL_VALUE_TRANSFORMATION_SEQUENCE)
                .iter()
                .all(&mut same)
            {
                return None;
            }
        }
    }
    found
}

/// Float voxels, borrowed.
#[derive(Debug, Clone, Copy)]
pub enum Floats<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl<'a> Floats<'a> {
    /// `data` when it holds floats.
    pub fn of(data: &'a VoxelData) -> Option<Self> {
        match data {
            VoxelData::F32(v) => Some(Self::F32(v)),
            VoxelData::F64(v) => Some(Self::F64(v)),
            _ => None,
        }
    }
}

/// Calls `f` with native-order `bytes` seen as floats of `dtype`; copies them only when
/// they are not aligned for it. `None` when `dtype` is not a float type.
pub fn with_float_bytes<R>(
    dtype: DType,
    bytes: &[u8],
    f: impl FnOnce(Floats<'_>) -> R,
) -> Option<R> {
    match dtype {
        DType::F32 => Some(match bytemuck::try_cast_slice(bytes) {
            Ok(v) => f(Floats::F32(v)),
            Err(_) => f(Floats::F32(&bytemuck::pod_collect_to_vec(bytes))),
        }),
        DType::F64 => Some(match bytemuck::try_cast_slice(bytes) {
            Ok(v) => f(Floats::F64(v)),
            Err(_) => f(Floats::F64(&bytemuck::pod_collect_to_vec(bytes))),
        }),
        _ => None,
    }
}

/// What to write for `data` under the `integer_scaling` setting (`enabled`): the stored
/// integers and the `(slope, intercept)` that gives `data` back (see [`pack`]), or
/// `None` to write `data` as it is. Only a slope or intercept with a fraction is used;
/// whole-number rescaling is [`narrow`]'s to handle.
pub fn pack_for_write(
    data: Floats<'_>,
    rescale: Option<(f64, f64)>,
    enabled: bool,
) -> Option<(VoxelData, (f64, f64))> {
    let (slope, intercept) = rescale.filter(|_| enabled)?;
    if slope.fract() == 0.0 && intercept.fract() == 0.0 {
        return None;
    }
    pack(data, slope, intercept).map(|stored| (stored, (slope, intercept)))
}

/// The integers that `stored × slope + intercept` turns into `data`, in the smallest
/// integer type that holds them, when there are such integers for every voxel and that
/// type is smaller than `data`'s. Each value is checked to come back exactly, computed
/// as the rescaling computed it (float64, or float32 for float32 data).
pub fn pack(data: Floats<'_>, slope: f64, intercept: f64) -> Option<VoxelData> {
    if slope == 0.0 || !slope.is_finite() || !intercept.is_finite() {
        return None;
    }
    // The stored integer behind `x`, if it gives `x` back.
    let stored64 = |x: f64| {
        let s = ((x - intercept) / slope).round();
        (s.abs() < 4.0e9 && s * slope + intercept == x).then_some(s)
    };
    let stored32 = |x: f32| {
        let s = ((f64::from(x) - intercept) / slope).round();
        (s.abs() < 4.0e9 && (s as f32) * slope as f32 + intercept as f32 == x).then_some(s)
    };
    fn range(values: impl ParallelIterator<Item = Option<f64>>) -> Option<(f64, f64)> {
        values
            .map(|s| s.map(|s| (s, s)))
            .reduce(
                || Some((f64::INFINITY, f64::NEG_INFINITY)),
                |a, b| Some((a?.0.min(b?.0), a?.1.max(b?.1))),
            )
            .filter(|(low, high)| low <= high)
    }
    let ((low, high), size) = match data {
        Floats::F64(v) => (range(v.par_iter().map(|&x| stored64(x)))?, 8),
        Floats::F32(v) => (range(v.par_iter().map(|&x| stored32(x)))?, 4),
    };
    let dtype = smallest_integer(low as i64, high as i64)?;
    if dtype.size() >= size {
        return None;
    }
    // Straight into the integer type. Every value passed above, so `unwrap_or` never
    // applies.
    macro_rules! stored {
        ($variant:ident, $t:ty) => {
            VoxelData::$variant(match data {
                Floats::F64(v) => v
                    .par_iter()
                    .map(|&x| stored64(x).unwrap_or(0.0) as $t)
                    .collect(),
                Floats::F32(v) => v
                    .par_iter()
                    .map(|&x| stored32(x).unwrap_or(0.0) as $t)
                    .collect(),
            })
        };
    }
    Some(match dtype {
        DType::I8 => stored!(I8, i8),
        DType::U8 => stored!(U8, u8),
        DType::I16 => stored!(I16, i16),
        DType::U16 => stored!(U16, u16),
        DType::I32 => stored!(I32, i32),
        DType::U32 => stored!(U32, u32),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_extension_of_12_bit_values() {
        // 0x0FFF is -1 and 0x0800 is -2048 in 12-bit two's complement.
        let mut data = VoxelData::I16(vec![5, 0x07FF, 0x0FFF, 0x0800]);
        sign_extend(&mut data, 11);
        assert_eq!(data, VoxelData::I16(vec![5, 2047, -1, -2048]));
    }

    #[test]
    fn integer_scaling_picks_the_smallest_type() {
        let ct = do_scaling(VoxelData::U16(vec![0, 1024, 4095]), 1.0, -1024.0);
        assert_eq!(ct, VoxelData::I16(vec![-1024, 0, 3071]));
        let small = do_scaling(VoxelData::U16(vec![0, 10, 200]), 1.0, 0.0);
        assert_eq!(small, VoxelData::U8(vec![0, 10, 200]));
        let wide = do_scaling(VoxelData::U16(vec![0, 60000]), 2.0, 0.0);
        assert_eq!(wide, VoxelData::U32(vec![0, 120000]));
    }

    #[test]
    fn narrowing_keeps_every_value() {
        // CT after pydicom's rescaling: float64, whole numbers.
        let ct = narrow(VoxelData::F64(vec![-1024.0, 0.0, 3071.0]));
        assert_eq!(ct, VoxelData::I16(vec![-1024, 0, 3071]));
        assert_eq!(
            narrow(VoxelData::F32(vec![0.0, 255.0])),
            VoxelData::U8(vec![0, 255])
        );
        assert_eq!(
            narrow(VoxelData::U16(vec![3, 200])),
            VoxelData::U8(vec![3, 200])
        );
        assert_eq!(
            narrow(VoxelData::I32(vec![-3, 200])),
            VoxelData::I16(vec![-3, 200])
        );
        // Nothing smaller holds it, or it is not whole: unchanged.
        for data in [
            VoxelData::F64(vec![0.5, 2.0]),
            VoxelData::F64(vec![0.0, f64::INFINITY]),
            VoxelData::U16(vec![0, 4095]),
            VoxelData::I16(vec![0, 1000]),
            VoxelData::U8(vec![1, 2]),
            VoxelData::F32(vec![0.0, 70000.0]),
            VoxelData::F64(vec![]),
        ] {
            assert_eq!(narrow(data.clone()), data);
        }
        assert!(matches!(
            narrow(VoxelData::F32(vec![1.0, f32::NAN])),
            VoxelData::F32(_)
        ));
        assert_eq!(
            narrow(VoxelData::F64(vec![0.0, 70000.0])),
            VoxelData::U32(vec![0, 70000])
        );
    }

    #[test]
    fn packing_recovers_the_stored_integers() {
        let pack = |data: &VoxelData, slope, intercept| pack(Floats::of(data)?, slope, intercept);
        let (slope, intercept) = (1.2234432234432, -3.5);
        let stored: Vec<u16> = vec![0, 7, 300, 4095];
        let scaled = VoxelData::F64(
            stored
                .iter()
                .map(|&s| f64::from(s) * slope + intercept)
                .collect(),
        );
        assert_eq!(
            pack(&scaled, slope, intercept),
            Some(VoxelData::U16(stored.clone()))
        );
        // float32, as `do_scaling` computes it.
        let scaled32 = do_scaling(VoxelData::U16(stored.clone()), slope, intercept);
        assert_eq!(
            pack(&scaled32, slope, intercept),
            Some(VoxelData::U16(stored.clone()))
        );
        let negative = VoxelData::F64(vec![-2.0 * 0.5, 3.0 * 0.5]);
        assert_eq!(pack(&negative, 0.5, 0.0), Some(VoxelData::I8(vec![-2, 3])));
        // A value no integer gives, or a wrong slope: nothing packed.
        assert_eq!(pack(&VoxelData::F64(vec![0.0, 0.25]), 0.5, 0.0), None);
        assert_eq!(pack(&scaled, slope * 1.0000001, intercept), None);
        assert_eq!(pack(&VoxelData::U16(vec![1, 2]), 0.5, 0.0), None);
        assert_eq!(pack(&scaled, 0.0, intercept), None);
        assert_eq!(pack(&VoxelData::F64(vec![]), 0.5, 0.0), None);

        // Only fractional rescaling is packed for writing, and only when enabled.
        let floats = Floats::of(&scaled).unwrap();
        let rescale = Some((slope, intercept));
        assert_eq!(
            pack_for_write(floats, rescale, true),
            Some((VoxelData::U16(stored), (slope, intercept)))
        );
        assert_eq!(pack_for_write(floats, rescale, false), None);
        assert_eq!(pack_for_write(floats, None, true), None);
        let ct = VoxelData::F64(vec![-1024.0, 3071.0]);
        assert_eq!(
            pack_for_write(Floats::of(&ct).unwrap(), Some((1.0, -1024.0)), true),
            None
        );
        // Bytes, aligned or not.
        let bytes: Vec<u8> = scaled.as_bytes().to_vec();
        let mut shifted = vec![0u8; bytes.len() + 1];
        shifted[1..].copy_from_slice(&bytes);
        for view in [&bytes[..], &shifted[1..]] {
            assert_eq!(
                with_float_bytes(DType::F64, view, |f| pack_for_write(f, rescale, true)),
                Some(pack_for_write(floats, rescale, true))
            );
        }
        assert_eq!(with_float_bytes(DType::U16, &bytes, |_| ()), None);
    }

    #[test]
    fn fractional_scaling_gives_float32() {
        let scaled = do_scaling(VoxelData::U16(vec![0, 2, 4]), 0.5, 1.0);
        assert_eq!(scaled, VoxelData::F32(vec![1.0, 2.0, 3.0]));
    }
}
