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
    let dtype = if minimum < 0 {
        let magnitude = maximum.max(-(minimum + 1));
        match magnitude {
            m if m < 1 << 7 => DType::I8,
            m if m < 1 << 15 => DType::I16,
            m if m < 1 << 31 => DType::I32,
            _ => DType::F32,
        }
    } else {
        match maximum {
            m if m < 1 << 8 => DType::U8,
            m if m < 1 << 16 => DType::U16,
            m if m < 1 << 32 => DType::U32,
            _ => DType::F32,
        }
    };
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
    fn fractional_scaling_gives_float32() {
        let scaled = do_scaling(VoxelData::U16(vec![0, 2, 4]), 0.5, 1.0);
        assert_eq!(scaled, VoxelData::F32(vec![1.0, 2.0, 3.0]));
    }
}
