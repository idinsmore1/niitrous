//! Resampling onto an orthogonal grid. Ports `resample.py`.
//!
//! Used for gantry-tilted volumes, whose slices are sheared against their normal
//! (`resample_single_nifti`), and for series with uneven slice spacing, which are cut
//! into evenly spaced pieces that are resampled into one volume
//! (`resample_nifti_images` with several images).
//!
//! The interpolation reproduces `scipy.ndimage.affine_transform` as the original calls
//! it (`mode="constant"`, `prefilter=False`), for spline orders 0 to 5: the same B-spline
//! weights, mirrored taps at the edges, the fill value outside the input, and the same
//! rounding to integer types. Integer and float32 results are identical to scipy's;
//! float64 results agree to rounding error.
//!
//! One thing cannot be reproduced exactly. A voxel of the new grid that lies on the
//! outer face of the input is inside or outside by rounding error alone, and in the
//! original that depends on the linear algebra library in use. Here a coordinate within
//! [`EDGE_TOLERANCE`] of a face counts as on it, so those faces are kept rather than
//! filled.

use rayon::prelude::*;

use crate::affine::{Affine, cross, norm, scale};
use crate::dtype::{DType, VoxelData};
use crate::error::{Error, Result};

/// How far outside the input, in voxels, a coordinate may fall and still be treated as
/// lying on its outer face.
pub const EDGE_TOLERANCE: f64 = 1e-6;

/// A 3D volume to resample: Fortran-ordered voxels, shape and voxel-to-world affine.
#[derive(Debug, Clone, Copy)]
pub struct Image<'a> {
    pub data: &'a VoxelData,
    pub shape: [usize; 3],
    pub affine: &'a Affine,
}

/// The voxel sizes nibabel reports for an affine: the lengths of its columns, in
/// single precision as stored in a NIfTI header.
pub fn zooms(affine: &Affine) -> [f64; 3] {
    std::array::from_fn(|c| f64::from(norm([affine[0][c], affine[1][c], affine[2][c]]) as f32))
}

fn column(affine: &Affine, c: usize) -> [f64; 3] {
    [affine[0][c], affine[1][c], affine[2][c]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit(v: [f64; 3]) -> [f64; 3] {
    scale(v, 1.0 / norm(v))
}

fn singular() -> Error {
    Error::Unsupported {
        code: "UNSUPPORTED_DATA",
        message: "cannot resample: the image affine is not invertible".into(),
    }
}

/// Inverse of a 4x4 matrix by Gauss-Jordan elimination with partial pivoting.
fn invert(matrix: &Affine) -> Result<Affine> {
    let mut a = *matrix;
    let mut inverse: Affine = std::array::from_fn(|r| std::array::from_fn(|c| f64::from(r == c)));
    for col in 0..4 {
        let pivot = (col..4)
            .max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))
            .expect("non-empty range");
        if a[pivot][col] == 0.0 || !a[pivot][col].is_finite() {
            return Err(singular());
        }
        a.swap(col, pivot);
        inverse.swap(col, pivot);
        let divisor = a[col][col];
        for c in 0..4 {
            a[col][c] /= divisor;
            inverse[col][c] /= divisor;
        }
        for row in (0..4).filter(|&row| row != col) {
            let factor = a[row][col];
            if factor != 0.0 {
                for c in 0..4 {
                    a[row][c] -= factor * a[col][c];
                    inverse[row][c] -= factor * inverse[col][c];
                }
            }
        }
    }
    Ok(inverse)
}

fn multiply(a: &Affine, b: &Affine) -> Affine {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..4).map(|k| a[r][k] * b[k][c]).sum()))
}

/// Converting an interpolated value to a voxel type the way scipy does: integers are
/// rounded half away from zero, and negative values become 0 in unsigned types.
trait Sample: Copy + Send + Sync + PartialEq {
    fn to_f64(self) -> f64;
    fn from_f64(value: f64) -> Self;
}

macro_rules! sample {
    (signed: $($t:ty),*) => {$(
        impl Sample for $t {
            fn to_f64(self) -> f64 { f64::from(self) }
            fn from_f64(v: f64) -> Self { (if v > 0.0 { v + 0.5 } else { v - 0.5 }) as $t }
        }
    )*};
    (unsigned: $($t:ty),*) => {$(
        impl Sample for $t {
            fn to_f64(self) -> f64 { f64::from(self) }
            fn from_f64(v: f64) -> Self { (if v > 0.0 { v + 0.5 } else { 0.0 }) as $t }
        }
    )*};
}
sample!(signed: i8, i16, i32);
sample!(unsigned: u8, u16, u32);

impl Sample for f32 {
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn from_f64(v: f64) -> Self {
        v as f32
    }
}

impl Sample for f64 {
    fn to_f64(self) -> f64 {
        self
    }
    fn from_f64(v: f64) -> Self {
        v
    }
}

const MAX_TAPS: usize = 6;

/// B-spline weights of the `order + 1` samples around `x` (scipy's
/// `get_spline_interpolation_weights`). `x` is the offset from the reference sample:
/// in `[0, 1)` for odd orders, `[-0.5, 0.5)` for even ones.
fn spline_weights(x: f64, order: usize) -> [f64; MAX_TAPS] {
    let mut w = [0.0; MAX_TAPS];
    match order {
        0 => w[0] = 1.0,
        1 => {
            w[0] = 1.0 - x;
            w[1] = x;
        }
        2 => {
            w[1] = 0.75 - x * x;
            let y = 0.5 - x;
            w[0] = 0.5 * y * y;
            w[2] = 1.0 - w[0] - w[1];
        }
        3 => {
            let z = 1.0 - x;
            w[1] = (x * x * (x - 2.0) * 3.0 + 4.0) / 6.0;
            w[2] = (z * z * (z - 2.0) * 3.0 + 4.0) / 6.0;
            w[0] = z * z * z / 6.0;
            w[3] = 1.0 - w[0] - w[1] - w[2];
        }
        4 => {
            let t = x * x;
            w[2] = t * (t * 0.25 - 0.625) + 115.0 / 192.0;
            let y = 1.0 + x;
            w[1] = y * (y * (y * (5.0 - y) / 6.0 - 1.25) + 5.0 / 24.0) + 55.0 / 96.0;
            let z = 1.0 - x;
            w[3] = z * (z * (z * (5.0 - z) / 6.0 - 1.25) + 5.0 / 24.0) + 55.0 / 96.0;
            let t = (0.5 - x) * (0.5 - x);
            w[0] = t * t / 24.0;
            w[4] = 1.0 - w[0] - w[1] - w[2] - w[3];
        }
        _ => {
            let z = 1.0 - x;
            let t = x * x;
            w[2] = t * (t * (0.25 - x / 12.0) - 0.5) + 0.55;
            let t = z * z;
            w[3] = t * (t * (0.25 - z / 12.0) - 0.5) + 0.55;
            let y = x + 1.0;
            w[1] = y * (y * (y * (y * (y / 24.0 - 0.375) + 1.25) - 1.75) + 0.625) + 0.425;
            let y = z + 1.0;
            w[4] = y * (y * (y * (y * (y / 24.0 - 0.375) + 1.25) - 1.75) + 0.625) + 0.425;
            w[0] = z * z * z * z * z / 120.0;
            w[5] = 1.0 - w[0] - w[1] - w[2] - w[3] - w[4];
        }
    }
    w
}

/// Reflects an index into `0..len` about the first and last samples.
fn mirror(index: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let len = len as isize;
    let period = 2 * len - 2;
    let mut index = index;
    if index < 0 {
        index += period * (-index / period);
        index = if index <= 1 - len {
            index + period
        } else {
            -index
        };
    } else if index >= len {
        index -= period * (index / period);
        if index >= len {
            index = period - index;
        }
    }
    index as usize
}

/// The samples that contribute along one axis, and their weights.
#[derive(Clone, Copy)]
struct Taps {
    index: [usize; MAX_TAPS],
    weight: [f64; MAX_TAPS],
}

/// `None` when `coordinate` is outside `0..=len - 1`.
fn taps(coordinate: f64, len: usize, order: usize) -> Option<Taps> {
    let last = (len - 1) as f64;
    if !(-EDGE_TOLERANCE..=last + EDGE_TOLERANCE).contains(&coordinate) {
        return None;
    }
    let coordinate = coordinate.clamp(0.0, last);
    let reference = if order & 1 == 1 {
        coordinate.floor()
    } else {
        (coordinate + 0.5).floor()
    };
    let start = reference as isize - (order / 2) as isize;
    let weight = spline_weights(coordinate - reference, order);
    let mut index = [0; MAX_TAPS];
    for (i, slot) in index.iter_mut().enumerate().take(order + 1) {
        *slot = mirror(start + i as isize, len);
    }
    Some(Taps { index, weight })
}

/// `scipy.ndimage.affine_transform(..., mode="constant", prefilter=False)`: output voxel
/// `o` takes the input at `matrix · o + offset`.
fn affine_transform<T: Sample>(
    input: &[T],
    shape: [usize; 3],
    matrix: [[f64; 3]; 3],
    offset: [f64; 3],
    out_shape: [usize; 3],
    order: usize,
    fill: f64,
) -> Vec<T> {
    let fill = T::from_f64(fill);
    let mut output = vec![fill; out_shape.iter().product()];
    let plane = out_shape[0] * out_shape[1];
    if plane == 0 {
        return output;
    }
    let count = order + 1;
    output
        .par_chunks_mut(plane)
        .enumerate()
        .for_each(|(o2, chunk)| {
            for o1 in 0..out_shape[1] {
                for o0 in 0..out_shape[0] {
                    let o = [o0 as f64, o1 as f64, o2 as f64];
                    let coordinate = |d: usize| {
                        let m = matrix[d];
                        m[0] * o[0] + m[1] * o[1] + m[2] * o[2] + offset[d]
                    };
                    let (Some(t0), Some(t1), Some(t2)) = (
                        taps(coordinate(0), shape[0], order),
                        taps(coordinate(1), shape[1], order),
                        taps(coordinate(2), shape[2], order),
                    ) else {
                        continue;
                    };
                    let mut sum = 0.0;
                    for a in 0..count {
                        for b in 0..count {
                            for c in 0..count {
                                let at =
                                    t0.index[a] + shape[0] * (t1.index[b] + shape[1] * t2.index[c]);
                                let mut value = input[at].to_f64();
                                if order > 0 {
                                    value *= t0.weight[a];
                                    value *= t1.weight[b];
                                    value *= t2.weight[c];
                                }
                                sum += value;
                            }
                        }
                    }
                    chunk[o0 + out_shape[0] * o1] = T::from_f64(sum);
                }
            }
        });
    output
}

/// Where the still-unfilled voxels of `combined` (those equal to the fill value) take
/// their value from `resampled`.
fn fill_gaps<T: Sample>(combined: &mut [T], resampled: &[T], fill: f64) {
    let fill = T::from_f64(fill);
    for (target, &source) in combined.iter_mut().zip(resampled) {
        if *target == fill {
            *target = source;
        }
    }
}

fn unsupported(message: &str) -> Error {
    Error::Unsupported {
        code: "UNSUPPORTED_DATA",
        message: message.into(),
    }
}

/// `resample_nifti_images`: resamples one or more volumes into a single orthogonal one
/// that covers them all. The new axes follow the first image's first two axes; voxels
/// no image covers get `padding`. Where images overlap, the first one wins unless its
/// value there equals the padding. The result has the first image's voxel type.
///
/// `voxel_size` defaults to the smallest voxel size among the images.
pub fn resample(
    images: &[Image<'_>],
    voxel_size: Option<[f64; 3]>,
    padding: f64,
    order: u8,
) -> Result<(VoxelData, [usize; 3], Affine)> {
    let first = images
        .first()
        .ok_or_else(|| unsupported("nothing to resample"))?;
    if images.iter().any(|i| i.data.dtype().is_colour()) {
        return Err(unsupported("colour images cannot be resampled"));
    }
    if images
        .iter()
        .any(|i| matches!(i.data.dtype(), DType::I64 | DType::U64) || i.data.dtype().is_complex())
    {
        return Err(unsupported(
            "64-bit integer and complex images cannot be resampled",
        ));
    }
    let voxel_size = voxel_size.unwrap_or_else(|| {
        images
            .iter()
            .skip(1)
            .fold(zooms(first.affine), |smallest, image| {
                let other = zooms(image.affine);
                std::array::from_fn(|i| smallest[i].min(other[i]))
            })
    });

    // The new axes: x as it is, z perpendicular to x and y, y perpendicular to both.
    let x_axis = unit(column(first.affine, 0));
    let z_axis = unit(cross(unit(column(first.affine, 1)), x_axis));
    let y_axis = unit(cross(x_axis, z_axis));
    let axes = [x_axis, y_axis, z_axis];

    // The box, along the new axes, around the corners of every image.
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for image in images {
        for corner in 0..8usize {
            let voxel: [f64; 3] = std::array::from_fn(|axis| {
                if corner >> axis & 1 == 1 {
                    (image.shape[axis] as f64) - 1.0
                } else {
                    0.0
                }
            });
            let world: [f64; 3] = std::array::from_fn(|r| {
                let row = image.affine[r];
                row[0] * voxel[0] + row[1] * voxel[1] + row[2] * voxel[2] + row[3]
            });
            for axis in 0..3 {
                let projected = dot(world, axes[axis]);
                low[axis] = low[axis].min(projected);
                high[axis] = high[axis].max(projected);
            }
        }
    }
    let mut out_shape = [0usize; 3];
    for axis in 0..3 {
        let cells = ((high[axis] - low[axis]) / voxel_size[axis]).ceil();
        if !cells.is_finite() || cells < 0.0 || cells > f64::from(i16::MAX) {
            return Err(unsupported(
                "cannot resample: the new grid has an unusable size",
            ));
        }
        out_shape[axis] = cells as usize + 1;
    }
    let mut new_affine: Affine = [[0.0; 4]; 4];
    new_affine[3][3] = 1.0;
    for row in 0..3 {
        for axis in 0..3 {
            new_affine[row][axis] = axes[axis][row] * voxel_size[axis];
            new_affine[row][3] += low[axis] * axes[axis][row];
        }
    }
    let to_new = invert(&new_affine)?;

    let dtype = first.data.dtype();
    let order = usize::from(order.min(5));
    let mut combined: Option<VoxelData> = None;
    for image in images {
        // Output voxel to input voxel, composed as the original composes it.
        let to_input = invert(&multiply(&to_new, image.affine))?;
        let matrix: [[f64; 3]; 3] =
            std::array::from_fn(|r| std::array::from_fn(|c| to_input[r][c]));
        let offset = [to_input[0][3], to_input[1][3], to_input[2][3]];
        macro_rules! transform {
            ($($variant:ident),*) => {
                match image.data {
                    $(VoxelData::$variant(v) => VoxelData::$variant(affine_transform(
                        v, image.shape, matrix, offset, out_shape, order, padding,
                    )),)*
                    _ => unreachable!("other voxel types are refused above"),
                }
            };
        }
        let resampled = transform!(I8, U8, I16, U16, I32, U32, F32, F64);
        let resampled = resampled.cast(dtype);
        match &mut combined {
            None => combined = Some(resampled),
            Some(combined) => {
                macro_rules! merge {
                    ($($variant:ident),*) => {
                        match (combined, &resampled) {
                            $((VoxelData::$variant(to), VoxelData::$variant(from)) => {
                                fill_gaps(to, from, padding)
                            })*
                            _ => unreachable!("both hold the first image's type"),
                        }
                    };
                }
                merge!(I8, U8, I16, U16, I32, U32, F32, F64);
            }
        }
    }
    Ok((
        combined.expect("there is at least one image"),
        out_shape,
        new_affine,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDENTITY: Affine = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    #[test]
    fn inverse() {
        let m: Affine = [
            [0.0, 2.0, 0.0, 10.0],
            [0.0, 0.5, -3.0, 20.0],
            [4.0, 0.0, 0.25, 30.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let product = multiply(&m, &invert(&m).unwrap());
        for r in 0..4 {
            for c in 0..4 {
                assert!((product[r][c] - IDENTITY[r][c]).abs() < 1e-12);
            }
        }
        assert!(invert(&[[0.0; 4]; 4]).is_err());
    }

    #[test]
    fn weights_sum_to_one_and_peak_at_the_sample() {
        for order in 0..=5 {
            for x in [0.0, 0.25, 0.49] {
                let w = spline_weights(x, order);
                assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12, "order {order}");
            }
        }
        assert_eq!(spline_weights(0.25, 1)[..2], [0.75, 0.25]);
    }

    #[test]
    fn mirroring() {
        let reflected: Vec<usize> = (-4..8).map(|i| mirror(i, 4)).collect();
        assert_eq!(reflected, [2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1]);
        assert_eq!(mirror(-3, 1), 0);
    }

    #[test]
    fn rounding_to_integers() {
        assert_eq!(i16::from_f64(2.5), 3);
        assert_eq!(i16::from_f64(-2.5), -3);
        assert_eq!(u16::from_f64(-2.5), 0);
        assert_eq!(u8::from_f64(1e9), 255);
    }

    #[test]
    fn an_orthogonal_image_comes_back_unchanged() {
        let data = VoxelData::I16((0..24).collect());
        let affine: Affine = [
            [-0.5, 0.0, 0.0, 10.0],
            [0.0, 0.75, 0.0, -20.0],
            [0.0, 0.0, 2.0, 30.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let image = Image {
            data: &data,
            shape: [2, 3, 4],
            affine: &affine,
        };
        for order in [0, 1, 3] {
            let (out, shape, new_affine) = resample(&[image], None, -7.0, order).unwrap();
            assert_eq!(shape, [2, 3, 4]);
            if order < 2 {
                assert_eq!(out, data, "order {order}");
            }
            for r in 0..4 {
                for c in 0..4 {
                    assert!((new_affine[r][c] - affine[r][c]).abs() < 1e-9);
                }
            }
        }
    }

    #[test]
    fn a_sheared_image_is_straightened_and_padded() {
        // Each slice is shifted one voxel along y: slice k holds the value k + 1.
        let shape = [2usize, 3, 3];
        let data = VoxelData::U8((0..18).map(|i| (i / 6 + 1) as u8).collect());
        let mut affine = IDENTITY;
        affine[1][2] = 1.0;
        let image = Image {
            data: &data,
            shape,
            affine: &affine,
        };
        let (out, out_shape, new_affine) = resample(&[image], None, 0.0, 0).unwrap();
        // y now spans the original extent plus the shear.
        assert_eq!(out_shape[0], 2);
        assert!(out_shape[1] > 3);
        let VoxelData::U8(out) = out else { panic!() };
        // The new axes are perpendicular.
        let (x, y, z) = (
            column(&new_affine, 0),
            column(&new_affine, 1),
            column(&new_affine, 2),
        );
        assert!(dot(x, y).abs() < 1e-12 && dot(x, z).abs() < 1e-12 && dot(y, z).abs() < 1e-12);
        // The new z axis points the other way (it is y cross x), and its spacing is the
        // length of the sheared slice step, so the three slices become two and a row of
        // padding, top slice first.
        assert!(z[2] < 0.0);
        assert_eq!(out_shape[2], 3);
        let plane = out_shape[0] * out_shape[1];
        assert!(out[..plane].contains(&3) && !out[..plane].contains(&1));
        assert!(out[plane..2 * plane].contains(&2));
        assert!(out[2 * plane..].iter().all(|&v| v == 0));
    }

    #[test]
    fn later_images_fill_what_earlier_ones_leave_empty() {
        // Two slabs along z that share a boundary slice.
        let lower = VoxelData::I16(vec![5; 8]);
        let upper = VoxelData::I16(vec![9; 8]);
        let mut upper_affine = IDENTITY;
        upper_affine[2][3] = 1.0;
        let images = [
            Image {
                data: &lower,
                shape: [2, 2, 2],
                affine: &IDENTITY,
            },
            Image {
                data: &upper,
                shape: [2, 2, 2],
                affine: &upper_affine,
            },
        ];
        let (out, shape, _) = resample(&images, Some([1.0; 3]), -1.0, 0).unwrap();
        assert_eq!(shape, [2, 2, 3]);
        // Top slice first, since the new z axis points down. The shared slice comes
        // from the first image.
        assert_eq!(
            out,
            VoxelData::I16(vec![9, 9, 9, 9, 5, 5, 5, 5, 5, 5, 5, 5])
        );
    }
}
