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

fn supported(dtype: DType) -> Result<()> {
    if dtype.is_colour() {
        return Err(unsupported("color images cannot be resampled"));
    }
    if matches!(dtype, DType::I64 | DType::U64) || dtype.is_complex() {
        return Err(unsupported(
            "64-bit integer and complex images cannot be resampled",
        ));
    }
    Ok(())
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
    for image in images {
        supported(image.data.dtype())?;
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

/// How [`resample_spacing`] interpolates between voxels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interpolation {
    /// The value of the closest voxel.
    Nearest,
    /// Trilinear.
    Linear,
    /// Cubic B-spline through the voxel values (with the prefilter, like ITK's
    /// `BSplineInterpolateImageFunction` of order 3).
    Cubic,
}

impl std::str::FromStr for Interpolation {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "nearest" => Ok(Self::Nearest),
            "linear" => Ok(Self::Linear),
            "cubic" => Ok(Self::Cubic),
            _ => Err(unsupported(&format!(
                "unknown interpolation `{name}`: expected nearest, linear or cubic"
            ))),
        }
    }
}

/// The floating-point type a volume is interpolated in.
trait Real:
    Sample + Default + std::ops::Mul<Output = Self> + std::ops::Add<Output = Self> + std::ops::AddAssign
{
}
impl Real for f32 {}
impl Real for f64 {}

/// Rows at least this long are combined on several threads.
const PARALLEL_ROW: usize = 1 << 15;

/// `dst = a * dst + b * src`, the one loop the prefilter is made of.
#[inline]
fn combine<F: Real>(dst: &mut [F], a: f64, b: f64, src: &[F]) {
    let (a, b) = (F::from_f64(a), F::from_f64(b));
    let apply = |dst: &mut [F], src: &[F]| {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = a * *d + b * s;
        }
    };
    if dst.len() >= PARALLEL_ROW {
        dst.par_chunks_mut(4096)
            .zip(src.par_chunks(4096))
            .for_each(|(d, s)| apply(d, s));
    } else {
        apply(dst, src);
    }
}

/// The pole of the cubic B-spline prefilter.
const POLE: f64 = -0.267_949_192_431_122_7; // sqrt(3) - 2
/// The gain of one prefilter pass, `(1 - POLE) * (1 - 1 / POLE)`.
const GAIN: f64 = 6.0;
/// `POLE` to this power is below double precision.
const HORIZON: usize = 30;

/// Turns samples into cubic B-spline coefficients in place, along the axis that steps
/// through `data` in rows of `row` elements. Mirror boundaries, as in ITK's
/// `BSplineDecompositionImageFilter`. The samples must already carry [`GAIN`].
fn prefilter_rows<F: Real>(data: &mut [F], row: usize) {
    let n = data.len() / row;
    if n < 2 {
        return;
    }
    let z = POLE;
    // The first causal coefficient: the sum over the mirrored signal.
    let (first, rest) = data.split_at_mut(row);
    if n > HORIZON {
        for k in 1..HORIZON {
            combine(first, 1.0, z.powi(k as i32), &rest[(k - 1) * row..k * row]);
        }
    } else {
        let period = (2 * n - 2) as i32;
        for k in 1..n {
            let mut weight = z.powi(k as i32);
            if k < n - 1 {
                weight += z.powi(period - k as i32);
            }
            combine(first, 1.0, weight, &rest[(k - 1) * row..k * row]);
        }
        let scale = F::from_f64(1.0 / (1.0 - z.powi(period)));
        for v in first.iter_mut() {
            *v = *v * scale;
        }
    }
    for k in 1..n {
        let (before, after) = data.split_at_mut(k * row);
        combine(&mut after[..row], 1.0, z, &before[(k - 1) * row..]);
    }
    let (before, last) = data.split_at_mut((n - 1) * row);
    let scale = z / (z * z - 1.0);
    combine(last, scale, scale * z, &before[(n - 2) * row..]);
    for k in (0..n - 1).rev() {
        let (before, after) = data.split_at_mut((k + 1) * row);
        combine(&mut before[k * row..], -z, z, &after[..row]);
    }
}

/// One output row: the weighted sum of the input rows a tap names.
fn blend_row<F: Real>(out: &mut [F], input: &[F], tap: &Taps, count: usize) {
    let row = out.len();
    out.fill(F::default());
    for k in 0..count {
        let weight = F::from_f64(tap.weight[k]);
        let source = &input[tap.index[k] * row..][..row];
        for (o, &s) in out.iter_mut().zip(source) {
            *o += weight * s;
        }
    }
}

/// Interpolation along x, where the samples of a row are neighbours in memory.
fn gather<S: Sample, F: Real>(source: &[S], nx: usize, taps: &[Taps], count: usize) -> Vec<F> {
    let mut out = vec![F::default(); source.len() / nx * taps.len()];
    out.par_chunks_mut(taps.len())
        .zip(source.par_chunks(nx))
        .for_each(|(out, row)| {
            for (o, tap) in out.iter_mut().zip(taps) {
                let mut sum = 0.0;
                for k in 0..count {
                    sum += tap.weight[k] * row[tap.index[k]].to_f64();
                }
                *o = F::from_f64(sum);
            }
        });
    out
}

/// The taps of every output voxel along each axis. `None` for an axis that is kept.
type AxisTaps = [Option<Vec<Taps>>; 3];

/// Linear or cubic interpolation of one volume, one axis at a time.
fn interpolate<T: Sample, F: Real>(
    input: &[T],
    shape: [usize; 3],
    out_shape: [usize; 3],
    taps: &AxisTaps,
    order: usize,
) -> Vec<T> {
    let count = order + 1;
    let [nx, ny, nz] = shape;
    let [ox, oy, _] = out_shape;

    let mut data: Vec<F> = if order == 3 {
        // Coefficients first, along the axes that are interpolated.
        let filtered = taps.iter().filter(|t| t.is_some()).count();
        let gain = GAIN.powi(filtered as i32);
        let mut data: Vec<F> = input
            .par_iter()
            .map(|v| F::from_f64(v.to_f64() * gain))
            .collect();
        if taps[0].is_some() {
            data.par_chunks_mut(nx)
                .for_each(|line| prefilter_rows(line, 1));
        }
        if taps[1].is_some() {
            data.par_chunks_mut(nx * ny)
                .for_each(|slice| prefilter_rows(slice, nx));
        }
        if taps[2].is_some() {
            prefilter_rows(&mut data, nx * ny);
        }
        match &taps[0] {
            Some(taps) => gather(&data, nx, taps, count),
            None => data,
        }
    } else {
        match &taps[0] {
            Some(taps) => gather(input, nx, taps, count),
            None => input.par_iter().map(|v| F::from_f64(v.to_f64())).collect(),
        }
    };

    // Along y and z, whole rows and planes are blended, which vectorizes.
    if let Some(taps) = &taps[1] {
        let mut out = vec![F::default(); ox * oy * nz];
        out.par_chunks_mut(ox * oy)
            .zip(data.par_chunks(ox * ny))
            .for_each(|(out, slice)| {
                for (row, tap) in out.chunks_mut(ox).zip(taps) {
                    blend_row(row, slice, tap, count);
                }
            });
        data = out;
    }
    let Some(taps) = &taps[2] else {
        return data.par_iter().map(|v| T::from_f64(v.to_f64())).collect();
    };
    // The last pass writes the voxel type itself, a plane at a time, so the result is
    // never held in floating point as well.
    let mut out = vec![T::from_f64(0.0); ox * oy * taps.len()];
    out.par_chunks_mut(ox * oy)
        .zip(taps.par_iter())
        .for_each_init(
            || vec![F::default(); ox * oy],
            |blended, (plane, tap)| {
                blend_row(blended, &data, tap, count);
                for (o, v) in plane.iter_mut().zip(blended.iter()) {
                    *o = T::from_f64(v.to_f64());
                }
            },
        );
    out
}

/// The taps of one output voxel along an axis that may be kept.
fn tap_of(taps: &Option<Vec<Taps>>, o: usize) -> Taps {
    match taps {
        Some(taps) => taps[o],
        None => {
            let mut tap = Taps {
                index: [o; MAX_TAPS],
                weight: [0.0; MAX_TAPS],
            };
            tap.weight[0] = 1.0;
            tap
        }
    }
}

/// Linear interpolation of one volume in a single pass over the output. [`interpolate`]
/// reads the whole input, so this is the cheaper one when the output is the smaller.
fn linear_direct<T: Sample>(
    input: &[T],
    shape: [usize; 3],
    out_shape: [usize; 3],
    taps: &AxisTaps,
) -> Vec<T> {
    // A kept axis has a second tap of weight 0, so every axis has two.
    let tx: Vec<Taps> = (0..out_shape[0]).map(|o| tap_of(&taps[0], o)).collect();
    let ty: Vec<Taps> = (0..out_shape[1]).map(|o| tap_of(&taps[1], o)).collect();
    let tz: Vec<Taps> = (0..out_shape[2]).map(|o| tap_of(&taps[2], o)).collect();
    let mut output = vec![T::from_f64(0.0); out_shape.iter().product()];
    output
        .par_chunks_mut(out_shape[0] * out_shape[1])
        .zip(tz.par_iter())
        .for_each(|(plane, t2)| {
            for (row, t1) in plane.chunks_mut(out_shape[0]).zip(&ty) {
                // The four input rows this output row is blended from.
                let rows: [(&[T], f64); 4] = std::array::from_fn(|i| {
                    let (b, c) = (i & 1, i >> 1);
                    let start = shape[0] * (t1.index[b] + shape[1] * t2.index[c]);
                    (&input[start..][..shape[0]], t1.weight[b] * t2.weight[c])
                });
                for (o, t0) in row.iter_mut().zip(&tx) {
                    let (i0, i1) = (t0.index[0], t0.index[1]);
                    let mut sum = 0.0;
                    for (source, weight) in rows {
                        sum += weight
                            * (t0.weight[0] * source[i0].to_f64()
                                + t0.weight[1] * source[i1].to_f64());
                    }
                    *o = T::from_f64(sum);
                }
            }
        });
    output
}

/// Nearest-neighbour resampling of one volume.
fn nearest<T: Sample>(
    input: &[T],
    shape: [usize; 3],
    out_shape: [usize; 3],
    taps: &AxisTaps,
) -> Vec<T> {
    let index = |axis: usize| -> Vec<usize> {
        (0..out_shape[axis])
            .map(|o| tap_of(&taps[axis], o).index[0])
            .collect()
    };
    let (ix, iy, iz) = (index(0), index(1), index(2));
    let mut output = vec![T::from_f64(0.0); out_shape.iter().product()];
    output
        .par_chunks_mut(out_shape[0] * out_shape[1])
        .zip(iz.par_iter())
        .for_each(|(plane, &z)| {
            for (row, &y) in plane.chunks_mut(out_shape[0]).zip(&iy) {
                let source = &input[shape[0] * (y + shape[1] * z)..][..shape[0]];
                for (o, &x) in row.iter_mut().zip(&ix) {
                    *o = source[x];
                }
            }
        });
    output
}

/// Label resampling of one volume: every tap adds its weight to the label it holds, and
/// the label with the most weight wins (the lower one on a tie). The same as
/// interpolating each label's mask with these weights and taking the largest, so no
/// value appears that is not in the input.
fn vote<T: Sample>(
    input: &[T],
    shape: [usize; 3],
    out_shape: [usize; 3],
    taps: &AxisTaps,
    order: usize,
) -> Vec<T> {
    const MAX_LABELS: usize = 64; // the taps of a cubic neighbourhood
    let count = |axis: usize| if taps[axis].is_some() { order + 1 } else { 1 };
    let (cx, cy, cz) = (count(0), count(1), count(2));
    let tx: Vec<Taps> = (0..out_shape[0]).map(|o| tap_of(&taps[0], o)).collect();
    let ty: Vec<Taps> = (0..out_shape[1]).map(|o| tap_of(&taps[1], o)).collect();
    let tz: Vec<Taps> = (0..out_shape[2]).map(|o| tap_of(&taps[2], o)).collect();
    let mut output = vec![T::from_f64(0.0); out_shape.iter().product()];
    output
        .par_chunks_mut(out_shape[0] * out_shape[1])
        .zip(tz.par_iter())
        .for_each(|(plane, t2)| {
            for (row, t1) in plane.chunks_mut(out_shape[0]).zip(&ty) {
                for (o, t0) in row.iter_mut().zip(&tx) {
                    let mut labels = [input[0]; MAX_LABELS];
                    let mut weights = [0.0f64; MAX_LABELS];
                    let mut seen = 0;
                    for c in 0..cz {
                        for b in 0..cy {
                            let weight = t2.weight[c] * t1.weight[b];
                            let base = shape[0] * (t1.index[b] + shape[1] * t2.index[c]);
                            for a in 0..cx {
                                let weight = weight * t0.weight[a];
                                if weight == 0.0 {
                                    continue;
                                }
                                let label = input[base + t0.index[a]];
                                match labels[..seen].iter().position(|&l| l == label) {
                                    Some(at) => weights[at] += weight,
                                    None => {
                                        labels[seen] = label;
                                        weights[seen] = weight;
                                        seen += 1;
                                    }
                                }
                            }
                        }
                    }
                    let mut best = 0;
                    for i in 1..seen {
                        if weights[i] > weights[best]
                            || (weights[i] == weights[best]
                                && labels[i].to_f64() < labels[best].to_f64())
                        {
                            best = i;
                        }
                    }
                    *o = labels[best];
                }
            }
        });
    output
}

/// Resamples a volume to new voxel sizes on its own axes. Voxel 0 stays where it is and
/// each axis gets `round(n * old / new)` voxels, the usual ITK recipe. Returns the
/// voxels, the new shape and the new affine; the voxel type is kept, with integers
/// rounded.
///
/// With `labels`, linear and cubic never blend values: each label is weighted by the
/// interpolation kernel and the heaviest wins (cubic uses the B-spline kernel without
/// the prefilter, which keeps every weight positive).
///
/// `image.data` may hold several volumes of `image.shape` one after another; each is
/// resampled on its own.
///
/// Positions past the last voxel centre (up to half a voxel, when upsampling) take the
/// value at the edge, where ITK would write its default pixel value.
pub fn resample_spacing(
    image: Image<'_>,
    spacing: [f64; 3],
    interpolation: Interpolation,
    labels: bool,
) -> Result<(VoxelData, [usize; 3], Affine)> {
    supported(image.data.dtype())?;
    let shape = image.shape;
    let voxels: usize = shape.iter().product();
    if voxels == 0 || image.data.len() % voxels != 0 {
        return Err(unsupported("cannot resample: the image has no voxels"));
    }
    let old = crate::affine::voxel_sizes(image.affine);
    let order = match interpolation {
        Interpolation::Nearest => 0,
        Interpolation::Linear => 1,
        Interpolation::Cubic => 3,
    };
    let mut out_shape = shape;
    let mut new_affine = *image.affine;
    let mut taps: AxisTaps = [None, None, None];
    for axis in 0..3 {
        let step = spacing[axis] / old[axis];
        if !(spacing[axis] > 0.0 && step.is_finite() && step > 0.0) {
            return Err(unsupported(
                "cannot resample: voxel sizes must be positive and finite",
            ));
        }
        for row in new_affine.iter_mut().take(3) {
            row[axis] *= step;
        }
        // The header keeps voxel sizes in single precision, so an unchanged one
        // rarely compares equal.
        if (step - 1.0).abs() < 1e-6 {
            continue;
        }
        let cells = (shape[axis] as f64 / step).round().max(1.0);
        if cells > f64::from(i16::MAX) {
            return Err(unsupported(
                "cannot resample: the new grid has an unusable size",
            ));
        }
        out_shape[axis] = cells as usize;
        let last = (shape[axis] - 1) as f64;
        taps[axis] = Some(
            (0..out_shape[axis])
                .map(|o| {
                    self::taps((o as f64 * step).min(last), shape[axis], order)
                        .expect("the coordinate is inside")
                })
                .collect(),
        );
    }

    // Measured: the single pass wins up to about three quarters of the input's size.
    let out_voxels: usize = out_shape.iter().product();
    let direct = out_voxels * 4 <= voxels * 3;
    // A request that cannot be met must fail here: a failed allocation further on
    // ends the process. shortcut: asks the allocator, which on Linux with unlimited
    // overcommit agrees to anything; cap against physical memory if that matters.
    let largest: usize = (0..3).map(|a| shape[a].max(out_shape[a])).product();
    macro_rules! run {
        ($($variant:ident: $real:ty),*) => {
            match image.data {
                $(VoxelData::$variant(v) => {
                    // The result, and the two floating-point volumes a pass holds.
                    let bytes = (v.len() / voxels)
                        .checked_mul(out_voxels)
                        .and_then(|n| n.checked_mul(std::mem::size_of_val(&v[0])))
                        .zip(largest.checked_mul(2 * std::mem::size_of::<$real>()))
                        .and_then(|(result, working)| result.checked_add(working));
                    if bytes.is_none_or(|n| Vec::<u8>::new().try_reserve_exact(n).is_err()) {
                        return Err(unsupported(
                            "cannot resample: not enough memory for the new grid",
                        ));
                    }
                    let one = |volume: &[_]| match (interpolation, labels) {
                        (Interpolation::Nearest, _) => nearest(volume, shape, out_shape, &taps),
                        (_, true) => vote(volume, shape, out_shape, &taps, order),
                        (Interpolation::Linear, false) if direct => {
                            linear_direct(volume, shape, out_shape, &taps)
                        }
                        (_, false) => {
                            interpolate::<_, $real>(volume, shape, out_shape, &taps, order)
                        }
                    };
                    // One volume, the usual case, is not copied again.
                    VoxelData::$variant(if v.len() == voxels {
                        one(v)
                    } else {
                        v.chunks(voxels).flat_map(one).collect()
                    })
                })*
                _ => unreachable!("other voxel types are refused above"),
            }
        };
    }
    let data = run!(I8: f32, U8: f32, I16: f32, U16: f32, F32: f32, I32: f64, U32: f64, F64: f64);
    Ok((data, out_shape, new_affine))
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

    fn ramp(shape: [usize; 3]) -> Vec<f64> {
        let mut v = Vec::new();
        for z in 0..shape[2] {
            for y in 0..shape[1] {
                for x in 0..shape[0] {
                    v.push(2.0 * x as f64 - 3.0 * y as f64 + 0.5 * z as f64 + 7.0);
                }
            }
        }
        v
    }

    const MODES: [Interpolation; 3] = [
        Interpolation::Nearest,
        Interpolation::Linear,
        Interpolation::Cubic,
    ];

    #[test]
    fn the_same_spacing_changes_nothing() {
        let data = VoxelData::I16((0..60).map(|i| (i * 37 % 101) as i16).collect());
        let mut affine = IDENTITY;
        (affine[0][0], affine[1][1], affine[2][2]) = (0.5, 0.75, 2.0);
        let image = Image {
            data: &data,
            shape: [3, 4, 5],
            affine: &affine,
        };
        for mode in MODES {
            for labels in [false, true] {
                let (out, shape, new_affine) =
                    resample_spacing(image, [0.5, 0.75, 2.0], mode, labels).unwrap();
                assert_eq!((out, shape, new_affine), (data.clone(), [3, 4, 5], affine));
            }
        }
    }

    #[test]
    fn the_grid_keeps_its_axes_and_origin() {
        // Oblique: x and y rotated in the plane, voxels of 1 x 2 x 3 mm.
        let (c, s) = (0.8, 0.6);
        let affine: Affine = [
            [c, -2.0 * s, 0.0, 10.0],
            [s, 2.0 * c, 0.0, -20.0],
            [0.0, 0.0, 3.0, 30.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let data = VoxelData::F32(vec![1.0; 4 * 5 * 6]);
        let image = Image {
            data: &data,
            shape: [4, 5, 6],
            affine: &affine,
        };
        let (out, shape, new_affine) =
            resample_spacing(image, [2.0, 1.0, 1.5], Interpolation::Linear, false).unwrap();
        assert_eq!(shape, [2, 10, 12]);
        assert_eq!(out, VoxelData::F32(vec![1.0; 2 * 10 * 12]));
        let sizes = crate::affine::voxel_sizes(&new_affine);
        for (size, wanted) in sizes.iter().zip([2.0, 1.0, 1.5]) {
            assert!((size - wanted).abs() < 1e-12);
        }
        assert_eq!(column(&new_affine, 3), column(&affine, 3));
        assert!((new_affine[0][0] - 2.0 * c).abs() < 1e-12);
        assert!(resample_spacing(image, [0.0, 1.0, 1.0], Interpolation::Linear, false).is_err());
        // A grid of 20000 x 25000 x 30000 voxels is an error, not a failed allocation.
        for mode in MODES {
            assert!(resample_spacing(image, [2e-4; 3], mode, false).is_err());
        }
    }

    #[test]
    fn linear_and_cubic_reproduce_a_ramp_and_the_samples() {
        let shape = [6, 7, 8];
        let data = VoxelData::F64(ramp(shape));
        let image = Image {
            data: &data,
            shape,
            affine: &IDENTITY,
        };
        for mode in [Interpolation::Linear, Interpolation::Cubic] {
            // Half the spacing: even outputs sit on the samples, odd ones between.
            let (out, out_shape, _) = resample_spacing(image, [0.5; 3], mode, false).unwrap();
            assert_eq!(out_shape, [12, 14, 16]);
            let VoxelData::F64(out) = out else { panic!() };
            let at = |x: usize, y: usize, z: usize| out[x + 12 * (y + 14 * z)];
            for (x, y, z) in [(0, 0, 0), (4, 6, 8), (10, 12, 14), (2, 12, 6)] {
                let wanted =
                    2.0 * (x / 2) as f64 - 3.0 * (y / 2) as f64 + 0.5 * (z / 2) as f64 + 7.0;
                assert!((at(x, y, z) - wanted).abs() < 1e-9, "{mode:?}");
            }
            // Between samples linear follows the ramp exactly; cubic nearly, since
            // the mirrored edges of so small a ramp are kinks it rings around.
            let wanted = 2.0 * 2.5 - 3.0 * 3.5 + 0.5 * 2.5 + 7.0;
            let tolerance = if mode == Interpolation::Linear {
                1e-12
            } else {
                0.2
            };
            assert!((at(5, 7, 5) - wanted).abs() < tolerance, "{mode:?}");
        }
    }

    #[test]
    fn cubic_passes_through_uneven_samples() {
        // Without the prefilter a cubic B-spline smooths; with it the samples survive.
        let values: Vec<f32> = (0..5 * 6 * 9).map(|i| ((i * 7919) % 31) as f32).collect();
        let data = VoxelData::F32(values.clone());
        let image = Image {
            data: &data,
            shape: [5, 6, 9],
            affine: &IDENTITY,
        };
        let (out, shape, _) =
            resample_spacing(image, [1.0, 1.0, 0.5], Interpolation::Cubic, false).unwrap();
        assert_eq!(shape, [5, 6, 18]);
        let VoxelData::F32(out) = out else { panic!() };
        for z in 0..9 {
            for i in 0..30 {
                assert!((out[i + 30 * 2 * z] - values[i + 30 * z]).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn labels_are_never_blended() {
        let shape = [8, 8, 8];
        let labels: Vec<u8> = (0..512)
            .map(|i| [0u8, 3, 7, 200][(i / 5 + i / 64) % 4])
            .collect();
        let data = VoxelData::U8(labels);
        let image = Image {
            data: &data,
            shape,
            affine: &IDENTITY,
        };
        for mode in MODES {
            for spacing in [[0.7; 3], [1.9, 0.6, 1.3]] {
                let (out, _, _) = resample_spacing(image, spacing, mode, true).unwrap();
                let VoxelData::U8(out) = out else { panic!() };
                assert!(out.iter().all(|v| [0, 3, 7, 200].contains(v)), "{mode:?}");
            }
        }
        // Halfway between a voxel of 3 and three of 7 along x, 7 has the weight.
        let data = VoxelData::U8(vec![3, 7, 7, 7]);
        let image = Image {
            data: &data,
            shape: [4, 1, 1],
            affine: &IDENTITY,
        };
        let (out, shape, _) =
            resample_spacing(image, [0.4, 1.0, 1.0], Interpolation::Linear, true).unwrap();
        assert_eq!(shape, [10, 1, 1]);
        assert_eq!(out, VoxelData::U8(vec![3, 3, 7, 7, 7, 7, 7, 7, 7, 7]));
    }

    #[test]
    fn both_linear_paths_agree() {
        let shape = [9, 8, 7];
        let values: Vec<f64> = (0..504).map(|i| ((i * 7919) % 257) as f64).collect();
        let out_shape = [4, 8, 5];
        let taps: AxisTaps = std::array::from_fn(|axis| {
            (out_shape[axis] != shape[axis]).then(|| {
                let step = shape[axis] as f64 / out_shape[axis] as f64;
                (0..out_shape[axis])
                    .map(|o| self::taps(o as f64 * step, shape[axis], 1).unwrap())
                    .collect()
            })
        });
        let direct = linear_direct(&values, shape, out_shape, &taps);
        let separable = interpolate::<f64, f64>(&values, shape, out_shape, &taps, 1);
        assert_eq!(direct.len(), separable.len());
        for (a, b) in direct.iter().zip(&separable) {
            assert!((a - b).abs() < 1e-9);
        }
        // And the public entry point takes the single pass when it shrinks the image.
        let data = VoxelData::F64(values);
        let image = Image {
            data: &data,
            shape,
            affine: &IDENTITY,
        };
        let (out, shape, _) =
            resample_spacing(image, [2.25, 1.0, 1.4], Interpolation::Linear, false).unwrap();
        assert_eq!((shape, out), (out_shape, VoxelData::F64(direct)));
    }

    #[test]
    fn several_volumes_are_resampled_one_by_one() {
        let data = VoxelData::I16([vec![1i16; 8], vec![5i16; 8]].concat());
        let image = Image {
            data: &data,
            shape: [2, 2, 2],
            affine: &IDENTITY,
        };
        let (out, shape, _) =
            resample_spacing(image, [0.5; 3], Interpolation::Linear, false).unwrap();
        assert_eq!(shape, [4, 4, 4]);
        assert_eq!(
            out,
            VoxelData::I16([vec![1i16; 64], vec![5i16; 64]].concat())
        );
    }
}
