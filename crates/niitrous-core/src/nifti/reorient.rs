//! Reorienting data and affine to LAS or RAS. Ports `image_reorientation.py` and the
//! axis detection in `image_volume.py`.
//!
//! The original writes the file, reloads it and rewrites it; here the reorientation is
//! applied in memory before the single write.

use rayon::prelude::*;

use crate::config::Orientation;
use crate::dicom::sort::Affine;
use crate::error::{Error, Result};
use crate::result::VoxelData;

/// The inverse of the upper-left 3x3 of an affine.
fn invert_3x3(a: &Affine) -> Option<[[f64; 3]; 3]> {
    let m = |r: usize, c: usize| a[r][c];
    let cofactor =
        |r0: usize, r1: usize, c0: usize, c1: usize| m(r0, c0) * m(r1, c1) - m(r0, c1) * m(r1, c0);
    let det = m(0, 0) * cofactor(1, 2, 1, 2) - m(0, 1) * cofactor(1, 2, 0, 2)
        + m(0, 2) * cofactor(1, 2, 0, 1);
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    let mut inverse = [[0.0; 3]; 3];
    for (r, row) in inverse.iter_mut().enumerate() {
        for (c, value) in row.iter_mut().enumerate() {
            // Entry (r, c) of the inverse is the (c, r) cofactor over the determinant.
            let rows = [(c + 1) % 3, (c + 2) % 3];
            let cols = [(r + 1) % 3, (r + 2) % 3];
            *value = cofactor(rows[0], rows[1], cols[0], cols[1]) / det;
        }
    }
    Some(inverse)
}

fn argmax(values: [f64; 3]) -> usize {
    // First maximum wins, as with numpy.argmax.
    (1..3).fold(0, |best, i| if values[i] > values[best] { i } else { best })
}

/// `__calc_most_likely_direction__`: for each world axis, the voxel axis it mostly runs
/// along, resolving clashes in favour of the stronger alignment.
fn voxel_axes(inverse: &[[f64; 3]; 3]) -> [usize; 3] {
    // Column `w` of the inverse is world axis `w` expressed in voxel coordinates.
    let mut dots: [[f64; 3]; 3] =
        std::array::from_fn(|w| std::array::from_fn(|v| inverse[v][w].abs()));
    let mut axis: [usize; 3] = std::array::from_fn(|w| argmax(dots[w]));
    let strength = |dots: &[[f64; 3]; 3], axis: &[usize; 3], w: usize| dots[w][axis[w]];
    for _ in 0..10 {
        if axis[0] != axis[1] && axis[0] != axis[2] && axis[1] != axis[2] {
            break;
        }
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            if axis[a] == axis[b] {
                let loser = if strength(&dots, &axis, a) >= strength(&dots, &axis, b) {
                    b
                } else {
                    a
                };
                dots[loser][axis[loser]] = 0.0;
                axis[loser] = argmax(dots[loser]);
            }
        }
    }
    axis
}

/// How to get from the stored voxel layout to the target orientation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Plan {
    /// New axis `k` is old axis `source[k]`.
    source: [usize; 3],
    /// Whether new axis `k` runs backwards along the old one.
    flip: [bool; 3],
}

fn plan(affine: &Affine, target: Orientation) -> Result<Plan> {
    let unusable = || Error::Unsupported {
        code: "UNSUPPORTED_DATA",
        message: "cannot determine the image axes from the affine".into(),
    };
    let inverse = invert_3x3(affine).ok_or_else(unusable)?;
    let source = voxel_axes(&inverse);
    if source[0] == source[1] || source[0] == source[2] || source[1] == source[2] {
        return Err(unusable());
    }
    // Whether each world axis decreases as its voxel axis increases.
    let inverted: [bool; 3] = std::array::from_fn(|w| inverse[source[w]][w] < 0.0);
    // LAS: first axis towards the patient's left (world -x), then anterior, superior.
    let flip_x = match target {
        Orientation::Ras => inverted[0],
        Orientation::Las | Orientation::Native => !inverted[0],
    };
    Ok(Plan {
        source,
        flip: [flip_x, inverted[1], inverted[2]],
    })
}

fn permute<T: Copy + Send + Sync>(data: &[T], shape: [usize; 3], plan: Plan) -> Vec<T> {
    let strides = [1, shape[0], shape[0] * shape[1]];
    let new_shape = plan.source.map(|axis| shape[axis]);
    let volume_len = shape[0] * shape[1] * shape[2];
    let row_len = new_shape[0];
    if volume_len == 0 {
        return data.to_vec();
    }
    // Offset in the old volume of new index `i` along new axis `k`.
    let offset = |k: usize, i: usize| {
        let old_index = if plan.flip[k] {
            new_shape[k] - 1 - i
        } else {
            i
        };
        old_index * strides[plan.source[k]]
    };
    let step = strides[plan.source[0]];
    let mut out = data.to_vec();
    out.par_chunks_mut(row_len)
        .enumerate()
        .for_each(|(row, chunk)| {
            let time_point = row / (new_shape[1] * new_shape[2]);
            let in_volume = row % (new_shape[1] * new_shape[2]);
            let (i1, i2) = (in_volume % new_shape[1], in_volume / new_shape[1]);
            let base = time_point * volume_len + offset(1, i1) + offset(2, i2);
            let start = base + offset(0, 0);
            for (i0, value) in chunk.iter_mut().enumerate() {
                *value = if plan.flip[0] {
                    data[start - i0 * step]
                } else {
                    data[start + i0 * step]
                };
            }
        });
    out
}

/// Reorders axes and flips them so the volume is stored in `target` orientation, and
/// updates the affine to match. `Native` returns the input unchanged.
pub fn reorient(
    data: VoxelData,
    shape: &[usize],
    affine: Affine,
    target: Orientation,
) -> Result<(VoxelData, Vec<usize>, Affine)> {
    if target == Orientation::Native || shape.len() < 3 {
        return Ok((data, shape.to_vec(), affine));
    }
    let plan = plan(&affine, target)?;
    let spatial = [shape[0], shape[1], shape[2]];

    let mut new_affine = [[0.0; 4]; 4];
    new_affine[3][3] = 1.0;
    // The voxel of the old volume that becomes the new origin.
    let mut corner = [0.0; 3];
    for k in 0..3 {
        let sign = if plan.flip[k] { -1.0 } else { 1.0 };
        for row in 0..3 {
            new_affine[row][k] = sign * affine[row][plan.source[k]];
        }
        if plan.flip[k] {
            corner[plan.source[k]] = (spatial[plan.source[k]] - 1) as f64;
        }
    }
    for row in 0..3 {
        new_affine[row][3] = affine[row][3]
            + affine[row][0] * corner[0]
            + affine[row][1] * corner[1]
            + affine[row][2] * corner[2];
    }

    let mut new_shape = shape.to_vec();
    for k in 0..3 {
        new_shape[k] = spatial[plan.source[k]];
    }
    let unchanged = plan.source == [0, 1, 2] && plan.flip == [false; 3];
    let data = if unchanged {
        data
    } else {
        crate::map_voxel_type!(&data, v => permute(v, spatial, plan))
    };
    Ok((data, new_shape, new_affine))
}

/// `common.is_orthogonal_nifti`: whether the third axis is perpendicular to the first
/// two, within tolerance.
pub fn is_orthogonal(affine: &Affine) -> bool {
    use crate::dicom::sort::{allclose, cross, norm, scale};
    let column = |c: usize| {
        let v = [affine[0][c], affine[1][c], affine[2][c]];
        scale(v, 1.0 / norm(v))
    };
    let perpendicular = cross(column(0), column(1));
    let perpendicular = scale(perpendicular, 1.0 / norm(perpendicular));
    let z = column(2);
    allclose(&z, &perpendicular, 0.05, 0.05)
        || allclose(&z, &scale(perpendicular, -1.0), 0.05, 0.05)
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

    /// World position of voxel (i, j, k).
    fn world(affine: &Affine, v: [usize; 3]) -> [f64; 3] {
        std::array::from_fn(|r| {
            affine[r][3] + (0..3).map(|c| affine[r][c] * v[c] as f64).sum::<f64>()
        })
    }

    #[test]
    fn ras_input_to_las_flips_x_only() {
        // 2x3x1 volume, values = Fortran index.
        let data = VoxelData::I16((0..6).collect());
        let (out, shape, affine) = reorient(data, &[2, 3, 1], IDENTITY, Orientation::Las).unwrap();
        assert_eq!(shape, [2, 3, 1]);
        assert_eq!(out, VoxelData::I16(vec![1, 0, 3, 2, 5, 4]));
        assert_eq!(affine[0], [-1.0, 0.0, 0.0, 1.0]);
        // New voxel (0,0,0) is old voxel (1,0,0).
        assert_eq!(world(&affine, [0, 0, 0]), world(&IDENTITY, [1, 0, 0]));
    }

    #[test]
    fn ras_input_stays_put_for_ras_and_native() {
        for target in [Orientation::Ras, Orientation::Native] {
            let data = VoxelData::U8((0..6).collect());
            let (out, shape, affine) =
                reorient(data.clone(), &[2, 3, 1], IDENTITY, target).unwrap();
            assert_eq!((out, shape, affine), (data, vec![2, 3, 1], IDENTITY));
        }
    }

    #[test]
    fn axes_are_permuted_and_every_voxel_keeps_its_world_position() {
        // Voxel axes (i, j, k) run along world (z, x, -y), with spacing and an offset.
        let affine: Affine = [
            [0.0, 2.0, 0.0, 10.0],
            [0.0, 0.0, -3.0, 20.0],
            [4.0, 0.0, 0.0, 30.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let shape = [2usize, 3, 4];
        let values: Vec<i32> = (0..24).collect();
        let (out, new_shape, new_affine) = reorient(
            VoxelData::I32(values.clone()),
            &shape,
            affine,
            Orientation::Ras,
        )
        .unwrap();
        assert_eq!(new_shape, [3, 4, 2]);
        // The result is RAS: positive diagonal, zeros elsewhere.
        for r in 0..3 {
            for c in 0..3 {
                assert_eq!(new_affine[r][c] > 0.0, r == c, "{new_affine:?}");
            }
        }
        let VoxelData::I32(out) = out else { panic!() };
        let mut seen = std::collections::HashMap::new();
        for k in 0..shape[2] {
            for j in 0..shape[1] {
                for i in 0..shape[0] {
                    let position = world(&affine, [i, j, k]).map(|x| x.to_bits());
                    seen.insert(position, values[i + shape[0] * (j + shape[1] * k)]);
                }
            }
        }
        for k in 0..new_shape[2] {
            for j in 0..new_shape[1] {
                for i in 0..new_shape[0] {
                    let position = world(&new_affine, [i, j, k]).map(|x| x.to_bits());
                    let value = out[i + new_shape[0] * (j + new_shape[1] * k)];
                    assert_eq!(seen.get(&position), Some(&value));
                }
            }
        }
    }

    #[test]
    fn time_points_are_reoriented_independently() {
        let data = VoxelData::U8(vec![0, 1, 2, 3, 10, 11, 12, 13]);
        let (out, shape, _) = reorient(data, &[2, 2, 1, 2], IDENTITY, Orientation::Las).unwrap();
        assert_eq!(shape, [2, 2, 1, 2]);
        assert_eq!(out, VoxelData::U8(vec![1, 0, 3, 2, 11, 10, 13, 12]));
    }

    #[test]
    fn orthogonality() {
        assert!(is_orthogonal(&IDENTITY));
        let mut sheared = IDENTITY;
        sheared[1][2] = 0.4;
        assert!(!is_orthogonal(&sheared));
    }
}
