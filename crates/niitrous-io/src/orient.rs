//! Voxel axis orientation.
//!
//! Ports `orientations.py`: determining which way an affine's voxel axes run, naming
//! them with axis codes such as `RAS`, and flipping/permuting axes to reorient arrays.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::affine::{self, Affine, IDENTITY, Mat3};
use crate::dtype::VoxelData;
use crate::error::{Error, Result};

/// The orientation the DICOM converter stores voxels in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Orientation {
    /// Reorient data and affine so voxels are stored left-anterior-superior (dicom2nifti's
    /// `reorient=True`).
    #[serde(rename = "LAS")]
    Las,
    /// Right-anterior-superior ("RAS+"): voxel axes run toward the patient's right,
    /// front, and head. The default, and what most neuroimaging tools assume.
    #[serde(rename = "RAS")]
    Ras,
    /// Keep the slice order and axes as acquired (dicom2nifti's `reorient=False`).
    #[serde(rename = "native")]
    Native,
}

/// Direction of a single voxel axis: the world (or output) axis it aligns with, and
/// whether it runs backward along it. One row of nibabel's orientation array.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AxisOrnt {
    pub axis: usize,
    pub flip: bool,
}

/// The orientation of the three spatial axes (`orientations.py`'s `ornt` arrays).
pub type Ornt = [AxisOrnt; 3];

/// Axes as they are: first to first, none flipped. RAS, for a world that is RAS+.
pub const CANONICAL: Ornt = [
    AxisOrnt {
        axis: 0,
        flip: false,
    },
    AxisOrnt {
        axis: 1,
        flip: false,
    },
    AxisOrnt {
        axis: 2,
        flip: false,
    },
];

/// The letters for the two ends of each world axis, negative end first.
const LABELS: [(char, char); 3] = [('L', 'R'), ('P', 'A'), ('I', 'S')];

fn checked(ornt: &Ornt) -> Result<()> {
    let mut seen = [false; 3];
    for entry in ornt {
        if entry.axis > 2 || std::mem::replace(&mut seen[entry.axis], true) {
            return Err(Error::unsupported(format!(
                "{ornt:?} is not an orientation: each of the axes 0, 1, 2 must appear once"
            )));
        }
    }
    Ok(())
}

/// The orientation of an affine's voxel axes (`io_orientation`): for each, the world
/// axis it is closest to and its direction along it. Each world axis is given to one
/// voxel axis only.
pub fn io_orientation(affine: &Affine) -> Result<Ornt> {
    let unusable = || Error::unsupported("cannot determine image axes from the affine");
    let (rzs, _) = affine::to_matvec(affine);
    let zooms = affine::voxel_sizes(affine);
    let rs: Mat3 = std::array::from_fn(|r| {
        std::array::from_fn(|c| rzs[r][c] / if zooms[c] == 0.0 { 1.0 } else { zooms[c] })
    });
    // The rotation nearest the direction cosines, which is `P Qs` of their SVD.
    let mut rotation = affine::nearest_rotation(&rs).ok_or_else(unusable)?;
    let mut ornt = CANONICAL;
    for (voxel_axis, entry) in ornt.iter_mut().enumerate() {
        let column: [f64; 3] = std::array::from_fn(|r| rotation[r][voxel_axis]);
        let world_axis = (1..3).fold(0, |best, r| {
            if column[r].abs() > column[best].abs() {
                r
            } else {
                best
            }
        });
        if column[world_axis] == 0.0 || !column[world_axis].is_finite() {
            return Err(unusable());
        }
        *entry = AxisOrnt {
            axis: world_axis,
            flip: column[world_axis] < 0.0,
        };
        // Taken: no other voxel axis may claim it.
        rotation[world_axis] = [0.0; 3];
    }
    Ok(ornt)
}

/// The orientation that takes an array from `start` to `end` (`ornt_transform`).
pub fn ornt_transform(start: &Ornt, end: &Ornt) -> Result<Ornt> {
    checked(start)?;
    checked(end)?;
    let mut result = CANONICAL;
    for (end_axis, target) in end.iter().enumerate() {
        let from = start
            .iter()
            .position(|s| s.axis == target.axis)
            .expect("both are permutations");
        result[from] = AxisOrnt {
            axis: end_axis,
            flip: start[from].flip != target.flip,
        };
    }
    Ok(result)
}

/// Moves one typed buffer; see [`apply_orientation`].
fn permute<T: Copy + Send + Sync>(data: &[T], shape: [usize; 3], ornt: &Ornt) -> Vec<T> {
    // New axis `k` is old axis `source[k]`, backwards if `flip[k]`.
    let mut source = [0; 3];
    let mut flip = [false; 3];
    for (old, entry) in ornt.iter().enumerate() {
        source[entry.axis] = old;
        flip[entry.axis] = entry.flip;
    }
    let strides = [1, shape[0], shape[0] * shape[1]];
    let new_shape = source.map(|axis| shape[axis]);
    let volume_len = shape[0] * shape[1] * shape[2];
    let row_len = new_shape[0];
    if volume_len == 0 {
        return data.to_vec();
    }
    // Offset in the old volume of new index `i` along new axis `k`.
    let offset = |k: usize, i: usize| {
        let old_index = if flip[k] { new_shape[k] - 1 - i } else { i };
        old_index * strides[source[k]]
    };
    let step = strides[source[0]];
    let mut out = data.to_vec();
    out.par_chunks_mut(row_len)
        .enumerate()
        .for_each(|(row, chunk)| {
            let volume = row / (new_shape[1] * new_shape[2]);
            let in_volume = row % (new_shape[1] * new_shape[2]);
            let (i1, i2) = (in_volume % new_shape[1], in_volume / new_shape[1]);
            let start = volume * volume_len + offset(1, i1) + offset(2, i2) + offset(0, 0);
            for (i0, value) in chunk.iter_mut().enumerate() {
                *value = if flip[0] {
                    data[start - i0 * step]
                } else {
                    data[start + i0 * step]
                };
            }
        });
    out
}

/// Flips and reorders the first three axes of an array as `ornt` says
/// (`apply_orientation`): axis `i` becomes axis `ornt[i].axis`, reversed if flipped.
/// Later axes stay as they are. Returns the array and its new shape.
pub fn apply_orientation(
    data: &VoxelData,
    shape: &[usize],
    ornt: &Ornt,
) -> Result<(VoxelData, Vec<usize>)> {
    checked(ornt)?;
    if shape.len() < 3 {
        return Err(Error::unsupported(format!(
            "an array of shape {shape:?} has no three axes to reorient"
        )));
    }
    if data.len() != shape.iter().product::<usize>() {
        return Err(Error::unsupported(format!(
            "{} voxels do not fill shape {shape:?}",
            data.len()
        )));
    }
    let spatial = [shape[0], shape[1], shape[2]];
    let mut new_shape = shape.to_vec();
    for (old, entry) in ornt.iter().enumerate() {
        new_shape[entry.axis] = spatial[old];
    }
    let data = if *ornt == CANONICAL {
        data.clone()
    } else {
        crate::map_voxel_type!(data, v => permute(v, spatial, ornt))
    };
    Ok((data, new_shape))
}

/// The affine from voxels of a reoriented array back to voxels of the original
/// (`inv_ornt_aff`). `shape` is the original's. An image reoriented with `ornt` has the
/// affine `affine * inv_ornt_aff(ornt, shape)`.
pub fn inv_ornt_aff(ornt: &Ornt, shape: &[usize]) -> Affine {
    let mut out = [[0.0; 4]; 4];
    out[3][3] = 1.0;
    for (old, entry) in ornt.iter().enumerate() {
        out[old][entry.axis] = if entry.flip { -1.0 } else { 1.0 };
        if entry.flip {
            out[old][3] = shape.get(old).copied().unwrap_or(1) as f64 - 1.0;
        }
    }
    out
}

/// Letters for an orientation (`ornt2axcodes`): `RAS` for [`CANONICAL`]. Each says
/// which way the voxel axis points.
pub fn ornt_to_axcodes(ornt: &Ornt) -> String {
    ornt.iter()
        .map(|entry| {
            let (negative, positive) = LABELS[entry.axis.min(2)];
            if entry.flip { negative } else { positive }
        })
        .collect()
}

/// The orientation that letters such as `LPS` name (`axcodes2ornt`). Case is ignored.
pub fn axcodes_to_ornt(codes: &str) -> Result<Ornt> {
    let invalid = || {
        Error::unsupported(format!(
            "'{codes}' is not an orientation: use three letters, one each of L or R, P or \
             A, and I or S, such as RAS"
        ))
    };
    let letters: Vec<char> = codes.chars().map(|c| c.to_ascii_uppercase()).collect();
    if letters.len() != 3 {
        return Err(invalid());
    }
    let mut ornt = CANONICAL;
    for (entry, letter) in ornt.iter_mut().zip(letters) {
        let axis = LABELS
            .iter()
            .position(|&(negative, positive)| letter == negative || letter == positive)
            .ok_or_else(invalid)?;
        *entry = AxisOrnt {
            axis,
            flip: letter == LABELS[axis].0,
        };
    }
    checked(&ornt).map_err(|_| invalid())?;
    Ok(ornt)
}

/// Letters for the voxel axes of an affine (`aff2axcodes`).
pub fn axcodes(affine: &Affine) -> Result<String> {
    Ok(ornt_to_axcodes(&io_orientation(affine)?))
}

/// A reoriented array's affine: [`inv_ornt_aff`] applied to the original's.
pub fn reoriented_affine(affine: &Affine, ornt: &Ornt, shape: &[usize]) -> Affine {
    affine::multiply(affine, &inv_ornt_aff(ornt, shape))
}

/// Whether `affine` has no rotation or shear: only its diagonal and translation are
/// set.
pub fn is_diagonal(affine: &Affine) -> bool {
    (0..3).all(|r| (0..3).all(|c| r == c || affine[r][c] == IDENTITY[r][c]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ornt(spec: [(usize, bool); 3]) -> Ornt {
        spec.map(|(axis, flip)| AxisOrnt { axis, flip })
    }

    #[test]
    fn orientation_of_affines() {
        assert_eq!(io_orientation(&IDENTITY).unwrap(), CANONICAL);
        assert_eq!(axcodes(&IDENTITY).unwrap(), "RAS");
        // Voxel axes along world (z, x, -y).
        let affine: Affine = [
            [0.0, 2.0, 0.0, 10.0],
            [0.0, 0.0, -3.0, 20.0],
            [4.0, 0.0, 0.0, 30.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let found = io_orientation(&affine).unwrap();
        assert_eq!(found, ornt([(2, false), (0, false), (1, true)]));
        assert_eq!(ornt_to_axcodes(&found), "SRP");
        // A small rotation does not change the nearest axes.
        let (s, c) = (0.2f64.sin(), 0.2f64.cos());
        let tilted: Affine = [
            [-c, -s, 0.0, 0.0],
            [-s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        assert_eq!(axcodes(&tilted).unwrap(), "LAS");
        assert!(io_orientation(&[[0.0; 4]; 4]).is_err());
    }

    #[test]
    fn codes_and_transforms() {
        assert_eq!(axcodes_to_ornt("RAS").unwrap(), CANONICAL);
        let lps = axcodes_to_ornt("lps").unwrap();
        assert_eq!(lps, ornt([(0, true), (1, true), (2, false)]));
        for codes in ["RAS", "LPS", "SRP", "AIL", "PLI"] {
            assert_eq!(ornt_to_axcodes(&axcodes_to_ornt(codes).unwrap()), codes);
        }
        for bad in ["RA", "RAX", "RLS", "RASS"] {
            assert!(axcodes_to_ornt(bad).is_err(), "{bad}");
        }
        // nibabel's doctest: from RAS to LPS flips the first two axes.
        assert_eq!(ornt_transform(&CANONICAL, &lps).unwrap(), lps);
        let start = axcodes_to_ornt("SRP").unwrap();
        let to_ras = ornt_transform(&start, &CANONICAL).unwrap();
        assert_eq!(to_ras, ornt([(2, false), (0, false), (1, true)]));
        assert!(ornt_transform(&ornt([(0, false), (0, false), (1, false)]), &CANONICAL).is_err());
    }

    /// World position of voxel (i, j, k).
    fn world(affine: &Affine, v: [usize; 3]) -> [u64; 3] {
        std::array::from_fn(|r| {
            (affine[r][3] + (0..3).map(|c| affine[r][c] * v[c] as f64).sum::<f64>()).to_bits()
        })
    }

    #[test]
    fn every_voxel_keeps_its_world_position() {
        let affine: Affine = [
            [0.0, 2.0, 0.0, 10.0],
            [0.0, 0.0, -3.0, 20.0],
            [4.0, 0.0, 0.0, 30.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let shape = [2usize, 3, 4, 2];
        let values: Vec<i32> = (0..48).collect();
        for target in ["RAS", "LPS", "ASL", "IRP"] {
            let transform = ornt_transform(
                &io_orientation(&affine).unwrap(),
                &axcodes_to_ornt(target).unwrap(),
            )
            .unwrap();
            let (out, new_shape) =
                apply_orientation(&VoxelData::I32(values.clone()), &shape, &transform).unwrap();
            let new_affine = reoriented_affine(&affine, &transform, &shape);
            assert_eq!(axcodes(&new_affine).unwrap(), target);
            assert_eq!(new_shape[3], 2);
            let VoxelData::I32(out) = out else { panic!() };
            let mut seen = std::collections::HashMap::new();
            let index = |s: &[usize], v: [usize; 3], t: usize| {
                v[0] + s[0] * (v[1] + s[1] * (v[2] + s[2] * t))
            };
            for t in 0..2 {
                for k in 0..shape[2] {
                    for j in 0..shape[1] {
                        for i in 0..shape[0] {
                            let v = [i, j, k];
                            seen.insert((world(&affine, v), t), values[index(&shape, v, t)]);
                        }
                    }
                }
                for k in 0..new_shape[2] {
                    for j in 0..new_shape[1] {
                        for i in 0..new_shape[0] {
                            let v = [i, j, k];
                            let value = out[index(&new_shape, v, t)];
                            assert_eq!(seen.get(&(world(&new_affine, v), t)), Some(&value));
                        }
                    }
                }
            }
        }
        assert!(apply_orientation(&VoxelData::U8(vec![0; 6]), &[2, 3], &CANONICAL).is_err());
    }
}
