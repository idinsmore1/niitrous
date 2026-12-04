//! Ordering slices, grouping stacks and building the affine.
//!
//! Ports `common.sort_dicoms`, `common.create_affine`, `common.multiframe_create_affine`,
//! `convert_generic.get_grouped_dicoms` and the per-frame geometry lookups
//! (`_multiframe_get_image_orientations`, `_multiframe_get_image_position`).

use dicom_dictionary_std::tags;
use dicom_object::InMemDicomObject;

use super::read::{Header, Instance, first_item, floats, items};
use crate::error::{Error, Result};

pub type Affine = [[f64; 4]; 4];

/// `numpy.allclose(a, b, rtol, atol)`: every `|a - b| <= atol + rtol * |b|`. NaN never
/// compares close, as in numpy.
pub fn allclose(a: &[f64], b: &[f64], rtol: f64, atol: f64) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| (a - b).abs() <= atol + rtol * b.abs())
}

pub fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

pub fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn missing(what: &str) -> Error {
    Error::Unsupported {
        code: "UNSUPPORTED_DATA",
        message: format!("missing or invalid {what}"),
    }
}

pub fn position(header: &Header) -> Result<[f64; 3]> {
    header
        .position
        .ok_or_else(|| missing("ImagePositionPatient"))
}

/// The row and column direction cosines.
pub fn orientation(header: &Header) -> Result<([f64; 3], [f64; 3])> {
    let o = header
        .orientation
        .ok_or_else(|| missing("ImageOrientationPatient"))?;
    Ok(([o[0], o[1], o[2]], [o[3], o[4], o[5]]))
}

/// Moves `instances` into the order given by `order`, a permutation of their indices.
fn take_in_order(instances: Vec<Instance>, order: &[usize]) -> Vec<Instance> {
    let mut slots: Vec<Option<Instance>> = instances.into_iter().map(Some).collect();
    order.iter().filter_map(|&i| slots[i].take()).collect()
}

/// The order `common.sort_dicoms` gives: along whichever patient axis the slices span
/// most. Stable, like Python's `sorted`, so ties keep their input order.
pub fn position_order(instances: &[Instance]) -> Result<Vec<usize>> {
    let positions = instances
        .iter()
        .map(|i| position(&i.header))
        .collect::<Result<Vec<_>>>()?;
    let spread = |axis: usize| {
        let values = positions.iter().map(|p| p[axis]);
        let (min, max) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
        (max - min).abs()
    };
    let (dx, dy, dz) = (spread(0), spread(1), spread(2));
    let axis = if dx >= dy && dx >= dz {
        0
    } else if dy >= dx && dy >= dz {
        1
    } else {
        2
    };
    let mut order: Vec<usize> = (0..instances.len()).collect();
    order.sort_by(|&a, &b| {
        positions[a][axis]
            .partial_cmp(&positions[b][axis])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(order)
}

/// `common.sort_dicoms`.
pub fn sort_by_position(instances: Vec<Instance>) -> Result<Vec<Instance>> {
    let order = position_order(&instances)?;
    Ok(take_in_order(instances, &order))
}

/// `convert_generic.get_grouped_dicoms`, as indices: orders by instance number, then
/// starts a new stack whenever the direction of travel between consecutive slices
/// changes.
pub fn stack_indices(instances: &[Instance]) -> Result<Vec<Vec<usize>>> {
    let mut order: Vec<usize> = (0..instances.len()).collect();
    order.sort_by_key(|&i| instances[i].header.instance_number);
    let mut stacks: Vec<Vec<usize>> = vec![Vec::new()];
    let mut previous_position: Option<[f64; 3]> = None;
    let mut previous_direction: Option<[f64; 3]> = None;
    for index in order {
        let current = position(&instances[index].header)?;
        let direction = previous_position.map(|previous| {
            let step = sub(current, previous);
            scale(step, 1.0 / norm(step))
        });
        match (direction, previous_direction) {
            (Some(now), Some(before)) if !allclose(&now, &before, 0.05, 0.05) => {
                previous_direction = None;
                stacks.push(Vec::new());
            }
            _ => previous_direction = direction,
        }
        previous_position = Some(current);
        stacks
            .last_mut()
            .expect("stacks is never empty")
            .push(index);
    }
    Ok(stacks)
}

/// `convert_generic.get_grouped_dicoms`.
pub fn group_stacks(instances: Vec<Instance>) -> Result<Vec<Vec<Instance>>> {
    let stacks = stack_indices(&instances)?;
    let mut slots: Vec<Option<Instance>> = instances.into_iter().map(Some).collect();
    Ok(stacks
        .into_iter()
        .map(|stack| stack.into_iter().filter_map(|i| slots[i].take()).collect())
        .collect())
}

fn assemble(
    (row_dir, col_dir): ([f64; 3], [f64; 3]),
    (delta_r, delta_c): (f64, f64),
    step: [f64; 3],
    origin: [f64; 3],
) -> Result<(Affine, f64)> {
    let increment = norm(step);
    if increment == 0.0 {
        return Err(Error::Unsupported {
            code: "NOT_A_VOLUME",
            message: "all slices are at the same position".into(),
        });
    }
    // DICOM patient coordinates are LPS; NIfTI world coordinates are RAS, hence the
    // sign changes on the first two rows.
    let affine = [
        [
            -row_dir[0] * delta_c,
            -col_dir[0] * delta_r,
            -step[0],
            -origin[0],
        ],
        [
            -row_dir[1] * delta_c,
            -col_dir[1] * delta_r,
            -step[1],
            -origin[1],
        ],
        [
            row_dir[2] * delta_c,
            col_dir[2] * delta_r,
            step[2],
            origin[2],
        ],
        [0.0, 0.0, 0.0, 1.0],
    ];
    Ok((affine, increment))
}

/// `common.create_affine` for position-sorted slices. Also returns the slice increment.
pub fn create_affine(sorted: &[Instance]) -> Result<(Affine, f64)> {
    let first = &sorted.first().ok_or_else(|| missing("slices"))?.header;
    let last = &sorted[sorted.len() - 1].header;
    let directions = orientation(first)?;
    let spacing = first.pixel_spacing.ok_or_else(|| missing("PixelSpacing"))?;
    let origin = position(first)?;
    let step = if sorted.len() == 1 {
        let thickness = first.slice_thickness.unwrap_or(1.0);
        scale(cross(directions.0, directions.1), -thickness)
    } else {
        scale(
            sub(origin, position(last)?),
            1.0 / (1.0 - sorted.len() as f64),
        )
    };
    assemble(directions, (spacing[0], spacing[1]), step, origin)
}

/// The per-frame functional groups of an enhanced object.
pub fn frames(obj: &InMemDicomObject) -> &[InMemDicomObject] {
    items(obj, tags::PER_FRAME_FUNCTIONAL_GROUPS_SEQUENCE)
}

fn resolve_frame(obj: &InMemDicomObject, frame: isize) -> Result<&InMemDicomObject> {
    let all = frames(obj);
    let index = if frame < 0 {
        all.len() as isize + frame
    } else {
        frame
    };
    usize::try_from(index)
        .ok()
        .and_then(|i| all.get(i))
        .ok_or_else(|| missing("PerFrameFunctionalGroupsSequence"))
}

fn orientation_of(group: &InMemDicomObject) -> Option<([f64; 3], [f64; 3])> {
    let o = floats(group, tags::IMAGE_ORIENTATION_PATIENT)?;
    (o.len() >= 6).then(|| ([o[0], o[1], o[2]], [o[3], o[4], o[5]]))
}

/// `_multiframe_get_image_orientations`. Negative `frame` counts from the end.
pub fn frame_orientation(obj: &InMemDicomObject, frame: isize) -> Result<([f64; 3], [f64; 3])> {
    let group = resolve_frame(obj, frame)?;
    let shared = first_item(obj, tags::SHARED_FUNCTIONAL_GROUPS_SEQUENCE);
    let plane = |g: &InMemDicomObject| {
        first_item(g, tags::PLANE_ORIENTATION_SEQUENCE).and_then(orientation_of)
    };
    plane(group)
        .or_else(|| shared.and_then(plane))
        .or_else(|| orientation_of(group))
        .or_else(|| shared.and_then(orientation_of))
        .ok_or_else(|| missing("PlaneOrientationSequence/ImageOrientationPatient"))
}

/// `_multiframe_get_image_position`. Negative `frame` counts from the end.
pub fn frame_position(obj: &InMemDicomObject, frame: isize) -> Result<[f64; 3]> {
    let group = resolve_frame(obj, frame)?;
    let of = |g: &InMemDicomObject| {
        let p = floats(g, tags::IMAGE_POSITION_PATIENT)?;
        (p.len() >= 3).then(|| [p[0], p[1], p[2]])
    };
    first_item(group, tags::PLANE_POSITION_SEQUENCE)
        .and_then(of)
        .or_else(|| of(group))
        .ok_or_else(|| missing("PlanePositionSequence/ImagePositionPatient"))
}

/// `common.multiframe_create_affine`. `slices_per_block` is the size of the volume
/// along its third axis.
pub fn multiframe_create_affine(
    obj: &InMemDicomObject,
    slices_per_block: usize,
) -> Result<(Affine, f64)> {
    let all = frames(obj);
    let directions = frame_orientation(obj, 0)?;
    let spacing_of = |g: &InMemDicomObject| {
        let s = floats(g, tags::PIXEL_SPACING)?;
        (s.len() >= 2).then(|| (s[0], s[1]))
    };
    fn measures(group: &InMemDicomObject) -> Option<&InMemDicomObject> {
        first_item(group, tags::PIXEL_MEASURES_SEQUENCE)
    }
    let first = all
        .first()
        .ok_or_else(|| missing("PerFrameFunctionalGroupsSequence"))?;
    let shared = first_item(obj, tags::SHARED_FUNCTIONAL_GROUPS_SEQUENCE);
    let spacing = measures(first)
        .and_then(spacing_of)
        .or_else(|| shared.and_then(measures).and_then(spacing_of))
        .or_else(|| spacing_of(obj))
        .ok_or_else(|| missing("PixelMeasuresSequence"))?;

    let origin = frame_position(obj, 0)?;
    let step = if all.len() == 1 {
        let thickness = measures(first)
            .and_then(|m| floats(m, tags::SLICE_THICKNESS))
            .and_then(|t| t.first().copied())
            .unwrap_or(1.0);
        scale(cross(directions.0, directions.1), -thickness)
    } else {
        scale(
            sub(origin, frame_position(obj, -1)?),
            1.0 / (1.0 - slices_per_block as f64),
        )
    };
    assemble(directions, spacing, step, origin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allclose_matches_numpy() {
        assert!(allclose(&[1.0, 2.0], &[1.04, 2.1], 0.05, 0.05));
        assert!(!allclose(&[1.0, 2.0], &[1.2, 2.0], 0.05, 0.05));
        assert!(!allclose(&[f64::NAN], &[f64::NAN], 0.05, 0.05));
        assert!(!allclose(&[1.0], &[1.0, 1.0], 0.05, 0.05));
    }

    #[test]
    fn vector_helpers() {
        assert_eq!(cross([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), [0.0, 0.0, 1.0]);
        assert_eq!(norm([3.0, 4.0, 0.0]), 5.0);
        assert_eq!(sub([1.0, 2.0, 3.0], [1.0, 1.0, 1.0]), [0.0, 1.0, 2.0]);
    }

    #[test]
    fn axial_affine_is_ras() {
        let identity = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let (affine, increment) =
            assemble(identity, (0.5, 0.25), [0.0, 0.0, 2.0], [10.0, 20.0, 30.0]).unwrap();
        assert_eq!(increment, 2.0);
        assert_eq!(affine[0], [-0.25, -0.0, -0.0, -10.0]);
        assert_eq!(affine[1], [-0.0, -0.5, -0.0, -20.0]);
        assert_eq!(affine[2], [0.0, 0.0, 2.0, 30.0]);
    }

    #[test]
    fn coincident_slices_are_not_a_volume() {
        let identity = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let error = assemble(identity, (1.0, 1.0), [0.0; 3], [0.0; 3]).unwrap_err();
        assert_eq!(error.code(), Some("NOT_A_VOLUME"));
    }
}
