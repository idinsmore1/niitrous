//! Checks on a series. The caller gates each one with a field of
//! [`crate::config::Checks`]; each fails with the matching
//! [`crate::error::ValidationCode`].
//!
//! Ports, with their multiframe variants: `common.validate_slicecount`,
//! `validate_orientation`, `validate_orthogonal`, `validate_slice_increment`,
//! `validate_instance_number`, `is_slice_increment_inconsistent`.

use std::path::PathBuf;

use dicom_object::InMemDicomObject;

use super::read::Instance;
use super::sort::{
    allclose, cross, frame_orientation, frame_position, frames, norm, orientation, position, scale,
    sub,
};
use crate::error::{Result, ValidationCode, ValidationError};

fn fail(code: ValidationCode, detail: String, files: Vec<PathBuf>) -> crate::Error {
    ValidationError::new(code)
        .with_detail(detail)
        .with_files(files)
        .into()
}

fn paths(instances: &[Instance]) -> Vec<PathBuf> {
    instances.iter().map(|i| i.header.path.clone()).collect()
}

/// Fewer than 4 slices is usually a localizer.
pub fn slicecount(instances: &[Instance]) -> Result<()> {
    if instances.len() <= 3 {
        let detail = format!("{} slices", instances.len());
        return Err(fail(ValidationCode::TooFewSlices, detail, paths(instances)));
    }
    Ok(())
}

pub fn multiframe_slicecount(obj: &InMemDicomObject) -> Result<()> {
    let count = frames(obj).len();
    if count <= 3 {
        return Err(fail(
            ValidationCode::TooFewSlices,
            format!("{count} frames"),
            Vec::new(),
        ));
    }
    Ok(())
}

fn same_orientation(a: ([f64; 3], [f64; 3]), b: ([f64; 3], [f64; 3])) -> bool {
    allclose(&a.0, &b.0, 0.001, 0.001) && allclose(&a.1, &b.1, 0.001, 0.001)
}

/// All slices must be parallel to the first.
pub fn orientation_consistent(instances: &[Instance]) -> Result<()> {
    let Some(first) = instances.first() else {
        return Ok(());
    };
    let reference = orientation(&first.header)?;
    for instance in instances {
        if !same_orientation(orientation(&instance.header)?, reference) {
            return Err(fail(
                ValidationCode::ImageOrientationInconsistent,
                String::new(),
                vec![first.header.path.clone(), instance.header.path.clone()],
            ));
        }
    }
    Ok(())
}

pub fn multiframe_orientation_consistent(obj: &InMemDicomObject) -> Result<()> {
    let reference = frame_orientation(obj, 0)?;
    for index in 0..frames(obj).len() {
        if !same_orientation(frame_orientation(obj, index as isize)?, reference) {
            let detail = format!("frame {index} differs from frame 0");
            return Err(fail(
                ValidationCode::ImageOrientationInconsistent,
                detail,
                Vec::new(),
            ));
        }
    }
    Ok(())
}

/// Whether the line from the first to the last slice runs along the slice normal.
fn along_normal(directions: ([f64; 3], [f64; 3]), first: [f64; 3], last: [f64; 3]) -> bool {
    let normal = cross(directions.0, directions.1);
    let normal = scale(normal, 1.0 / norm(normal));
    let travel = sub(last, first);
    let travel = scale(travel, 1.0 / norm(travel));
    allclose(&normal, &travel, 0.05, 0.05) || allclose(&normal, &scale(travel, -1.0), 0.05, 0.05)
}

/// `common.is_orthogonal`, on slices in their current order.
pub fn is_orthogonal(instances: &[Instance]) -> Result<bool> {
    let (Some(first), Some(last)) = (instances.first(), instances.last()) else {
        return Ok(true);
    };
    Ok(along_normal(
        orientation(&first.header)?,
        position(&first.header)?,
        position(&last.header)?,
    ))
}

/// Rejects volumes whose slices are sheared against their normal (gantry tilt).
pub fn orthogonal(instances: &[Instance]) -> Result<()> {
    if instances.len() == 1 || is_orthogonal(instances)? {
        return Ok(());
    }
    Err(fail(
        ValidationCode::NonCubicalImage,
        String::new(),
        paths(instances),
    ))
}

pub fn multiframe_orthogonal(obj: &InMemDicomObject) -> Result<()> {
    let ok = along_normal(
        frame_orientation(obj, 0)?,
        frame_position(obj, 0)?,
        frame_position(obj, -1)?,
    );
    if ok {
        Ok(())
    } else {
        Err(fail(
            ValidationCode::NonCubicalImage,
            String::new(),
            Vec::new(),
        ))
    }
}

/// The index of the first position whose step from its predecessor differs from the
/// step between the first two.
fn first_irregular_step(positions: &[[f64; 3]]) -> Option<usize> {
    let increment = sub(positions[0], positions[1]);
    (2..positions.len())
        .find(|&i| !allclose(&increment, &sub(positions[i - 1], positions[i]), 0.05, 0.1))
}

/// `common.is_slice_increment_inconsistent`, on position-sorted slices. A single slice
/// counts as inconsistent, as in the original.
pub fn is_slice_increment_inconsistent(sorted: &[Instance]) -> Result<bool> {
    if sorted.len() == 1 {
        return Ok(true);
    }
    let positions = sorted
        .iter()
        .map(|i| position(&i.header))
        .collect::<Result<Vec<_>>>()?;
    Ok(first_irregular_step(&positions).is_some())
}

/// The distance between consecutive position-sorted slices must be constant.
pub fn slice_increment(sorted: &[Instance]) -> Result<()> {
    if sorted.len() <= 1 {
        return Ok(());
    }
    let positions = sorted
        .iter()
        .map(|i| position(&i.header))
        .collect::<Result<Vec<_>>>()?;
    match first_irregular_step(&positions) {
        None => Ok(()),
        Some(index) => {
            let detail = match sorted[index].header.instance_number {
                Some(number) => format!("at instance number {number}"),
                None => String::new(),
            };
            let files = vec![
                sorted[index - 1].header.path.clone(),
                sorted[index].header.path.clone(),
            ];
            Err(fail(
                ValidationCode::SliceIncrementInconsistent,
                detail,
                files,
            ))
        }
    }
}

fn frame_positions(obj: &InMemDicomObject) -> Result<Vec<[f64; 3]>> {
    (0..frames(obj).len())
        .map(|i| frame_position(obj, i as isize))
        .collect()
}

pub fn multiframe_is_slice_increment_inconsistent(obj: &InMemDicomObject) -> Result<bool> {
    let positions = frame_positions(obj)?;
    Ok(positions.len() >= 2 && first_irregular_step(&positions).is_some())
}

pub fn multiframe_slice_increment(obj: &InMemDicomObject) -> Result<()> {
    let positions = frame_positions(obj)?;
    if positions.len() < 2 {
        return Ok(());
    }
    match first_irregular_step(&positions) {
        None => Ok(()),
        Some(index) => {
            let detail = format!("at frame {index}");
            Err(fail(
                ValidationCode::SliceIncrementInconsistent,
                detail,
                Vec::new(),
            ))
        }
    }
}

/// Instance numbers must change by the same amount from each slice to the next.
pub fn instance_number(sorted: &[Instance]) -> Result<()> {
    let numbers: Vec<i64> = sorted
        .iter()
        .filter_map(|i| i.header.instance_number)
        .collect();
    if numbers.len() != sorted.len() || numbers.len() < 2 {
        return Ok(());
    }
    let increment = numbers[0] - numbers[1];
    match (2..numbers.len()).find(|&i| numbers[i - 1] - numbers[i] != increment) {
        None => Ok(()),
        Some(index) => {
            let detail = format!("{} follows {}", numbers[index], numbers[index - 1]);
            let files = vec![sorted[index].header.path.clone()];
            Err(fail(
                ValidationCode::InstanceNumberInconsistent,
                detail,
                files,
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn irregular_step_detection() {
        let regular = [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 3.05],
        ];
        assert_eq!(first_irregular_step(&regular), None);
        let gap = [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 4.0],
        ];
        assert_eq!(first_irregular_step(&gap), Some(3));
    }

    #[test]
    fn tilt_detection() {
        let axial = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert!(along_normal(axial, [0.0; 3], [0.0, 0.0, 10.0]));
        assert!(along_normal(axial, [0.0, 0.0, 10.0], [0.0; 3]));
        assert!(!along_normal(axial, [0.0; 3], [0.0, 3.0, 10.0]));
    }
}
