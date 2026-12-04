//! Philips conversion. Ports `convert_philips.py`.
//!
//! To port: enhanced multiframe (`_multiframe_to_nifti`, anatomical, 4D and diffusion),
//! classic single-frame 4D (`_singleframe_to_nifti`, `_get_grouped_dicoms`), the two
//! b-value layouts (`_is_bval_type_a`, `_is_bval_type_b`), removal of the trailing
//! trace/ADC volume (`_fix_diffusion_images`) and the implicit-VR check
//! (`_assert_explicit_vr`, gated by `validate_multiframe_implicit`).

use crate::dicom::read::Instance;
use crate::dicom::sort;
use crate::error::Result;

/// The number of time points `_get_grouped_dicoms` would find: slices are ordered by
/// instance number, and a repeat of the private stack position (2001,100A) on
/// consecutive slices means the next time point of the same slice.
pub fn time_point_count(instances: &[Instance]) -> Result<usize> {
    let mut order: Vec<usize> = (0..instances.len()).collect();
    if instances.iter().any(|i| i.header.instance_number.is_some()) {
        order.sort_by_key(|&i| instances[i].header.instance_number);
    } else {
        order = sort::position_order(instances)?;
    }
    Ok(count(order.into_iter().map(|i| &instances[i])))
}

fn count<'a>(ordered: impl Iterator<Item = &'a Instance>) -> usize {
    let (mut time_point, mut most, mut previous) = (0usize, 0usize, -1i64);
    for instance in ordered {
        let position = instance.header.philips_stack_position.unwrap_or(0);
        time_point = if position == previous {
            time_point + 1
        } else {
            0
        };
        most = most.max(time_point);
        previous = position;
    }
    most + 1
}
