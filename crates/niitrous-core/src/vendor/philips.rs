//! Philips conversion. Ports `convert_philips.py`.
//!
//! Two 4D layouts beyond plain anatomical series:
//! - classic files, one per slice (`_singleframe_to_nifti`): in instance-number order,
//!   a repeat of the private slice number (2001,100A) is the same slice at the next
//!   time point (`_get_grouped_dicoms`).
//! - a single enhanced multiframe object containing multiple stacks (`_multiframe_to_nifti`).
//!
//! Diffusion data is recognized in both layouts. Classic files store b-values and
//! gradient directions in either private elements (`_is_bval_type_a`) or standard
//! diffusion elements (`_is_bval_type_b`), while enhanced objects store them per frame.
//!
//! Preserved from dicom2nifti for output parity:
//! - when the last volume has a b-value of zero and some direction is non-zero, that
//!   volume is dropped from the image and the tables (`_fix_diffusion_images`; Philips
//!   appends a derived image there).
//! - b-values are truncated to whole numbers and directions are taken as stored.
//! - for enhanced objects, the diffusion of volume `i` is read from frame `i`.

use dicom_core::{Tag, VR};
use dicom_dictionary_std::tags;
use dicom_object::InMemDicomObject;

use super::generic::{self, Converted};
use crate::config::Settings;
use crate::dicom::pixels;
use crate::dicom::read::{Instance, first_item, float, text};
use crate::dicom::sort::{self, frames};
use crate::error::{Error, Result, ValidationCode, ValidationError};
use crate::result::{Diffusion, VoxelData};

// Private elements of classic files.
const PRIVATE_B_VALUE: Tag = Tag(0x2001, 0x1003);
const PRIVATE_DIRECTION: [Tag; 3] = [
    Tag(0x2005, 0x10b0),
    Tag(0x2005, 0x10b1),
    Tag(0x2005, 0x10b2),
];
// Standard diffusion elements.
const DIFFUSION_B_VALUE: Tag = Tag(0x0018, 0x9087);
const DIFFUSION_GRADIENT_ORIENTATION: Tag = Tag(0x0018, 0x9089);
const MR_DIFFUSION_SEQUENCE: Tag = Tag(0x0018, 0x9117);
const DIFFUSION_DIRECTIONALITY: Tag = Tag(0x0018, 0x9075);
const DIFFUSION_GRADIENT_DIRECTION_SEQUENCE: Tag = Tag(0x0018, 0x9076);
const MR_TIMING_AND_RELATED_PARAMETERS_SEQUENCE: Tag = Tag(0x0018, 0x9112);
const MR_ECHO_SEQUENCE: Tag = Tag(0x0018, 0x9114);

/// `convert_philips.dicom_to_nifti`, for a series already cleared of duplicates and
/// localizers.
pub fn convert(instances: Vec<Instance>, settings: &Settings) -> Result<Converted> {
    let Some(first) = instances.first() else {
        return Err(ValidationError::new(ValidationCode::TooFewSlices).into());
    };
    if first.header.multiframe {
        if generic::multiframe_stack_count(&first.obj).0 > 1 {
            return convert_multiframe_4d(instances);
        }
        return generic::convert_multiframe(instances, settings);
    }
    if first.header.philips_stack_position.is_none() {
        return generic::convert(instances, settings);
    }
    let groups = time_points(instances)?;
    if groups.len() > 1 {
        return convert_singleframe_4d(groups);
    }
    generic::convert(groups.into_iter().flatten().collect(), settings)
}

/// `_get_grouped_dicoms`: the slices of each time point, in acquisition order.
fn time_points(mut instances: Vec<Instance>) -> Result<Vec<Vec<Instance>>> {
    if instances.iter().any(|i| i.header.instance_number.is_some()) {
        instances.sort_by_key(|i| i.header.instance_number);
    } else {
        instances = sort::sort_by_position(instances)?;
    }
    let mut groups: Vec<Vec<Instance>> = vec![Vec::new()];
    let (mut time_point, mut previous) = (0usize, -1i64);
    for instance in instances {
        let position = instance.header.philips_stack_position.unwrap_or(0);
        if position == previous {
            // The same slice again: its next time point.
            time_point += 1;
            if groups.len() <= time_point {
                groups.push(Vec::new());
            }
        } else {
            time_point = 0;
        }
        previous = position;
        groups[time_point].push(instance);
    }
    Ok(groups)
}

fn missing_files(detail: String) -> Error {
    Error::DicomRead {
        code: "MISSING_DICOM_FILES",
        message: detail,
        path: None,
    }
}

/// `_singleframe_to_nifti`.
fn convert_singleframe_4d(groups: Vec<Vec<Instance>>) -> Result<Converted> {
    // `_singleframe_to_block`: unlike the generic 4D code, the block takes the type
    // that holds every time point.
    let blocks: Vec<(VoxelData, [usize; 3])> = groups
        .iter()
        .map(|group| pixels::volume_pixels(group))
        .collect::<Result<_>>()?;
    let shape = blocks[0].1;
    let mut dtype = blocks[0].0.dtype();
    for (index, (block, block_shape)) in blocks.iter().enumerate() {
        if *block_shape != shape {
            return Err(missing_files(format!(
                "time point {index} has {} slices, but the first time point has {}",
                block_shape[2], shape[2]
            )));
        }
        dtype = dtype.promote(block.dtype());
    }
    let block_len = blocks[0].0.len();
    let mut data = VoxelData::zeros(dtype, block_len * blocks.len());
    for (index, (block, _)) in blocks.into_iter().enumerate() {
        data.write_at(index * block_len, &block.cast(dtype));
    }

    let (affine, _) = sort::create_affine(&groups[0])?;
    let first = &groups[0][0].header;
    let tr_te = first.repetition_time.zip(first.echo_time);
    let mut volumes = Volumes {
        data,
        shape: [shape[0], shape[1], shape[2], groups.len()],
    };
    let firsts: Vec<&Instance> = groups.iter().map(|group| &group[0]).collect();
    let diffusion = match singleframe_diffusion(&firsts)? {
        Some(diffusion) => finish_diffusion(diffusion, &mut volumes),
        None => None,
    };
    let mut groups = groups;
    groups.truncate(volumes.shape[3]);
    Ok(Converted {
        shape: volumes.squeezed_shape(),
        data: volumes.data,
        affine,
        tr_te,
        diffusion,
        instances: groups.into_iter().flatten().collect(),
    })
}

/// A 4D voxel block whose final volume can be truncated.
struct Volumes {
    data: VoxelData,
    shape: [usize; 4],
}

impl Volumes {
    fn drop_last(&mut self) {
        self.shape[3] -= 1;
        let len = self.shape.iter().product();
        crate::each_voxel_type!(&mut self.data, v => v.truncate(len));
    }

    /// Without the time axis when one volume is left.
    fn squeezed_shape(&self) -> Vec<usize> {
        let [x, y, z, t] = self.shape;
        if t == 1 {
            vec![x, y, z]
        } else {
            vec![x, y, z, t]
        }
    }
}

/// `_fix_diffusion_images`, then the test that decides whether the series counts as
/// diffusion data at all: some b-value or direction must be non-zero.
fn finish_diffusion(mut diffusion: Diffusion, volumes: &mut Volumes) -> Option<Diffusion> {
    let any_direction = diffusion.bvecs.iter().flatten().any(|&v| v != 0.0);
    if any_direction && diffusion.bvals.last() == Some(&0.0) && volumes.shape[3] > 1 {
        diffusion.bvals.pop();
        diffusion.bvecs.pop();
        volumes.drop_last();
    }
    let any = diffusion.bvals.iter().any(|&b| b != 0.0)
        || diffusion.bvecs.iter().flatten().any(|&v| v != 0.0);
    any.then_some(diffusion)
}

/// Bytes of an element whose VR was not known when the file was read (private
/// elements in implicit-VR files).
fn raw(obj: &InMemDicomObject, tag: Tag) -> Option<Option<Vec<u8>>> {
    let element = obj.get(tag)?;
    if matches!(element.vr(), VR::UN | VR::OB) {
        Some(Some(element.to_bytes().ok()?.to_vec()))
    } else {
        Some(None)
    }
}

/// `common.get_fl_value`: a single-precision number.
fn fl_value(obj: &InMemDicomObject, tag: Tag) -> Option<f64> {
    match raw(obj, tag)? {
        Some(bytes) => Some(f64::from(f32::from_le_bytes(
            bytes.get(..4)?.try_into().ok()?,
        ))),
        None => float(obj, tag),
    }
}

/// `common.get_fd_array_value`: `count` double-precision numbers.
fn fd_values(obj: &InMemDicomObject, tag: Tag, count: usize) -> Option<Vec<f64>> {
    let values: Vec<f64> = match raw(obj, tag)? {
        Some(bytes) => bytes
            .chunks_exact(8)
            .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("eight bytes")))
            .collect(),
        None => obj.get(tag)?.to_multi_float64().ok()?,
    };
    (values.len() >= count).then(|| values[..count].to_vec())
}

/// `common.get_fd_value`.
fn fd_value(obj: &InMemDicomObject, tag: Tag) -> Option<f64> {
    fd_values(obj, tag, 1).map(|v| v[0])
}

fn unreadable(what: &str, instance: &Instance) -> Error {
    Error::DicomRead {
        code: "UNSUPPORTED_DATA",
        message: format!("missing or unreadable {what} in a Philips diffusion series"),
        path: Some(instance.header.path.clone()),
    }
}

/// Reads the b-value and direction of one file in one of the two layouts.
type ReadDiffusion = fn(&InMemDicomObject) -> Option<(f64, [f64; 3])>;

/// The private layout: b-value and direction of one file, if it has all four elements.
fn private_diffusion(obj: &InMemDicomObject) -> Option<(f64, [f64; 3])> {
    let [x, y, z] = PRIVATE_DIRECTION;
    Some((
        fl_value(obj, PRIVATE_B_VALUE)?,
        [fl_value(obj, x)?, fl_value(obj, y)?, fl_value(obj, z)?],
    ))
}

/// The standard layout.
fn standard_diffusion(obj: &InMemDicomObject) -> Option<(f64, [f64; 3])> {
    let direction = fd_values(obj, DIFFUSION_GRADIENT_ORIENTATION, 3)?;
    Some((
        fd_value(obj, DIFFUSION_B_VALUE)?,
        [direction[0], direction[1], direction[2]],
    ))
}

/// `_create_singleframe_bvals_bvecs` up to the tables, from the first file of each time
/// point. `None` when no file has a non-zero b-value in either layout.
fn singleframe_diffusion(firsts: &[&Instance]) -> Result<Option<Diffusion>> {
    let uses = |read: ReadDiffusion| {
        firsts
            .iter()
            .any(|i| read(&i.obj).is_some_and(|(bval, _)| bval != 0.0))
    };
    // The private layout wins when both are present, as in the original.
    let (read, what): (ReadDiffusion, _) = if uses(private_diffusion) {
        (private_diffusion, "private diffusion elements")
    } else if uses(standard_diffusion) {
        (standard_diffusion, "diffusion elements")
    } else {
        return Ok(None);
    };
    let mut diffusion = Diffusion::default();
    for instance in firsts {
        let (bval, bvec) = read(&instance.obj).ok_or_else(|| unreadable(what, instance))?;
        diffusion.bvals.push(bval.trunc());
        diffusion.bvecs.push(bvec);
    }
    Ok(Some(diffusion))
}

/// `_multiframe_to_nifti`: an enhanced object with several stacks.
fn convert_multiframe_4d(instances: Vec<Instance>) -> Result<Converted> {
    let instance = &instances[0];
    let obj = &instance.obj;
    let (data, shape) = generic::multiframe_block(instance)?;
    let (affine, _) = sort::multiframe_create_affine(obj, shape[2])?;

    // Repetition time from the shared groups, echo time from the first frame. Left
    // unset when either is absent, as the original does.
    let repetition_time = first_item(obj, tags::SHARED_FUNCTIONAL_GROUPS_SEQUENCE)
        .and_then(|shared| first_item(shared, MR_TIMING_AND_RELATED_PARAMETERS_SEQUENCE))
        .and_then(|timing| float(timing, tags::REPETITION_TIME));
    let echo_time = frames(obj)
        .first()
        .and_then(|frame| first_item(frame, MR_ECHO_SEQUENCE))
        .and_then(|echo| float(echo, tags::ECHO_TIME));

    let mut volumes = Volumes { data, shape };
    let diffusion = match multiframe_diffusion(instance, shape[3])? {
        Some(diffusion) => finish_diffusion(diffusion, &mut volumes),
        None => None,
    };
    Ok(Converted {
        shape: volumes.squeezed_shape(),
        data: volumes.data,
        affine,
        tr_te: repetition_time.zip(echo_time),
        diffusion,
        instances,
    })
}

/// `_is_multiframe_diffusion_imaging` and `_create_bvals_bvecs` up to the tables.
fn multiframe_diffusion(instance: &Instance, time_points: usize) -> Result<Option<Diffusion>> {
    let groups = frames(&instance.obj);
    if !groups
        .iter()
        .any(|frame| frame.get(MR_DIFFUSION_SEQUENCE).is_some())
    {
        return Ok(None);
    }
    let mut diffusion = Diffusion::default();
    for frame in groups.iter().take(time_points) {
        let entry = first_item(frame, MR_DIFFUSION_SEQUENCE)
            .ok_or_else(|| unreadable("MRDiffusionSequence", instance))?;
        let directional =
            text(entry, DIFFUSION_DIRECTIONALITY).is_some_and(|kind| kind == "DIRECTIONAL");
        let (bval, bvec) = if directional {
            let bval = fd_value(entry, DIFFUSION_B_VALUE)
                .ok_or_else(|| unreadable("DiffusionBValue", instance))?;
            let direction = first_item(entry, DIFFUSION_GRADIENT_DIRECTION_SEQUENCE)
                .and_then(|item| fd_values(item, DIFFUSION_GRADIENT_ORIENTATION, 3))
                .ok_or_else(|| unreadable("DiffusionGradientOrientation", instance))?;
            (bval.trunc(), [direction[0], direction[1], direction[2]])
        } else {
            (0.0, [0.0; 3])
        };
        diffusion.bvals.push(bval);
        diffusion.bvecs.push(bvec);
    }
    Ok(Some(diffusion))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn volumes(time_points: usize) -> Volumes {
        Volumes {
            data: VoxelData::I16((0..(2 * time_points) as i16).collect()),
            shape: [2, 1, 1, time_points],
        }
    }

    #[test]
    fn trailing_unweighted_volume_is_dropped() {
        let mut block = volumes(3);
        let diffusion = Diffusion {
            bvals: vec![0.0, 1000.0, 0.0],
            bvecs: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0; 3]],
        };
        let kept = finish_diffusion(diffusion, &mut block).unwrap();
        assert_eq!(kept.bvals, [0.0, 1000.0]);
        assert_eq!(kept.bvecs.len(), 2);
        assert_eq!(block.shape, [2, 1, 1, 2]);
        assert_eq!(block.data, VoxelData::I16(vec![0, 1, 2, 3]));
    }

    #[test]
    fn weighted_last_volume_is_kept() {
        let mut block = volumes(2);
        let diffusion = Diffusion {
            bvals: vec![0.0, 1000.0],
            bvecs: vec![[0.0; 3], [0.0, 1.0, 0.0]],
        };
        assert_eq!(
            finish_diffusion(diffusion, &mut block).unwrap().bvals.len(),
            2
        );
        assert_eq!(block.squeezed_shape(), [2, 1, 1, 2]);
    }

    #[test]
    fn all_zero_tables_are_not_diffusion() {
        let mut block = volumes(2);
        let diffusion = Diffusion {
            bvals: vec![0.0, 0.0],
            bvecs: vec![[0.0; 3]; 2],
        };
        assert!(finish_diffusion(diffusion, &mut block).is_none());
        assert_eq!(block.shape[3], 2);
    }
}
