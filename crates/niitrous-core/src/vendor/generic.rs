//! Vendor-neutral conversion. Ports `convert_generic.py`: classic single-frame series
//! (3D and multi-stack 4D), enhanced multiframe objects, and color images.
//! With `resample` on and the spacing check off, series with uneven slice spacing are
//! resampled onto an even grid (`_convert_slice_incement_inconsistencies`).

use dicom_dictionary_std::tags;
use dicom_object::InMemDicomObject;

use crate::config::Settings;
use crate::dicom::pixels::{self, do_scaling};
use crate::dicom::read::{Instance, first_item, float, int, items, text};
use crate::dicom::sort::{self, Affine, allclose, frames};
use crate::dicom::validate;
use crate::error::{Error, Result, ValidationCode, ValidationError};
use crate::resample;
use crate::result::{DType, Diffusion, VoxelData};

/// A series turned into a voxel block, in acquisition orientation.
#[derive(Debug)]
pub struct Converted {
    pub data: VoxelData,
    /// `[x, y, z]` or `[x, y, z, t]`.
    pub shape: Vec<usize>,
    pub affine: Affine,
    pub tr_te: Option<(f64, f64)>,
    /// B-values and gradient directions, for diffusion series.
    pub diffusion: Option<Diffusion>,
    /// The files that went into the volume, in slice order.
    pub instances: Vec<Instance>,
}

fn too_few() -> Error {
    ValidationError::new(ValidationCode::TooFewSlices)
        .with_detail("no slices remain after removing duplicate, non-image, and localizer slices")
        .into()
}

fn tr_te(instance: &Instance) -> Option<(f64, f64)> {
    Some((instance.header.repetition_time?, instance.header.echo_time?))
}

fn has_geometry(instances: &[Instance]) -> bool {
    instances
        .first()
        .is_some_and(|i| i.header.orientation.is_some() && i.header.position.is_some())
}

/// Drops files that carry image geometry but no pixel data.
pub fn remove_non_imaging_slices(instances: Vec<Instance>) -> Vec<Instance> {
    if !has_geometry(&instances) {
        return instances;
    }
    instances
        .into_iter()
        .filter(|i| i.obj.get(tags::PIXEL_DATA).is_some())
        .collect()
}

/// Drops a slice when an earlier slice has exactly the same position and pixel data.
pub fn remove_duplicate_slices(instances: Vec<Instance>) -> Vec<Instance> {
    if !has_geometry(&instances) {
        return instances;
    }
    let key = |i: &Instance| i.header.position.map(|p| p.map(f64::to_bits));
    let mut first_at: std::collections::HashMap<_, usize> = std::collections::HashMap::new();
    let mut kept: Vec<Instance> = Vec::with_capacity(instances.len());
    for instance in instances {
        match first_at.get(&key(&instance)) {
            Some(&index) => {
                let same = |tag| {
                    instance.obj.get(tag).map(|e| e.value())
                        == kept[index].obj.get(tag).map(|e| e.value())
                };
                if !same(tags::PIXEL_DATA) {
                    kept.push(instance);
                }
            }
            None => {
                first_at.insert(key(&instance), kept.len());
                kept.push(instance);
            }
        }
    }
    kept
}

/// Drops localizers that say so in ImageType (and CT projection images).
pub fn remove_localizers_by_imagetype(instances: Vec<Instance>) -> Vec<Instance> {
    instances
        .into_iter()
        .filter(|i| {
            let has = |label: &str| i.header.image_type.iter().any(|t| t == label);
            let ct = i
                .header
                .modality
                .as_deref()
                .is_some_and(|m| m.contains("CT"));
            !(has("LOCALIZER") || (ct && has("PROJECTION IMAGE")))
        })
        .collect()
}

/// Some CT localizers cannot be told apart by their headers. When a series mixes
/// orientations, this keeps only the orientations that have at least 4 slices.
pub fn remove_localizers_by_orientation(instances: Vec<Instance>) -> Vec<Instance> {
    if instances
        .first()
        .is_none_or(|i| i.header.orientation.is_none())
    {
        return instances;
    }
    let mut groups: Vec<([f64; 6], Vec<Instance>)> = Vec::new();
    for instance in instances {
        let Some(o) = instance.header.orientation else {
            continue;
        };
        let found = groups.iter_mut().find(|(reference, _)| {
            allclose(&o[..3], &reference[..3], 0.001, 0.001)
                && allclose(&o[3..], &reference[3..], 0.001, 0.001)
        });
        match found {
            Some((_, members)) => members.push(instance),
            None => groups.push((o, vec![instance])),
        }
    }
    let mixed = groups.len() > 1;
    groups
        .into_iter()
        .filter(|(_, members)| !mixed || members.len() >= 4)
        .flat_map(|(_, members)| members)
        .collect()
}

/// The three filters every vendor path starts with.
pub fn remove_non_volume_slices(instances: Vec<Instance>) -> Vec<Instance> {
    remove_localizers_by_imagetype(remove_duplicate_slices(remove_non_imaging_slices(
        instances,
    )))
}

/// `convert_generic.dicom_to_nifti`.
pub fn convert(instances: Vec<Instance>, settings: &Settings) -> Result<Converted> {
    if instances.is_empty() {
        return Err(no_files());
    }
    let mut instances = remove_non_volume_slices(instances);
    if instances.first().is_some_and(|i| i.header.multiframe) {
        return convert_multiframe(instances, settings);
    }
    if instances.is_empty() {
        return Err(too_few());
    }

    let checks = settings.checks();
    if checks.slicecount {
        validate::slicecount(&instances)?;
        instances = remove_localizers_by_orientation(instances);
        validate::slicecount(&instances)?;
    }
    if checks.orientation {
        validate::orientation_consistent(&instances)?;
    }
    if checks.orthogonal {
        validate::orthogonal(&instances)?;
    }

    let stacks = sort::group_stacks(instances)?;
    if stacks.len() > 1 {
        return convert_4d(stacks);
    }
    let instances = sort::sort_by_position(stacks.into_iter().flatten().collect())?;

    let uneven = if checks.slice_increment {
        validate::slice_increment(&instances)?;
        false
    } else {
        validate::is_slice_increment_inconsistent(&instances)?
    };
    if checks.instance_number {
        validate::instance_number(&instances)?;
    }

    let (data, shape, affine) = if uneven && settings.resample {
        resample_uneven_spacing(&instances, settings)?
    } else {
        let (data, shape) = pixels::volume_pixels(&instances)?;
        (data, shape, sort::create_affine(&instances)?.0)
    };
    Ok(Converted {
        data,
        shape: shape.to_vec(),
        affine,
        tr_te: tr_te(&instances[0]),
        diffusion: None,
        instances,
    })
}

/// `_convert_slice_incement_inconsistencies`: cuts position-sorted slices into runs of
/// even spacing, each sharing its first slice with the run before, and resamples the
/// runs into one volume. The output slice spacing is the most common fine spacing
/// among the runs (the one nearest the 15th percentile, counted per slice gap).
fn resample_uneven_spacing(
    sorted: &[Instance],
    settings: &Settings,
) -> Result<(VoxelData, [usize; 3], Affine)> {
    let positions = sorted
        .iter()
        .map(|i| sort::position(&i.header))
        .collect::<Result<Vec<_>>>()?;
    if positions.len() < 2 {
        return Err(unsupported("cannot resample a single slice".into()));
    }
    // Each run as the indices of its first and last slice.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut increment = sort::sub(positions[0], positions[1]);
    let mut start = 0;
    for index in 2..positions.len() {
        let current = sort::sub(positions[index - 1], positions[index]);
        if !allclose(&increment, &current, 0.05, 0.1) {
            runs.push((start, index - 1));
            start = index - 1;
            increment = current;
        }
    }
    runs.push((start, positions.len() - 1));

    struct Run {
        data: VoxelData,
        shape: [usize; 3],
        affine: Affine,
    }
    let mut volumes = Vec::with_capacity(runs.len());
    // (spacing measure, number of gaps, voxel size), one per run. The measure is the
    // length of the whole voxel-size vector, as in the original.
    let mut spacings: Vec<(f32, usize, [f64; 3])> = Vec::new();
    for &(first, last) in &runs {
        let slices = &sorted[first..=last];
        let (data, shape) = pixels::volume_pixels(slices)?;
        let (affine, _) = sort::create_affine(slices)?;
        let voxel_size = resample::zooms(&affine);
        let measure = voxel_size
            .iter()
            .map(|&v| (v as f32) * (v as f32))
            .sum::<f32>()
            .sqrt();
        spacings.push((measure, last - first, voxel_size));
        volumes.push(Run {
            data,
            shape,
            affine,
        });
    }

    // numpy.percentile(..., 15) with linear interpolation, over one entry per gap.
    let mut measures: Vec<f64> = spacings
        .iter()
        .flat_map(|&(measure, gaps, _)| std::iter::repeat_n(f64::from(measure), gaps))
        .collect();
    measures.sort_by(f64::total_cmp);
    let rank = 0.15 * (measures.len() - 1) as f64;
    let below = measures[rank.floor() as usize];
    let above = measures[(rank.floor() as usize + 1).min(measures.len() - 1)];
    let percentile = below + (above - below) * rank.fract();
    // The first run whose measure is nearest wins; runs with the same measure (to five
    // decimals) share the voxel size of the last of them.
    let nearest = spacings
        .iter()
        .map(|&(measure, _, _)| measure)
        .min_by(|a, b| {
            let distance = |m: &f32| (f64::from(*m) - percentile).abs();
            distance(a).total_cmp(&distance(b))
        })
        .expect("there is at least one run");
    let key = |measure: f32| format!("{measure:.5}");
    let voxel_size = spacings
        .iter()
        .rev()
        .find(|&&(measure, _, _)| key(measure) == key(nearest))
        .map(|&(_, _, voxel_size)| voxel_size)
        .expect("the nearest measure comes from this list");

    let images: Vec<resample::Image<'_>> = volumes
        .iter()
        .map(|run| resample::Image {
            data: &run.data,
            shape: run.shape,
            affine: &run.affine,
        })
        .collect();
    resample::resample(
        &images,
        Some(voxel_size),
        settings.resample_padding,
        settings.resample_spline_order,
    )
    .map_err(Error::from)
}

fn no_files() -> Error {
    Error::DicomRead {
        code: "NO_DICOM_FILES_FOUND",
        message: "no DICOM files to convert".into(),
        path: None,
    }
}

/// `convert_generic.four_d_to_nifti`: each stack is one time point.
pub(crate) fn convert_4d(stacks: Vec<Vec<Instance>>) -> Result<Converted> {
    let (affine, _) = sort::create_affine(&stacks[0])?;
    let blocks: Vec<(VoxelData, [usize; 3])> = stacks
        .iter()
        .map(|stack| pixels::volume_pixels(stack))
        .collect::<Result<_>>()?;
    let shape = blocks[0].1;
    // The original allocates the 4D block in the first time point's type.
    let dtype = blocks[0].0.dtype();
    let block_len = blocks[0].0.len();
    let mut data = VoxelData::zeros(dtype, block_len * blocks.len());
    for (index, (block, block_shape)) in blocks.into_iter().enumerate() {
        if block_shape != shape {
            return Err(Error::DicomRead {
                code: "MISSING_DICOM_FILES",
                message: format!(
                    "time point {index} has {} slices, but the first time point has {}",
                    block_shape[2], shape[2]
                ),
                path: None,
            });
        }
        data.write_at(index * block_len, &block.cast(dtype));
    }
    let tr_te = tr_te(&stacks[0][0]);
    let time_points = stacks.len();
    Ok(Converted {
        data,
        shape: vec![shape[0], shape[1], shape[2], time_points],
        affine,
        tr_te,
        diffusion: None,
        instances: stacks.into_iter().flatten().collect(),
    })
}

/// `common.multiframe_get_stack_count`: `(time points, slices per time point)`.
pub fn multiframe_stack_count(obj: &InMemDicomObject) -> (usize, usize) {
    let groups = frames(obj);
    let mut temporal: Vec<i64> = Vec::new();
    let mut in_stack: Vec<i64> = Vec::new();
    for group in groups {
        let Some(content) = first_item(group, tags::FRAME_CONTENT_SEQUENCE) else {
            continue;
        };
        temporal.extend(int(content, tags::TEMPORAL_POSITION_INDEX));
        in_stack.extend(int(content, tags::IN_STACK_POSITION_NUMBER));
    }
    temporal.sort_unstable();
    temporal.dedup();
    if temporal.len() > 1 {
        return (temporal.len(), groups.len() / temporal.len());
    }
    if in_stack.len() > 1 {
        let mut values = in_stack.clone();
        values.sort_unstable();
        values.dedup();
        let count_of_first = in_stack.iter().filter(|&&v| v == values[0]).count();
        return (count_of_first, values.len());
    }
    (1, groups.len())
}

/// `common._get_t_position_index`: which entry of DimensionIndexValues is time.
fn time_dimension_index(obj: &InMemDicomObject) -> Option<usize> {
    let dimensions = items(obj, tags::DIMENSION_INDEX_SEQUENCE);
    let labels: Vec<Option<String>> = dimensions
        .iter()
        .map(|d| text(d, tags::DIMENSION_DESCRIPTION_LABEL))
        .collect();
    [
        "Temporal Position Index",
        "Diffusion Gradient Orientation",
        "Effective Echo Time",
        "Trigger Delay Time",
    ]
    .iter()
    .find_map(|wanted| {
        labels
            .iter()
            .position(|l| l.as_deref().is_some_and(|l| l.contains(wanted)))
    })
}

/// `common.multiframe_to_block`: places each frame at its slice and time position and
/// applies its own rescale. Returns the data with shape `[x, y, z, t]`.
pub fn multiframe_block(instance: &Instance) -> Result<(VoxelData, [usize; 4])> {
    let obj = &instance.obj;
    let decoded = pixels::decode(obj)?;
    let (size_t, size_z) = multiframe_stack_count(obj);
    let frame_len = decoded.frame_len();
    let groups = frames(obj);
    let total = size_t * size_z;
    if total == 0 || total > groups.len() || total > decoded.frames {
        return Err(Error::DicomRead {
            code: "MISSING_DICOM_FILES",
            message: format!(
                "expected {size_t}x{size_z} frames, found {} in the pixel data and {} in the \
                 functional groups",
                decoded.frames,
                groups.len()
            ),
            path: Some(instance.header.path.clone()),
        });
    }

    let time_index = time_dimension_index(obj);
    let mut block = VoxelData::zeros(decoded.data.dtype(), frame_len * total);
    for (index, group) in groups.iter().take(total).enumerate() {
        let content = first_item(group, tags::FRAME_CONTENT_SEQUENCE);
        let one_based = |value: Option<i64>| value.and_then(|v| usize::try_from(v - 1).ok());
        let z = match content {
            Some(content) => one_based(int(content, tags::IN_STACK_POSITION_NUMBER)),
            None => Some(index),
        };
        let t = match (time_index, content) {
            (Some(dimension), Some(content)) => content
                .get(tags::DIMENSION_INDEX_VALUES)
                .and_then(|e| e.to_multi_int::<i64>().ok())
                .and_then(|values| one_based(values.get(dimension).copied())),
            (None, Some(content)) if content.get(tags::TEMPORAL_POSITION_INDEX).is_some() => {
                one_based(int(content, tags::TEMPORAL_POSITION_INDEX))
            }
            (Some(_), None) => None,
            _ => Some(0),
        };
        let (Some(z), Some(t)) = (z, t) else {
            return Err(unsupported(format!(
                "frame {index} has no usable position indices"
            )));
        };
        if z >= size_z || t >= size_t {
            return Err(unsupported(format!(
                "frame {index} is at slice {z}, time {t}, outside {size_z}x{size_t}"
            )));
        }

        let mut frame = slice_of(&decoded.data, index * frame_len, frame_len);
        if let Some(transform) = first_item(group, tags::PIXEL_VALUE_TRANSFORMATION_SEQUENCE) {
            let slope = float(transform, tags::RESCALE_SLOPE);
            let intercept = float(transform, tags::RESCALE_INTERCEPT);
            if let (Some(slope), Some(intercept)) = (slope, intercept) {
                frame = do_scaling(frame, slope, intercept);
            }
        }
        if frame.dtype() != block.dtype() {
            let common = frame.dtype().promote(block.dtype());
            block = block.cast(common);
            frame = frame.cast(common);
        }
        block.write_at((t * size_z + z) * frame_len, &frame);
    }
    Ok((block, [decoded.columns, decoded.rows, size_z, size_t]))
}

fn unsupported(message: String) -> Error {
    Error::Unsupported {
        code: "UNSUPPORTED_DATA",
        message,
    }
}

fn slice_of(data: &VoxelData, start: usize, len: usize) -> VoxelData {
    crate::map_voxel_type!(data, v => v[start..start + len].to_vec())
}

/// Ports `convert_generic.multiframe_to_nifti` for a single enhanced DICOM object
/// containing the entire series.
pub fn convert_multiframe(instances: Vec<Instance>, settings: &Settings) -> Result<Converted> {
    let instance = instances.first().ok_or_else(no_files)?;
    let obj = &instance.obj;
    let checks = settings.checks();
    if checks.slicecount {
        validate::multiframe_slicecount(obj)?;
    }
    if checks.orientation {
        validate::multiframe_orientation_consistent(obj)?;
    }
    if checks.orthogonal {
        validate::multiframe_orthogonal(obj)?;
    }
    if checks.slice_increment {
        validate::multiframe_slice_increment(obj)?;
    } else if settings.resample && validate::multiframe_is_slice_increment_inconsistent(obj)? {
        // Not supported by dicom2nifti either.
        return Err(unsupported(
            "resampling an enhanced (multiframe) series with uneven slice spacing is not \
             supported. Set `resample` to false to convert it without resampling."
                .into(),
        ));
    }

    let (data, [x, y, z, t]) = multiframe_block(instance)?;
    let (affine, _) = sort::multiframe_create_affine(obj, z)?;
    let shape = if t == 1 {
        vec![x, y, z]
    } else {
        vec![x, y, z, t]
    };
    debug_assert!(data.dtype() != DType::Rgba || t == 1);
    Ok(Converted {
        data,
        shape,
        affine,
        tr_te: tr_te(instance),
        diffusion: None,
        instances,
    })
}
