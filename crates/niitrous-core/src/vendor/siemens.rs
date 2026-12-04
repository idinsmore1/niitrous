//! Siemens conversion. Ports `convert_siemens.py`.
//!
//! Three layouts beyond plain anatomical series:
//! - mosaic: each file is one time point, its slices tiled into a single image
//!   (`_mosaic_4d_to_nifti`). The tile count and slice order come from the ASCCONV
//!   protocol text in the private CSA series header.
//! - classic 4D: one file per slice, several time points in one series
//!   (`_classic_4d_to_nifti`), split where the direction of travel between consecutive
//!   instance numbers changes.
//! - diffusion, in either layout: b-values and gradient directions from the private
//!   elements (0019,100C) and (0019,100E).
//!
//! Kept as in the original, for identical output: mosaic pixels are not rescaled, and
//! gradient directions are expressed along the acquired image axes and are not changed
//! when the volume is reoriented.

use dicom_core::{Tag, VR};
use dicom_dictionary_std::tags;
use dicom_object::InMemDicomObject;
use rayon::prelude::*;

use super::generic::{self, Converted};
use crate::config::Settings;
use crate::dicom::pixels;
use crate::dicom::read::{Instance, float, int};
use crate::dicom::sort::{self, Affine, allclose, cross, norm, scale, sub};
use crate::dicom::validate;
use crate::error::{Error, Result, ValidationCode, ValidationError};
use crate::result::{Diffusion, VoxelData};

const B_VALUE: Tag = Tag(0x0019, 0x100c);
const DIFFUSION_DIRECTION: Tag = Tag(0x0019, 0x100e);
const CSA_SERIES_HEADER: Tag = Tag(0x0029, 0x1020);

/// `convert_siemens.dicom_to_nifti`, for a series already cleared of duplicates and
/// localizers.
pub fn convert(instances: Vec<Instance>, settings: &Settings) -> Result<Converted> {
    let Some(first) = instances.first() else {
        return Err(ValidationError::new(ValidationCode::TooFewSlices).into());
    };
    if is_mosaic(first) {
        return convert_mosaic(instances);
    }
    if first.header.multiframe {
        return generic::convert_multiframe(instances, settings);
    }
    // Without instance numbers the time points cannot be told apart this way; the
    // generic path groups by position instead.
    if instances.iter().any(|i| i.header.instance_number.is_none()) {
        return generic::convert(instances, settings);
    }
    let groups = classic_groups(instances)?;
    if groups.len() > 1 {
        return convert_classic_4d(groups);
    }
    generic::convert(groups.into_iter().flatten().collect(), settings)
}

/// `_is_mosaic`.
pub fn is_mosaic(instance: &Instance) -> bool {
    instance.header.image_type.iter().any(|t| t == "MOSAIC")
        && instance.header.has_acquisition_matrix
}

fn not_supported(detail: &str) -> Error {
    Error::Unsupported {
        code: "MOSAIC_TYPE_NOT_SUPPORTED",
        message: format!("cannot read the mosaic layout from the Siemens protocol: {detail}"),
    }
}

/// `_get_asconv_headers`: the protocol text between the ASCCONV markers of the CSA
/// series header.
fn ascconv(obj: &InMemDicomObject) -> Result<String> {
    let bytes = obj
        .get(CSA_SERIES_HEADER)
        .and_then(|e| e.to_bytes().ok())
        .ok_or_else(|| not_supported("no CSA series header (0029,1020)"))?;
    // ISO-8859-1: every byte is the code point of the same number.
    let text: String = bytes.iter().map(|&b| b as char).collect();
    let begin = text.find("### ASCCONV BEGIN");
    let end = text.rfind("### ASCCONV END ###");
    match (begin, end) {
        (Some(begin), Some(end)) if begin + "### ASCCONV BEGIN".len() <= end => {
            Ok(text[begin + "### ASCCONV BEGIN".len()..end].to_owned())
        }
        _ => Err(not_supported("no ASCCONV section")),
    }
}

/// What follows each `key = ` in the protocol text.
fn assignments<'a>(text: &'a str, key: &'a str) -> impl Iterator<Item = &'a str> {
    text.match_indices(key).filter_map(move |(at, _)| {
        let rest = text[at + key.len()..].trim_start();
        Some(rest.strip_prefix('=')?.trim_start())
    })
}

fn leading_digits(text: &str) -> &str {
    let end = text
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(text.len());
    &text[..end]
}

/// `sSliceArray.lSize`: the number of slices tiled into each mosaic.
fn slice_count(protocol: &str) -> Result<usize> {
    assignments(protocol, "sSliceArray.lSize")
        .map(leading_digits)
        .find(|digits| !digits.is_empty())
        .and_then(|digits| digits.parse().ok())
        .filter(|&count| count > 0)
        .ok_or_else(|| not_supported("no sSliceArray.lSize"))
}

/// The axial position of slice `index`; 0 when the protocol does not give one. Reads
/// a plain decimal number, as the original's pattern does.
fn axial_position(protocol: &str, index: usize) -> Result<f64> {
    let key = format!("sSliceArray.asSlice[{index}].sPosition.dTra");
    let Some(rest) = assignments(protocol, &key).next() else {
        return Ok(0.0);
    };
    let unsigned = rest.strip_prefix(['-', '+']).unwrap_or(rest);
    let whole = leading_digits(unsigned);
    let after = &unsigned[whole.len()..];
    let fraction = after
        .strip_prefix('.')
        .map_or(0, |f| 1 + leading_digits(f).len());
    let len = (rest.len() - unsigned.len()) + whole.len() + fraction;
    rest[..len]
        .parse()
        .map_err(|_| not_supported("unreadable slice position"))
}

/// Whether `sSliceArray.ucImageNumbTra` is present and not negative, which reverses the
/// slice order.
fn image_numbering_reversed(protocol: &str) -> Result<bool> {
    for rest in assignments(protocol, "sSliceArray.ucImageNumbTra") {
        let negative = rest.starts_with('-');
        let unsigned = rest.strip_prefix(['-', '+']).unwrap_or(rest);
        let hex = unsigned.strip_prefix("0x");
        let digits = match hex.map(leading_digits) {
            Some(digits) if !digits.is_empty() => digits,
            _ if unsigned.starts_with('x') && !leading_digits(&unsigned[1..]).is_empty() => {
                return Err(not_supported("unreadable sSliceArray.ucImageNumbTra"));
            }
            _ => leading_digits(unsigned),
        };
        if digits.is_empty() {
            continue;
        }
        let zero = digits.bytes().all(|b| b == b'0');
        return Ok(!negative || zero);
    }
    Ok(false)
}

/// How one mosaic image is cut into slices.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Layout {
    /// Tiles per row and per column of the mosaic.
    tiles: usize,
    size_x: usize,
    size_y: usize,
    size_z: usize,
    /// `MosaicType.ASCENDING`: the first tile is the first slice.
    ascending: bool,
}

/// `_get_mosaic_type` and `_get_mosaic_block_dimensions`.
fn layout(instance: &Instance) -> Result<Layout> {
    let protocol = ascconv(&instance.obj)?;
    let size_z = slice_count(&protocol)?;
    if size_z < 2 {
        return Err(not_supported("a mosaic needs at least two slices"));
    }
    let first_is_lower = axial_position(&protocol, 0)? <= axial_position(&protocol, 1)?;
    let ascending = first_is_lower != image_numbering_reversed(&protocol)?;
    let tiles = (size_z as f64).sqrt().ceil() as usize;
    let layout = Layout {
        tiles,
        size_x: instance.header.columns / tiles,
        size_y: instance.header.rows / tiles,
        size_z,
        ascending,
    };
    if layout.size_x == 0 || layout.size_y == 0 {
        return Err(not_supported("the image is smaller than its tile grid"));
    }
    Ok(layout)
}

/// Copies the tiles of a mosaic into a volume, slice after slice.
fn untile<T: Copy + Default>(mosaic: &[T], columns: usize, layout: Layout) -> Vec<T> {
    let Layout {
        tiles,
        size_x,
        size_y,
        size_z,
        ascending,
    } = layout;
    let mut volume = vec![T::default(); size_x * size_y * size_z];
    for tile in 0..size_z {
        let (tile_x, tile_y) = (tile % tiles, tile / tiles);
        let z = if ascending { tile } else { size_z - 1 - tile };
        for y in 0..size_y {
            let from = (tile_y * size_y + y) * columns + tile_x * size_x;
            let to = (z * size_y + y) * size_x;
            volume[to..to + size_x].copy_from_slice(&mosaic[from..from + size_x]);
        }
    }
    volume
}

/// `_mosaic_to_block`: the stored values of one mosaic as an `x, y, z` volume.
fn mosaic_block(instance: &Instance) -> Result<(VoxelData, Layout)> {
    let layout = layout(instance)?;
    let decoded = pixels::decode(&instance.obj)?;
    if decoded.frames != 1 || decoded.rows < layout.tiles * layout.size_y {
        return Err(not_supported("unexpected pixel data dimensions"));
    }
    let data = match &decoded.data {
        VoxelData::Rgba(_) => return Err(not_supported("color mosaic")),
        other => crate::map_voxel_type!(other, v => untile(v, decoded.columns, layout)),
    };
    Ok((data, layout))
}

/// `_create_affine_siemens_mosaic`.
fn mosaic_affine(instance: &Instance, layout: Layout) -> Result<Affine> {
    let header = &instance.header;
    let missing = |what: &str| Error::Unsupported {
        code: "UNSUPPORTED_DATA",
        message: format!("missing or invalid {what}"),
    };
    let (row, column) = sort::orientation(header)?;
    let normal = cross(row, column);
    let spacing = header
        .pixel_spacing
        .ok_or_else(|| missing("PixelSpacing"))?;
    let (delta_r, delta_c) = (spacing[0], spacing[1]);
    let delta_s = float(&instance.obj, tags::SPACING_BETWEEN_SLICES)
        .ok_or_else(|| missing("SpacingBetweenSlices"))?;
    let position = sort::position(header)?;
    let mut affine = [
        [
            -row[0] * delta_c,
            -column[0] * delta_r,
            -delta_s * normal[0],
            -position[0],
        ],
        [
            -row[1] * delta_c,
            -column[1] * delta_r,
            -delta_s * normal[1],
            -position[1],
        ],
        [
            row[2] * delta_c,
            column[2] * delta_r,
            delta_s * normal[2],
            position[2],
        ],
        [0.0, 0.0, 0.0, 1.0],
    ];
    // ImagePositionPatient is the corner of the whole mosaic, not of the first slice:
    // https://nipy.org/nibabel/dicom/dicom_mosaic.html
    let shift_x = (header.columns as f64 - layout.size_x as f64) / 2.0;
    let shift_y = (header.rows as f64 - layout.size_y as f64) / 2.0;
    for row in affine.iter_mut().take(3) {
        row[3] += row[0] * shift_x + row[1] * shift_y;
    }
    Ok(affine)
}

fn acquisition_number(instance: &Instance) -> Result<i64> {
    int(&instance.obj, tags::ACQUISITION_NUMBER).ok_or_else(|| Error::Unsupported {
        code: "UNSUPPORTED_DATA",
        message: "mosaic file is missing AcquisitionNumber".into(),
    })
}

/// `_get_sorted_mosaics`: in acquisition order, each number used once.
fn sorted_mosaics(instances: Vec<Instance>) -> Result<Vec<Instance>> {
    let mut keyed = instances
        .into_iter()
        .map(|i| Ok((acquisition_number(&i)?, i)))
        .collect::<Result<Vec<_>>>()?;
    keyed.sort_by_key(|(number, _)| *number);
    if let Some(pair) = keyed.windows(2).find(|pair| pair[0].0 >= pair[1].0) {
        return Err(
            ValidationError::new(ValidationCode::InconsistentAcquisitionNumbers)
                .with_detail(format!("duplicate acquisition number {}", pair[0].0))
                .with_files(vec![
                    pair[0].1.header.path.clone(),
                    pair[1].1.header.path.clone(),
                ])
                .into(),
        );
    }
    Ok(keyed.into_iter().map(|(_, instance)| instance).collect())
}

/// `_mosaic_4d_to_nifti`.
fn convert_mosaic(instances: Vec<Instance>) -> Result<Converted> {
    let mosaics = sorted_mosaics(instances)?;
    validate::orientation_consistent(&mosaics)?;

    let blocks: Vec<(VoxelData, Layout)> = mosaics
        .par_iter()
        .map(mosaic_block)
        .collect::<Result<_>>()?;
    let (first_block, layout) = (&blocks[0].0, blocks[0].1);
    let dtype = first_block.dtype();
    let block_len = first_block.len();
    let mut data = VoxelData::zeros(dtype, block_len * blocks.len());
    for (index, (block, block_layout)) in blocks.into_iter().enumerate() {
        if (
            block_layout.size_x,
            block_layout.size_y,
            block_layout.size_z,
        ) != (layout.size_x, layout.size_y, layout.size_z)
        {
            return Err(not_supported("mosaic files have inconsistent dimensions"));
        }
        data.write_at(index * block_len, &block.cast(dtype));
    }

    let mut shape = vec![layout.size_x, layout.size_y, layout.size_z];
    if mosaics.len() > 1 {
        shape.push(mosaics.len());
    }
    let first = &mosaics[0];
    let diffusion = if is_diffusion(first) {
        Some(diffusion(mosaics.iter())?)
    } else {
        None
    };
    Ok(Converted {
        data,
        shape,
        affine: mosaic_affine(first, layout)?,
        tr_te: first.header.repetition_time.zip(first.header.echo_time),
        diffusion,
        instances: mosaics,
    })
}

/// `_classic_get_grouped_dicoms`: in instance-number order, a new time point starts
/// where the step from one slice to the next changes direction.
fn classic_groups(mut instances: Vec<Instance>) -> Result<Vec<Vec<Instance>>> {
    instances.sort_by_key(|i| i.header.instance_number);
    let mut groups: Vec<Vec<Instance>> = vec![Vec::new()];
    let mut previous_position: Option<[f64; 3]> = None;
    let mut previous_direction: Option<[f64; 3]> = None;
    for instance in instances {
        let position = sort::position(&instance.header)?;
        // Two slices at the same position give a direction of NaN, which matches
        // nothing, so they too start a new time point.
        let direction = previous_position.map(|previous| {
            let step = sub(position, previous);
            scale(step, 1.0 / norm(step))
        });
        match (direction, previous_direction) {
            (Some(current), Some(previous)) if !allclose(&current, &previous, 0.05, 0.05) => {
                previous_direction = None;
                groups.push(Vec::new());
            }
            _ => previous_direction = direction,
        }
        previous_position = Some(position);
        groups
            .last_mut()
            .expect("there is always a group")
            .push(instance);
    }
    Ok(groups)
}

/// `_classic_4d_to_nifti`.
fn convert_classic_4d(groups: Vec<Vec<Instance>>) -> Result<Converted> {
    let all: Vec<&Instance> = groups.iter().flatten().collect();
    let reference = sort::orientation(&all[0].header)?;
    for instance in &all {
        let (row, column) = sort::orientation(&instance.header)?;
        if !allclose(&row, &reference.0, 0.001, 0.001)
            || !allclose(&column, &reference.1, 0.001, 0.001)
        {
            return Err(
                ValidationError::new(ValidationCode::ImageOrientationInconsistent)
                    .with_files(vec![
                        all[0].header.path.clone(),
                        instance.header.path.clone(),
                    ])
                    .into(),
            );
        }
    }
    let diffusion = if is_diffusion(&groups[0][0]) {
        Some(diffusion(groups.iter().map(|group| &group[0]))?)
    } else {
        None
    };
    let mut converted = generic::convert_4d(groups)?;
    converted.diffusion = diffusion;
    Ok(converted)
}

/// `_is_diffusion_imaging`.
fn is_diffusion(instance: &Instance) -> bool {
    instance.obj.get(B_VALUE).is_some()
}

fn diffusion_error(what: &str, instance: &Instance) -> Error {
    Error::DicomRead {
        code: "UNSUPPORTED_DATA",
        message: format!("unreadable {what} in a diffusion series"),
        path: Some(instance.header.path.clone()),
    }
}

/// The gradient direction of a volume in patient coordinates; zero when absent.
/// (`common.get_fd_array_value`: three doubles, raw when the VR is not known.)
fn gradient(instance: &Instance) -> Result<[f64; 3]> {
    let Some(element) = instance.obj.get(DIFFUSION_DIRECTION) else {
        return Ok([0.0; 3]);
    };
    let values: Vec<f64> = if matches!(element.vr(), VR::OB | VR::UN) {
        let bytes = element
            .to_bytes()
            .map_err(|_| diffusion_error("gradient direction", instance))?;
        bytes
            .chunks_exact(8)
            .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("eight bytes")))
            .collect()
    } else {
        element
            .to_multi_float64()
            .map_err(|_| diffusion_error("gradient direction", instance))?
    };
    values
        .get(..3)
        .and_then(|v| v.try_into().ok())
        .ok_or_else(|| diffusion_error("gradient direction", instance))
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `_create_bvals` and `_create_bvecs`, from one file per volume. Directions are
/// projected onto the image axes of the first volume, with the phase axis reversed.
fn diffusion<'a>(volumes: impl Iterator<Item = &'a Instance>) -> Result<Diffusion> {
    let volumes: Vec<&Instance> = volumes.collect();
    let (read, phase) = sort::orientation(&volumes[0].header)?;
    let slice = cross(read, phase);
    let unit = |v: [f64; 3]| scale(v, 1.0 / norm(v));
    let (read, phase, slice) = (unit(read), unit(phase), unit(slice));

    let mut bvals = Vec::with_capacity(volumes.len());
    let mut bvecs = Vec::with_capacity(volumes.len());
    for volume in volumes {
        let bval =
            int(&volume.obj, B_VALUE).ok_or_else(|| diffusion_error("b-value", volume))? as f64;
        let direction = gradient(volume)?;
        let bvec = if bval > 0.0 && direction != [0.0; 3] {
            unit([
                dot(direction, read),
                -dot(direction, phase),
                dot(direction, slice),
            ])
        } else {
            [0.0; 3]
        };
        bvals.push(bval);
        bvecs.push(bvec);
    }
    Ok(Diffusion { bvals, bvecs })
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROTOCOL: &str = "\n\
        sSliceArray.asSlice[0].sPosition.dTra\t = \t-20.5\n\
        sSliceArray.asSlice[1].sPosition.dSag = 3.0\n\
        sSliceArray.asSlice[1].sPosition.dTra = -17.5\n\
        sSliceArray.asSlice[10].sPosition.dTra = 9.5\n\
        sSliceArray.lSize\t = \t11\n";

    #[test]
    fn protocol_values() {
        assert_eq!(slice_count(PROTOCOL).unwrap(), 11);
        assert_eq!(axial_position(PROTOCOL, 0).unwrap(), -20.5);
        assert_eq!(axial_position(PROTOCOL, 1).unwrap(), -17.5);
        assert_eq!(axial_position(PROTOCOL, 10).unwrap(), 9.5);
        // Omitted values default to zero, as for a slice through the isocenter.
        assert_eq!(axial_position(PROTOCOL, 5).unwrap(), 0.0);
        assert!(slice_count("sSliceArray.lSize = x").is_err());
        assert!(axial_position("sSliceArray.asSlice[0].sPosition.dTra = abc", 0).is_err());
        // The exponent is not read, as in the original.
        let small = "sSliceArray.asSlice[0].sPosition.dTra = 1.5e-05";
        assert_eq!(axial_position(small, 0).unwrap(), 1.5);
    }

    #[test]
    fn image_numbering() {
        assert!(!image_numbering_reversed(PROTOCOL).unwrap());
        for (value, reversed) in [("0x1", true), ("1", true), ("0", true), ("-0x1", false)] {
            let protocol = format!("sSliceArray.ucImageNumbTra = {value}\n");
            assert_eq!(
                image_numbering_reversed(&protocol).unwrap(),
                reversed,
                "{value}"
            );
        }
    }

    #[test]
    fn tiles_become_slices() {
        // A 4x4 mosaic of 2x2 tiles containing three slices, with the fourth tile unused.
        #[rustfmt::skip]
        let mosaic: Vec<u16> = vec![
            1, 2,   5, 6,
            3, 4,   7, 8,
            9, 10,  0, 0,
            11, 12, 0, 0,
        ];
        let mut layout = Layout {
            tiles: 2,
            size_x: 2,
            size_y: 2,
            size_z: 3,
            ascending: true,
        };
        assert_eq!(untile(&mosaic, 4, layout), (1..=12).collect::<Vec<u16>>());
        layout.ascending = false;
        assert_eq!(
            untile(&mosaic, 4, layout),
            vec![9, 10, 11, 12, 5, 6, 7, 8, 1, 2, 3, 4]
        );
    }
}
