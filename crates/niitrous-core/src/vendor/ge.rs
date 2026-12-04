//! GE conversion. Ports `convert_ge.py`.
//!
//! A GE series with several stacks is 4D (`_four_d_to_nifti`), built by the generic 4D
//! code. It is diffusion data when any file has a non-zero b-value in the private
//! element (0043,1039), with gradient directions in (0019,10BB..10BD)
//! (`_get_bvals_bvecs`).
//!
//! One departure from the original: in files with implicit VR it took the first *byte*
//! of the b-value element, which is never zero, so every implicit-VR 4D series (fMRI
//! included) got `.bval` / `.bvec` files. Here the value is parsed numerically.

use dicom_core::{Tag, VR};
use dicom_object::InMemDicomObject;

use super::generic::{self, Converted};
use crate::config::Settings;
use crate::dicom::read::Instance;
use crate::dicom::sort;
use crate::error::{Error, Result};
use crate::result::Diffusion;

/// Four-element tag whose first entry is the b-value.
const B_VALUE: Tag = Tag(0x0043, 0x1039);
const DIFFUSION_X: Tag = Tag(0x0019, 0x10bb);
const DIFFUSION_Y: Tag = Tag(0x0019, 0x10bc);
const DIFFUSION_Z: Tag = Tag(0x0019, 0x10bd);

/// `convert_ge.dicom_to_nifti`, for a series already cleared of duplicates and
/// localizers.
pub fn convert(instances: Vec<Instance>, settings: &Settings) -> Result<Converted> {
    let stacks = sort::group_stacks(instances)?;
    if stacks.len() <= 1 {
        return generic::convert(stacks.into_iter().flatten().collect(), settings);
    }
    let diffusion = if is_diffusion(&stacks) {
        Some(diffusion(&stacks)?)
    } else {
        None
    };
    let mut converted = generic::convert_4d(stacks)?;
    converted.diffusion = diffusion;
    Ok(converted)
}

/// The first value of a numeric element, whether typed or, in implicit-VR files,
/// left as backslash-separated text.
fn first_number(obj: &InMemDicomObject, tag: Tag) -> Option<f64> {
    let element = obj.get(tag)?;
    if matches!(element.vr(), VR::UN | VR::OB) {
        let bytes = element.to_bytes().ok()?;
        let text = String::from_utf8_lossy(&bytes);
        let first = text.split('\\').next()?;
        return first.trim_matches([' ', '\0']).parse().ok();
    }
    element.to_multi_float64().ok()?.first().copied()
}

/// `_is_diffusion_imaging`: some file has a non-zero b-value.
fn is_diffusion(stacks: &[Vec<Instance>]) -> bool {
    stacks
        .iter()
        .flatten()
        .any(|i| first_number(&i.obj, B_VALUE).is_some_and(|b| b.trunc() != 0.0))
}

/// `_get_bvals_bvecs`, from the first file of each time point.
fn diffusion(stacks: &[Vec<Instance>]) -> Result<Diffusion> {
    let mut bvals = Vec::with_capacity(stacks.len());
    let mut bvecs = Vec::with_capacity(stacks.len());
    for stack in stacks {
        let instance = &stack[0];
        let read = |tag: Tag, what: &str| {
            first_number(&instance.obj, tag).ok_or_else(|| Error::DicomRead {
                code: "UNSUPPORTED_DATA",
                message: format!("missing or unreadable {what} in a GE diffusion series"),
                path: Some(instance.header.path.clone()),
            })
        };
        let bval = read(B_VALUE, "b-value (0043,1039)")?;
        // Single precision, as in the original. x is reversed to agree with MRIcron.
        let vector = [
            -read(DIFFUSION_X, "gradient direction (0019,10BB)")? as f32,
            read(DIFFUSION_Y, "gradient direction (0019,10BC)")? as f32,
            read(DIFFUSION_Z, "gradient direction (0019,10BD)")? as f32,
        ];
        let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
        // The stored direction is scaled by the fraction of the nominal b-value in
        // use; undo that to get the b-value of the protocol and a unit direction.
        let (bval, vector) = if bval != 0.0 {
            let corrected = bval * f64::from(norm).powi(2);
            let unit = if norm != 0.0 {
                vector.map(|v| v / norm)
            } else {
                vector
            };
            (corrected, unit)
        } else {
            (bval, vector)
        };
        bvals.push(bval.round_ties_even());
        bvecs.push(vector.map(f64::from));
    }
    Ok(Diffusion { bvals, bvecs })
}
