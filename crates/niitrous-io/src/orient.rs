//! Voxel axis orientation.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Orientation {
    /// Reorient data and affine so voxels are stored left-anterior-superior (dicom2nifti's
    /// `reorient=True`).
    #[serde(rename = "LAS")]
    Las,
    /// Right-anterior-superior ("RAS+"): voxel axes run towards the patient's right,
    /// front and head. The default, and what most neuroimaging tools assume.
    #[serde(rename = "RAS")]
    Ras,
    /// Keep the slice order and axes as acquired (dicom2nifti's `reorient=False`).
    #[serde(rename = "native")]
    Native,
}
