//! What the public functions return.

use std::path::PathBuf;

use serde::Serialize;

use crate::dicom::sort::Affine;
use crate::error::Error;
use crate::naming::NameFields;
use crate::sidecar::Sidecar;
use crate::vendor::Vendor;

/// One DICOM series found by [`crate::scan`], described from its headers alone.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Series {
    pub uid: String,
    pub number: Option<i64>,
    pub description: Option<String>,
    /// See [`crate::naming::normalize`].
    pub description_normalized: String,
    pub protocol_name: Option<String>,
    pub sequence_name: Option<String>,
    pub modality: Option<String>,
    pub vendor: Vendor,
    /// Array shape expected from the headers: `[columns, rows, slices]`. The converted
    /// volume can differ (localizers removed, time points split out).
    pub shape: Vec<usize>,
    pub files: Vec<PathBuf>,
}

impl Series {
    pub fn name_fields(&self) -> NameFields {
        NameFields {
            series_number: self.number,
            series_description: self.description.clone(),
            series_uid: self.uid.clone(),
            protocol_name: self.protocol_name.clone(),
            sequence_name: self.sequence_name.clone(),
            modality: self.modality.clone(),
        }
    }
}

pub use niitrous_io::dtype::{DType, VoxelData, rgba_into_bytes};

/// Diffusion weighting, one entry per volume of a 4D series.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Diffusion {
    /// B-values in s/mm².
    pub bvals: Vec<f64>,
    /// Unit gradient directions; zero for unweighted volumes.
    pub bvecs: Vec<[f64; 3]>,
}

/// A converted series held in memory.
#[derive(Debug, Clone, PartialEq)]
pub struct Volume {
    pub data: VoxelData,
    /// `[x, y, z]` or `[x, y, z, t]`; `data` is in Fortran order over these axes.
    pub shape: Vec<usize>,
    /// Voxel-to-world transform (RAS millimetres), row-major.
    pub affine: Affine,
    /// Diffusion b-values, one per volume; `None` for non-diffusion data.
    pub bvals: Option<Vec<f64>>,
    /// Diffusion gradient directions, one per volume.
    pub bvecs: Option<Vec<[f64; 3]>>,
    /// Repetition and echo time in milliseconds, written to the NIfTI header.
    pub tr_te: Option<(f64, f64)>,
    pub meta: Sidecar,
}

/// The files written for one series.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Outputs {
    pub nifti: PathBuf,
    pub sidecar: Option<PathBuf>,
    pub bval: Option<PathBuf>,
    pub bvec: Option<PathBuf>,
}

/// How converting one series went. [`crate::convert`] returns one per series, so a
/// failure in one series never hides the others.
#[derive(Debug)]
pub struct SeriesOutcome {
    pub series: Series,
    pub result: Result<Outputs, Error>,
}
