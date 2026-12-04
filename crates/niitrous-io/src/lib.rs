//! niitrous-io: reading and writing neuroimaging volumes.
//!
//! The image layer under niitrous, independent of DICOM: element types and voxel
//! buffers, affines, compression, NIfTI files, reorientation and resampling. It is being
//! grown into a Rust counterpart of [nibabel](https://nipy.org/nibabel/); each module
//! names the nibabel functions it ports.

pub mod affine;
pub mod compress;
pub mod dtype;
pub mod error;
pub mod fileio;
pub mod filename;
pub mod nifti;
pub mod orient;
pub mod resample;
pub mod scaling;

pub use affine::Affine;
pub use compress::{Compression, WriteOptions};
pub use dtype::{DType, VoxelData};
pub use error::{Error, Result};
pub use orient::Orientation;
