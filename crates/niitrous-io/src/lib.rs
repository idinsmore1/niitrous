//! niitrous-io: reading and writing neuroimaging volumes.
//!
//! The DICOM-independent image I/O layer for niitrous: element types, voxel buffers,
//! affines, compression, NIfTI/Analyze/MGH files, reorientation, and resampling.
//! Designed as a Rust counterpart to [nibabel](https://nipy.org/nibabel/), with each
//! module noting the nibabel functions it ports.

pub mod affine;
pub mod compress;
pub mod dtype;
pub mod error;
pub mod extension;
pub mod fileio;
pub mod filename;
pub mod formats;
pub mod funcs;
pub mod header;
pub mod image;
pub mod nifti;
pub mod orient;
pub mod pool;
pub mod proxy;
pub mod resample;
pub mod scaling;

pub use affine::Affine;
pub use compress::{Compression, WriteOptions};
pub use dtype::{DType, VoxelData};
pub use error::{Error, Result};
pub use extension::Extension;
pub use formats::{load, save};
pub use header::{Endian, NiftiHeader};
pub use image::{Data, Header, Image};
pub use orient::Orientation;
pub use proxy::ArrayProxy;
pub use resample::Interpolation;
