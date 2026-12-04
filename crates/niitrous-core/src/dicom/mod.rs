//! Reading, grouping, sorting and validating DICOM input. Ports the non-vendor parts
//! of `common.py` and the series grouping in `convert_dir.py`.

pub mod pixels;
pub mod read;
pub mod sort;
pub mod validate;
