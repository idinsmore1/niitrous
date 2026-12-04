//! Reading and writing image files: telling the format, then handing over to it.
//!
//! Ports `loadsave.load` and `loadsave.save`. The format of a file being read is told
//! from its content, as is its compression; the name only says where a two-file
//! image's other half is. The format of a file being written comes from its name.

pub mod nifti;

use std::path::Path;
use std::sync::Arc;

use crate::compress::{Source, WriteOptions};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::filename;
use crate::header::NiftiHeader;
use crate::image::{Header, Image};

/// Enough of a file to tell its format and hold any fixed-size header.
const SNIFF: usize = 544;

/// Reads an image. The voxel data stays in the file until it is asked for.
///
/// For a two-file image, either the `.hdr` or the `.img` file may be named.
pub fn load(path: &Path) -> Result<Image> {
    let parts = filename::split(path);
    // The header of a pair is in the `.hdr` file, whichever was named.
    let header_path = match filename::pair(path) {
        Some((header, _)) => header,
        None => path.to_owned(),
    };
    let source = Arc::new(open(&header_path)?);
    let mut head = vec![0u8; SNIFF];
    let have = source.read_up_to(0, &mut head)?;
    head.truncate(have);
    if have == 0 {
        return Err(Error::format(format!(
            "{}: the file is empty",
            header_path.display()
        )));
    }
    if NiftiHeader::sniff(&head).is_some() {
        return nifti::read(source, &head, &parts);
    }
    Err(Error::format(format!(
        "{}: not a file format niitrous reads",
        path.display()
    )))
}

/// Opens a file, with its name in any error.
pub(crate) fn open(path: &Path) -> Result<Source> {
    Source::open(path).map_err(|e| {
        Error::Io(std::io::Error::new(
            e.kind(),
            format!("{}: {e}", path.display()),
        ))
    })
}

/// Writes an image. The extension chooses the format (`.nii` for single-file NIfTI,
/// `.hdr` or `.img` for a NIfTI pair) and the suffix after it the compression (`.gz`,
/// `.zst`, or none); `options.compression` is not consulted.
///
/// A lazy image is written from its file without rescaling: the stored values and the
/// header's scaling are copied as they are. An image in memory is written in its own
/// element type, unscaled.
pub fn save(image: &Image, path: &Path, options: &WriteOptions) -> Result<()> {
    save_as(image, path, options, None)
}

/// [`save`], storing the voxels as `dtype`. Values that do not fit get a slope and
/// intercept in the header, as nibabel gives them ([`crate::scaling::to_stored`]).
pub fn save_as(
    image: &Image,
    path: &Path,
    options: &WriteOptions,
    dtype: Option<DType>,
) -> Result<()> {
    let parts = filename::split(path);
    match (&image.header, parts.kind().as_str()) {
        (Header::Nifti(_), ".nii" | ".hdr" | ".img") => nifti::write(image, &parts, options, dtype),
        (_, other) => Err(Error::format(format!(
            "{}: cannot tell an image format from the extension '{other}'",
            path.display()
        ))),
    }
}
