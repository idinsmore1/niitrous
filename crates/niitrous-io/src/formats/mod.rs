//! Reading and writing image files: detecting the format and dispatching to its handler.
//!
//! Ports `loadsave.load` and `loadsave.save`. When reading, format and compression are
//! detected from file contents; the filename is only used to locate the companion file
//! of a two-file image. When writing, the format is determined from the filename.

pub mod analyze;
pub mod mgh;
pub mod nifti;

use std::path::Path;
use std::sync::Arc;

use crate::affine::close;
use crate::compress::{Source, WriteOptions};
use crate::dtype::{DType, VoxelData};
use crate::error::{Error, Result};
use crate::filename;
use crate::header::{AnalyzeHeader, MghHeader, NiftiHeader};
use crate::image::{Data, Header, Image};
use crate::scaling;

/// Enough leading bytes to detect the file format and hold any fixed-size header.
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
    if MghHeader::sniff(&head) {
        return mgh::read(source, &head);
    }
    if AnalyzeHeader::sniff(&head) {
        return analyze::read(&head, &parts);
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

/// Writes an image. The extension chooses the format and the suffix after it the
/// compression (`.gz`, `.zst`, or none); `options.compression` is not consulted.
///
/// | extension | format |
/// |---|---|
/// | `.nii` | single-file NIfTI, version 2 if the header is NIfTI-2 |
/// | `.hdr`, `.img` | Analyze if the header is Analyze, SPM99 or SPM2, else a NIfTI pair |
/// | `.mgh`, `.mgz` | FreeSurfer MGH; `.mgz` is gzipped |
///
/// A header of another format is converted ([`Header::convert`]).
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
    crate::pool::install(options.threads, || write_as(image, path, options, dtype))?
}

fn write_as(
    image: &Image,
    path: &Path,
    options: &WriteOptions,
    dtype: Option<DType>,
) -> Result<()> {
    let parts = filename::split(path);
    let current = image.header.format();
    let format = match (parts.kind().as_str(), &image.header) {
        (".nii", Header::Nifti(_)) => current,
        (".nii", _) => "nifti1",
        (".hdr" | ".img", Header::Mgh(_)) => "nifti1",
        (".hdr" | ".img", _) => current,
        (".mgh" | ".mgz", _) => "mgh",
        (other, _) => {
            return Err(Error::format(format!(
                "{}: cannot tell an image format from the extension '{other}'",
                path.display()
            )));
        }
    };
    let (header, data) = prepare(image, format, dtype)?;
    match header {
        Header::Nifti(header) => nifti::write(header, &data, &image.extensions, &parts, options),
        Header::Analyze(header) => analyze::write(&header, &data, &image.affine, &parts, options),
        Header::Mgh(header) => mgh::write(&header, data, &parts, options),
    }
}

/// The header to write for `image` in `format`, and the voxels to write under it.
fn prepare(image: &Image, format: &str, dtype: Option<DType>) -> Result<(Header, VoxelData)> {
    // `None` leaves the header's scaling as it is.
    let (data, scaling) = match (image.data(), dtype) {
        // Straight from the file: the stored values with the scaling that goes with
        // them. Nothing is recomputed, so nothing is lost.
        (Data::Lazy(proxy), dtype) if dtype.is_none_or(|d| d == proxy.dtype()) => {
            (proxy.read_unscaled()?, None)
        }
        (Data::Lazy(proxy), Some(dtype)) => {
            let stored = scaling::to_stored(&proxy.read()?, dtype)?;
            (stored.data, Some(stored.scaling))
        }
        (Data::Loaded(data), None) => (VoxelData::clone(data), Some(None)),
        (Data::Loaded(data), Some(dtype)) => {
            let stored = scaling::to_stored(data, dtype)?;
            (stored.data, Some(stored.scaling))
        }
        (Data::Lazy(_), None) => unreachable!("covered by the first arm"),
    };
    let mut header = if image.header.format() == format {
        let mut header = image.header.clone();
        header.set_dtype(data.dtype())?;
        if let Some(scaling) = scaling {
            header.set_slope_inter(scaling)?;
        }
        header
    } else {
        let scaling = match (scaling, image.proxy()) {
            (Some(scaling), _) => scaling,
            (None, Some(proxy)) => proxy.is_scaled().then(|| (proxy.slope(), proxy.inter())),
            (None, None) => None,
        };
        image.header.convert_as(format, data.dtype(), scaling)?
    };
    header.set_shape(image.shape())?;
    // Only touch the stored transforms if they no longer say what the image says.
    if !close(&header.best_affine(), &image.affine, 0.0) {
        header.set_affine(&image.affine);
    }
    Ok((header, data))
}
