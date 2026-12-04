//! niitrous: fast DICOM to NIfTI conversion.
//!
//! A Rust rewrite of [dicom2nifti](https://github.com/icometrix/dicom2nifti). This crate
//! is the engine; `niitrous-py` exposes it to Python and `niitrous-cli` to the shell.
//!
//! Three entry points:
//! - [`scan`] lists the series in the input without decoding pixels.
//! - [`read`] converts one series in memory.
//! - [`convert`] converts every series and writes NIfTI files and sidecars.
//!
//! Status: classic and enhanced series convert through the vendor-neutral path, which
//! covers anatomical data from every vendor, and Siemens, GE and Philips 4D and
//! diffusion series through their own. With `resample` on, gantry-tilted volumes and
//! series with uneven slice spacing are resampled onto an orthogonal grid.

pub mod config;
pub mod dicom;
pub mod error;
pub mod naming;
pub mod result;
pub mod sidecar;
pub mod vendor;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

pub use config::Settings;
use config::{Compression, OnError, Orientation};
use dicom::read::{self, Header};
pub use error::{Error, Result, ValidationCode, ValidationError};
pub use niitrous_io::{each_voxel_type, map_voxel_type, nifti, resample};
pub use result::{DType, Outputs, Series, SeriesOutcome, Volume, VoxelData};
use sidecar::Provenance;
pub use vendor::Vendor;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Whether this build can decode JPEG 2000 and JPEG-LS (the `codecs` feature).
pub const HAS_CODECS: bool = cfg!(feature = "codecs");

/// Runs `work` on a pool of `threads` workers, or on the shared pool when `threads` is 0.
fn in_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> Result<T> {
    if threads == 0 {
        return Ok(work());
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| Error::Config(format!("cannot start {threads} threads: {e}")))?;
    Ok(pool.install(work))
}

fn no_dicom_files(sources: &[PathBuf]) -> Error {
    let shown: Vec<String> = sources
        .iter()
        .take(3)
        .map(|p| p.display().to_string())
        .collect();
    Error::DicomRead {
        code: "NO_DICOM_FILES_FOUND",
        message: format!("no imaging DICOM files found in {}", shown.join(", ")),
        path: sources.first().cloned(),
    }
}

/// Groups headers by SeriesInstanceUID, in order of first appearance.
fn group_series(headers: Vec<Header>) -> Vec<Series> {
    let mut groups: Vec<(String, Vec<Header>)> = Vec::new();
    for header in headers {
        let uid = header.series_uid.clone().unwrap_or_default();
        match groups.iter_mut().find(|(existing, _)| *existing == uid) {
            Some((_, members)) => members.push(header),
            None => groups.push((uid, vec![header])),
        }
    }
    groups
        .into_iter()
        .map(|(uid, members)| {
            let first = &members[0];
            let slices = if members.len() == 1 {
                first.frames
            } else {
                members.len()
            };
            let mut series = Series {
                uid,
                number: first.series_number,
                description: first.series_description.clone(),
                description_normalized: String::new(),
                protocol_name: first.protocol_name.clone(),
                sequence_name: first.sequence_name.clone(),
                modality: first.modality.clone(),
                vendor: Vendor::detect(first),
                shape: vec![first.columns, first.rows, slices],
                files: members.iter().map(|h| h.path.clone()).collect(),
            };
            series.description_normalized = series.name_fields().description_normalized();
            series
        })
        .collect()
}

fn scan_series(sources: &[PathBuf], settings: &Settings) -> Result<Vec<Series>> {
    let files = read::collect_files(sources)?;
    let headers = read::read_headers(&files, settings.read_force);
    if headers.is_empty() {
        return Err(no_dicom_files(sources));
    }
    Ok(group_series(headers))
}

/// The directory shared by all files of a series, for the sidecar's `source`.
fn common_directory(files: &[PathBuf]) -> String {
    let mut common: Option<&Path> = files.first().and_then(|f| f.parent());
    for file in files {
        while let Some(dir) = common {
            if file.starts_with(dir) {
                break;
            }
            common = dir.parent();
        }
    }
    common
        .map(|dir| dir.display().to_string())
        .unwrap_or_default()
}

/// Converts one scanned series to a [`Volume`]: read, convert, reorient, describe.
fn convert_series(series: &Series, settings: &Settings) -> Result<Volume> {
    let instances = read::read_instances(&series.files)?;
    let converted = vendor::convert(instances, settings)?;

    // As in dicom2nifti, asking for resampling implies reorientation (there to LAS).
    let target = match settings.orientation {
        Orientation::Native if settings.resample => Orientation::Ras,
        other => other,
    };
    let (data, shape, affine) =
        nifti::reorient::reorient(converted.data, &converted.shape, converted.affine, target)?;
    // Gantry-tilted volumes are straightened after reorientation.
    let (data, shape, affine) = if settings.resample && !nifti::reorient::is_orthogonal(&affine) {
        let &[x, y, z] = shape.as_slice() else {
            return Err(Error::Unsupported {
                code: "UNSUPPORTED_DATA",
                message: "only 3D volumes can be resampled; set `resample` to false to \
                          convert this tilted 4D series as it is"
                    .into(),
            });
        };
        let image = resample::Image {
            data: &data,
            shape: [x, y, z],
            affine: &affine,
        };
        let (data, shape, affine) = resample::resample(
            &[image],
            None,
            settings.resample_padding,
            settings.resample_spline_order,
        )?;
        // The new grid keeps x and y but may point z the other way.
        nifti::reorient::reorient(data, &shape, affine, target)?
    } else {
        (data, shape, affine)
    };

    let provenance = Provenance {
        version: VERSION.to_owned(),
        vendor: series.vendor,
        orientation: target,
        shape: shape.clone(),
        dtype: data.dtype().name().to_owned(),
        n_files: converted.instances.len(),
        source: common_directory(&series.files),
    };
    let objects: Vec<_> = converted.instances.iter().map(|i| &i.obj).collect();
    let meta = sidecar::build(
        provenance,
        series.description_normalized.clone(),
        &objects,
        settings,
    );
    let (bvals, bvecs) = match converted.diffusion {
        Some(diffusion) => (Some(diffusion.bvals), Some(diffusion.bvecs)),
        None => (None, None),
    };
    Ok(Volume {
        data,
        shape,
        affine,
        bvals,
        bvecs,
        tr_te: converted.tr_te,
        meta,
    })
}

/// Lists the DICOM series under `sources` (directories are walked recursively; files
/// are taken as given). Reads headers only.
pub fn scan(sources: &[PathBuf], settings: &Settings) -> Result<Vec<Series>> {
    settings.validate()?;
    in_pool(settings.threads, || scan_series(sources, settings))?
}

/// Converts one series to an in-memory [`Volume`]. `series_uid` selects the series when
/// `sources` holds more than one; with several series and no selection this is an error.
pub fn read(sources: &[PathBuf], series_uid: Option<&str>, settings: &Settings) -> Result<Volume> {
    settings.validate()?;
    in_pool(settings.threads, || {
        let mut all = scan_series(sources, settings)?;
        let series = match series_uid {
            Some(uid) => {
                all.into_iter()
                    .find(|s| s.uid == uid)
                    .ok_or_else(|| Error::DicomRead {
                        code: "NO_DICOM_FILES_FOUND",
                        message: format!("no series with SeriesInstanceUID {uid} in the input"),
                        path: None,
                    })?
            }
            None if all.len() == 1 => all.remove(0),
            None => {
                let listing: Vec<String> = all
                    .iter()
                    .map(|s| format!("{} ({})", s.uid, s.description_normalized))
                    .collect();
                return Err(Error::Unsupported {
                    code: "UNSUPPORTED_DATA",
                    message: format!(
                        "the input holds {} series; choose one with `series`: {}",
                        all.len(),
                        listing.join(", ")
                    ),
                });
            }
        };
        convert_series(&series, settings)
    })?
}

/// Writes a volume as `<stem><extension>` in `out_dir`, with its sidecar if enabled and,
/// for diffusion data, `<stem>.bval` and `<stem>.bvec`.
pub fn write_volume(
    volume: &Volume,
    out_dir: &Path,
    stem: &str,
    settings: &Settings,
) -> Result<Outputs> {
    let nifti = out_dir.join(format!("{stem}{}", settings.compression.extension()));
    let image = nifti::write::Image {
        dtype: volume.data.dtype(),
        bytes: volume.data.as_bytes(),
        shape: &volume.shape,
        affine: &volume.affine,
        tr_te: volume.tr_te,
    };
    nifti::write::write(&nifti, &image, &settings.write_options())?;
    let sidecar = if settings.sidecar {
        let path = out_dir.join(format!("{stem}.json"));
        let file = std::io::BufWriter::new(std::fs::File::create(&path)?);
        serde_json::to_writer_pretty(file, &volume.meta)
            .map_err(|e| Error::Io(std::io::Error::other(e)))?;
        Some(path)
    } else {
        None
    };
    let (bval, bvec) = match (&volume.bvals, &volume.bvecs) {
        (Some(bvals), Some(bvecs)) => {
            let (bval, bvec) = (
                out_dir.join(format!("{stem}.bval")),
                out_dir.join(format!("{stem}.bvec")),
            );
            nifti::write::write_bval(&bval, bvals)?;
            nifti::write::write_bvec(&bvec, bvecs)?;
            (Some(bval), Some(bvec))
        }
        _ => (None, None),
    };
    Ok(Outputs {
        nifti,
        sidecar,
        bval,
        bvec,
    })
}

/// Output file stems for each series, made unique within the run.
fn output_stems(series: &[Series], template: &str) -> Result<Vec<String>> {
    let mut used = HashSet::new();
    series
        .iter()
        .map(|s| {
            let base = naming::render(template, &s.name_fields()).map_err(Error::Config)?;
            let mut stem = base.clone();
            let mut suffix = 2;
            while !used.insert(stem.clone()) {
                stem = format!("{base}_{suffix}");
                suffix += 1;
            }
            Ok(stem)
        })
        .collect()
}

/// Splits an output path that names a NIfTI file (`.nii` or `.nii.gz`) into its
/// directory, stem and compression. None for anything else, which is a directory.
fn file_target(out: &Path) -> Option<(PathBuf, String, Compression)> {
    if out.is_dir() {
        return None;
    }
    let name = out.file_name()?.to_str()?;
    let lower = name.to_ascii_lowercase();
    let (compression, extension) = if lower.ends_with(".nii.gz") {
        (Compression::Gzip, ".nii.gz")
    } else if lower.ends_with(".nii") {
        (Compression::None, ".nii")
    } else {
        return None;
    };
    let stem = &name[..name.len() - extension.len()];
    if stem.is_empty() {
        return None;
    }
    let dir = out.parent().unwrap_or(Path::new("")).to_path_buf();
    Some((dir, stem.to_owned(), compression))
}

/// Converts every series under `sources`, in parallel across series.
///
/// `out` is a directory, where files are named by `settings.output_naming`, or the path
/// of one `.nii` / `.nii.gz` file. A file path needs `sources` to hold exactly one
/// series; its extension decides the compression, and the sidecar and diffusion files
/// go next to it under the same name.
///
/// The outer `Result` is for failures that prevent starting at all. Per-series failures
/// are reported in each [`SeriesOutcome`], unless `settings.on_error` is `raise`, in
/// which case the first failure is returned.
pub fn convert(sources: &[PathBuf], out: &Path, settings: &Settings) -> Result<Vec<SeriesOutcome>> {
    convert_with_progress(sources, out, settings, &|_, _| {})
}

/// [`convert`], calling `progress(done, total)` as each series finishes. The calls come
/// from worker threads, in completion order.
pub fn convert_with_progress(
    sources: &[PathBuf],
    out: &Path,
    settings: &Settings,
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<Vec<SeriesOutcome>> {
    settings.validate()?;
    let target = file_target(out);
    let for_file;
    let settings = match &target {
        Some((_, _, compression)) => {
            for_file = Settings {
                compression: *compression,
                ..settings.clone()
            };
            &for_file
        }
        None => settings,
    };
    in_pool(settings.threads, || {
        let all = scan_series(sources, settings)?;
        let (out_dir, stems) = match &target {
            Some((dir, stem, _)) => {
                if all.len() != 1 {
                    return Err(Error::Unsupported {
                        code: "UNSUPPORTED_DATA",
                        message: format!(
                            "the input holds {} series, which cannot all be written to {}; \
                             give an output directory, or an input with one series",
                            all.len(),
                            out.display()
                        ),
                    });
                }
                (dir.as_path(), vec![stem.clone()])
            }
            None => (out, output_stems(&all, &settings.output_naming)?),
        };
        if !out_dir.as_os_str().is_empty() {
            std::fs::create_dir_all(out_dir)?;
        }
        let done = AtomicUsize::new(0);
        let results: Vec<Result<Outputs>> = all
            .par_iter()
            .zip(&stems)
            .map(|(series, stem)| {
                let result = convert_series(series, settings)
                    .and_then(|volume| write_volume(&volume, out_dir, stem, settings));
                progress(done.fetch_add(1, Ordering::Relaxed) + 1, all.len());
                result
            })
            .collect();
        let mut outcomes = Vec::with_capacity(all.len());
        for (series, result) in all.into_iter().zip(results) {
            match result {
                Err(error) if settings.on_error == OnError::Raise => return Err(error),
                result => outcomes.push(SeriesOutcome { series, result }),
            }
        }
        Ok(outcomes)
    })?
}
