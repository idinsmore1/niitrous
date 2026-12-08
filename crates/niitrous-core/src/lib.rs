//! niitrous: fast DICOM to NIfTI conversion.
//!
//! A Rust rewrite of [dicom2nifti](https://github.com/icometrix/dicom2nifti). This crate
//! is the core conversion engine. `niitrous-py` exposes it to Python, and `niitrous-cli`
//! provides the command-line interface.
//!
//! Three entry points:
//! - [`scan`] lists the series in the input without decoding pixels.
//! - [`read`] converts one series in memory.
//! - [`convert`] converts every series and writes NIfTI files and sidecars.
//!
//! Status: Classic and enhanced anatomical series from all vendors use the
//! vendor-neutral path, while Siemens, GE, and Philips 4D and diffusion series use
//! vendor-specific converters. When `resample` is enabled, gantry-tilted volumes and
//! series with uneven slice spacing are resampled onto an orthogonal grid.

pub mod config;
pub mod dicom;
pub mod error;
pub mod naming;
pub mod reference;
pub mod result;
pub mod sidecar;
pub mod vendor;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

pub use config::Settings;
use config::{Compression, LogLevel, OnError, Orientation};
use dicom::read::{self, Header};
pub use error::{Error, Result, ValidationCode, ValidationError};
pub use niitrous_io::{each_voxel_type, map_voxel_type, nifti, resample};
pub use result::{DType, Outputs, Series, SeriesOutcome, Volume, VoxelData};
use sidecar::Provenance;
pub use vendor::Vendor;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Whether this build can decode JPEG 2000 and JPEG-LS (the `codecs` feature).
pub const HAS_CODECS: bool = cfg!(feature = "codecs");

/// Runs `work` on `threads` workers; 0 is the process default
/// ([`niitrous_io::pool::set_threads`], else one per core).
fn in_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> Result<T> {
    niitrous_io::pool::install(threads, work).map_err(|e| Error::Config(e.to_string()))
}

fn no_dicom_files(sources: &[PathBuf], skipped: &[read::Skipped]) -> Error {
    let shown: Vec<String> = sources
        .iter()
        .take(3)
        .map(|p| p.display().to_string())
        .collect();
    Error::DicomRead {
        code: "NO_DICOM_FILES_FOUND",
        message: match skipped.first() {
            Some(s) => format!(
                "no imaging DICOM files found in {} ({} skipped; first: {}: {})",
                shown.join(", "),
                skipped.len(),
                s.path.display(),
                s.reason
            ),
            None => format!("no imaging DICOM files found in {}", shown.join(", ")),
        },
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
    let (headers, skipped) = read::read_headers(&files, settings.read_force);
    if headers.is_empty() {
        return Err(no_dicom_files(sources, &skipped));
    }
    for s in &skipped {
        let level = if s.non_imaging {
            LogLevel::Info
        } else {
            LogLevel::Warning
        };
        if settings.log_level >= level {
            let label = if s.non_imaging { "info" } else { "warning" };
            eprintln!("{label}: skipped {}: {}", s.path.display(), s.reason);
        }
    }
    Ok(group_series(headers))
}

/// Returns the common parent directory of all files in a series, used for the sidecar's
/// `source` field.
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

/// Converts a single scanned series into a [`Volume`] by reading instances, assembling
/// pixels, reorienting, and building sidecar metadata.
fn convert_series(series: &Series, settings: &Settings) -> Result<Volume> {
    let instances = read::read_instances(&series.files)?;
    let converted = vendor::convert(instances, settings)?;

    // Matching dicom2nifti, enabling resampling implies reorientation (dicom2nifti targets LAS; niitrous defaults to RAS).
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
                message: "only 3D volumes can be resampled. Set `resample` to false to \
                          convert this tilted 4D series without resampling."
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
        // The resampled grid preserves the x and y axes but may invert z.
        nifti::reorient::reorient(data, &shape, affine, target)?
    } else {
        (data, shape, affine)
    };
    let data = if settings.narrow_dtype {
        dicom::pixels::narrow(data)
    } else {
        data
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
    let reference_dicom = if settings.reference_dicom {
        match converted.instances.first() {
            Some(first) => Some(reference::build(&first.obj, settings)?),
            None => None,
        }
    } else {
        None
    };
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
        rescale: dicom::pixels::uniform_rescale(&converted.instances),
        meta,
        reference_dicom,
    })
}

/// Lists the DICOM series found under `sources`, recursively scanning directories and
/// inspecting individual files directly. Reads headers only.
pub fn scan(sources: &[PathBuf], settings: &Settings) -> Result<Vec<Series>> {
    settings.validate()?;
    in_pool(settings.threads, || scan_series(sources, settings))?
}

/// Converts a single series to an in-memory [`Volume`]. Pass `series_uid` to select a
/// specific series when `sources` contains more than one. Returns an error if multiple
/// series are found and `series_uid` is `None`.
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
                        "input contains {} series. Specify one with `series_uid`: {}",
                        all.len(),
                        listing.join(", ")
                    ),
                });
            }
        };
        convert_series(&series, settings)
    })?
}

/// Writes a volume as `<stem><extension>` in `out_dir`, with its sidecar
/// (`<sidecar_stem>.json`) and reference DICOM (`<reference_stem>.dcm`) if enabled and,
/// for diffusion data, `<stem>.bval` and `<stem>.bvec`.
pub fn write_volume(
    volume: &Volume,
    out_dir: &Path,
    stem: &str,
    sidecar_stem: &str,
    reference_stem: &str,
    settings: &Settings,
) -> Result<Outputs> {
    let nifti = out_dir.join(format!("{stem}{}", settings.compression.extension()));
    let packed = dicom::pixels::Floats::of(&volume.data).and_then(|floats| {
        dicom::pixels::pack_for_write(floats, volume.rescale, settings.integer_scaling)
    });
    let (data, scaling) = match &packed {
        Some((data, scaling)) => (data, Some(*scaling)),
        None => (&volume.data, None),
    };
    let image = nifti::write::Image {
        dtype: data.dtype(),
        bytes: data.as_bytes(),
        shape: &volume.shape,
        affine: &volume.affine,
        tr_te: volume.tr_te,
        scaling,
    };
    nifti::write::write(&nifti, &image, &settings.write_options())?;
    let sidecar = if settings.sidecar {
        let path = out_dir.join(format!("{sidecar_stem}.json"));
        let file = std::io::BufWriter::new(std::fs::File::create(&path)?);
        serde_json::to_writer_pretty(file, &volume.meta)
            .map_err(|e| Error::Io(std::io::Error::other(e)))?;
        Some(path)
    } else {
        None
    };
    let reference_dicom = match &volume.reference_dicom {
        Some(bytes) if settings.reference_dicom => {
            let path = out_dir.join(format!("{reference_stem}.dcm"));
            std::fs::write(&path, bytes)?;
            Some(path)
        }
        _ => None,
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
        reference_dicom,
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

/// Splits an explicit NIfTI output path (`.nii` or `.nii.gz`) into its parent
/// directory, filename stem, and compression mode. Returns `None` if `out` should be
/// treated as an output directory.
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
/// `out` may be either a directory (naming files with `settings.output_naming`) or a
/// single `.nii` / `.nii.gz` file path. When `out` is a file path, `sources` must
/// contain exactly one series. The file extension determines compression, and
/// sidecar/diffusion files are written alongside it with the same stem.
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
                            "input contains {} series and cannot be written to a single file ({}). \
                             Specify an output directory or provide an input with only one series.",
                            all.len(),
                            out.display()
                        ),
                    });
                }
                (dir.as_path(), vec![stem.clone()])
            }
            None => (out, output_stems(&all, &settings.output_naming)?),
        };
        let companion_stems = |template: &Option<String>| match template {
            Some(template) => output_stems(&all, template),
            None => Ok(stems.clone()),
        };
        let sidecar_stems = companion_stems(&settings.sidecar_naming)?;
        let reference_stems = companion_stems(&settings.reference_naming)?;
        if !out_dir.as_os_str().is_empty() {
            std::fs::create_dir_all(out_dir)?;
        }
        let done = AtomicUsize::new(0);
        let results: Vec<Result<Outputs>> = all
            .par_iter()
            .zip(&stems)
            .zip(&sidecar_stems)
            .zip(&reference_stems)
            .map(|(((series, stem), sidecar_stem), reference_stem)| {
                let result = convert_series(series, settings).and_then(|volume| {
                    write_volume(
                        &volume,
                        out_dir,
                        stem,
                        sidecar_stem,
                        reference_stem,
                        settings,
                    )
                });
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
