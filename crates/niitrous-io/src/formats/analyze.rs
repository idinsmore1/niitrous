//! Analyze 7.5 images, and the SPM99 and SPM2 variants: a `.hdr` and an `.img` file.
//!
//! Ports `analyze.AnalyzeImage`, `spm99analyze.Spm99AnalyzeImage` and
//! `spm2analyze.Spm2AnalyzeImage`. Like nibabel's `load`, every Analyze file is read as
//! SPM2, the most permissive reading of the shared layout.
//!
//! SPM keeps the affine in a `.mat` file beside the image, since the header has no
//! room for one. Those are written here, and read back, in MATLAB's version 4 format,
//! as nibabel writes them. A `.mat` file in the version 5 format SPM itself writes is
//! not read: the affine then comes from the header alone.

use std::path::Path;
use std::sync::Arc;

use super::nifti::options_for;
use crate::affine::{Affine, IDENTITY, multiply};
use crate::compress::{self, Source, WriteOptions};
use crate::dtype::VoxelData;
use crate::error::{Error, Result};
use crate::filename::Parts;
use crate::header::analyze::Flavor;
use crate::header::{AnalyzeHeader, Endian};
use crate::image::{Header, Image};
use crate::proxy::ArrayProxy;

/// A `.mat` file larger than this is not one of ours.
const MAX_MAT: usize = 1 << 20;

fn not_a_pair(parts: &Parts) -> Error {
    Error::format(format!(
        "{}: an Analyze image is a `.hdr` and an `.img` file, and the name is neither",
        parts.path().display()
    ))
}

/// The matrices named in a MATLAB version 4 file of double-precision 4x4 matrices.
fn mat_matrices(bytes: &[u8]) -> Vec<(String, Affine)> {
    let mut found = Vec::new();
    let mut at = 0;
    while at + 20 <= bytes.len() {
        let word = |i: usize, big: bool| {
            let raw: [u8; 4] = bytes[at + 4 * i..at + 4 * i + 4]
                .try_into()
                .expect("sized slice");
            if big {
                i32::from_be_bytes(raw)
            } else {
                i32::from_le_bytes(raw)
            }
        };
        // The type is at most 4052, so its byte order shows in its size.
        let big = !(0..=4052).contains(&word(0, false));
        let (kind, rows, columns, imaginary, name_len) = (
            word(0, big),
            word(1, big),
            word(2, big),
            word(3, big),
            word(4, big),
        );
        if !(0..=4052).contains(&kind) || rows < 0 || columns < 0 || name_len < 1 {
            break;
        }
        let width = match kind / 10 % 10 {
            0 => 8,
            1 | 2 => 4,
            3 | 4 => 2,
            5 => 1,
            _ => break,
        };
        let name_at = at + 20;
        let data_at = name_at + name_len as usize;
        let count = rows as usize * columns as usize;
        let end = data_at + count * width * if imaginary != 0 { 2 } else { 1 };
        if end > bytes.len() {
            break;
        }
        let name: String = bytes[name_at..data_at]
            .iter()
            .take_while(|&&b| b != 0)
            .map(|&b| b as char)
            .collect();
        // Full, real, double precision, and the right shape.
        if kind % 1000 == 0 && imaginary == 0 && (rows, columns) == (4, 4) {
            let value = |i: usize| {
                let raw: [u8; 8] = bytes[data_at + 8 * i..data_at + 8 * i + 8]
                    .try_into()
                    .expect("sized slice");
                if big {
                    f64::from_be_bytes(raw)
                } else {
                    f64::from_le_bytes(raw)
                }
            };
            // Stored a column at a time.
            let matrix: Affine = std::array::from_fn(|r| std::array::from_fn(|c| value(4 * c + r)));
            found.push((name, matrix));
        }
        at = end;
    }
    found
}

/// The translation between MATLAB's voxel (1, 1, 1) and voxel (0, 0, 0).
fn shift(by: f64) -> Affine {
    let mut affine = IDENTITY;
    for row in affine.iter_mut().take(3) {
        row[3] = by;
    }
    affine
}

const X_FLIP: Affine = [
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// The affine in the `.mat` file beside an image, if there is one niitrous can read
/// (`Spm99AnalyzeImage.from_file_map`).
fn read_mat(path: &Path) -> Option<Affine> {
    let source = Source::open(path).ok()?;
    let mut bytes = vec![0u8; MAX_MAT];
    let have = source.read_up_to(0, &mut bytes).ok()?;
    let matrices = mat_matrices(&bytes[..have]);
    let named = |name: &str| matrices.iter().find(|(n, _)| n == name).map(|(_, m)| *m);
    // `mat` includes the left-right flip, and wins; `M` leaves it out.
    let affine = named("mat").or_else(|| named("M").map(|m| multiply(&X_FLIP, &m)))?;
    Some(multiply(&affine, &shift(1.0)))
}

/// The bytes of a version 4 `.mat` file holding `M` and `mat`, as nibabel writes it.
fn mat_bytes(affine: &Affine) -> Vec<u8> {
    let mat = multiply(affine, &shift(-1.0));
    let m = multiply(&X_FLIP, &mat);
    let mut out = Vec::new();
    for (name, matrix) in [("M", m), ("mat", mat)] {
        for word in [0i32, 4, 4, 0, name.len() as i32 + 1] {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out.extend_from_slice(name.as_bytes());
        out.push(0);
        for c in 0..4 {
            for row in &matrix {
                out.extend_from_slice(&row[c].to_le_bytes());
            }
        }
    }
    out
}

/// Reads the image whose `.hdr` file starts with `head`. `parts` is the name of the
/// file that was asked for.
pub fn read(head: &[u8], parts: &Parts) -> Result<Image> {
    let header = AnalyzeHeader::parse(head, Flavor::Spm2)?;
    if !matches!(parts.kind().as_str(), ".hdr" | ".img") {
        return Err(not_a_pair(parts));
    }
    let source = Arc::new(super::open(&parts.with_extension(".img"))?);
    let proxy = ArrayProxy::new(
        source,
        header.dtype()?,
        header.shape()?,
        header.data_offset(),
        !header.endian.is_native(),
        header.slope_inter(),
    )?;
    let affine = read_mat(&parts.with_extension(".mat")).unwrap_or_else(|| header.best_affine());
    Ok(Image::lazy(
        Header::Analyze(header),
        affine,
        proxy,
        Vec::new(),
    ))
}

/// Writes voxels under `header` to the `.hdr` and `.img` files `parts` names, and for
/// the SPM flavours the affine to a `.mat` file beside them.
pub fn write(
    header: &AnalyzeHeader,
    data: &VoxelData,
    affine: &Affine,
    parts: &Parts,
    options: &WriteOptions,
) -> Result<()> {
    if !matches!(parts.kind().as_str(), ".hdr" | ".img") {
        return Err(not_a_pair(parts));
    }
    let mut header = header.with_endian(Endian::NATIVE);
    header.set_data_offset(0);
    let write = |extension: &str, bytes: &[u8]| {
        let path = parts.with_extension(extension);
        compress::write_file(&path, &[bytes], &options_for(&path, options))
    };
    write(".hdr", &header.to_bytes())?;
    write(".img", data.as_bytes())?;
    if header.flavor != Flavor::Analyze {
        write(".mat", &mat_bytes(affine))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::affine::close;
    use crate::dtype::DType;

    const AFFINE: Affine = [
        [0.0, -2.0, 0.0, 30.0],
        [3.0, 0.0, 0.0, -20.0],
        [0.0, 0.0, 4.0, 10.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    fn image(format: &str) -> Image {
        let data = VoxelData::I16((0..24).map(|i| i * 5 - 40).collect());
        let mut image = Image::new(data, &[2, 3, 4], AFFINE).unwrap();
        image.header = Header::new(format).unwrap();
        image
    }

    #[test]
    fn mat_files_round_trip() {
        let bytes = mat_bytes(&AFFINE);
        let found = mat_matrices(&bytes);
        assert_eq!(found.len(), 2);
        assert_eq!((found[0].0.as_str(), found[1].0.as_str()), ("M", "mat"));
        assert_eq!(multiply(&found[1].1, &shift(1.0)), AFFINE);
        assert!(mat_matrices(b"MATLAB 5.0 MAT-file, Platform: GLNXA64").is_empty());
    }

    #[test]
    fn spm_keeps_the_affine_and_analyze_cannot() {
        let dir = tempfile::tempdir().unwrap();
        for (format, name) in [
            ("spm2", "a.img"),
            ("spm99", "b.hdr.gz"),
            ("analyze", "c.img"),
        ] {
            let original = image(format);
            let path = dir.path().join(name);
            original.save(&path, &WriteOptions::default()).unwrap();
            let loaded = Image::load(&path).unwrap();
            assert_eq!(
                loaded.header.format(),
                "spm2",
                "every Analyze file reads as SPM2"
            );
            assert_eq!(loaded.shape(), [2, 3, 4]);
            assert_eq!(loaded.dtype(), DType::I16);
            assert_eq!(loaded.read().unwrap(), original.read().unwrap());
            if format == "analyze" {
                assert_eq!(loaded.header.zooms(), [3.0, 2.0, 4.0]);
                assert!(!close(&loaded.affine, &AFFINE, 1e-6));
            } else {
                assert!(close(&loaded.affine, &AFFINE, 1e-12), "{format}");
            }
        }
    }

    #[test]
    fn scaling_goes_where_the_flavour_has_room() {
        let dir = tempfile::tempdir().unwrap();
        let values: Vec<f32> = (0..24).map(|i| i as f32 * 0.37 - 3.0).collect();
        let mut image = Image::new(VoxelData::F32(values.clone()), &[2, 3, 4], AFFINE).unwrap();
        image.header = Header::new("spm2").unwrap();
        let path = dir.path().join("s.img");
        image
            .save_as(&path, &WriteOptions::default(), DType::I16)
            .unwrap();
        let loaded = Image::load(&path).unwrap();
        let VoxelData::F64(back) = loaded.read().unwrap() else {
            panic!("scaled data is float64")
        };
        for (a, b) in values.iter().zip(&back) {
            assert!((f64::from(*a) - b).abs() < 1e-3);
        }
        image.header = Header::new("analyze").unwrap();
        assert!(
            image
                .save_as(&path, &WriteOptions::default(), DType::I16)
                .is_err()
        );
        // Unsigned 16-bit has no Analyze code.
        let unsigned = Image::from_parts(
            Header::new("spm2").unwrap(),
            AFFINE,
            VoxelData::U16(vec![1; 24]),
            &[2, 3, 4],
            Vec::new(),
        )
        .unwrap();
        assert!(unsigned.save(&path, &WriteOptions::default()).is_err());
    }
}
