//! NIfTI-1 and NIfTI-2 files, single (`.nii`) and paired (`.hdr` + `.img`).
//!
//! Ports the file handling of `nifti1.Nifti1Pair` / `Nifti1Image` and their NIfTI-2
//! subclasses (`from_file_map`, `to_file_map`).

use std::sync::Arc;

use crate::affine::close;
use crate::compress::{self, Compression, Source, WriteOptions};
use crate::dtype::{DType, VoxelData};
use crate::error::{Error, Result};
use crate::extension::{self, Extension};
use crate::filename::Parts;
use crate::header::{Endian, NiftiHeader};
use crate::image::{Data, Header, Image};
use crate::proxy::ArrayProxy;
use crate::scaling;

/// Largest run of header extensions read from a `.hdr` file, which has no field
/// saying where they end.
const MAX_PAIR_EXTENSIONS: usize = 1 << 30;

/// Reads the image whose header starts `head`, the first bytes of `source`. `parts`
/// is the name of the file that was asked for.
pub fn read(source: Arc<Source>, head: &[u8], parts: &Parts) -> Result<Image> {
    let header = NiftiHeader::parse(head)?;
    let header_len = header.version.header_len();
    let shape = header.shape()?;
    let dtype = header.dtype()?;

    let flagged = head.len() >= header_len + 4 && head[header_len] != 0;
    let extensions = if !flagged {
        Vec::new()
    } else {
        let start = header_len as u64 + 4;
        let bytes = if header.single_file {
            let mut bytes = vec![0u8; header.data_offset().saturating_sub(start) as usize];
            source.read_at(start, &mut bytes).map_err(|_| {
                Error::format(format!(
                    "{}: the file ends inside the header extensions",
                    source.path().display()
                ))
            })?;
            bytes
        } else {
            read_to_end(&source, start)?
        };
        extension::parse(&bytes, header.endian)
    };

    // The magic says where the data is: after the header, or in the `.img` file.
    let data_source = if header.single_file {
        source
    } else {
        let image_path = match parts.kind().as_str() {
            ".hdr" | ".img" => parts.with_extension(".img"),
            _ => {
                return Err(Error::format(format!(
                    "{}: the header is one half of a two-file image, but the name is not \
                     `.hdr` or `.img`, so the data file cannot be found",
                    source.path().display()
                )));
            }
        };
        Arc::new(super::open(&image_path)?)
    };
    let proxy = ArrayProxy::new(
        data_source,
        dtype,
        shape,
        header.data_offset(),
        !header.endian.is_native(),
        header.slope_inter()?,
    )?;
    let affine = header.best_affine();
    Ok(Image::lazy(
        Header::Nifti(header),
        affine,
        proxy,
        extensions,
    ))
}

/// Everything in `source` from `offset` on, up to [`MAX_PAIR_EXTENSIONS`].
fn read_to_end(source: &Source, offset: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    let mut step = 1 << 16;
    loop {
        let old = bytes.len();
        bytes.resize(old + step, 0);
        let got = source.read_up_to(offset + old as u64, &mut bytes[old..])?;
        bytes.truncate(old + got);
        if got < step || bytes.len() >= MAX_PAIR_EXTENSIONS {
            return Ok(bytes);
        }
        step *= 2;
    }
}

/// The header as it will be written for `image`, with the voxel data to write.
fn prepare(
    image: &Image,
    single_file: bool,
    dtype: Option<DType>,
) -> Result<(NiftiHeader, VoxelData)> {
    let Header::Nifti(header) = &image.header;
    let mut header = header.clone();
    let data = match (image.data(), dtype) {
        // Straight from the file: the stored values with the scaling that goes with
        // them. Nothing is recomputed, so nothing is lost.
        (Data::Lazy(proxy), None) => proxy.read_unscaled()?,
        (Data::Lazy(proxy), Some(dtype)) if dtype == proxy.dtype() => proxy.read_unscaled()?,
        (Data::Lazy(proxy), Some(dtype)) => {
            let stored = scaling::to_stored(&proxy.read()?, dtype)?;
            header.set_slope_inter(stored.scaling);
            stored.data
        }
        (Data::Loaded(data), None) => {
            header.set_slope_inter(None);
            data.clone()
        }
        (Data::Loaded(data), Some(dtype)) => {
            let stored = scaling::to_stored(data, dtype)?;
            header.set_slope_inter(stored.scaling);
            stored.data
        }
    };
    header.endian = Endian::NATIVE;
    header.single_file = single_file;
    header.set_dtype(data.dtype());
    header.set_shape(image.shape())?;
    // Only touch the stored transforms if they no longer say what the image says.
    if !close(&header.best_affine(), &image.affine, 0.0) {
        header.set_affine(&image.affine);
    }
    Ok((header, data))
}

fn options_for(path: &std::path::Path, options: &WriteOptions) -> WriteOptions {
    WriteOptions {
        compression: Compression::from_path(path),
        ..*options
    }
}

/// Writes `image` to the file or pair of files that `parts` names.
///
/// `dtype` is the element type to store, with a scaling in the header if the values
/// need one ([`scaling::to_stored`]); `None` keeps the image's own.
pub fn write(
    image: &Image,
    parts: &Parts,
    options: &WriteOptions,
    dtype: Option<DType>,
) -> Result<()> {
    let single_file = parts.kind() == ".nii";
    let (mut header, data) = prepare(image, single_file, dtype)?;
    let extensions: &[Extension] = &image.extensions;
    let trailer = extension::to_bytes(extensions, header.endian)?;
    header.vox_offset = if single_file {
        (header.version.header_len() + trailer.len()) as f64
    } else {
        0.0
    };
    let mut head = header.to_bytes()?;
    head.extend_from_slice(&trailer);
    if single_file {
        let path = parts.path();
        // The header is its own part, so in an indexed gzip file it can be read alone.
        compress::write_file(
            &path,
            &[&head, data.as_bytes()],
            &options_for(&path, options),
        )?;
    } else {
        let (header_path, image_path) =
            (parts.with_extension(".hdr"), parts.with_extension(".img"));
        compress::write_file(&header_path, &[&head], &options_for(&header_path, options))?;
        compress::write_file(
            &image_path,
            &[data.as_bytes()],
            &options_for(&image_path, options),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::affine::Affine;
    use crate::dtype::DType;
    use crate::header::nifti::Version;

    const AFFINE: Affine = [
        [-2.0, 0.0, 0.0, 90.0],
        [0.0, 2.0, 0.0, -126.0],
        [0.0, 0.0, 3.0, -72.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    fn image() -> Image {
        let data = VoxelData::I16((0..2 * 3 * 4).map(|i| i * 7 - 50).collect());
        Image::new(data, &[2, 3, 4], AFFINE).unwrap()
    }

    #[test]
    fn single_file_round_trip_in_every_compression() {
        let dir = tempfile::tempdir().unwrap();
        let original = image();
        let mut names = vec!["a.nii", "a.nii.gz", "b.NII.GZ"];
        if compress::HAS_ZSTD {
            names.push("a.nii.zst");
        }
        for name in names {
            let path = dir.path().join(name);
            original.save(&path, &WriteOptions::default()).unwrap();
            let loaded = Image::load(&path).unwrap();
            assert!(!loaded.in_memory());
            assert_eq!(loaded.shape(), [2, 3, 4]);
            assert_eq!(loaded.dtype(), DType::I16);
            assert_eq!(loaded.affine, AFFINE);
            assert_eq!(loaded.header.format(), "nifti1");
            assert_eq!(loaded.header.zooms(), [2.0, 2.0, 3.0]);
            assert_eq!(loaded.read().unwrap(), original.read().unwrap(), "{name}");
        }
    }

    #[test]
    fn pairs_and_nifti2() {
        let dir = tempfile::tempdir().unwrap();
        let mut original = image();
        let Header::Nifti(header) = &mut original.header;
        header.version = Version::Two;
        for (written, read) in [
            ("p.hdr", "p.img"),
            ("q.img.gz", "q.hdr.gz"),
            ("r.nii", "r.nii"),
        ] {
            original
                .save(&dir.path().join(written), &WriteOptions::default())
                .unwrap();
            let loaded = Image::load(&dir.path().join(read)).unwrap();
            assert_eq!(loaded.header.format(), "nifti2");
            assert_eq!(loaded.affine, AFFINE);
            assert_eq!(
                loaded.read().unwrap(),
                original.read().unwrap(),
                "{written}"
            );
        }
        assert!(dir.path().join("q.hdr.gz").exists() && dir.path().join("q.img.gz").exists());
        assert_eq!(
            std::fs::metadata(dir.path().join("p.hdr")).unwrap().len(),
            544
        );
    }

    #[test]
    fn scaling_big_endian_and_extensions() {
        let dir = tempfile::tempdir().unwrap();
        // A big-endian file with a scaling and two extensions, built by hand.
        let mut header = NiftiHeader::for_image(&[2, 2, 1], DType::I16, &AFFINE).unwrap();
        header.endian = Endian::Big;
        header.set_slope_inter(Some((0.5, 10.0)));
        let extensions = vec![
            Extension::new(6, *b"note"),
            Extension::new(32, vec![1u8; 40]),
        ];
        let trailer = extension::to_bytes(&extensions, Endian::Big).unwrap();
        header.vox_offset = (348 + trailer.len()) as f64;
        let mut bytes = header.to_bytes().unwrap();
        bytes.extend_from_slice(&trailer);
        for value in [1i16, -2, 300, 4] {
            bytes.extend_from_slice(&value.to_be_bytes());
        }
        let path = dir.path().join("be.nii");
        std::fs::write(&path, &bytes).unwrap();

        let loaded = Image::load(&path).unwrap();
        let proxy = loaded.proxy().unwrap();
        assert!(proxy.swapped() && proxy.is_scaled());
        assert_eq!(
            proxy.read_unscaled().unwrap(),
            VoxelData::I16(vec![1, -2, 300, 4])
        );
        assert_eq!(
            loaded.read().unwrap(),
            VoxelData::F64(vec![10.5, 9.0, 160.0, 12.0])
        );
        assert_eq!(
            loaded.read_float(true).unwrap(),
            VoxelData::F32(vec![10.5, 9.0, 160.0, 12.0])
        );
        assert_eq!(loaded.extensions.len(), 2);
        assert_eq!(loaded.extensions[0].trimmed(), b"note");

        // Saved again: native byte order, same stored values, scaling and extensions.
        let copy = dir.path().join("copy.nii.gz");
        loaded.save(&copy, &WriteOptions::default()).unwrap();
        let again = Image::load(&copy).unwrap();
        let proxy = again.proxy().unwrap();
        assert!(!proxy.swapped());
        assert_eq!(
            proxy.read_unscaled().unwrap(),
            VoxelData::I16(vec![1, -2, 300, 4])
        );
        assert_eq!((proxy.slope(), proxy.inter()), (0.5, 10.0));
        assert_eq!(again.extensions, loaded.extensions);
        assert_eq!(again.affine, AFFINE);
    }

    #[test]
    fn changed_affine_and_data_are_written() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.nii.gz");
        image().save(&path, &WriteOptions::default()).unwrap();
        let mut loaded = Image::load(&path).unwrap();
        loaded.affine[0][3] = 5.0;
        loaded
            .set_data(VoxelData::F32(vec![1.5; 6]), &[1, 2, 3])
            .unwrap();
        loaded.save(&path, &WriteOptions::default()).unwrap();
        let again = Image::load(&path).unwrap();
        assert_eq!(again.affine[0][3], 5.0);
        assert_eq!((again.shape(), again.dtype()), (&[1, 2, 3][..], DType::F32));
        assert_eq!(again.read().unwrap(), VoxelData::F32(vec![1.5; 6]));
    }

    #[test]
    fn bad_files_are_reported() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.nii");
        image().save(&path, &WriteOptions::default()).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 3]).unwrap();
        let error = Image::load(&path).unwrap_err().to_string();
        assert!(error.contains("needs 48"), "{error}");
        std::fs::write(&path, b"").unwrap();
        assert!(
            Image::load(&path)
                .unwrap_err()
                .to_string()
                .contains("empty")
        );
        std::fs::write(&path, vec![7u8; 600]).unwrap();
        assert!(
            Image::load(&path)
                .unwrap_err()
                .to_string()
                .contains("not a file format")
        );
        assert!(Image::load(&dir.path().join("missing.nii")).is_err());
        assert!(
            image()
                .save(&dir.path().join("x.xyz"), &WriteOptions::default())
                .is_err()
        );
    }
}
