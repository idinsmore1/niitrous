//! FreeSurfer MGH and MGZ volumes.
//!
//! Ports `freesurfer.mghformat.MGHImage`. One big-endian file: header, voxels, then a
//! footer of acquisition parameters. `.mgz` is the same file gzipped.

use std::sync::Arc;

use super::nifti::options_for;
use crate::compress::{self, Source, WriteOptions};
use crate::dtype::VoxelData;
use crate::error::{Error, Result};
use crate::filename::Parts;
use crate::header::MghHeader;
use crate::header::mgh::{FOOTER_LEN, LEN};
use crate::image::{Header, Image};
use crate::proxy::ArrayProxy;

/// Reads the image whose file starts with `head`.
pub fn read(source: Arc<Source>, head: &[u8]) -> Result<Image> {
    let bare = MghHeader::parse(head, &[])?;
    // The footer is past the voxels; a file may end before it.
    let mut footer = [0u8; FOOTER_LEN];
    let have = source.read_up_to(bare.footer_offset()?, &mut footer)?;
    let header = MghHeader::parse(head, &footer[..have])?;
    let proxy = ArrayProxy::new(
        source,
        header.dtype()?,
        header.shape()?,
        LEN as u64,
        !MghHeader::ENDIAN.is_native(),
        None,
    )?;
    let affine = header.affine();
    Ok(Image::lazy(Header::Mgh(header), affine, proxy, Vec::new()))
}

/// Writes voxels under `header` to the `.mgh` or `.mgz` file `parts` names.
pub fn write(
    header: &MghHeader,
    mut data: VoxelData,
    parts: &Parts,
    options: &WriteOptions,
) -> Result<()> {
    if !matches!(parts.kind().as_str(), ".mgh" | ".mgz") {
        return Err(Error::format(format!(
            "{}: an MGH file is named `.mgh` or `.mgz`",
            parts.path().display()
        )));
    }
    if !MghHeader::ENDIAN.is_native() {
        data.byteswap();
    }
    let path = parts.path();
    compress::write_file(
        &path,
        &[&header.to_bytes(), data.as_bytes(), &header.footer_bytes()],
        &options_for(&path, options),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::affine::{Affine, close};
    use crate::dtype::DType;
    use crate::header::Value;

    const AFFINE: Affine = [
        [0.0, 0.0, 2.5, -30.0],
        [-1.5, 0.0, 0.0, 40.0],
        [0.0, 3.0, 0.0, -7.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    #[test]
    fn round_trip_plain_and_gzipped() {
        let dir = tempfile::tempdir().unwrap();
        let data = VoxelData::I16((0..2 * 3 * 4 * 2).map(|i| i * 9 - 200).collect());
        let mut original = Image::new(data, &[2, 3, 4, 2], AFFINE).unwrap();
        original.header = Header::new("mgh").unwrap();
        original.header.set("tr", &Value::Float(2000.0)).unwrap();
        for name in ["a.mgh", "a.mgz", "b.mgh.gz"] {
            let path = dir.path().join(name);
            original.save(&path, &WriteOptions::default()).unwrap();
            let loaded = Image::load(&path).unwrap();
            assert_eq!(loaded.header.format(), "mgh");
            assert_eq!(loaded.shape(), [2, 3, 4, 2]);
            assert_eq!(loaded.dtype(), DType::I16);
            assert!(close(&loaded.affine, &AFFINE, 1e-5), "{name}");
            assert_eq!(loaded.header.zooms(), [1.5, 3.0, 2.5, 2000.0]);
            assert_eq!(loaded.read().unwrap(), original.read().unwrap(), "{name}");
        }
        assert_eq!(
            std::fs::metadata(dir.path().join("a.mgh")).unwrap().len(),
            284 + 96 + 20
        );
    }

    #[test]
    fn from_nifti_and_back() {
        let dir = tempfile::tempdir().unwrap();
        let data = VoxelData::F32((0..24).map(|i| i as f32 * 0.5).collect());
        let nifti = Image::new(data.clone(), &[2, 3, 4], AFFINE).unwrap();
        let path = dir.path().join("x.mgz");
        nifti.save(&path, &WriteOptions::default()).unwrap();
        let mgh = Image::load(&path).unwrap();
        assert_eq!(mgh.header.format(), "mgh");
        assert_eq!(mgh.read().unwrap(), data);
        let back = dir.path().join("x.nii.gz");
        mgh.save(&back, &WriteOptions::default()).unwrap();
        let again = Image::load(&back).unwrap();
        assert_eq!(again.header.format(), "nifti1");
        assert!(close(&again.affine, &AFFINE, 1e-5));
        assert_eq!(again.read().unwrap(), data);
        // No MGH code for float64, and no scaling to fall back on.
        let wide = Image::new(VoxelData::F64(vec![0.5; 24]), &[2, 3, 4], AFFINE).unwrap();
        assert!(wide.save(&path, &WriteOptions::default()).is_err());
        assert!(
            wide.save_as(&path, &WriteOptions::default(), DType::I16)
                .is_err()
        );
        wide.save_as(&path, &WriteOptions::default(), DType::F32)
            .unwrap();
    }
}
