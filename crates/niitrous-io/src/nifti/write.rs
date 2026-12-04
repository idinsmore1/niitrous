//! NIfTI-1 writer: the 348-byte header plus voxel data, compressed on all cores (see
//! [`crate::compress`]).
//!
//! The header matches what dicom2nifti produced through nibabel: the affine in the
//! sform (code 2), the qform parameters filled in but marked unknown (code 0), spatial
//! units in millimetres, and TR/TE in `pixdim[4]` and `db_name` (`common.set_tr_te`).
//!
//! Also the FSL-style `.bval` / `.bvec` text files for diffusion series
//! (`common.write_bval_file`, `write_bvec_file`).

use std::path::Path;

use crate::affine::Affine;
use crate::compress::{self, WriteOptions};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::header::{NiftiHeader, type_code};

#[cfg(target_endian = "big")]
compile_error!(
    "niitrous writes voxel data in native byte order and supports little-endian targets only"
);

const HEADER_LEN: usize = 348;
/// The header plus the 4-byte extension flag; voxel data starts here.
const VOX_OFFSET: usize = 352;

/// Everything that goes into a NIfTI file, borrowed.
#[derive(Debug, Clone, Copy)]
pub struct Image<'a> {
    pub dtype: DType,
    /// Voxel values in Fortran order, native (little-endian) bytes.
    pub bytes: &'a [u8],
    pub shape: &'a [usize],
    pub affine: &'a Affine,
    /// Repetition and echo time in milliseconds.
    pub tr_te: Option<(f64, f64)>,
    /// `scl_slope` and `scl_inter`: readers multiply the stored values by the slope and
    /// add the intercept. `None` writes none.
    pub scaling: Option<(f64, f64)>,
}

/// Voxel sizes, the rotation as a quaternion `(b, c, d)` and `qfac`, from the affine.
/// This is the standard NIfTI `mat44_to_quatern` without its orthogonalization step, so
/// the quaternion is only meaningful for unsheared affines; the sform carries the truth.
fn quaternion(affine: &Affine) -> ([f64; 3], [f64; 3], f64) {
    let zooms: [f64; 3] = std::array::from_fn(|c| {
        (0..3)
            .map(|r| affine[r][c] * affine[r][c])
            .sum::<f64>()
            .sqrt()
    });
    let mut r = [[0.0; 3]; 3];
    for (row, values) in r.iter_mut().enumerate() {
        for (col, value) in values.iter_mut().enumerate() {
            *value = if zooms[col] > 0.0 {
                affine[row][col] / zooms[col]
            } else {
                0.0
            };
        }
    }
    let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    let qfac = if det < 0.0 { -1.0 } else { 1.0 };
    if det < 0.0 {
        for row in &mut r {
            row[2] = -row[2];
        }
    }
    // `a` is the scalar part; NIfTI stores only (b, c, d) and requires a >= 0.
    let trace = r[0][0] + r[1][1] + r[2][2] + 1.0;
    let [b, c, d] = if trace > 0.5 {
        let a = 0.5 * trace.sqrt();
        [
            0.25 * (r[2][1] - r[1][2]) / a,
            0.25 * (r[0][2] - r[2][0]) / a,
            0.25 * (r[1][0] - r[0][1]) / a,
        ]
    } else {
        let xd = 1.0 + r[0][0] - (r[1][1] + r[2][2]);
        let yd = 1.0 + r[1][1] - (r[0][0] + r[2][2]);
        let zd = 1.0 + r[2][2] - (r[0][0] + r[1][1]);
        let (a, vector) = if xd > 1.0 {
            let b = 0.5 * xd.sqrt();
            let vector = [
                b,
                0.25 * (r[0][1] + r[1][0]) / b,
                0.25 * (r[0][2] + r[2][0]) / b,
            ];
            (0.25 * (r[2][1] - r[1][2]) / b, vector)
        } else if yd > 1.0 {
            let c = 0.5 * yd.sqrt();
            let vector = [
                0.25 * (r[0][1] + r[1][0]) / c,
                c,
                0.25 * (r[1][2] + r[2][1]) / c,
            ];
            (0.25 * (r[0][2] - r[2][0]) / c, vector)
        } else {
            let d = 0.5 * zd.max(0.0).sqrt();
            let vector = [
                0.25 * (r[0][2] + r[2][0]) / d,
                0.25 * (r[1][2] + r[2][1]) / d,
                d,
            ];
            (0.25 * (r[1][0] - r[0][1]) / d, vector)
        };
        if a < 0.0 { vector.map(|x| -x) } else { vector }
    };
    let finite = |x: f64| if x.is_finite() { x } else { 0.0 };
    (zooms, [finite(b), finite(c), finite(d)], qfac)
}

/// The 352 bytes that precede the voxel data.
pub fn header(image: &Image<'_>) -> Result<[u8; VOX_OFFSET]> {
    let ndim = image.shape.len();
    if !(1..=7).contains(&ndim) || image.shape.iter().any(|&n| n == 0 || n > i16::MAX as usize) {
        return Err(Error::Unsupported {
            code: "UNSUPPORTED_DATA",
            message: format!(
                "a volume of shape {:?} does not fit in a NIfTI-1 file",
                image.shape
            ),
        });
    }
    let mut h = NiftiHeader::default();
    h.set_shape(image.shape)?;
    h.set_dtype(image.dtype);
    h.set_slope_inter(image.scaling);
    let (zooms, quatern, qfac) = quaternion(image.affine);
    h.pixdim = [qfac, zooms[0], zooms[1], zooms[2], 1.0, 1.0, 1.0, 1.0];
    if let Some((tr, te)) = image.tr_te {
        h.pixdim[4] = tr / 1000.0;
        let mut name = format!("?TR:{tr:.3} TE:{}", te.trunc() as i64).into_bytes();
        name.truncate(18);
        h.db_name[..name.len()].copy_from_slice(&name);
    }
    h.vox_offset = VOX_OFFSET as f64;
    h.xyzt_units = 2; // millimetres, time unknown
    h.set_sform(image.affine, 2); // aligned
    h.qform_code = 0; // unknown
    h.quatern = quatern;
    h.qoffset = [image.affine[0][3], image.affine[1][3], image.affine[2][3]];
    let mut out = [0u8; VOX_OFFSET];
    out[..HEADER_LEN].copy_from_slice(&h.to_bytes()?);
    Ok(out)
}

/// Writes a single-file NIfTI image (`.nii`, `.nii.gz`, `.nii.zst`), compressed as
/// `options` say.
pub fn write(path: &Path, image: &Image<'_>, options: &WriteOptions) -> Result<()> {
    crate::pool::install(options.threads, || write_single(path, image, options))?
}

fn write_single(path: &Path, image: &Image<'_>, options: &WriteOptions) -> Result<()> {
    let (_, bitpix) = type_code(image.dtype);
    let expected = image.shape.iter().product::<usize>() * (bitpix as usize / 8);
    if image.bytes.len() != expected {
        return Err(Error::Unsupported {
            code: "UNSUPPORTED_DATA",
            message: format!(
                "voxel buffer holds {} bytes, shape {:?} of {} needs {expected}",
                image.bytes.len(),
                image.shape,
                image.dtype.name()
            ),
        });
    }
    let header = header(image)?;
    // The header is its own part, so in an indexed gzip file it can be read alone.
    compress::write_file(path, &[&header, image.bytes], options)?;
    Ok(())
}

/// One line of b-values separated by spaces; whole numbers without a decimal point.
pub fn write_bval(path: &Path, bvals: &[f64]) -> Result<()> {
    let values: Vec<String> = bvals
        .iter()
        .map(|&b| {
            if b.fract() == 0.0 && b.abs() < 1e15 {
                format!("{}", b as i64)
            } else {
                format!("{b:?}")
            }
        })
        .collect();
    std::fs::write(path, values.join(" ") + "\n")?;
    Ok(())
}

/// Three lines: the x components of every direction, then y, then z.
pub fn write_bvec(path: &Path, bvecs: &[[f64; 3]]) -> Result<()> {
    let mut text = String::new();
    for axis in 0..3 {
        let values: Vec<String> = bvecs.iter().map(|v| format!("{:?}", v[axis])).collect();
        text.push_str(&values.join(" "));
        text.push('\n');
    }
    std::fs::write(path, text)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const AFFINE: Affine = [
        [-0.5, 0.0, 0.0, 10.0],
        [0.0, 0.5, 0.0, -20.0],
        [0.0, 0.0, 2.0, 30.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    fn plain() -> WriteOptions {
        WriteOptions {
            compression: compress::Compression::None,
            ..WriteOptions::default()
        }
    }

    /// The header as it was built before `NiftiHeader` existed, byte by byte.
    fn legacy_header(image: &Image<'_>) -> Result<[u8; VOX_OFFSET]> {
        let ndim = image.shape.len();
        if !(1..=7).contains(&ndim) || image.shape.iter().any(|&n| n == 0 || n > i16::MAX as usize)
        {
            return Err(Error::Unsupported {
                code: "UNSUPPORTED_DATA",
                message: format!(
                    "a volume of shape {:?} does not fit in a NIfTI-1 file",
                    image.shape
                ),
            });
        }
        let mut h = [0u8; VOX_OFFSET];
        let mut put =
            |offset: usize, bytes: &[u8]| h[offset..offset + bytes.len()].copy_from_slice(bytes);
        let f = |x: f64| (x as f32).to_le_bytes();

        put(0, &(HEADER_LEN as i32).to_le_bytes());
        put(38, b"r");
        put(40, &(ndim as i16).to_le_bytes());
        for axis in 0..7 {
            let size = image.shape.get(axis).copied().unwrap_or(1) as i16;
            put(42 + 2 * axis, &size.to_le_bytes());
        }
        let (code, bitpix) = type_code(image.dtype);
        put(70, &code.to_le_bytes());
        put(72, &bitpix.to_le_bytes());

        let (zooms, quatern, qfac) = quaternion(image.affine);
        put(76, &f(qfac));
        for axis in 0..7 {
            put(80 + 4 * axis, &f(zooms.get(axis).copied().unwrap_or(1.0)));
        }
        if let Some((tr, te)) = image.tr_te {
            put(92, &f(tr / 1000.0));
            let mut name = format!("?TR:{tr:.3} TE:{}", te.trunc() as i64).into_bytes();
            name.truncate(18);
            put(14, &name);
        }
        put(108, &f(VOX_OFFSET as f64));
        put(112, &f(1.0)); // scl_slope
        put(123, &[2]); // xyzt_units: millimetres, time unknown
        put(252, &0i16.to_le_bytes()); // qform_code: unknown
        put(254, &2i16.to_le_bytes()); // sform_code: aligned
        for (i, q) in quatern.iter().enumerate() {
            put(256 + 4 * i, &f(*q));
        }
        for (row, values) in image.affine.iter().take(3).enumerate() {
            put(268 + 4 * row, &f(values[3]));
            for (col, &value) in values.iter().enumerate() {
                put(280 + 16 * row + 4 * col, &f(value));
            }
        }
        put(344, b"n+1\0");
        Ok(h)
    }

    #[test]
    fn header_bytes_are_unchanged() {
        let oblique: Affine = [
            [0.4, -0.3, 0.1, 10.5],
            [0.3, 0.4, -0.2, -20.25],
            [0.05, 0.1, 1.9, 30.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let bytes = [0u8; 16];
        for dtype in DType::ALL {
            for affine in [&AFFINE, &oblique] {
                for (shape, tr_te) in [
                    (&[2usize, 3, 4][..], None),
                    (&[2, 3, 4, 5][..], Some((2000.0, 30.9))),
                    (&[7][..], Some((123456.789, 0.0))),
                ] {
                    let image = Image {
                        dtype,
                        bytes: &bytes,
                        shape,
                        affine,
                        tr_te,
                        scaling: None,
                    };
                    assert_eq!(header(&image).unwrap(), legacy_header(&image).unwrap());
                }
            }
        }
    }

    fn le_i16(h: &[u8], at: usize) -> i16 {
        i16::from_le_bytes([h[at], h[at + 1]])
    }

    fn le_f32(h: &[u8], at: usize) -> f32 {
        f32::from_le_bytes(h[at..at + 4].try_into().unwrap())
    }

    #[test]
    fn header_fields() {
        let bytes = vec![0u8; 2 * 3 * 4 * 2];
        let image = Image {
            dtype: DType::U16,
            bytes: &bytes,
            shape: &[2, 3, 4],
            affine: &AFFINE,
            tr_te: Some((2000.0, 30.9)),
            scaling: None,
        };
        let h = header(&image).unwrap();
        assert_eq!(i32::from_le_bytes(h[0..4].try_into().unwrap()), 348);
        assert_eq!(
            (0..5).map(|i| le_i16(&h, 40 + 2 * i)).collect::<Vec<_>>(),
            [3, 2, 3, 4, 1]
        );
        assert_eq!((le_i16(&h, 70), le_i16(&h, 72)), (512, 16));
        // LAS affine: left-handed, so qfac is -1.
        assert_eq!(le_f32(&h, 76), -1.0);
        assert_eq!(
            [le_f32(&h, 80), le_f32(&h, 84), le_f32(&h, 88)],
            [0.5, 0.5, 2.0]
        );
        assert_eq!(le_f32(&h, 92), 2.0);
        assert_eq!(&h[14..30], b"?TR:2000.000 TE:");
        assert_eq!(le_f32(&h, 108), 352.0);
        assert_eq!(le_f32(&h, 112), 1.0);
        assert_eq!(h[123], 2);
        assert_eq!((le_i16(&h, 252), le_i16(&h, 254)), (0, 2));
        assert_eq!(le_f32(&h, 280), -0.5);
        assert_eq!(le_f32(&h, 292), 10.0);
        assert_eq!(le_f32(&h, 320), 2.0);
        assert_eq!(&h[344..348], b"n+1\0");
    }

    #[test]
    fn quaternion_of_identity_and_flips() {
        let identity: Affine = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0; 4],
        ];
        assert_eq!(quaternion(&identity), ([1.0; 3], [0.0; 3], 1.0));
        let (zooms, q, qfac) = quaternion(&AFFINE);
        assert_eq!((zooms, qfac), ([0.5, 0.5, 2.0], -1.0));
        // A half turn about y: (b, c, d) = (0, 1, 0).
        assert!((q[1].abs() - 1.0).abs() < 1e-12 && q[0].abs() < 1e-12 && q[2].abs() < 1e-12);
    }

    #[test]
    fn wrong_buffer_size_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let image = Image {
            dtype: DType::I16,
            bytes: &[0; 3],
            shape: &[2, 1, 1],
            affine: &AFFINE,
            tr_te: None,
            scaling: None,
        };
        assert!(write(&dir.path().join("x.nii"), &image, &plain()).is_err());
    }

    #[test]
    fn uncompressed_file_is_header_then_data() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.nii");
        let bytes = [1u8, 0, 2, 0];
        let image = Image {
            dtype: DType::I16,
            bytes: &bytes,
            shape: &[2, 1, 1],
            affine: &AFFINE,
            tr_te: None,
            scaling: None,
        };
        write(&path, &image, &plain()).unwrap();
        let written = std::fs::read(&path).unwrap();
        assert_eq!(written.len(), 352 + 4);
        assert_eq!(&written[352..], &bytes);

        let gz = dir.path().join("x.nii.gz");
        write(&gz, &image, &WriteOptions::default()).unwrap();
        assert_eq!(&std::fs::read(&gz).unwrap()[..2], &[0x1f, 0x8b]);
    }
}
