//! The NIfTI-1 and NIfTI-2 header.
//!
//! Ports `nifti1.Nifti1Header` and `nifti2.Nifti2Header`. The two versions hold the
//! same fields at different widths, so one struct serves both: fields are kept at the
//! NIfTI-2 width, and writing a NIfTI-1 header narrows them.

use crate::affine::{
    self, Affine, Mat3, determinant3, from_matvec, mat_to_quat, nearest_rotation, quat_to_mat,
    shape_zoom_affine, to_matvec,
};
use crate::dtype::DType;
use crate::error::{Error, Result};

use super::{Endian, Reader, Value, Writer, set_text, text, type_code, type_from_code};

const MAGIC_2: [u8; 8] = *b"n+2\0\r\n\x1a\n";
const MAGIC_2_PAIR: [u8; 8] = *b"ni2\0\r\n\x1a\n";

/// Which NIfTI standard a header follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Version {
    One,
    Two,
}

impl Version {
    /// Bytes in the header proper, without the extension flag.
    pub fn header_len(self) -> usize {
        match self {
            Self::One => 348,
            Self::Two => 540,
        }
    }
}

/// `nifti1.xform_codes`: what space an affine maps into.
pub const XFORM_CODES: [(i32, &str); 6] = [
    (0, "unknown"),
    (1, "scanner"),
    (2, "aligned"),
    (3, "talairach"),
    (4, "mni"),
    (5, "template"),
];

/// The xform code of a name from [`XFORM_CODES`].
pub fn xform_code(name: &str) -> Option<i32> {
    XFORM_CODES
        .iter()
        .find(|(_, n)| *n == name)
        .map(|(c, _)| *c)
}

/// `nifti1.unit_codes`.
const UNIT_CODES: [(i32, &str); 10] = [
    (0, "unknown"),
    (1, "meter"),
    (2, "mm"),
    (3, "micron"),
    (8, "sec"),
    (16, "msec"),
    (24, "usec"),
    (32, "hz"),
    (40, "ppm"),
    (48, "rads"),
];

fn unit_name(code: i32) -> &'static str {
    UNIT_CODES
        .iter()
        .find(|(c, _)| *c == code)
        .map_or("unknown", |(_, n)| n)
}

/// A NIfTI-1 or NIfTI-2 header. Field names and meanings are the standard's.
#[derive(Debug, Clone, PartialEq)]
pub struct NiftiHeader {
    pub version: Version,
    /// Byte order of the file the header was read from, and of the bytes it writes.
    pub endian: Endian,
    /// Header and data in one file (magic `n+1`), not a `.hdr`/`.img` pair (`ni1`).
    pub single_file: bool,
    /// `dim[0]` is the number of dimensions; the sizes follow.
    pub dim: [i64; 8],
    pub intent_p: [f64; 3],
    pub intent_code: i32,
    pub intent_name: [u8; 16],
    pub datatype: i16,
    pub bitpix: i16,
    pub slice_start: i64,
    pub slice_end: i64,
    pub slice_code: i32,
    pub slice_duration: f64,
    /// `pixdim[0]` is `qfac`; the voxel sizes follow.
    pub pixdim: [f64; 8],
    pub vox_offset: f64,
    pub scl_slope: f64,
    pub scl_inter: f64,
    pub xyzt_units: i32,
    pub cal_max: f64,
    pub cal_min: f64,
    pub toffset: f64,
    pub descrip: [u8; 80],
    pub aux_file: [u8; 24],
    pub qform_code: i32,
    pub sform_code: i32,
    pub quatern: [f64; 3],
    pub qoffset: [f64; 3],
    pub srow: [[f64; 4]; 3],
    pub dim_info: u8,
    // NIfTI-1 only: unused fields inherited from Analyze, kept so files round-trip.
    pub data_type: [u8; 10],
    pub db_name: [u8; 18],
    pub extents: i32,
    pub session_error: i16,
    pub regular: u8,
    pub glmax: i32,
    pub glmin: i32,
}

impl Default for NiftiHeader {
    /// An empty NIfTI-1 single-file header, as `Nifti1Header()` makes it, except that
    /// the scaling is the identity rather than NaN.
    fn default() -> Self {
        Self {
            version: Version::One,
            endian: Endian::NATIVE,
            single_file: true,
            dim: [0, 1, 1, 1, 1, 1, 1, 1],
            intent_p: [0.0; 3],
            intent_code: 0,
            intent_name: [0; 16],
            datatype: 16,
            bitpix: 32,
            slice_start: 0,
            slice_end: 0,
            slice_code: 0,
            slice_duration: 0.0,
            pixdim: [1.0; 8],
            vox_offset: 0.0,
            scl_slope: 1.0,
            scl_inter: 0.0,
            xyzt_units: 0,
            cal_max: 0.0,
            cal_min: 0.0,
            toffset: 0.0,
            descrip: [0; 80],
            aux_file: [0; 24],
            qform_code: 0,
            sform_code: 0,
            quatern: [0.0; 3],
            qoffset: [0.0; 3],
            srow: [[0.0; 4]; 3],
            dim_info: 0,
            data_type: [0; 10],
            db_name: [0; 18],
            extents: 0,
            session_error: 0,
            regular: b'r',
            glmax: 0,
            glmin: 0,
        }
    }
}

impl NiftiHeader {
    /// Whether `head`, the first bytes of a file, starts a NIfTI header, and of which
    /// version and byte order. Needs 348 bytes for NIfTI-1 and 12 for NIfTI-2.
    pub fn sniff(head: &[u8]) -> Option<(Version, Endian)> {
        if head.len() < 12 {
            return None;
        }
        let size = [head[0], head[1], head[2], head[3]];
        for endian in [Endian::Little, Endian::Big] {
            let sizeof_hdr = match endian {
                Endian::Little => i32::from_le_bytes(size),
                Endian::Big => i32::from_be_bytes(size),
            };
            if sizeof_hdr == 540 && (head[4..12] == MAGIC_2 || head[4..12] == MAGIC_2_PAIR) {
                return Some((Version::Two, endian));
            }
            if sizeof_hdr == 348
                && head.len() >= 348
                && (head[344..348] == *b"n+1\0" || head[344..348] == *b"ni1\0")
            {
                return Some((Version::One, endian));
            }
        }
        None
    }

    /// Parses a header from the first bytes of a file. As nibabel does on loading, the
    /// fixable faults are fixed: `bitpix` is made to match the datatype, a `qfac` that
    /// is not 1 or -1 becomes 1, and negative voxel sizes lose their sign.
    pub fn parse(head: &[u8]) -> Result<Self> {
        let (version, endian) = Self::sniff(head)
            .ok_or_else(|| Error::format("not a NIfTI file: no NIfTI magic in the header"))?;
        if head.len() < version.header_len() {
            return Err(Error::format("the file ends inside the NIfTI header"));
        }
        let r = Reader {
            bytes: head,
            endian,
        };
        let mut h = match version {
            Version::One => Self {
                version,
                endian,
                single_file: head[344..347] == *b"n+1",
                data_type: r.array(4),
                db_name: r.array(14),
                extents: r.i32(32),
                session_error: r.i16(36),
                regular: r.u8(38),
                dim_info: r.u8(39),
                dim: std::array::from_fn(|i| i64::from(r.i16(40 + 2 * i))),
                intent_p: std::array::from_fn(|i| f64::from(r.f32(56 + 4 * i))),
                intent_code: i32::from(r.i16(68)),
                datatype: r.i16(70),
                bitpix: r.i16(72),
                slice_start: i64::from(r.i16(74)),
                pixdim: std::array::from_fn(|i| f64::from(r.f32(76 + 4 * i))),
                vox_offset: f64::from(r.f32(108)),
                scl_slope: f64::from(r.f32(112)),
                scl_inter: f64::from(r.f32(116)),
                slice_end: i64::from(r.i16(120)),
                slice_code: i32::from(r.u8(122)),
                xyzt_units: i32::from(r.u8(123)),
                cal_max: f64::from(r.f32(124)),
                cal_min: f64::from(r.f32(128)),
                slice_duration: f64::from(r.f32(132)),
                toffset: f64::from(r.f32(136)),
                glmax: r.i32(140),
                glmin: r.i32(144),
                descrip: r.array(148),
                aux_file: r.array(228),
                qform_code: i32::from(r.i16(252)),
                sform_code: i32::from(r.i16(254)),
                quatern: std::array::from_fn(|i| f64::from(r.f32(256 + 4 * i))),
                qoffset: std::array::from_fn(|i| f64::from(r.f32(268 + 4 * i))),
                srow: std::array::from_fn(|row| {
                    std::array::from_fn(|col| f64::from(r.f32(280 + 16 * row + 4 * col)))
                }),
                intent_name: r.array(328),
            },
            Version::Two => Self {
                version,
                endian,
                single_file: head[4..7] == *b"n+2",
                datatype: r.i16(12),
                bitpix: r.i16(14),
                dim: std::array::from_fn(|i| r.i64(16 + 8 * i)),
                intent_p: std::array::from_fn(|i| r.f64(80 + 8 * i)),
                pixdim: std::array::from_fn(|i| r.f64(104 + 8 * i)),
                vox_offset: r.i64(168) as f64,
                scl_slope: r.f64(176),
                scl_inter: r.f64(184),
                cal_max: r.f64(192),
                cal_min: r.f64(200),
                slice_duration: r.f64(208),
                toffset: r.f64(216),
                slice_start: r.i64(224),
                slice_end: r.i64(232),
                descrip: r.array(240),
                aux_file: r.array(320),
                qform_code: r.i32(344),
                sform_code: r.i32(348),
                quatern: std::array::from_fn(|i| r.f64(352 + 8 * i)),
                qoffset: std::array::from_fn(|i| r.f64(376 + 8 * i)),
                srow: std::array::from_fn(|row| {
                    std::array::from_fn(|col| r.f64(400 + 32 * row + 8 * col))
                }),
                slice_code: r.i32(496),
                xyzt_units: r.i32(500),
                intent_code: r.i32(504),
                intent_name: r.array(508),
                dim_info: r.u8(524),
                ..Self::default()
            },
        };
        h.fix();
        Ok(h)
    }

    /// Repairs what nibabel repairs when it loads a header (the fixes of
    /// `Nifti1Header._chk_*`).
    pub fn fix(&mut self) {
        if let Some(dtype) = type_from_code(self.datatype) {
            self.bitpix = type_code(dtype).1;
        }
        if self.pixdim[0] != 1.0 && self.pixdim[0] != -1.0 {
            self.pixdim[0] = 1.0;
        }
        for size in &mut self.pixdim[1..] {
            *size = size.abs();
        }
        if !XFORM_CODES.iter().any(|(c, _)| *c == self.qform_code) {
            self.qform_code = 0;
        }
        if !XFORM_CODES.iter().any(|(c, _)| *c == self.sform_code) {
            self.sform_code = 0;
        }
    }

    /// The header as file bytes, in [`NiftiHeader::endian`] order: 348 bytes for
    /// NIfTI-1, 540 for NIfTI-2. Fails if a value does not fit the NIfTI-1 fields.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut w = Writer {
            bytes: vec![0; self.version.header_len()],
            endian: self.endian,
        };
        match self.version {
            Version::One => {
                let narrow = |value: i64, what: &str| {
                    i16::try_from(value).map_err(|_| {
                        Error::header(format!(
                            "{what} = {value} does not fit a NIfTI-1 header; save as NIfTI-2"
                        ))
                    })
                };
                w.i32(0, 348);
                w.put(4, &self.data_type);
                w.put(14, &self.db_name);
                w.i32(32, self.extents);
                w.i16(36, self.session_error);
                w.put(38, &[self.regular, self.dim_info]);
                for (i, &size) in self.dim.iter().enumerate() {
                    w.i16(40 + 2 * i, narrow(size, "dim")?);
                }
                for (i, &p) in self.intent_p.iter().enumerate() {
                    w.f32(56 + 4 * i, p as f32);
                }
                w.i16(68, narrow(i64::from(self.intent_code), "intent_code")?);
                w.i16(70, self.datatype);
                w.i16(72, self.bitpix);
                w.i16(74, narrow(self.slice_start, "slice_start")?);
                for (i, &size) in self.pixdim.iter().enumerate() {
                    w.f32(76 + 4 * i, size as f32);
                }
                w.f32(108, self.vox_offset as f32);
                w.f32(112, self.scl_slope as f32);
                w.f32(116, self.scl_inter as f32);
                w.i16(120, narrow(self.slice_end, "slice_end")?);
                w.put(122, &[self.slice_code as u8, self.xyzt_units as u8]);
                w.f32(124, self.cal_max as f32);
                w.f32(128, self.cal_min as f32);
                w.f32(132, self.slice_duration as f32);
                w.f32(136, self.toffset as f32);
                w.i32(140, self.glmax);
                w.i32(144, self.glmin);
                w.put(148, &self.descrip);
                w.put(228, &self.aux_file);
                w.i16(252, self.qform_code as i16);
                w.i16(254, self.sform_code as i16);
                for i in 0..3 {
                    w.f32(256 + 4 * i, self.quatern[i] as f32);
                    w.f32(268 + 4 * i, self.qoffset[i] as f32);
                    for (col, &value) in self.srow[i].iter().enumerate() {
                        w.f32(280 + 16 * i + 4 * col, value as f32);
                    }
                }
                w.put(328, &self.intent_name);
                w.put(344, if self.single_file { b"n+1\0" } else { b"ni1\0" });
            }
            Version::Two => {
                w.i32(0, 540);
                w.put(
                    4,
                    if self.single_file {
                        &MAGIC_2
                    } else {
                        &MAGIC_2_PAIR
                    },
                );
                w.i16(12, self.datatype);
                w.i16(14, self.bitpix);
                for (i, &size) in self.dim.iter().enumerate() {
                    w.i64(16 + 8 * i, size);
                }
                for (i, &p) in self.intent_p.iter().enumerate() {
                    w.f64(80 + 8 * i, p);
                }
                for (i, &size) in self.pixdim.iter().enumerate() {
                    w.f64(104 + 8 * i, size);
                }
                w.i64(168, self.vox_offset as i64);
                w.f64(176, self.scl_slope);
                w.f64(184, self.scl_inter);
                w.f64(192, self.cal_max);
                w.f64(200, self.cal_min);
                w.f64(208, self.slice_duration);
                w.f64(216, self.toffset);
                w.i64(224, self.slice_start);
                w.i64(232, self.slice_end);
                w.put(240, &self.descrip);
                w.put(320, &self.aux_file);
                w.i32(344, self.qform_code);
                w.i32(348, self.sform_code);
                for i in 0..3 {
                    w.f64(352 + 8 * i, self.quatern[i]);
                    w.f64(376 + 8 * i, self.qoffset[i]);
                    for (col, &value) in self.srow[i].iter().enumerate() {
                        w.f64(400 + 32 * i + 8 * col, value);
                    }
                }
                w.i32(496, self.slice_code);
                w.i32(500, self.xyzt_units);
                w.i32(504, self.intent_code);
                w.put(508, &self.intent_name);
                w.put(524, &[self.dim_info]);
            }
        }
        Ok(w.bytes)
    }

    /// A NIfTI-1 single-file header for an array, as `Nifti1Image(data, affine)` builds
    /// it: the affine in the sform (code `aligned`) and in the qform with code
    /// `unknown`.
    pub fn for_image(shape: &[usize], dtype: DType, affine: &Affine) -> Result<Self> {
        let mut header = Self::default();
        header.set_shape(shape)?;
        header.set_dtype(dtype);
        header.set_affine(affine);
        Ok(header)
    }

    /// Array shape: the first `dim[0]` sizes (`get_data_shape`).
    pub fn shape(&self) -> Result<Vec<usize>> {
        let ndim = self.dim[0];
        if !(0..=7).contains(&ndim) {
            return Err(Error::header(format!(
                "dim[0] = {ndim} is not between 0 and 7"
            )));
        }
        if ndim == 0 {
            return Ok(vec![0]);
        }
        self.dim[1..=ndim as usize]
            .iter()
            .map(|&n| {
                usize::try_from(n).map_err(|_| Error::header(format!("negative dimension {n}")))
            })
            .collect()
    }

    /// Sets the shape; sizes of the unused dimensions become 1 (`set_data_shape`).
    pub fn set_shape(&mut self, shape: &[usize]) -> Result<()> {
        if shape.len() > 7 {
            return Err(Error::header(format!(
                "NIfTI holds at most 7 dimensions, not {}",
                shape.len()
            )));
        }
        self.dim = [1; 8];
        self.dim[0] = shape.len() as i64;
        for (slot, &size) in self.dim[1..].iter_mut().zip(shape) {
            *slot = size as i64;
        }
        Ok(())
    }

    /// Element type of the stored voxels.
    pub fn dtype(&self) -> Result<DType> {
        type_from_code(self.datatype).ok_or_else(|| {
            Error::unsupported(format!(
                "NIfTI datatype code {} is not supported",
                self.datatype
            ))
        })
    }

    pub fn set_dtype(&mut self, dtype: DType) {
        (self.datatype, self.bitpix) = type_code(dtype);
    }

    /// Voxel sizes, one per dimension (`get_zooms`).
    pub fn zooms(&self) -> Vec<f64> {
        let ndim = self.dim[0].clamp(0, 7) as usize;
        self.pixdim[1..=ndim].to_vec()
    }

    /// Sets the voxel sizes of the first `zooms.len()` dimensions.
    pub fn set_zooms(&mut self, zooms: &[f64]) -> Result<()> {
        if zooms.len() > 7 || zooms.iter().any(|&z| z < 0.0 || z.is_nan()) {
            return Err(Error::header(
                "zooms must be at most 7 non-negative numbers",
            ));
        }
        self.pixdim[1..=zooms.len()].copy_from_slice(zooms);
        Ok(())
    }

    /// The scaling to apply to stored values, or `None` for none: a slope of zero or a
    /// non-finite slope means the data is unscaled (`get_slope_inter`).
    pub fn slope_inter(&self) -> Result<Option<(f64, f64)>> {
        if self.scl_slope == 0.0 || !self.scl_slope.is_finite() {
            return Ok(None);
        }
        if !self.scl_inter.is_finite() {
            return Err(Error::header("valid scl_slope but invalid scl_inter"));
        }
        Ok(Some((self.scl_slope, self.scl_inter)))
    }

    /// Sets the scaling; `None` writes the identity.
    pub fn set_slope_inter(&mut self, scaling: Option<(f64, f64)>) {
        (self.scl_slope, self.scl_inter) = scaling.unwrap_or((1.0, 0.0));
    }

    /// Where the voxel data starts in its file.
    pub fn data_offset(&self) -> u64 {
        let offset = if self.vox_offset.is_finite() && self.vox_offset > 0.0 {
            self.vox_offset as u64
        } else {
            0
        };
        if self.single_file {
            // Data cannot start inside the header; a smaller offset is a common fault.
            offset.max(self.version.header_len() as u64 + 4)
        } else {
            offset
        }
    }

    /// The affine stored as a quaternion, offsets and voxel sizes (`get_qform`).
    pub fn qform(&self) -> Affine {
        let [b, c, d] = self.quatern;
        // `fillpositive`: the scalar part is whatever makes the quaternion unit length.
        // nibabel does this in the precision of the stored fields, which decides whether
        // a quaternion a hair over unit length gets a scalar part of exactly zero.
        let a = match self.version {
            Version::One => {
                let (b, c, d) = (b as f32, c as f32, d as f32);
                f64::from((1.0 - (b * b + c * c + d * d)).max(0.0).sqrt())
            }
            Version::Two => (1.0 - (b * b + c * c + d * d)).max(0.0).sqrt(),
        };
        let rotation = quat_to_mat([a, b, c, d]);
        let qfac = if self.pixdim[0] == -1.0 { -1.0 } else { 1.0 };
        let zooms = [self.pixdim[1], self.pixdim[2], self.pixdim[3] * qfac];
        let matrix: Mat3 =
            std::array::from_fn(|r| std::array::from_fn(|c| rotation[r][c] * zooms[c]));
        from_matvec(&matrix, self.qoffset)
    }

    /// Stores `affine` as quaternion, offsets and voxel sizes, with shears removed
    /// (`set_qform` with `strip_shears=True`). `code` is from [`XFORM_CODES`].
    pub fn set_qform(&mut self, affine: &Affine, code: i32) {
        let (rzs, translation) = to_matvec(affine);
        let zooms = affine::voxel_sizes(affine);
        let mut rotation: Mat3 = std::array::from_fn(|r| {
            std::array::from_fn(|c| {
                if zooms[c] > 0.0 {
                    rzs[r][c] / zooms[c]
                } else {
                    0.0
                }
            })
        });
        let qfac = if determinant3(&rotation) > 0.0 {
            1.0
        } else {
            -1.0
        };
        if qfac < 0.0 {
            for row in &mut rotation {
                row[2] = -row[2];
            }
        }
        let quat = nearest_rotation(&rotation).map_or([1.0, 0.0, 0.0, 0.0], |r| mat_to_quat(&r));
        self.qoffset = translation;
        self.pixdim[0] = qfac;
        self.pixdim[1..4].copy_from_slice(&zooms);
        self.quatern = [quat[1], quat[2], quat[3]].map(|x| if x.is_finite() { x } else { 0.0 });
        self.qform_code = code;
    }

    /// The affine stored as three matrix rows (`get_sform`).
    pub fn sform(&self) -> Affine {
        [
            self.srow[0],
            self.srow[1],
            self.srow[2],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    pub fn set_sform(&mut self, affine: &Affine, code: i32) {
        self.srow = [affine[0], affine[1], affine[2]];
        self.sform_code = code;
    }

    /// The affine an image with this header has: the sform if it is set, else the
    /// qform if it is set, else one built from the shape and voxel sizes
    /// (`get_best_affine`).
    pub fn best_affine(&self) -> Affine {
        if self.sform_code != 0 {
            self.sform()
        } else if self.qform_code != 0 {
            self.qform()
        } else {
            let ndim = self.dim[0].clamp(0, 7) as usize;
            let shape: Vec<usize> = self.dim[1..=ndim]
                .iter()
                .map(|&n| n.max(0) as usize)
                .collect();
            shape_zoom_affine(&shape, &self.pixdim[1..=ndim], true)
        }
    }

    /// Stores an image's affine as nibabel does for a new image: in the sform with
    /// code `aligned`, and in the qform with code `unknown`.
    pub fn set_affine(&mut self, affine: &Affine) {
        self.set_sform(affine, 2);
        self.set_qform(affine, 0);
    }

    /// Units of the spatial and time axes, by name (`get_xyzt_units`).
    pub fn units(&self) -> (&'static str, &'static str) {
        (
            unit_name(self.xyzt_units & 7),
            unit_name(self.xyzt_units & 0x38),
        )
    }

    /// Sets the units by name: `unknown`, `meter`, `mm`, `micron` for space and
    /// `unknown`, `sec`, `msec`, `usec`, `hz`, `ppm`, `rads` for time.
    pub fn set_units(&mut self, space: &str, time: &str) -> Result<()> {
        let code = |name: &str, mask: i32| {
            UNIT_CODES
                .iter()
                .find(|(c, n)| *n == name && (*c == 0 || c & mask == *c))
                .map(|(c, _)| *c)
                .ok_or_else(|| Error::header(format!("unknown unit '{name}'")))
        };
        self.xyzt_units = code(space, 7)? | code(time, 0x38)?;
        Ok(())
    }

    pub fn description(&self) -> String {
        text(&self.descrip)
    }

    pub fn set_description(&mut self, value: &str) -> Result<()> {
        set_text(&mut self.descrip, value)
    }

    /// Names of the fields [`NiftiHeader::get`] and [`NiftiHeader::set`] accept, in
    /// header order.
    pub const FIELDS: [&'static str; 39] = [
        "sizeof_hdr",
        "data_type",
        "db_name",
        "extents",
        "session_error",
        "regular",
        "dim_info",
        "dim",
        "intent_p1",
        "intent_p2",
        "intent_p3",
        "intent_code",
        "datatype",
        "bitpix",
        "slice_start",
        "pixdim",
        "vox_offset",
        "scl_slope",
        "scl_inter",
        "slice_end",
        "slice_code",
        "xyzt_units",
        "cal_max",
        "cal_min",
        "slice_duration",
        "toffset",
        "glmax",
        "glmin",
        "descrip",
        "aux_file",
        "qform_code",
        "sform_code",
        "quatern",
        "qoffset",
        "srow_x",
        "srow_y",
        "srow_z",
        "intent_name",
        "magic",
    ];

    /// One field by its standard name. `quatern` and `qoffset` are the three
    /// `quatern_b/c/d` and `qoffset_x/y/z` values, which can also be asked for singly.
    pub fn get(&self, name: &str) -> Option<Value> {
        use Value::*;
        let part = |values: &[f64; 3], which: usize| Float(values[which]);
        Some(match name {
            "sizeof_hdr" => Int(self.version.header_len() as i64),
            "data_type" => Text(text(&self.data_type)),
            "db_name" => Text(text(&self.db_name)),
            "extents" => Int(self.extents.into()),
            "session_error" => Int(self.session_error.into()),
            "regular" => Text(text(&[self.regular])),
            "dim_info" => Int(self.dim_info.into()),
            "dim" => Ints(self.dim.to_vec()),
            "intent_p1" => Float(self.intent_p[0]),
            "intent_p2" => Float(self.intent_p[1]),
            "intent_p3" => Float(self.intent_p[2]),
            "intent_code" => Int(self.intent_code.into()),
            "datatype" => Int(self.datatype.into()),
            "bitpix" => Int(self.bitpix.into()),
            "slice_start" => Int(self.slice_start),
            "pixdim" => Floats(self.pixdim.to_vec()),
            "vox_offset" => Float(self.vox_offset),
            "scl_slope" => Float(self.scl_slope),
            "scl_inter" => Float(self.scl_inter),
            "slice_end" => Int(self.slice_end),
            "slice_code" => Int(self.slice_code.into()),
            "xyzt_units" => Int(self.xyzt_units.into()),
            "cal_max" => Float(self.cal_max),
            "cal_min" => Float(self.cal_min),
            "slice_duration" => Float(self.slice_duration),
            "toffset" => Float(self.toffset),
            "glmax" => Int(self.glmax.into()),
            "glmin" => Int(self.glmin.into()),
            "descrip" => Text(text(&self.descrip)),
            "aux_file" => Text(text(&self.aux_file)),
            "qform_code" => Int(self.qform_code.into()),
            "sform_code" => Int(self.sform_code.into()),
            "quatern" => Floats(self.quatern.to_vec()),
            "quatern_b" => part(&self.quatern, 0),
            "quatern_c" => part(&self.quatern, 1),
            "quatern_d" => part(&self.quatern, 2),
            "qoffset" => Floats(self.qoffset.to_vec()),
            "qoffset_x" => part(&self.qoffset, 0),
            "qoffset_y" => part(&self.qoffset, 1),
            "qoffset_z" => part(&self.qoffset, 2),
            "srow_x" => Floats(self.srow[0].to_vec()),
            "srow_y" => Floats(self.srow[1].to_vec()),
            "srow_z" => Floats(self.srow[2].to_vec()),
            "intent_name" => Text(text(&self.intent_name)),
            "magic" => Text(
                match (self.version, self.single_file) {
                    (Version::One, true) => "n+1",
                    (Version::One, false) => "ni1",
                    (Version::Two, true) => "n+2",
                    (Version::Two, false) => "ni2",
                }
                .to_owned(),
            ),
            _ => return None,
        })
    }

    /// Sets one field by name. `sizeof_hdr` and `magic` follow from the version and
    /// cannot be set.
    pub fn set(&mut self, name: &str, value: &Value) -> Result<()> {
        let wrong = || Error::header(format!("wrong kind of value for `{name}`"));
        let float = || match value {
            Value::Float(x) => Ok(*x),
            Value::Int(x) => Ok(*x as f64),
            _ => Err(wrong()),
        };
        let int = || match value {
            Value::Int(x) => Ok(*x),
            Value::Float(x) if x.fract() == 0.0 => Ok(*x as i64),
            _ => Err(wrong()),
        };
        let sized = |limit: i64| -> Result<i64> {
            let x = int()?;
            if (-limit - 1..=limit).contains(&x) {
                Ok(x)
            } else {
                Err(Error::header(format!("{x} is out of range for `{name}`")))
            }
        };
        let floats = |n: usize| -> Result<Vec<f64>> {
            match value {
                Value::Floats(v) if v.len() == n => Ok(v.clone()),
                Value::Ints(v) if v.len() == n => Ok(v.iter().map(|&x| x as f64).collect()),
                _ => Err(Error::header(format!("`{name}` takes {n} numbers"))),
            }
        };
        let string = || match value {
            Value::Text(s) => Ok(s.as_str()),
            _ => Err(wrong()),
        };
        match name {
            "data_type" => set_text(&mut self.data_type, string()?)?,
            "db_name" => set_text(&mut self.db_name, string()?)?,
            "extents" => self.extents = sized(i32::MAX.into())? as i32,
            "session_error" => self.session_error = sized(i16::MAX.into())? as i16,
            "dim_info" => self.dim_info = sized(127)?.max(0) as u8,
            "dim" => match value {
                Value::Ints(v) if v.len() == 8 => self.dim.copy_from_slice(v),
                _ => return Err(Error::header("`dim` takes 8 integers")),
            },
            "intent_p1" => self.intent_p[0] = float()?,
            "intent_p2" => self.intent_p[1] = float()?,
            "intent_p3" => self.intent_p[2] = float()?,
            "intent_code" => self.intent_code = sized(i32::MAX.into())? as i32,
            "datatype" => {
                let code = sized(i16::MAX.into())? as i16;
                let dtype = type_from_code(code)
                    .ok_or_else(|| Error::header(format!("unsupported datatype code {code}")))?;
                self.set_dtype(dtype);
            }
            "slice_start" => self.slice_start = int()?,
            "slice_end" => self.slice_end = int()?,
            "slice_code" => self.slice_code = sized(127)? as i32,
            "pixdim" => self.pixdim.copy_from_slice(&floats(8)?),
            "vox_offset" => self.vox_offset = float()?,
            "scl_slope" => self.scl_slope = float()?,
            "scl_inter" => self.scl_inter = float()?,
            "xyzt_units" => self.xyzt_units = sized(127)? as i32,
            "cal_max" => self.cal_max = float()?,
            "cal_min" => self.cal_min = float()?,
            "slice_duration" => self.slice_duration = float()?,
            "toffset" => self.toffset = float()?,
            "glmax" => self.glmax = sized(i32::MAX.into())? as i32,
            "glmin" => self.glmin = sized(i32::MAX.into())? as i32,
            "descrip" => set_text(&mut self.descrip, string()?)?,
            "aux_file" => set_text(&mut self.aux_file, string()?)?,
            "intent_name" => set_text(&mut self.intent_name, string()?)?,
            "qform_code" | "sform_code" => {
                let code = int()? as i32;
                if !XFORM_CODES.iter().any(|(c, _)| *c == code) {
                    return Err(Error::header(format!("{code} is not an xform code")));
                }
                if name == "qform_code" {
                    self.qform_code = code;
                } else {
                    self.sform_code = code;
                }
            }
            "quatern" => self.quatern.copy_from_slice(&floats(3)?),
            "quatern_b" => self.quatern[0] = float()?,
            "quatern_c" => self.quatern[1] = float()?,
            "quatern_d" => self.quatern[2] = float()?,
            "qoffset" => self.qoffset.copy_from_slice(&floats(3)?),
            "qoffset_x" => self.qoffset[0] = float()?,
            "qoffset_y" => self.qoffset[1] = float()?,
            "qoffset_z" => self.qoffset[2] = float()?,
            "srow_x" => self.srow[0].copy_from_slice(&floats(4)?),
            "srow_y" => self.srow[1].copy_from_slice(&floats(4)?),
            "srow_z" => self.srow[2].copy_from_slice(&floats(4)?),
            "sizeof_hdr" | "magic" | "bitpix" | "regular" => {
                return Err(Error::header(format!("`{name}` cannot be set directly")));
            }
            _ => {
                return Err(Error::header(format!(
                    "NIfTI headers have no field `{name}`"
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::affine::close;

    const AFFINE: Affine = [
        [-0.5, 0.0, 0.0, 10.0],
        [0.0, 0.5, 0.0, -20.0],
        [0.0, 0.0, 2.0, 30.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    fn sample() -> NiftiHeader {
        let mut h = NiftiHeader::for_image(&[4, 5, 6, 7], DType::I16, &AFFINE).unwrap();
        h.set_description("a test").unwrap();
        h.set_units("mm", "sec").unwrap();
        h.set_slope_inter(Some((0.5, -3.0)));
        h.pixdim[4] = 2.5;
        h.vox_offset = 352.0;
        h.intent_code = 1007;
        h
    }

    #[test]
    fn both_versions_and_byte_orders_round_trip() {
        for version in [Version::One, Version::Two] {
            for endian in [Endian::Little, Endian::Big] {
                for single_file in [true, false] {
                    let mut h = sample();
                    (h.version, h.endian, h.single_file) = (version, endian, single_file);
                    let bytes = h.to_bytes().unwrap();
                    assert_eq!(bytes.len(), version.header_len());
                    assert_eq!(NiftiHeader::sniff(&bytes), Some((version, endian)));
                    assert_eq!(
                        NiftiHeader::parse(&bytes).unwrap(),
                        h,
                        "{version:?} {endian:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn geometry() {
        let h = sample();
        assert_eq!(h.shape().unwrap(), [4, 5, 6, 7]);
        assert_eq!(h.zooms(), [0.5, 0.5, 2.0, 2.5]);
        assert_eq!(h.dtype().unwrap(), DType::I16);
        assert_eq!((h.qform_code, h.sform_code), (0, 2));
        assert_eq!(h.best_affine(), AFFINE);
        // The qform holds the same affine: a flip, so qfac is -1.
        assert_eq!(h.pixdim[0], -1.0);
        assert!(close(&h.qform(), &AFFINE, 1e-12));
        assert_eq!(h.units(), ("mm", "sec"));
        assert_eq!(h.slope_inter().unwrap(), Some((0.5, -3.0)));
        assert_eq!(h.data_offset(), 352);
    }

    #[test]
    fn affine_fallbacks() {
        let mut h = sample();
        h.sform_code = 0;
        h.qform_code = 1;
        assert!(close(&h.best_affine(), &AFFINE, 1e-12));
        h.qform_code = 0;
        let base = h.best_affine();
        assert_eq!(base[0], [-0.5, 0.0, 0.0, 0.75]);
        assert_eq!(base[2], [0.0, 0.0, 2.0, -5.0]);
        // An oblique affine survives the quaternion.
        let rotation = quat_to_mat([0.9, 0.1, -0.3, 0.3].map(|x: f64| x / 1.0f64.sqrt()));
        let oblique = from_matvec(
            &std::array::from_fn(|r| std::array::from_fn(|c| rotation[r][c] * [1.0, 2.0, 3.0][c])),
            [5.0, 6.0, 7.0],
        );
        h.set_qform(&oblique, 1);
        // To the precision of the float32 quaternion a NIfTI-1 header holds.
        assert!(close(&h.best_affine(), &oblique, 1e-5));
    }

    #[test]
    fn scaling_rules() {
        let mut h = sample();
        for slope in [0.0, f64::NAN, f64::INFINITY] {
            h.scl_slope = slope;
            assert_eq!(h.slope_inter().unwrap(), None);
        }
        h.scl_slope = 2.0;
        h.scl_inter = f64::NAN;
        assert!(h.slope_inter().is_err());
    }

    #[test]
    fn faults_are_fixed_on_parse() {
        let mut h = sample();
        h.bitpix = 7;
        h.pixdim[0] = 0.0;
        h.pixdim[2] = -0.5;
        h.vox_offset = 0.0;
        let parsed = NiftiHeader::parse(&h.to_bytes().unwrap()).unwrap();
        assert_eq!(
            (parsed.bitpix, parsed.pixdim[0], parsed.pixdim[2]),
            (16, 1.0, 0.5)
        );
        assert_eq!(parsed.data_offset(), 352);
        assert!(NiftiHeader::parse(&[0; 348]).is_err());
        let mut large = sample();
        large.dim[1] = 40_000;
        assert!(large.to_bytes().is_err());
        large.version = Version::Two;
        assert_eq!(
            NiftiHeader::parse(&large.to_bytes().unwrap()).unwrap().dim[1],
            40_000
        );
    }

    #[test]
    fn fields_by_name() {
        let mut h = sample();
        for name in NiftiHeader::FIELDS {
            assert!(h.get(name).is_some(), "{name}");
        }
        assert_eq!(h.get("descrip"), Some(Value::Text("a test".to_owned())));
        assert_eq!(h.get("magic"), Some(Value::Text("n+1".to_owned())));
        h.set("descrip", &Value::Text("changed".to_owned()))
            .unwrap();
        h.set("cal_max", &Value::Int(7)).unwrap();
        h.set("srow_x", &Value::Floats(vec![1.0, 2.0, 3.0, 4.0]))
            .unwrap();
        h.set("datatype", &Value::Int(64)).unwrap();
        assert_eq!(
            (h.description().as_str(), h.cal_max, h.srow[0], h.bitpix),
            ("changed", 7.0, [1.0, 2.0, 3.0, 4.0], 64)
        );
        assert!(h.set("descrip", &Value::Text("x".repeat(81))).is_err());
        assert!(h.set("qform_code", &Value::Int(9)).is_err());
        assert!(h.set("nope", &Value::Int(0)).is_err());
        assert!(h.set("magic", &Value::Text("n+2".to_owned())).is_err());
        assert_eq!(h.get("nope"), None);
    }
}
