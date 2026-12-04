//! The FreeSurfer MGH header.
//!
//! Ports `freesurfer.mghformat.MGHHeader`. The file is big-endian throughout: 284
//! bytes of header, of which the first 90 are in use, then the voxels, then a footer
//! with the acquisition parameters. Header and footer are held here as one block of
//! the file's bytes.

use super::{Endian, Field, Kind, Reader, Value};
use crate::affine::{Affine, IDENTITY, from_matvec, to_matvec};
use crate::dtype::DType;
use crate::error::{Error, Result};

/// Bytes before the voxel data.
pub const LEN: usize = 284;
/// Bytes of acquisition parameters after the voxel data.
pub const FOOTER_LEN: usize = 20;

const fn field(name: &'static str, at: usize, kind: Kind) -> Field {
    Field { name, at, kind }
}

const VERSION: Field = field("version", 0, Kind::I32);
const DIMS: Field = field("dims", 4, Kind::I32s(4));
const TYPE: Field = field("type", 20, Kind::I32);
const GOOD_RAS: Field = field("goodRASFlag", 28, Kind::I16);
const DELTA: Field = field("delta", 30, Kind::F32s(3));
const MDC: Field = field("Mdc", 42, Kind::F32s(9));
const PXYZ_C: Field = field("Pxyz_c", 78, Kind::F32s(3));
const TR: Field = field("tr", LEN, Kind::F32);

/// `mghformat.header_dtd` then `footer_dtd`. `Mdc` holds the direction cosines of the
/// three voxel axes, one axis after another.
const FIELDS: [Field; 13] = [
    VERSION,
    DIMS,
    TYPE,
    field("dof", 24, Kind::I32),
    GOOD_RAS,
    DELTA,
    MDC,
    PXYZ_C,
    TR,
    field("flip_angle", LEN + 4, Kind::F32),
    field("te", LEN + 8, Kind::F32),
    field("ti", LEN + 12, Kind::F32),
    field("fov", LEN + 16, Kind::F32),
];

/// MGH type codes (`mghformat.data_type_codes`).
const TYPES: [(DType, i32); 4] = [
    (DType::U8, 0),
    (DType::I16, 4),
    (DType::I32, 1),
    (DType::F32, 3),
];

/// An MGH header, with its footer.
#[derive(Debug, Clone, PartialEq)]
pub struct MghHeader {
    bytes: [u8; LEN + FOOTER_LEN],
}

impl Default for MghHeader {
    fn default() -> Self {
        Self::new()
    }
}

impl MghHeader {
    /// MGH files are big-endian.
    pub const ENDIAN: Endian = Endian::Big;

    /// An empty header, as nibabel makes one: a 1x1x1 `float32` volume with unit
    /// voxels in nibabel's default orientation.
    pub fn new() -> Self {
        let mut header = Self {
            bytes: [0; LEN + FOOTER_LEN],
        };
        header.put(&VERSION, Value::Int(1));
        header.put(&DIMS, Value::Ints(vec![1; 4]));
        header.put(&TYPE, Value::Int(3));
        header.set_default_affine();
        header
    }

    /// A header for an image of this shape and type at this affine.
    pub fn for_image(shape: &[usize], dtype: DType, affine: &Affine) -> Result<Self> {
        let mut header = Self::new();
        header.set_shape(shape)?;
        header.set_dtype(dtype)?;
        header.set_affine(affine);
        Ok(header)
    }

    /// Whether `head` starts like an MGH header: version 1, a known type, and a volume
    /// with something in it. There is no magic number.
    pub fn sniff(head: &[u8]) -> bool {
        if head.len() < 90 {
            return false;
        }
        let r = Reader {
            bytes: head,
            endian: Self::ENDIAN,
        };
        r.i32(0) == 1
            && TYPES.iter().any(|(_, code)| *code == r.i32(TYPE.at))
            && (0..4).all(|i| r.i32(DIMS.at + 4 * i) > 0)
    }

    /// Parses the header; `footer` is what follows the voxel data, if anything does.
    /// A header that says its orientation is not good gets the default one, as in
    /// nibabel.
    pub fn parse(head: &[u8], footer: &[u8]) -> Result<Self> {
        if head.len() < LEN {
            return Err(Error::format(format!(
                "an MGH header is {LEN} bytes, and only {} are there",
                head.len()
            )));
        }
        let mut header = Self {
            bytes: [0; LEN + FOOTER_LEN],
        };
        header.bytes[..LEN].copy_from_slice(&head[..LEN]);
        let have = footer.len().min(FOOTER_LEN);
        header.bytes[LEN..LEN + have].copy_from_slice(&footer[..have]);
        if header.get("version") != Some(Value::Int(1)) {
            return Err(Error::format("not an MGH file: the version is not 1"));
        }
        if header.get("goodRASFlag") == Some(Value::Int(0)) {
            header.set_default_affine();
        }
        Ok(header)
    }

    fn set_default_affine(&mut self) {
        self.put(&GOOD_RAS, Value::Int(1));
        self.put(&DELTA, Value::Floats(vec![1.0; 3]));
        self.put(
            &MDC,
            Value::Floats(vec![-1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0]),
        );
        self.put(&PXYZ_C, Value::Floats(vec![0.0; 3]));
    }

    /// The 284 bytes that go before the voxel data.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.bytes[..LEN].to_vec()
    }

    /// The bytes that go after the voxel data.
    pub fn footer_bytes(&self) -> Vec<u8> {
        self.bytes[LEN..].to_vec()
    }

    fn put(&mut self, field: &Field, value: Value) {
        field
            .set(&mut self.bytes, Self::ENDIAN, &value)
            .expect("the value fits the field");
    }

    fn ints(&self, field: &Field) -> Vec<i64> {
        match field.get(&self.bytes, Self::ENDIAN) {
            Value::Ints(values) => values,
            _ => unreachable!("an integer array field"),
        }
    }

    fn floats(&self, field: &Field) -> Vec<f64> {
        match field.get(&self.bytes, Self::ENDIAN) {
            Value::Floats(values) => values,
            Value::Float(value) => vec![value],
            _ => unreachable!("a float field"),
        }
    }

    /// Field names, in file order.
    pub fn fields(&self) -> Vec<&'static str> {
        FIELDS.iter().map(|f| f.name).collect()
    }

    pub fn get(&self, name: &str) -> Option<Value> {
        let field = FIELDS.iter().find(|f| f.name == name)?;
        Some(field.get(&self.bytes, Self::ENDIAN))
    }

    pub fn set(&mut self, name: &str, value: &Value) -> Result<()> {
        let field = FIELDS
            .iter()
            .find(|f| f.name == name)
            .ok_or_else(|| Error::header(format!("no header field named {name}")))?;
        if name == "version" {
            return Err(Error::header("version is fixed by the format"));
        }
        field.set(&mut self.bytes, Self::ENDIAN, value)
    }

    /// Array shape: three dimensions, or four if there is more than one frame.
    pub fn shape(&self) -> Result<Vec<usize>> {
        let mut shape = self
            .ints(&DIMS)
            .into_iter()
            .map(|n| {
                usize::try_from(n).map_err(|_| Error::header(format!("negative dimension {n}")))
            })
            .collect::<Result<Vec<usize>>>()?;
        if shape[3] == 1 {
            shape.pop();
        }
        Ok(shape)
    }

    pub fn set_shape(&mut self, shape: &[usize]) -> Result<()> {
        if shape.is_empty() || shape.len() > 4 || shape.iter().any(|&n| n > i32::MAX as usize) {
            return Err(Error::header(format!(
                "MGH holds one to four dimensions, not {shape:?}"
            )));
        }
        let mut dims = vec![1i64; 4];
        for (slot, &size) in dims.iter_mut().zip(shape) {
            *slot = size as i64;
        }
        self.put(&DIMS, Value::Ints(dims));
        Ok(())
    }

    /// Element type of the stored voxels.
    pub fn dtype(&self) -> Result<DType> {
        let code = self.ints(&Field {
            kind: Kind::I32s(1),
            ..TYPE
        })[0];
        TYPES
            .iter()
            .find(|(_, c)| i64::from(*c) == code)
            .map(|(dtype, _)| *dtype)
            .ok_or_else(|| Error::unsupported(format!("MGH type code {code} is not supported")))
    }

    /// Sets the element type: MGH stores `uint8`, `int16`, `int32` or `float32`.
    pub fn set_dtype(&mut self, dtype: DType) -> Result<()> {
        let (_, code) = TYPES.iter().find(|(d, _)| *d == dtype).ok_or_else(|| {
            Error::unsupported(format!(
                "MGH cannot store {} voxels; save as uint8, int16, int32 or float32",
                dtype.name()
            ))
        })?;
        self.put(&TYPE, Value::Int(i64::from(*code)));
        Ok(())
    }

    /// Voxel sizes, and for a series the repetition time (`get_zooms`).
    pub fn zooms(&self) -> Vec<f64> {
        let mut zooms = self.floats(&DELTA);
        if self.ints(&DIMS)[3] != 1 {
            zooms.push(self.floats(&TR)[0]);
        }
        zooms
    }

    /// Sets three voxel sizes, and with a fourth number the repetition time.
    pub fn set_zooms(&mut self, zooms: &[f64]) -> Result<()> {
        if !(3..=4).contains(&zooms.len())
            || zooms[..3].iter().any(|&z| z <= 0.0 || z.is_nan())
            || zooms.get(3).is_some_and(|&tr| tr < 0.0 || tr.is_nan())
        {
            return Err(Error::header(
                "MGH zooms are three positive voxel sizes, then optionally a repetition time",
            ));
        }
        self.put(&DELTA, Value::Floats(zooms[..3].to_vec()));
        if let Some(&tr) = zooms.get(3) {
            self.put(&TR, Value::Float(tr));
        }
        Ok(())
    }

    /// Where the footer starts: after the header and the voxels.
    pub fn footer_offset(&self) -> Result<u64> {
        let voxels: u64 = self.ints(&DIMS).iter().map(|&n| n.max(0) as u64).product();
        Ok(LEN as u64 + voxels * self.dtype()?.size() as u64)
    }

    /// The voxel-to-world affine (`get_affine`): the direction cosines scaled by the
    /// voxel sizes, placed so the centre of the volume is at `Pxyz_c`.
    pub fn affine(&self) -> Affine {
        let delta = self.floats(&DELTA);
        let cosines = self.floats(&MDC);
        let dims = self.ints(&DIMS);
        let centre = self.floats(&PXYZ_C);
        // Axis `c` of the volume is the `c`th triple of `Mdc`.
        let matrix: [[f64; 3]; 3] =
            std::array::from_fn(|r| std::array::from_fn(|c| cosines[3 * c + r] * delta[c]));
        let translation: [f64; 3] = std::array::from_fn(|r| {
            centre[r] - (0..3).map(|c| matrix[r][c] * dims[c] as f64).sum::<f64>() / 2.0
        });
        from_matvec(&matrix, translation)
    }

    /// Stores an affine (`MGHImage._affine2header`). Set the shape first: the centre
    /// of the volume depends on it.
    pub fn set_affine(&mut self, affine: &Affine) {
        let (matrix, translation) = to_matvec(affine);
        let dims = self.ints(&DIMS);
        let delta: Vec<f64> = (0..3)
            .map(|c| {
                (0..3)
                    .map(|r| matrix[r][c] * matrix[r][c])
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        let cosines: Vec<f64> = (0..9)
            .map(|i| {
                let (c, r) = (i / 3, i % 3);
                if delta[c] > 0.0 {
                    matrix[r][c] / delta[c]
                } else {
                    IDENTITY[r][c]
                }
            })
            .collect();
        let centre: Vec<f64> = (0..3)
            .map(|r| {
                (0..3).map(|c| matrix[r][c] * dims[c] as f64).sum::<f64>() / 2.0 + translation[r]
            })
            .collect();
        self.put(&GOOD_RAS, Value::Int(1));
        self.put(&DELTA, Value::Floats(delta));
        self.put(&MDC, Value::Floats(cosines));
        self.put(&PXYZ_C, Value::Floats(centre));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::affine::close;

    #[test]
    fn defaults() {
        let h = MghHeader::new();
        assert_eq!(h.shape().unwrap(), [1, 1, 1]);
        assert_eq!(h.dtype().unwrap(), DType::F32);
        assert_eq!(h.zooms(), [1.0, 1.0, 1.0]);
        // The orientation nibabel gives a header without one.
        let default = [
            [-1.0, 0.0, 0.0, 0.5],
            [0.0, 0.0, -1.0, 0.5],
            [0.0, 1.0, 0.0, -0.5],
            [0.0, 0.0, 0.0, 1.0],
        ];
        assert_eq!(h.affine(), default);
        assert!(MghHeader::sniff(&h.to_bytes()));
        assert_eq!(h.to_bytes().len(), 284);
        assert_eq!(h.footer_offset().unwrap(), 288);
    }

    #[test]
    fn affine_round_trip_and_fields() {
        let affine = [
            [0.0, 0.0, 2.5, -30.0],
            [-1.5, 0.0, 0.0, 40.0],
            [0.0, 3.0, 0.0, -7.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let mut h = MghHeader::for_image(&[4, 6, 8, 3], DType::I16, &affine).unwrap();
        assert!(close(&h.affine(), &affine, 1e-5));
        assert_eq!(h.shape().unwrap(), [4, 6, 8, 3]);
        h.set_zooms(&[1.5, 3.0, 2.5, 2.0]).unwrap();
        assert_eq!(h.zooms(), [1.5, 3.0, 2.5, 2.0]);
        assert_eq!(h.get("tr"), Some(Value::Float(2.0)));
        h.set("flip_angle", &Value::Float(0.5)).unwrap();
        assert!(h.set_dtype(DType::F64).is_err() && h.set_zooms(&[1.0]).is_err());

        let parsed = MghHeader::parse(&h.to_bytes(), &h.footer_bytes()).unwrap();
        assert_eq!(parsed, h);
        // Without a footer the acquisition parameters are zero.
        let bare = MghHeader::parse(&h.to_bytes(), &[]).unwrap();
        assert_eq!(bare.get("flip_angle"), Some(Value::Float(0.0)));
        assert_eq!(bare.shape().unwrap(), [4, 6, 8, 3]);

        let mut bad = h.clone();
        bad.set("goodRASFlag", &Value::Int(0)).unwrap();
        let mended = MghHeader::parse(&bad.to_bytes(), &[]).unwrap();
        assert_eq!(mended.zooms()[..3], [1.0, 1.0, 1.0]);
    }
}
