//! The Analyze 7.5 header and its SPM99 and SPM2 variants.
//!
//! Ports `analyze.AnalyzeHeader`, `spm99analyze.Spm99AnalyzeHeader` and
//! `spm2analyze.Spm2AnalyzeHeader`. The three share one 348-byte layout and differ in
//! what a few fields mean: SPM99 keeps a scale factor in `funused1` and an origin in
//! `originator`; SPM2 adds an intercept in `funused2`. The header is held as the bytes
//! of the file, so fields niitrous has no use for survive a round trip.

use super::{Endian, Field, Kind, Reader, Value, type_code, type_from_code};
use crate::affine::{self, Affine, IDENTITY, shape_zoom_affine};
use crate::dtype::DType;
use crate::error::{Error, Result};

/// Bytes in the header.
pub const LEN: usize = 348;

/// Which reading of the shared layout applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Flavor {
    /// Plain Analyze 7.5: no scaling, no origin.
    Analyze,
    /// SPM99: a scale factor and an origin.
    Spm99,
    /// SPM2: a scale factor, an intercept and an origin.
    Spm2,
}

impl Flavor {
    pub fn name(self) -> &'static str {
        match self {
            Self::Analyze => "analyze",
            Self::Spm99 => "spm99",
            Self::Spm2 => "spm2",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Analyze, Self::Spm99, Self::Spm2]
            .into_iter()
            .find(|f| f.name() == name)
    }

    fn is_spm(self) -> bool {
        self != Self::Analyze
    }
}

const fn field(name: &'static str, at: usize, kind: Kind) -> Field {
    Field { name, at, kind }
}

const DIM: Field = field("dim", 40, Kind::I16s(8));
const DATATYPE: Field = field("datatype", 70, Kind::I16);
const BITPIX: Field = field("bitpix", 72, Kind::I16);
const PIXDIM: Field = field("pixdim", 76, Kind::F32s(8));
const VOX_OFFSET: Field = field("vox_offset", 108, Kind::F32);
const SCL_SLOPE: Field = field("scl_slope", 112, Kind::F32);
const SCL_INTER: Field = field("scl_inter", 116, Kind::F32);
const ORIGIN: Field = field("origin", 253, Kind::I16s(5));

/// The layout as plain Analyze names it (`analyze.header_dtype`).
const FIELDS: [Field; 43] = [
    field("sizeof_hdr", 0, Kind::I32),
    field("data_type", 4, Kind::Text(10)),
    field("db_name", 14, Kind::Text(18)),
    field("extents", 32, Kind::I32),
    field("session_error", 36, Kind::I16),
    field("regular", 38, Kind::Text(1)),
    field("hkey_un0", 39, Kind::Text(1)),
    DIM,
    field("vox_units", 56, Kind::Text(4)),
    field("cal_units", 60, Kind::Text(8)),
    field("unused1", 68, Kind::I16),
    DATATYPE,
    BITPIX,
    field("dim_un0", 74, Kind::I16),
    PIXDIM,
    VOX_OFFSET,
    field("funused1", 112, Kind::F32),
    field("funused2", 116, Kind::F32),
    field("funused3", 120, Kind::F32),
    field("cal_max", 124, Kind::F32),
    field("cal_min", 128, Kind::F32),
    field("compressed", 132, Kind::I32),
    field("verified", 136, Kind::I32),
    field("glmax", 140, Kind::I32),
    field("glmin", 144, Kind::I32),
    field("descrip", 148, Kind::Text(80)),
    field("aux_file", 228, Kind::Text(24)),
    field("orient", 252, Kind::Text(1)),
    field("originator", 253, Kind::Text(10)),
    field("generated", 263, Kind::Text(10)),
    field("scannum", 273, Kind::Text(10)),
    field("patient_id", 283, Kind::Text(10)),
    field("exp_date", 293, Kind::Text(10)),
    field("exp_time", 303, Kind::Text(10)),
    field("hist_un0", 313, Kind::Text(3)),
    field("views", 316, Kind::I32),
    field("vols_added", 320, Kind::I32),
    field("start_field", 324, Kind::I32),
    field("field_skip", 328, Kind::I32),
    field("omax", 332, Kind::I32),
    field("omin", 336, Kind::I32),
    field("smax", 340, Kind::I32),
    field("smin", 344, Kind::I32),
];

/// The element types Analyze has codes for.
const DTYPES: [DType; 7] = [
    DType::U8,
    DType::I16,
    DType::I32,
    DType::F32,
    DType::C64,
    DType::F64,
    DType::Rgb,
];

/// An Analyze header.
#[derive(Debug, Clone, PartialEq)]
pub struct AnalyzeHeader {
    pub flavor: Flavor,
    /// Byte order of `bytes`.
    pub endian: Endian,
    bytes: [u8; LEN],
}

impl AnalyzeHeader {
    /// An empty header, as nibabel makes one: no dimensions, unit voxels, `float32`.
    pub fn new(flavor: Flavor) -> Self {
        let mut header = Self {
            flavor,
            endian: Endian::NATIVE,
            bytes: [0; LEN],
        };
        let set = |h: &mut Self, f: &Field, v: Value| {
            f.set(&mut h.bytes, h.endian, &v).expect("defaults fit");
        };
        set(&mut header, &FIELDS[0], Value::Int(LEN as i64));
        set(&mut header, &DIM, Value::Ints(vec![0, 1, 1, 1, 1, 1, 1, 1]));
        set(&mut header, &PIXDIM, Value::Floats(vec![1.0; 8]));
        header
            .set_dtype(DType::F32)
            .expect("float32 is an Analyze type");
        if flavor.is_spm() {
            set(&mut header, &SCL_SLOPE, Value::Float(1.0));
        }
        header
    }

    /// A header for an image of this shape and type at this affine.
    pub fn for_image(
        flavor: Flavor,
        shape: &[usize],
        dtype: DType,
        affine: &Affine,
    ) -> Result<Self> {
        let mut header = Self::new(flavor);
        header.set_shape(shape)?;
        header.set_dtype(dtype)?;
        header.set_affine(affine);
        Ok(header)
    }

    /// Whether `head` starts with an Analyze header: the right size in the first field,
    /// in either byte order, and no NIfTI magic (`Spm2AnalyzeHeader.may_contain_header`).
    pub fn sniff(head: &[u8]) -> bool {
        head.len() >= LEN
            && !matches!(&head[344..348], b"ni1\0" | b"n+1\0")
            && [348i32.to_le_bytes(), 348i32.to_be_bytes()]
                .contains(&[head[0], head[1], head[2], head[3]])
    }

    /// Parses a header, mending what nibabel mends on loading: `bitpix` that disagrees
    /// with the datatype, and voxel sizes that are zero or negative.
    pub fn parse(head: &[u8], flavor: Flavor) -> Result<Self> {
        if head.len() < LEN {
            return Err(Error::format(format!(
                "an Analyze header is {LEN} bytes, and only {} are there",
                head.len()
            )));
        }
        let bytes: [u8; LEN] = head[..LEN].try_into().expect("sized slice");
        // `guessed_endian`: the number of dimensions is small in the right byte order.
        let native = Reader {
            bytes: &bytes,
            endian: Endian::NATIVE,
        };
        let is_native = match native.i16(DIM.at) {
            0 => native.i32(0) == LEN as i32,
            1..=7 => true,
            _ => false,
        };
        let endian = match (is_native, Endian::NATIVE) {
            (true, endian) => endian,
            (false, Endian::Little) => Endian::Big,
            (false, Endian::Big) => Endian::Little,
        };
        let mut header = Self {
            flavor,
            endian,
            bytes,
        };
        header.fix();
        Ok(header)
    }

    fn fix(&mut self) {
        if let Some(dtype) = type_from_code(self.i16(&DATATYPE)) {
            let bits = type_code(dtype).1;
            self.put(&BITPIX, Value::Int(i64::from(bits)));
        }
        let mut pixdim = self.floats(&PIXDIM);
        for size in &mut pixdim[1..4] {
            *size = if *size == 0.0 { 1.0 } else { size.abs() };
        }
        self.put(&PIXDIM, Value::Floats(pixdim));
    }

    /// The header as file bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.bytes.to_vec()
    }

    /// The same header in another byte order.
    pub fn with_endian(&self, endian: Endian) -> Self {
        let mut out = Self {
            flavor: self.flavor,
            endian,
            bytes: self.bytes,
        };
        if endian != self.endian {
            for field in &FIELDS {
                let value = field.get(&self.bytes, self.endian);
                field
                    .set(&mut out.bytes, endian, &value)
                    .expect("same field");
            }
        }
        out
    }

    fn i16(&self, field: &Field) -> i16 {
        Reader {
            bytes: &self.bytes,
            endian: self.endian,
        }
        .i16(field.at)
    }

    fn f32(&self, field: &Field) -> f64 {
        f64::from(
            Reader {
                bytes: &self.bytes,
                endian: self.endian,
            }
            .f32(field.at),
        )
    }

    fn ints(&self, field: &Field) -> Vec<i64> {
        match field.get(&self.bytes, self.endian) {
            Value::Ints(values) => values,
            _ => unreachable!("an integer array field"),
        }
    }

    fn floats(&self, field: &Field) -> Vec<f64> {
        match field.get(&self.bytes, self.endian) {
            Value::Floats(values) => values,
            _ => unreachable!("a float array field"),
        }
    }

    /// Sets a field to a value known to fit it.
    fn put(&mut self, field: &Field, value: Value) {
        field
            .set(&mut self.bytes, self.endian, &value)
            .expect("the value fits the field");
    }

    /// The field of this name in this flavour: SPM renames three of them.
    fn field(&self, name: &str) -> Option<Field> {
        let spm = self.flavor.is_spm();
        match name {
            "scl_slope" if spm => Some(SCL_SLOPE),
            "scl_inter" if self.flavor == Flavor::Spm2 => Some(SCL_INTER),
            "origin" if spm => Some(ORIGIN),
            "funused1" | "originator" if spm => None,
            "funused2" if self.flavor == Flavor::Spm2 => None,
            _ => FIELDS.iter().find(|f| f.name == name).copied(),
        }
    }

    /// Field names, in file order.
    pub fn fields(&self) -> Vec<&'static str> {
        FIELDS
            .iter()
            .map(|f| match f.name {
                "funused1" if self.flavor.is_spm() => "scl_slope",
                "funused2" if self.flavor == Flavor::Spm2 => "scl_inter",
                "originator" if self.flavor.is_spm() => "origin",
                name => name,
            })
            .collect()
    }

    /// One field by name.
    pub fn get(&self, name: &str) -> Option<Value> {
        Some(self.field(name)?.get(&self.bytes, self.endian))
    }

    /// Sets one field by name.
    pub fn set(&mut self, name: &str, value: &Value) -> Result<()> {
        let field = self
            .field(name)
            .ok_or_else(|| Error::header(format!("no header field named {name}")))?;
        if name == "sizeof_hdr" {
            return Err(Error::header("sizeof_hdr is fixed by the format"));
        }
        field.set(&mut self.bytes, self.endian, value)
    }

    /// Array shape: the first `dim[0]` sizes.
    pub fn shape(&self) -> Result<Vec<usize>> {
        let dim = self.ints(&DIM);
        let ndim = dim[0];
        if !(0..=7).contains(&ndim) {
            return Err(Error::header(format!(
                "dim[0] = {ndim} is not between 0 and 7"
            )));
        }
        if ndim == 0 {
            return Ok(vec![0]);
        }
        dim[1..=ndim as usize]
            .iter()
            .map(|&n| {
                usize::try_from(n).map_err(|_| Error::header(format!("negative dimension {n}")))
            })
            .collect()
    }

    pub fn set_shape(&mut self, shape: &[usize]) -> Result<()> {
        if shape.len() > 7 || shape.iter().any(|&n| n > i16::MAX as usize) {
            return Err(Error::header(format!(
                "Analyze holds at most 7 dimensions of at most {} each, not {shape:?}",
                i16::MAX
            )));
        }
        let mut dim = vec![1i64; 8];
        dim[0] = shape.len() as i64;
        for (slot, &size) in dim[1..].iter_mut().zip(shape) {
            *slot = size as i64;
        }
        self.put(&DIM, Value::Ints(dim));
        Ok(())
    }

    /// Element type of the stored voxels.
    pub fn dtype(&self) -> Result<DType> {
        let code = self.i16(&DATATYPE);
        type_from_code(code)
            .ok_or_else(|| Error::unsupported(format!("datatype code {code} is not supported")))
    }

    /// Sets the element type. Analyze has no code for `int8`, unsigned integers wider
    /// than a byte, 64-bit integers, `complex128` or RGBA.
    pub fn set_dtype(&mut self, dtype: DType) -> Result<()> {
        if !DTYPES.contains(&dtype) {
            return Err(Error::unsupported(format!(
                "Analyze cannot store {} voxels; save as uint8, int16, int32, float32, \
                 float64 or complex64, or as NIfTI",
                dtype.name()
            )));
        }
        let (code, bits) = type_code(dtype);
        self.put(&DATATYPE, Value::Int(i64::from(code)));
        self.put(&BITPIX, Value::Int(i64::from(bits)));
        Ok(())
    }

    fn ndim(&self) -> usize {
        self.i16(&DIM).clamp(0, 7) as usize
    }

    /// Voxel sizes, one per dimension.
    pub fn zooms(&self) -> Vec<f64> {
        self.floats(&PIXDIM)[1..=self.ndim()].to_vec()
    }

    pub fn set_zooms(&mut self, zooms: &[f64]) -> Result<()> {
        if zooms.len() > 7 || zooms.iter().any(|&z| z < 0.0 || z.is_nan()) {
            return Err(Error::header(
                "zooms must be at most 7 non-negative numbers",
            ));
        }
        let mut pixdim = self.floats(&PIXDIM);
        pixdim[1..=zooms.len()].copy_from_slice(zooms);
        self.put(&PIXDIM, Value::Floats(pixdim));
        Ok(())
    }

    /// The scaling to apply to stored values, or `None`. Plain Analyze has none; SPM99
    /// has a slope; SPM2 a slope and intercept, or failing a valid slope, whatever the
    /// `gl` and `cal` ranges imply (`Spm2AnalyzeHeader.get_slope_inter`).
    pub fn slope_inter(&self) -> Option<(f64, f64)> {
        if !self.flavor.is_spm() {
            return None;
        }
        let slope = self.f32(&SCL_SLOPE);
        let valid = slope.is_finite() && slope != 0.0;
        match self.flavor {
            Flavor::Spm99 => valid.then_some((slope, 0.0)),
            _ if valid => {
                let inter = self.f32(&SCL_INTER);
                Some((slope, if inter.is_finite() { inter } else { 0.0 }))
            }
            _ => {
                let number = |name: &str| match self.get(name) {
                    Some(Value::Int(x)) => x as f64,
                    Some(Value::Float(x)) => x,
                    _ => 0.0,
                };
                let stored = number("glmax") - number("glmin");
                let scaled = number("cal_max") - number("cal_min");
                (stored != 0.0 && scaled != 0.0).then(|| {
                    let slope = scaled / stored;
                    (slope, number("cal_min") - slope * number("glmin"))
                })
            }
        }
    }

    /// Sets the scaling; `None` is the identity. Fails if the flavour has nowhere to
    /// keep it.
    pub fn set_slope_inter(&mut self, scaling: Option<(f64, f64)>) -> Result<()> {
        let (slope, inter) = scaling.unwrap_or((1.0, 0.0));
        let cannot = |what: &str| {
            Err(Error::unsupported(format!(
                "{} cannot store {what}; use spm2 or NIfTI, or a float element type",
                self.flavor.name()
            )))
        };
        match self.flavor {
            Flavor::Analyze if slope != 1.0 || inter != 0.0 => cannot("a scaling"),
            Flavor::Analyze => Ok(()),
            Flavor::Spm99 if inter != 0.0 => cannot("an intercept"),
            Flavor::Spm99 => {
                self.put(&SCL_SLOPE, Value::Float(slope));
                Ok(())
            }
            Flavor::Spm2 => {
                self.put(&SCL_SLOPE, Value::Float(slope));
                self.put(&SCL_INTER, Value::Float(inter));
                Ok(())
            }
        }
    }

    /// Where the voxel data starts in the `.img` file.
    pub fn data_offset(&self) -> u64 {
        let offset = self.f32(&VOX_OFFSET);
        if offset.is_finite() && offset > 0.0 {
            offset as u64
        } else {
            0
        }
    }

    pub fn set_data_offset(&mut self, offset: u64) {
        self.put(&VOX_OFFSET, Value::Float(offset as f64));
    }

    /// The affine the header implies. There is no orientation in Analyze: axes are
    /// taken to run right-to-left, posterior-to-anterior, inferior-to-superior, with
    /// the centre of the image at the origin (`get_base_affine`), or for SPM the voxel
    /// in `origin` there, if that is set and plausible (`get_origin_affine`).
    pub fn best_affine(&self) -> Affine {
        let dim = self.ints(&DIM);
        let pixdim = self.floats(&PIXDIM);
        if !self.flavor.is_spm() {
            let ndim = self.ndim();
            let shape: Vec<usize> = dim[1..=ndim].iter().map(|&n| n.max(0) as usize).collect();
            return shape_zoom_affine(&shape, &pixdim[1..=ndim], true);
        }
        let origin = self.ints(&ORIGIN);
        let plausible = origin[..3].iter().any(|&o| o != 0)
            && (0..3).all(|i| origin[i] > -dim[i + 1] && origin[i] < dim[i + 1] * 2);
        let mut affine = IDENTITY;
        for axis in 0..3 {
            let zoom = if axis == 0 {
                -pixdim[1]
            } else {
                pixdim[axis + 1]
            };
            // The origin counts from one, as MATLAB does.
            let centre = if plausible {
                (origin[axis] - 1) as f64
            } else {
                (dim[axis + 1] - 1) as f64 / 2.0
            };
            affine[axis][axis] = zoom;
            affine[axis][3] = -centre * zoom;
        }
        affine
    }

    /// Stores what the header can hold of an affine: the voxel sizes, and for SPM the
    /// voxel at the origin (`set_origin_from_affine`). Rotations and flips are lost;
    /// SPM keeps those in a `.mat` file beside the image.
    pub fn set_affine(&mut self, affine: &Affine) {
        let sizes = affine::voxel_sizes(affine);
        let mut pixdim = self.floats(&PIXDIM);
        pixdim[1..4].copy_from_slice(&sizes);
        self.put(&PIXDIM, Value::Floats(pixdim));
        if self.flavor.is_spm() {
            let mut origin = self.ints(&ORIGIN);
            for axis in 0..3 {
                let voxel = -affine[axis][3] / sizes[axis] + 1.0;
                origin[axis] = if voxel.is_finite() {
                    voxel.clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i64
                } else {
                    0
                };
            }
            self.put(&ORIGIN, Value::Ints(origin));
        }
    }

    pub fn description(&self) -> String {
        match self.get("descrip") {
            Some(Value::Text(text)) => text,
            _ => String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_fields() {
        let mut h = AnalyzeHeader::new(Flavor::Spm2);
        assert_eq!(h.get("sizeof_hdr"), Some(Value::Int(348)));
        assert_eq!(h.shape().unwrap(), [0]);
        assert_eq!(h.dtype().unwrap(), DType::F32);
        assert_eq!(h.slope_inter(), Some((1.0, 0.0)));
        assert!(h.get("funused1").is_none() && h.get("origin").is_some());
        assert!(AnalyzeHeader::new(Flavor::Analyze).get("origin").is_none());
        assert_eq!(h.fields().len(), 43);

        h.set_shape(&[4, 5, 6]).unwrap();
        h.set_zooms(&[3.0, 2.0, 1.0]).unwrap();
        h.set("descrip", &Value::Text("hello".into())).unwrap();
        h.set("glmax", &Value::Int(7)).unwrap();
        assert!(h.set("glmax", &Value::Float(0.5)).is_err());
        assert!(h.set("sizeof_hdr", &Value::Int(1)).is_err());
        assert!(h.set_dtype(DType::U16).is_err());
        assert_eq!(h.description(), "hello");
        // nibabel's doctest for `get_origin_affine`.
        let centred = [
            [-3.0, 0.0, 0.0, 4.5],
            [0.0, 2.0, 0.0, -4.0],
            [0.0, 0.0, 1.0, -2.5],
            [0.0, 0.0, 0.0, 1.0],
        ];
        assert_eq!(h.best_affine(), centred);
        h.set("origin", &Value::Ints(vec![3, 4, 5, 0, 0])).unwrap();
        assert_eq!(h.best_affine()[0][3], 6.0);
        assert_eq!(h.best_affine()[1][3], -6.0);
        h.set("origin", &Value::Ints(vec![30, 4, 5, 0, 0])).unwrap();
        assert_eq!(h.best_affine(), centred);
    }

    #[test]
    fn byte_orders_and_fixes() {
        let mut h = AnalyzeHeader::new(Flavor::Spm99);
        h.set_shape(&[2, 3, 4]).unwrap();
        h.set_dtype(DType::I16).unwrap();
        h.set_slope_inter(Some((2.0, 0.0))).unwrap();
        assert!(h.set_slope_inter(Some((2.0, 1.0))).is_err());
        let big = h.with_endian(Endian::Big);
        assert_ne!(big.to_bytes(), h.to_bytes());
        let parsed = AnalyzeHeader::parse(&big.to_bytes(), Flavor::Spm99).unwrap();
        assert_eq!(parsed.endian, Endian::Big);
        assert_eq!(parsed, big);
        assert_eq!(parsed.shape().unwrap(), [2, 3, 4]);
        assert_eq!(parsed.slope_inter(), Some((2.0, 0.0)));
        assert_eq!(parsed.with_endian(Endian::Little), h);
        assert!(AnalyzeHeader::sniff(&big.to_bytes()) && AnalyzeHeader::sniff(&h.to_bytes()));

        let mut broken = h.clone();
        broken
            .set(
                "pixdim",
                &Value::Floats(vec![1.0, -2.0, 0.0, 3.0, 1.0, 1.0, 1.0, 1.0]),
            )
            .unwrap();
        broken.set("scl_slope", &Value::Float(0.0)).unwrap();
        assert_eq!(broken.slope_inter(), None);
        broken.set("bitpix", &Value::Int(99)).unwrap();
        let mended = AnalyzeHeader::parse(&broken.to_bytes(), Flavor::Spm99).unwrap();
        assert_eq!(mended.zooms(), [2.0, 1.0, 3.0]);
        assert_eq!(mended.slope_inter(), None);
        assert_eq!(mended.get("bitpix"), Some(Value::Int(16)));
    }
}
