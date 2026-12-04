//! Image headers as typed structs.
//!
//! nibabel keeps a header as a numpy structured array wrapped in a class
//! (`wrapstruct.py`); here each format is a plain struct with one field per header
//! field, parsed from and serialized to the file's bytes in either byte order.

pub mod analyze;
pub mod mgh;
pub mod nifti;

pub use analyze::AnalyzeHeader;
pub use mgh::MghHeader;
pub use nifti::NiftiHeader;

use crate::dtype::DType;

/// Byte order of a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Endian {
    Little,
    Big,
}

impl Endian {
    /// This machine's byte order. niitrous builds for little-endian targets only.
    pub const NATIVE: Endian = Endian::Little;

    pub fn is_native(self) -> bool {
        self == Self::NATIVE
    }

    /// `"<"` or `">"`, as numpy writes it.
    pub fn symbol(self) -> &'static str {
        match self {
            Self::Little => "<",
            Self::Big => ">",
        }
    }
}

/// The value of one header field, for access by name.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    /// A character field, up to its first NUL.
    Text(String),
    Ints(Vec<i64>),
    Floats(Vec<f64>),
}

/// The data type codes NIfTI and Analyze share (`nifti1.data_type_codes`), with bits
/// per voxel. Extended-precision floats (1536, 2048) and bits (1) are not supported.
const TYPE_CODES: [(DType, i16, i16); 14] = [
    (DType::U8, 2, 8),
    (DType::I16, 4, 16),
    (DType::I32, 8, 32),
    (DType::F32, 16, 32),
    (DType::C64, 32, 64),
    (DType::F64, 64, 64),
    (DType::Rgb, 128, 24),
    (DType::I8, 256, 8),
    (DType::U16, 512, 16),
    (DType::U32, 768, 32),
    (DType::I64, 1024, 64),
    (DType::U64, 1280, 64),
    (DType::C128, 1792, 128),
    (DType::Rgba, 2304, 32),
];

/// The NIfTI datatype code and bits per voxel of an element type.
pub fn type_code(dtype: DType) -> (i16, i16) {
    let (_, code, bits) = TYPE_CODES
        .iter()
        .find(|(d, _, _)| *d == dtype)
        .expect("every element type has a code");
    (*code, *bits)
}

/// The element type of a NIfTI datatype code.
pub fn type_from_code(code: i16) -> Option<DType> {
    TYPE_CODES
        .iter()
        .find(|(_, c, _)| *c == code)
        .map(|(d, _, _)| *d)
}

/// Bytes of a fixed-width character field as text: up to the first NUL, one character
/// per byte (Latin-1), so nothing is lost.
pub(crate) fn text(field: &[u8]) -> String {
    field
        .iter()
        .take_while(|&&b| b != 0)
        .map(|&b| b as char)
        .collect()
}

/// Text into a fixed-width character field, NUL padded. Fails if it does not fit or
/// has characters beyond Latin-1.
pub(crate) fn set_text<const N: usize>(field: &mut [u8; N], value: &str) -> crate::Result<()> {
    let bytes: Option<Vec<u8>> = value.chars().map(|c| u8::try_from(c as u32).ok()).collect();
    match bytes {
        Some(bytes) if bytes.len() <= N => {
            *field = [0; N];
            field[..bytes.len()].copy_from_slice(&bytes);
            Ok(())
        }
        Some(bytes) => Err(crate::Error::header(format!(
            "text of {} bytes does not fit a field of {N}",
            bytes.len()
        ))),
        None => Err(crate::Error::header("header text must be Latin-1")),
    }
}

/// Reads scalars out of header bytes in a given byte order.
pub(crate) struct Reader<'a> {
    pub bytes: &'a [u8],
    pub endian: Endian,
}

macro_rules! read_scalar {
    ($($name:ident: $t:ty),*) => {$(
        pub fn $name(&self, at: usize) -> $t {
            let raw = self.bytes[at..at + size_of::<$t>()].try_into().expect("sized slice");
            match self.endian {
                Endian::Little => <$t>::from_le_bytes(raw),
                Endian::Big => <$t>::from_be_bytes(raw),
            }
        }
    )*};
}

impl Reader<'_> {
    read_scalar!(i16: i16, i32: i32, i64: i64, f32: f32, f64: f64);

    pub fn u8(&self, at: usize) -> u8 {
        self.bytes[at]
    }

    pub fn array<const N: usize>(&self, at: usize) -> [u8; N] {
        self.bytes[at..at + N].try_into().expect("sized slice")
    }
}

/// Writes scalars into header bytes in a given byte order.
pub(crate) struct Writer {
    pub bytes: Vec<u8>,
    pub endian: Endian,
}

macro_rules! write_scalar {
    ($($name:ident: $t:ty),*) => {$(
        pub fn $name(&mut self, at: usize, value: $t) {
            let raw = match self.endian {
                Endian::Little => value.to_le_bytes(),
                Endian::Big => value.to_be_bytes(),
            };
            self.bytes[at..at + raw.len()].copy_from_slice(&raw);
        }
    )*};
}

impl Writer {
    write_scalar!(i16: i16, i32: i32, i64: i64, f32: f32, f64: f64);

    pub fn put(&mut self, at: usize, bytes: &[u8]) {
        self.bytes[at..at + bytes.len()].copy_from_slice(bytes);
    }
}

/// How one field of a header kept as raw bytes is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    I16,
    I32,
    F32,
    /// A character field of this many bytes.
    Text(usize),
    I16s(usize),
    I32s(usize),
    F32s(usize),
}

/// A named field at a byte offset. Headers with no need for typed fields are kept as
/// the bytes of the file and read through a table of these, so what is not understood
/// is still written back as it was.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Field {
    pub name: &'static str,
    pub at: usize,
    pub kind: Kind,
}

/// Numbers out of a value, for a field of `count` of them.
fn numbers(field: &Field, value: &Value, count: usize, whole: bool) -> crate::Result<Vec<f64>> {
    let values = match value {
        Value::Int(x) => vec![*x as f64],
        Value::Float(x) => vec![*x],
        Value::Ints(x) => x.iter().map(|&v| v as f64).collect(),
        Value::Floats(x) => x.clone(),
        Value::Text(_) => {
            return Err(crate::Error::header(format!(
                "header field {} takes numbers, not text",
                field.name
            )));
        }
    };
    if values.len() != count {
        return Err(crate::Error::header(format!(
            "header field {} takes {count} value(s), not {}",
            field.name,
            values.len()
        )));
    }
    if whole && values.iter().any(|v| v.fract() != 0.0) {
        return Err(crate::Error::header(format!(
            "header field {} takes whole numbers",
            field.name
        )));
    }
    Ok(values)
}

impl Field {
    pub fn get(&self, bytes: &[u8], endian: Endian) -> Value {
        let r = Reader { bytes, endian };
        let at = self.at;
        match self.kind {
            Kind::I16 => Value::Int(i64::from(r.i16(at))),
            Kind::I32 => Value::Int(i64::from(r.i32(at))),
            Kind::F32 => Value::Float(f64::from(r.f32(at))),
            Kind::Text(n) => Value::Text(text(&bytes[at..at + n])),
            Kind::I16s(n) => Value::Ints((0..n).map(|i| i64::from(r.i16(at + 2 * i))).collect()),
            Kind::I32s(n) => Value::Ints((0..n).map(|i| i64::from(r.i32(at + 4 * i))).collect()),
            Kind::F32s(n) => Value::Floats((0..n).map(|i| f64::from(r.f32(at + 4 * i))).collect()),
        }
    }

    pub fn set(&self, bytes: &mut [u8], endian: Endian, value: &Value) -> crate::Result<()> {
        let at = self.at;
        let fits = |v: f64, low: f64, high: f64| {
            if (low..=high).contains(&v) {
                Ok(v)
            } else {
                Err(crate::Error::header(format!(
                    "{v} does not fit header field {}",
                    self.name
                )))
            }
        };
        let put = |bytes: &mut [u8], at: usize, little: &[u8]| {
            bytes[at..at + little.len()].copy_from_slice(little);
            if endian == Endian::Big {
                bytes[at..at + little.len()].reverse();
            }
        };
        match self.kind {
            Kind::Text(n) => {
                let Value::Text(value) = value else {
                    return Err(crate::Error::header(format!(
                        "header field {} takes text",
                        self.name
                    )));
                };
                let raw: Option<Vec<u8>> =
                    value.chars().map(|c| u8::try_from(c as u32).ok()).collect();
                match raw {
                    Some(raw) if raw.len() <= n => {
                        bytes[at..at + n].fill(0);
                        bytes[at..at + raw.len()].copy_from_slice(&raw);
                    }
                    _ => {
                        return Err(crate::Error::header(format!(
                            "header field {} takes at most {n} Latin-1 characters",
                            self.name
                        )));
                    }
                }
            }
            Kind::I16 | Kind::I16s(_) => {
                let n = if let Kind::I16s(n) = self.kind { n } else { 1 };
                for (i, v) in numbers(self, value, n, true)?.into_iter().enumerate() {
                    let v = fits(v, f64::from(i16::MIN), f64::from(i16::MAX))? as i16;
                    put(bytes, at + 2 * i, &v.to_le_bytes());
                }
            }
            Kind::I32 | Kind::I32s(_) => {
                let n = if let Kind::I32s(n) = self.kind { n } else { 1 };
                for (i, v) in numbers(self, value, n, true)?.into_iter().enumerate() {
                    let v = fits(v, f64::from(i32::MIN), f64::from(i32::MAX))? as i32;
                    put(bytes, at + 4 * i, &v.to_le_bytes());
                }
            }
            Kind::F32 | Kind::F32s(_) => {
                let n = if let Kind::F32s(n) = self.kind { n } else { 1 };
                for (i, v) in numbers(self, value, n, false)?.into_iter().enumerate() {
                    put(bytes, at + 4 * i, &(v as f32).to_le_bytes());
                }
            }
        }
        Ok(())
    }
}
