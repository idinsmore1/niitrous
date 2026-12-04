//! Image headers as typed structs.
//!
//! nibabel keeps a header as a numpy structured array wrapped in a class
//! (`wrapstruct.py`); here each format is a plain struct with one field per header
//! field, parsed from and serialized to the file's bytes in either byte order.

pub mod nifti;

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
