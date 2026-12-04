//! NIfTI header extensions.
//!
//! Ports the file layout handled by `nifti1.Nifti1Extensions`: a 4-byte flag after the
//! header, then a run of `(size, code, content)` records up to where the data starts.
//! Contents are kept as raw bytes, so every extension, known or not, is written back
//! as it was read. (CIFTI-2, for one, lives in an extension with code 32.)

use crate::error::{Error, Result};
use crate::header::Endian;

/// Common NIfTI extension codes (matching `nifti1.extension_codes`).
pub const CODES: [(i32, &str); 8] = [
    (0, "ignore"),
    (2, "dicom"),
    (4, "afni"),
    (6, "comment"),
    (8, "xcede"),
    (10, "jimdiminfo"),
    (12, "workflow_fwds"),
    (32, "cifti"),
];

/// One header extension.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Extension {
    pub code: i32,
    /// The content as stored, including any padding to the record's size.
    pub content: Vec<u8>,
}

impl Extension {
    pub fn new(code: i32, content: impl Into<Vec<u8>>) -> Self {
        Self {
            code,
            content: content.into(),
        }
    }

    /// The name of the code, where it has one.
    pub fn code_name(&self) -> Option<&'static str> {
        CODES.iter().find(|(c, _)| *c == self.code).map(|(_, n)| *n)
    }

    /// The content without trailing NUL padding.
    pub fn trimmed(&self) -> &[u8] {
        let end = self
            .content
            .iter()
            .rposition(|&b| b != 0)
            .map_or(0, |i| i + 1);
        &self.content[..end]
    }

    /// Bytes this extension takes in a file: size and code, then the content padded to
    /// a multiple of 16.
    pub fn file_len(&self) -> usize {
        (8 + self.content.len()).div_ceil(16) * 16
    }
}

/// Parses the extension records in `bytes`, which starts after the 4-byte flag and
/// ends where the extensions end. A record that runs past the end ends the list, as
/// in nibabel.
pub fn parse(bytes: &[u8], endian: Endian) -> Vec<Extension> {
    let int = |at: usize| {
        let raw = [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]];
        match endian {
            Endian::Little => i32::from_le_bytes(raw),
            Endian::Big => i32::from_be_bytes(raw),
        }
    };
    let mut extensions = Vec::new();
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let (size, code) = (int(at), int(at + 4));
        let Ok(size) = usize::try_from(size) else {
            break;
        };
        if size < 8 || at + size > bytes.len() {
            break;
        }
        extensions.push(Extension::new(code, &bytes[at + 8..at + size]));
        at += size;
    }
    extensions
}

/// The extension flag and records as file bytes: what goes between a NIfTI header and
/// its data.
pub fn to_bytes(extensions: &[Extension], endian: Endian) -> Result<Vec<u8>> {
    let mut out = vec![u8::from(!extensions.is_empty()), 0, 0, 0];
    for extension in extensions {
        let size = extension.file_len();
        let size_field = i32::try_from(size)
            .map_err(|_| Error::header("an extension is too large for a NIfTI file"))?;
        let put = |out: &mut Vec<u8>, value: i32| match endian {
            Endian::Little => out.extend_from_slice(&value.to_le_bytes()),
            Endian::Big => out.extend_from_slice(&value.to_be_bytes()),
        };
        put(&mut out, size_field);
        put(&mut out, extension.code);
        out.extend_from_slice(&extension.content);
        out.resize(out.len() + size - 8 - extension.content.len(), 0);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_with_padding() {
        let extensions = vec![
            Extension::new(6, *b"hello"),
            Extension::new(32, vec![7u8; 24]),
        ];
        for endian in [Endian::Little, Endian::Big] {
            let bytes = to_bytes(&extensions, endian).unwrap();
            assert_eq!(bytes.len(), 4 + 16 + 32);
            assert_eq!(bytes[0], 1);
            let back = parse(&bytes[4..], endian);
            assert_eq!(back.len(), 2);
            assert_eq!((back[0].code, back[0].trimmed()), (6, &b"hello"[..]));
            assert_eq!(back[0].code_name(), Some("comment"));
            assert_eq!(back[1], extensions[1]);
            // Padded content is a fixed point.
            assert_eq!(to_bytes(&back, endian).unwrap(), bytes);
        }
        assert_eq!(to_bytes(&[], Endian::Little).unwrap(), [0, 0, 0, 0]);
    }

    #[test]
    fn truncated_records_end_the_list() {
        let mut bytes = to_bytes(&[Extension::new(6, *b"hello")], Endian::Little).unwrap();
        bytes.extend_from_slice(&[64, 0, 0, 0, 6, 0, 0, 0, 1, 2]);
        assert_eq!(parse(&bytes[4..], Endian::Little).len(), 1);
        assert!(parse(&[0, 0, 0, 0, 0, 0, 0, 0], Endian::Little).is_empty());
    }
}
