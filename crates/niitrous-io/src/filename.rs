//! Image file names: extensions, compression suffixes, header and data pairs.
//!
//! Ports the parts of `filename_parser.py` that `load` and `save` rely on
//! (`splitext_addext`, `types_filenames`). Matching ignores case and the pieces keep
//! the case they were given in, as in nibabel.

use std::path::{Path, PathBuf};

/// Suffixes that say a file is compressed.
const COMPRESSED: [&str; 3] = [".gz", ".bz2", ".zst"];

/// A file name in three parts: `stem + extension + suffix`, for example
/// `scan` + `.nii` + `.gz`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parts {
    /// The path without extension or compression suffix.
    pub stem: PathBuf,
    /// The extension with its dot, or empty.
    pub extension: String,
    /// The compression suffix with its dot, or empty.
    pub suffix: String,
}

impl Parts {
    /// The extension in lower case.
    pub fn kind(&self) -> String {
        self.extension.to_ascii_lowercase()
    }

    /// The path these parts make.
    pub fn path(&self) -> PathBuf {
        with_tail(&self.stem, &format!("{}{}", self.extension, self.suffix))
    }

    /// The same file with another extension, written in the case of the present one:
    /// `SCAN.IMG.gz` with `.hdr` is `SCAN.HDR.gz`.
    pub fn with_extension(&self, extension: &str) -> PathBuf {
        let letters = || self.extension.chars().filter(|c| c.is_alphabetic());
        let upper = letters().next().is_some() && letters().all(char::is_uppercase);
        let extension = if upper {
            extension.to_ascii_uppercase()
        } else {
            extension.to_owned()
        };
        with_tail(&self.stem, &format!("{extension}{}", self.suffix))
    }
}

fn with_tail(stem: &Path, tail: &str) -> PathBuf {
    let mut name = stem.as_os_str().to_owned();
    name.push(tail);
    PathBuf::from(name)
}

/// Takes the last dotted piece off `name` if `matches` accepts it in lower case;
/// returns what was taken.
fn strip<'a>(name: &mut &'a str, matches: impl Fn(&str) -> bool) -> &'a str {
    if let Some(dot) = name.rfind('.') {
        // A leading dot is a hidden file, not an extension.
        if dot > 0 && matches(&name[dot..].to_ascii_lowercase()) {
            let tail = &name[dot..];
            *name = &name[..dot];
            return tail;
        }
    }
    ""
}

/// Splits a file name into stem, extension and compression suffix.
pub fn split(path: &Path) -> Parts {
    let full = path.file_name().map(|n| n.to_string_lossy().into_owned());
    let Some(full) = full else {
        return Parts {
            stem: path.to_owned(),
            extension: String::new(),
            suffix: String::new(),
        };
    };
    let mut name = full.as_str();
    let suffix = strip(&mut name, |tail| COMPRESSED.contains(&tail));
    let extension = strip(&mut name, |_| true);
    Parts {
        stem: path.with_file_name(name),
        extension: extension.to_owned(),
        suffix: suffix.to_owned(),
    }
}

/// The header and data files of a two-file image, given either: `x.img.gz` gives
/// `(x.hdr.gz, x.img.gz)`. `None` for any other kind of file.
pub fn pair(path: &Path) -> Option<(PathBuf, PathBuf)> {
    let parts = split(path);
    matches!(parts.kind().as_str(), ".hdr" | ".img")
        .then(|| (parts.with_extension(".hdr"), parts.with_extension(".img")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts(path: &str) -> (String, String, String) {
        let p = split(Path::new(path));
        assert_eq!(p.path(), Path::new(path), "{path}");
        (p.stem.to_string_lossy().into_owned(), p.extension, p.suffix)
    }

    fn owned(a: &str, b: &str, c: &str) -> (String, String, String) {
        (a.to_owned(), b.to_owned(), c.to_owned())
    }

    #[test]
    fn splitting() {
        assert_eq!(parts("dir/scan.nii.gz"), owned("dir/scan", ".nii", ".gz"));
        assert_eq!(parts("scan.nii"), owned("scan", ".nii", ""));
        assert_eq!(parts("scan.NII.GZ"), owned("scan", ".NII", ".GZ"));
        assert_eq!(parts("a.b.img.bz2"), owned("a.b", ".img", ".bz2"));
        assert_eq!(parts("scan.mgz"), owned("scan", ".mgz", ""));
        assert_eq!(parts("scan.nii.zst"), owned("scan", ".nii", ".zst"));
        assert_eq!(parts("scan"), owned("scan", "", ""));
        assert_eq!(parts("scan.gz"), owned("scan", "", ".gz"));
        assert_eq!(parts(".hidden"), owned(".hidden", "", ""));
        assert_eq!(split(Path::new("x.NII.gz")).kind(), ".nii");
    }

    #[test]
    fn pairs() {
        let both = |path: &str| {
            pair(Path::new(path)).map(|(h, i)| {
                (
                    h.to_string_lossy().into_owned(),
                    i.to_string_lossy().into_owned(),
                )
            })
        };
        let expect = |h: &str, i: &str| Some((h.to_owned(), i.to_owned()));
        assert_eq!(both("d/x.img"), expect("d/x.hdr", "d/x.img"));
        assert_eq!(both("d/x.hdr.gz"), expect("d/x.hdr.gz", "d/x.img.gz"));
        assert_eq!(both("X.IMG"), expect("X.HDR", "X.IMG"));
        assert_eq!(both("x.nii"), None);
        assert_eq!(both("x.gz"), None);
    }
}
