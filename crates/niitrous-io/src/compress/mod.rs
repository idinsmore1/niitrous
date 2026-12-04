//! Compressed image files: choosing a codec, writing, and reading at any offset.
//!
//! Ports the job of nibabel's `openers.py` and `_compression.py`. Reading goes through
//! [`Source`], which hides whether the bytes come straight from the file, from an
//! indexed gzip file read in parallel (see [`gzip`]), or from a stream that can only
//! be inflated front to back.

pub mod gzip;

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::fileio::{read_exact_at, read_exact_at_parallel};

/// Whether this build can read and write Zstandard (the `zstd` feature).
pub const HAS_ZSTD: bool = cfg!(feature = "zstd");

/// How an image file is compressed when written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Compression {
    Gzip,
    /// Zstandard: much faster to read than gzip, but not understood by FSL or SPM.
    Zstd,
    None,
}

impl Compression {
    /// The NIfTI file extension.
    pub fn extension(self) -> &'static str {
        match self {
            Self::Gzip => ".nii.gz",
            Self::Zstd => ".nii.zst",
            Self::None => ".nii",
        }
    }

    /// The compression a file name asks for: `.gz` and `.mgz` are gzip, `.zst` is
    /// Zstandard, anything else is uncompressed. Case is ignored, as in nibabel.
    pub fn from_path(path: &Path) -> Self {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if name.ends_with(".gz") || name.ends_with(".mgz") {
            Self::Gzip
        } else if name.ends_with(".zst") {
            Self::Zstd
        } else {
            Self::None
        }
    }
}

/// How a file being read is compressed, told from its first bytes rather than its name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    None,
    Gzip,
    Bzip2,
    Zstd,
}

impl Codec {
    /// The codec whose magic number starts `head`.
    pub fn sniff(head: &[u8]) -> Self {
        if head.starts_with(&[0x1f, 0x8b]) {
            Self::Gzip
        } else if head.starts_with(b"BZh") {
            Self::Bzip2
        } else if head.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
            Self::Zstd
        } else {
            Self::None
        }
    }
}

/// How to compress a file being written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteOptions {
    pub compression: Compression,
    /// 0 (store) to 9 (smallest).
    pub gzip_level: u8,
    /// Write gzip as independent members that can be read in parallel and seeked
    /// (see [`gzip::write_indexed`]) rather than as a single member.
    pub gzip_indexed: bool,
    /// 1 (fastest) to 22 (smallest).
    pub zstd_level: u8,
}

impl Default for WriteOptions {
    fn default() -> Self {
        Self {
            compression: Compression::Gzip,
            gzip_level: 6,
            gzip_indexed: true,
            zstd_level: 3,
        }
    }
}

fn no_zstd() -> io::Error {
    io::Error::new(
        io::ErrorKind::Unsupported,
        "this build of niitrous has no Zstandard support (the `zstd` feature is off)",
    )
}

#[cfg(feature = "zstd")]
fn write_zstd<W: Write>(out: W, parts: &[&[u8]], level: u8) -> io::Result<()> {
    let mut encoder = zstd::stream::write::Encoder::new(out, i32::from(level))?;
    encoder.include_checksum(true)?;
    let total: usize = parts.iter().map(|p| p.len()).sum();
    encoder.set_pledged_src_size(Some(total as u64))?;
    encoder.multithread(rayon::current_num_threads() as u32)?;
    for part in parts {
        encoder.write_all(part)?;
    }
    encoder.finish()?.flush()
}

#[cfg(not(feature = "zstd"))]
fn write_zstd<W: Write>(_out: W, _parts: &[&[u8]], _level: u8) -> io::Result<()> {
    Err(no_zstd())
}

/// Writes `parts`, taken as one run of bytes, to `out`.
pub fn write<W: Write>(mut out: W, parts: &[&[u8]], options: &WriteOptions) -> io::Result<()> {
    match options.compression {
        Compression::None => {
            for part in parts {
                out.write_all(part)?;
            }
            out.flush()
        }
        Compression::Gzip => {
            if options.gzip_indexed {
                gzip::write_indexed(&mut out, parts, options.gzip_level)?;
            } else {
                gzip::write(&mut out, parts, options.gzip_level)?;
            }
            out.flush()
        }
        Compression::Zstd => write_zstd(out, parts, options.zstd_level),
    }
}

/// Creates `path` and writes `parts` to it. See [`write`].
pub fn write_file(path: &Path, parts: &[&[u8]], options: &WriteOptions) -> io::Result<()> {
    if options.compression == Compression::Zstd && !HAS_ZSTD {
        return Err(no_zstd());
    }
    let file = BufWriter::with_capacity(1 << 20, File::create(path)?);
    write(file, parts, options)
}

/// A stream being inflated front to back, and how far it has got.
struct Stream {
    reader: Box<dyn Read + Send>,
    position: u64,
}

enum Kind {
    Plain {
        file: File,
        len: u64,
    },
    Indexed {
        file: File,
        index: gzip::Index,
    },
    /// `None` until first read, and after a failed read.
    Stream(Mutex<Option<Stream>>),
}

/// The uncompressed bytes of a file, readable at any offset from any thread.
///
/// Uncompressed files and indexed gzip files are read where the bytes are, in
/// parallel. Other compressed files are inflated from the start: reading forwards
/// continues where the last read stopped, and reading backwards starts over.
pub struct Source {
    path: PathBuf,
    codec: Codec,
    kind: Kind,
}

impl std::fmt::Debug for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Source")
            .field("path", &self.path)
            .field("codec", &self.codec)
            .field("seekable", &self.is_seekable())
            .finish()
    }
}

/// A decoder over `file`, which is positioned at its start.
fn decoder(codec: Codec, file: File) -> io::Result<Box<dyn Read + Send>> {
    let buffered = BufReader::with_capacity(1 << 20, file);
    Ok(match codec {
        Codec::None => Box::new(buffered),
        Codec::Gzip => Box::new(flate2::bufread::MultiGzDecoder::new(buffered)),
        Codec::Bzip2 => Box::new(bzip2::bufread::MultiBzDecoder::new(buffered)),
        #[cfg(feature = "zstd")]
        Codec::Zstd => Box::new(zstd::stream::read::Decoder::with_buffer(buffered)?),
        #[cfg(not(feature = "zstd"))]
        Codec::Zstd => return Err(no_zstd()),
    })
}

impl Source {
    /// Opens `path`, telling the codec from the file's first bytes.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        let mut head = [0u8; 4];
        let have = (len as usize).min(head.len());
        read_exact_at(&file, &mut head[..have], 0)?;
        let codec = Codec::sniff(&head[..have]);
        let kind = match codec {
            Codec::None => Kind::Plain { file, len },
            Codec::Gzip => match gzip::Index::read(&file)? {
                Some(index) => Kind::Indexed { file, index },
                None => Kind::Stream(Mutex::new(None)),
            },
            Codec::Zstd if !HAS_ZSTD => return Err(no_zstd()),
            Codec::Bzip2 | Codec::Zstd => Kind::Stream(Mutex::new(None)),
        };
        Ok(Self {
            path: path.to_owned(),
            codec,
            kind,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn codec(&self) -> Codec {
        self.codec
    }

    /// Whether a read costs the same wherever it is in the file.
    pub fn is_seekable(&self) -> bool {
        !matches!(self.kind, Kind::Stream(_))
    }

    /// Length of the uncompressed data, where that is known without reading it all.
    pub fn uncompressed_len(&self) -> Option<u64> {
        match &self.kind {
            Kind::Plain { len, .. } => Some(*len),
            Kind::Indexed { index, .. } => Some(index.len()),
            Kind::Stream(_) => None,
        }
    }

    /// Fills `out` with the uncompressed bytes from `offset` on. Fails with
    /// `UnexpectedEof` if the data ends first.
    pub fn read_at(&self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        match &self.kind {
            Kind::Plain { file, .. } => read_exact_at_parallel(file, out, offset),
            Kind::Indexed { file, index } => index.read_at(file, offset, out),
            Kind::Stream(stream) => {
                let mut guard = stream.lock().unwrap_or_else(|e| e.into_inner());
                // Taken out while in use, so a failure leaves nothing half-read behind.
                let mut stream = match guard.take() {
                    Some(stream) if stream.position <= offset => stream,
                    _ => Stream {
                        reader: decoder(self.codec, File::open(&self.path)?)?,
                        position: 0,
                    },
                };
                let skip = offset - stream.position;
                let skipped = io::copy(&mut (&mut stream.reader).take(skip), &mut io::sink())?;
                if skipped < skip {
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
                stream.reader.read_exact(out)?;
                stream.position = offset + out.len() as u64;
                *guard = Some(stream);
                Ok(())
            }
        }
    }

    /// Like [`Source::read_at`], but stops early at the end of the data; returns the
    /// number of bytes read. For headers, whose length is not known up front.
    pub fn read_up_to(&self, offset: u64, out: &mut [u8]) -> io::Result<usize> {
        if let Some(len) = self.uncompressed_len() {
            let available = len.saturating_sub(offset).min(out.len() as u64) as usize;
            self.read_at(offset, &mut out[..available])?;
            return Ok(available);
        }
        // A stream: start over and read what is there.
        let Kind::Stream(stream) = &self.kind else {
            unreachable!("only streams have no known length")
        };
        *stream.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let mut reader = decoder(self.codec, File::open(&self.path)?)?;
        let skipped = io::copy(&mut (&mut reader).take(offset), &mut io::sink())?;
        if skipped < offset {
            return Ok(0);
        }
        let mut done = 0;
        while done < out.len() {
            match reader.read(&mut out[done..]) {
                Ok(0) => break,
                Ok(n) => done += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(done)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(len: usize) -> Vec<u8> {
        (0..len as u32)
            .map(|i| (i.wrapping_mul(2654435761) >> 27) as u8 ^ (i >> 9) as u8)
            .collect()
    }

    fn check_reads(source: &Source, data: &[u8]) {
        // Forwards, then backwards (a stream starts over), then the whole thing.
        for (offset, len) in [(0, 348), (352, 5000), (2_000_000, 300_000), (10, 20)] {
            let mut out = vec![0; len];
            source.read_at(offset as u64, &mut out).unwrap();
            assert_eq!(out, data[offset..offset + len], "{offset}+{len}");
        }
        let mut all = vec![0; data.len()];
        source.read_at(0, &mut all).unwrap();
        assert_eq!(all, data);
        let mut past = vec![0; 10];
        let error = source
            .read_at(data.len() as u64 - 5, &mut past)
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
        // A failed read does not poison the source.
        assert_eq!(
            source.read_up_to(data.len() as u64 - 5, &mut past).unwrap(),
            5
        );
        assert_eq!(past[..5], data[data.len() - 5..]);
        assert_eq!(
            source.read_up_to(data.len() as u64 + 9, &mut past).unwrap(),
            0
        );
        source.read_at(1, &mut past).unwrap();
        assert_eq!(past, data[1..11]);
    }

    #[test]
    fn every_codec_reads_back() {
        let dir = tempfile::tempdir().unwrap();
        let data = sample(3 * (1 << 20) + 4321);
        let parts: [&[u8]; 2] = [&data[..352], &data[352..]];
        let mut cases = vec![
            ("plain.nii", Compression::None, true, Codec::None, true),
            ("indexed.nii.gz", Compression::Gzip, true, Codec::Gzip, true),
            (
                "single.nii.gz",
                Compression::Gzip,
                false,
                Codec::Gzip,
                false,
            ),
        ];
        if HAS_ZSTD {
            cases.push(("x.nii.zst", Compression::Zstd, true, Codec::Zstd, false));
        }
        for (name, compression, gzip_indexed, codec, seekable) in cases {
            let path = dir.path().join(name);
            let options = WriteOptions {
                compression,
                gzip_indexed,
                ..WriteOptions::default()
            };
            assert_eq!(Compression::from_path(&path), compression);
            write_file(&path, &parts, &options).unwrap();
            let source = Source::open(&path).unwrap();
            assert_eq!(
                (source.codec(), source.is_seekable()),
                (codec, seekable),
                "{name}"
            );
            assert_eq!(source.uncompressed_len().is_some(), seekable);
            check_reads(&source, &data);
        }
    }

    #[test]
    fn bzip2_reads() {
        let dir = tempfile::tempdir().unwrap();
        let data = sample(3 * (1 << 20) + 4321);
        let path = dir.path().join("x.nii.bz2");
        let mut encoder =
            bzip2::write::BzEncoder::new(File::create(&path).unwrap(), bzip2::Compression::fast());
        encoder.write_all(&data).unwrap();
        encoder.finish().unwrap();
        let source = Source::open(&path).unwrap();
        assert_eq!(source.codec(), Codec::Bzip2);
        check_reads(&source, &data);
    }

    #[test]
    fn codec_comes_from_content_not_name() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("misnamed.nii");
        let options = WriteOptions::default();
        write_file(&path, &[b"hello"], &options).unwrap();
        let source = Source::open(&path).unwrap();
        assert_eq!(source.codec(), Codec::Gzip);
        let mut out = [0u8; 5];
        source.read_at(0, &mut out).unwrap();
        assert_eq!(&out, b"hello");
        let empty = dir.path().join("empty.nii.gz");
        std::fs::write(&empty, b"").unwrap();
        assert_eq!(Source::open(&empty).unwrap().uncompressed_len(), Some(0));
    }

    #[test]
    fn names_choose_compression() {
        for (name, expected) in [
            ("a.nii", Compression::None),
            ("a.NII.GZ", Compression::Gzip),
            ("a.mgz", Compression::Gzip),
            ("a.nii.zst", Compression::Zstd),
            ("a.img", Compression::None),
        ] {
            assert_eq!(Compression::from_path(Path::new(name)), expected, "{name}");
        }
    }
}
