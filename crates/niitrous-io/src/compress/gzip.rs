//! Gzip on all cores, writing and reading.
//!
//! Compression is most of the cost of writing a `.nii.gz`, and inflating it most of
//! the cost of reading one. Both are serial in an ordinary gzip file, because each
//! byte may refer back to the 32 KiB before it.
//!
//! [`write_indexed`] cuts the input into blocks and stores each as its own gzip member,
//! whose header records the member's compressed and uncompressed sizes in an extra
//! field. A file of several members is ordinary gzip: `gunzip`, zlib, Python and
//! nibabel read it as the concatenation. A reader that knows the extra field
//! ([`Index`]) can hop from header to header without inflating anything, then inflate
//! any set of members in parallel, which also makes the file seekable. This is BGZF's
//! design with larger blocks.
//!
//! [`write`] is the older form: the blocks are deflated independently, each ending on
//! a byte boundary (a sync flush), and joined into one member, as `pigz` does. Every
//! reader accepts it, but none can inflate it in parallel.
//!
//! Either way the output depends only on the input and level, not on the thread count.

use std::fs::File;
use std::io::{self, Write};

use flate2::{Compress, Compression, Decompress, FlushCompress, FlushDecompress, Status};
use rayon::prelude::*;

use crate::fileio::read_exact_at;

/// Input bytes per independently compressed block. Each block starts without history,
/// which costs a little compression; at this size the loss is negligible.
const BLOCK: usize = 1 << 20;

/// The extra-field subfield that marks an indexed member: the id, then the member's
/// whole size in the file and the size of the data it holds, both `u32`.
const SUBFIELD_ID: [u8; 2] = *b"NT";
/// Fixed header (10), extra-field length (2), subfield id and length (4), sizes (8).
const MEMBER_HEADER: usize = 24;
/// CRC-32 and length of the uncompressed data.
const MEMBER_TRAILER: usize = 8;

/// Deflates one block as raw deflate data ending on a byte boundary; `last` ends the
/// stream instead.
fn deflate_block(input: &[u8], level: u8, last: bool) -> io::Result<Vec<u8>> {
    let mut compress = Compress::new(Compression::new(level.into()), false);
    let flush = if last {
        FlushCompress::Finish
    } else {
        FlushCompress::Sync
    };
    let mut out = Vec::with_capacity(input.len() / 2 + 4096);
    loop {
        if out.capacity() - out.len() < 4096 {
            out.reserve(out.capacity().max(1 << 16));
        }
        let consumed = compress.total_in() as usize;
        let status = compress
            .compress_vec(&input[consumed..], &mut out, flush)
            .map_err(io::Error::other)?;
        let all_read = compress.total_in() as usize == input.len();
        match status {
            Status::StreamEnd => break,
            // A sync flush is complete once the input is used up and the compressor
            // stopped short of filling the output.
            _ if !last && all_read && out.len() < out.capacity() => break,
            _ => {}
        }
    }
    Ok(out)
}

/// `parts` cut into blocks of at most [`BLOCK`] bytes; one empty block for no input.
fn blocks<'a>(parts: &[&'a [u8]]) -> Vec<&'a [u8]> {
    let mut blocks: Vec<&[u8]> = parts.iter().flat_map(|part| part.chunks(BLOCK)).collect();
    if blocks.is_empty() {
        blocks.push(&[]);
    }
    blocks
}

/// Blocks compressed per round, so the compressed data held in memory stays small.
fn batch_len() -> usize {
    rayon::current_num_threads().max(1) * 4
}

/// Writes `parts`, taken as one run of bytes, to `out` as a single gzip member.
pub fn write<W: Write>(out: &mut W, parts: &[&[u8]], level: u8) -> io::Result<()> {
    // Magic, deflate, no flags, no timestamp, no extra flags, unknown OS.
    out.write_all(&[0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255])?;

    let blocks = blocks(parts);
    let last_index = blocks.len() - 1;
    let mut checksum = crc32fast::Hasher::new();
    let mut length = 0u64;
    let batch_len = batch_len();
    for (batch_index, batch) in blocks.chunks(batch_len).enumerate() {
        let first = batch_index * batch_len;
        let compressed: Vec<io::Result<(Vec<u8>, crc32fast::Hasher)>> = batch
            .par_iter()
            .enumerate()
            .map(|(i, block)| {
                let mut hasher = crc32fast::Hasher::new();
                hasher.update(block);
                let data = deflate_block(block, level, first + i == last_index)?;
                Ok((data, hasher))
            })
            .collect();
        for (result, block) in compressed.into_iter().zip(batch) {
            let (data, hasher) = result?;
            out.write_all(&data)?;
            checksum.combine(&hasher);
            length += block.len() as u64;
        }
    }
    out.write_all(&checksum.finalize().to_le_bytes())?;
    out.write_all(&(length as u32).to_le_bytes())?;
    Ok(())
}

/// One block as a complete gzip member with the size subfield.
fn member(block: &[u8], level: u8) -> io::Result<Vec<u8>> {
    let deflated = deflate_block(block, level, true)?;
    let size = MEMBER_HEADER + deflated.len() + MEMBER_TRAILER;
    let mut out = Vec::with_capacity(size);
    // Magic, deflate, FEXTRA, no timestamp, no extra flags, unknown OS.
    out.extend_from_slice(&[0x1f, 0x8b, 8, 4, 0, 0, 0, 0, 0, 255]);
    out.extend_from_slice(&12u16.to_le_bytes());
    out.extend_from_slice(&SUBFIELD_ID);
    out.extend_from_slice(&8u16.to_le_bytes());
    out.extend_from_slice(&(size as u32).to_le_bytes());
    out.extend_from_slice(&(block.len() as u32).to_le_bytes());
    out.extend_from_slice(&deflated);
    out.extend_from_slice(&crc32fast::hash(block).to_le_bytes());
    out.extend_from_slice(&(block.len() as u32).to_le_bytes());
    Ok(out)
}

/// Writes `parts`, taken as one run of bytes, to `out` as a gzip file of independent
/// members that [`Index`] can read in parallel. Each part starts a new member, so a
/// file header passed as its own part can be read without touching the data.
pub fn write_indexed<W: Write>(out: &mut W, parts: &[&[u8]], level: u8) -> io::Result<()> {
    for batch in blocks(parts).chunks(batch_len()) {
        let members: Vec<io::Result<Vec<u8>>> =
            batch.par_iter().map(|block| member(block, level)).collect();
        for member in members {
            out.write_all(&member?)?;
        }
    }
    Ok(())
}

/// Where one member of an indexed gzip file lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Member {
    /// Offset of the member in the file.
    offset: u64,
    /// Size of the member in the file.
    size: u32,
    /// Offset of its data in the uncompressed stream.
    start: u64,
    /// Length of its data.
    len: u32,
}

/// The members of a gzip file written by [`write_indexed`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Index {
    members: Vec<Member>,
    len: u64,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("gzip: {message}"))
}

impl Index {
    /// Reads the member headers of `file`. `None` if any member lacks the size
    /// subfield, which is the case for every gzip file not written by
    /// [`write_indexed`]; such a file has to be read from the start.
    pub fn read(file: &File) -> io::Result<Option<Self>> {
        let file_len = file.metadata()?.len();
        let mut members = Vec::new();
        let (mut offset, mut start) = (0u64, 0u64);
        while offset < file_len {
            let mut header = [0u8; MEMBER_HEADER];
            if file_len - offset < (MEMBER_HEADER + MEMBER_TRAILER) as u64 {
                return Ok(None);
            }
            read_exact_at(file, &mut header, offset)?;
            let marked = header[..4] == [0x1f, 0x8b, 8, 4]
                && header[10..12] == 12u16.to_le_bytes()
                && header[12..14] == SUBFIELD_ID
                && header[14..16] == 8u16.to_le_bytes();
            if !marked {
                return Ok(None);
            }
            let size = u32::from_le_bytes(header[16..20].try_into().expect("four bytes"));
            let len = u32::from_le_bytes(header[20..24].try_into().expect("four bytes"));
            if (size as usize) < MEMBER_HEADER + MEMBER_TRAILER
                || offset + u64::from(size) > file_len
            {
                return Ok(None);
            }
            members.push(Member {
                offset,
                size,
                start,
                len,
            });
            offset += u64::from(size);
            start += u64::from(len);
        }
        if members.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self {
            members,
            len: start,
        }))
    }

    /// Length of the uncompressed data.
    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Fills `out` with the uncompressed bytes from `offset` on, inflating only the
    /// members that hold them, in parallel. Every member read is checked against its
    /// CRC.
    pub fn read_at(&self, file: &File, offset: u64, out: &mut [u8]) -> io::Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        let end = offset + out.len() as u64;
        if end > self.len {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        // The first member whose data reaches past `offset`; empty members are skipped.
        let first = self
            .members
            .partition_point(|m| m.start + u64::from(m.len) <= offset);
        // Pair each member with the part of `out` it fills and where in the member
        // that part starts.
        let mut tasks = Vec::new();
        let mut rest = out;
        let mut position = offset;
        for member in &self.members[first..] {
            if rest.is_empty() {
                break;
            }
            let skip = (position - member.start) as usize;
            let take = (member.len as usize - skip).min(rest.len());
            let (target, remaining) = rest.split_at_mut(take);
            tasks.push((*member, skip, target));
            rest = remaining;
            position += take as u64;
        }
        tasks
            .into_par_iter()
            .try_for_each(|(member, skip, target)| inflate_member(file, member, skip, target))
    }
}

/// Inflates `member` and copies its data from `skip` on into `target`.
fn inflate_member(file: &File, member: Member, skip: usize, target: &mut [u8]) -> io::Result<()> {
    let mut raw = vec![0u8; member.size as usize];
    read_exact_at(file, &mut raw, member.offset)?;
    let (deflated, trailer) =
        raw[MEMBER_HEADER..].split_at(raw.len() - MEMBER_HEADER - MEMBER_TRAILER);
    let len = member.len as usize;
    let whole = skip == 0 && target.len() == len;
    let mut scratch = Vec::new();
    let data: &mut [u8] = if whole {
        target
    } else {
        scratch.resize(len, 0);
        &mut scratch
    };
    let mut inflate = Decompress::new(false);
    loop {
        let (read, written) = (inflate.total_in() as usize, inflate.total_out() as usize);
        let status = inflate
            .decompress(
                &deflated[read..],
                &mut data[written..],
                FlushDecompress::Finish,
            )
            .map_err(|e| invalid(&e.to_string()))?;
        let progressed =
            inflate.total_in() as usize > read || inflate.total_out() as usize > written;
        match status {
            Status::StreamEnd => break,
            _ if progressed => {}
            _ => {
                return Err(invalid(
                    "gzip member is truncated or exceeds its declared length",
                ));
            }
        }
    }
    let crc = u32::from_le_bytes(trailer[..4].try_into().expect("four bytes"));
    if inflate.total_out() as usize != len || crc32fast::hash(data) != crc {
        return Err(invalid("gzip member failed CRC-32 verification"));
    }
    if !whole {
        target.copy_from_slice(&scratch[skip..skip + target.len()]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use super::*;

    fn round_trip(parts: &[&[u8]], level: u8) -> Vec<u8> {
        let mut file = Vec::new();
        write(&mut file, parts, level).unwrap();
        // `GzDecoder` reads exactly one member and checks its CRC and length.
        let mut decoder = flate2::read::GzDecoder::new(file.as_slice());
        let mut back = Vec::new();
        decoder.read_to_end(&mut back).unwrap();
        assert!(
            decoder.into_inner().is_empty(),
            "data after the gzip member"
        );
        back
    }

    /// Compressible but not trivial.
    fn sample(len: usize) -> Vec<u8> {
        (0..len as u32)
            .map(|i| (i.wrapping_mul(2654435761) >> 27) as u8 ^ (i >> 9) as u8)
            .collect()
    }

    fn indexed_file(parts: &[&[u8]], level: u8) -> (tempfile::TempDir, File, Vec<u8>) {
        let mut bytes = Vec::new();
        write_indexed(&mut bytes, parts, level).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.gz");
        std::fs::write(&path, &bytes).unwrap();
        (dir, File::open(path).unwrap(), bytes)
    }

    #[test]
    fn small_and_empty_inputs() {
        assert_eq!(round_trip(&[], 6), b"");
        assert_eq!(round_trip(&[b"", b""], 6), b"");
        assert_eq!(
            round_trip(&[b"header", b"", b" and data"], 1),
            b"header and data"
        );
    }

    #[test]
    fn many_blocks_in_one_member() {
        // Not a multiple of the block size.
        let data = sample(3 * BLOCK + 12345);
        for level in [1, 6, 9] {
            assert_eq!(round_trip(&[&data[..352], &data[352..]], level), data);
        }
        let mut file = Vec::new();
        write(&mut file, &[&data], 6).unwrap();
        assert!(file.len() < data.len());
    }

    #[test]
    fn output_does_not_depend_on_thread_count() {
        let data: Vec<u8> = (0..(5 * BLOCK) as u32).map(|i| (i % 251) as u8).collect();
        let with_threads = |threads: usize, indexed: bool| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let mut file = Vec::new();
            pool.install(|| {
                if indexed {
                    write_indexed(&mut file, &[&data], 6)
                } else {
                    write(&mut file, &[&data], 6)
                }
            })
            .unwrap();
            file
        };
        assert_eq!(with_threads(1, false), with_threads(4, false));
        assert_eq!(with_threads(1, true), with_threads(4, true));
    }

    #[test]
    fn indexed_file_is_ordinary_gzip() {
        let data = sample(3 * BLOCK + 12345);
        for level in [1, 6] {
            let mut file = Vec::new();
            write_indexed(&mut file, &[&data[..352], &data[352..]], level).unwrap();
            let mut back = Vec::new();
            flate2::read::MultiGzDecoder::new(file.as_slice())
                .read_to_end(&mut back)
                .unwrap();
            assert_eq!(back, data);
            assert!(file.len() < data.len());
        }
        let mut empty = Vec::new();
        write_indexed(&mut empty, &[], 6).unwrap();
        let mut back = Vec::new();
        flate2::read::MultiGzDecoder::new(empty.as_slice())
            .read_to_end(&mut back)
            .unwrap();
        assert!(back.is_empty());
    }

    #[test]
    fn index_reads_any_range() {
        let data = sample(3 * BLOCK + 12345);
        let (_dir, file, _) = indexed_file(&[&data[..352], &data[352..]], 6);
        let index = Index::read(&file).unwrap().expect("an indexed file");
        assert_eq!(index.len(), data.len() as u64);
        // The header part is a member of its own, then the data in blocks.
        assert_eq!(index.members.len(), 5);
        assert_eq!(index.members[0].len, 352);
        for (offset, len) in [
            (0, data.len()),
            (0, 352),
            (352, BLOCK),
            (100, 400),
            (BLOCK - 3, 2 * BLOCK + 9),
            (data.len() - 1, 1),
            (data.len(), 0),
            (7, 0),
        ] {
            let mut out = vec![0xAA; len];
            index.read_at(&file, offset as u64, &mut out).unwrap();
            assert_eq!(out, data[offset..offset + len], "{offset}+{len}");
        }
        let mut past = [0u8; 2];
        let error = index
            .read_at(&file, data.len() as u64 - 1, &mut past)
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn empty_indexed_file() {
        let (_dir, file, _) = indexed_file(&[], 6);
        let index = Index::read(&file).unwrap().expect("an indexed file");
        assert!(index.is_empty());
        index.read_at(&file, 0, &mut []).unwrap();
    }

    #[test]
    fn other_gzip_files_have_no_index() {
        let data = sample(BLOCK + 5);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.gz");
        let mut bytes = Vec::new();
        write(&mut bytes, &[&data], 6).unwrap();
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(Index::read(&File::open(&path).unwrap()).unwrap(), None);
        // An indexed file followed by a plain member is not indexed either.
        let mut mixed = Vec::new();
        write_indexed(&mut mixed, &[&data], 6).unwrap();
        mixed.extend_from_slice(&bytes);
        std::fs::write(&path, &mixed).unwrap();
        assert_eq!(Index::read(&File::open(&path).unwrap()).unwrap(), None);
        std::fs::write(&path, b"").unwrap();
        assert_eq!(Index::read(&File::open(&path).unwrap()).unwrap(), None);
    }

    #[test]
    fn corruption_is_detected() {
        let data = sample(2 * BLOCK);
        let (dir, _, mut bytes) = indexed_file(&[&data], 6);
        let middle = bytes.len() / 2;
        bytes[middle] ^= 0x55;
        let path = dir.path().join("bad.gz");
        std::fs::write(&path, &bytes).unwrap();
        let file = File::open(&path).unwrap();
        let index = Index::read(&file).unwrap().expect("headers are intact");
        let mut out = vec![0; data.len()];
        assert!(index.read_at(&file, 0, &mut out).is_err());
    }
}
