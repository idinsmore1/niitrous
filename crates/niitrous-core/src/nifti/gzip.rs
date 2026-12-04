//! Gzip compression on all cores.
//!
//! Compression is most of the cost of writing a `.nii.gz`. The input is cut into
//! blocks that are deflated independently, each ending on a byte boundary (a sync
//! flush), and the pieces are written one after another. That is one ordinary deflate
//! stream in one gzip member, so every reader accepts it; this is the approach `pigz`
//! takes. The output depends only on the input and level, not on the thread count.

use std::io::{self, Write};

use flate2::{Compress, Compression, FlushCompress, Status};
use rayon::prelude::*;

/// Input bytes per independently compressed block. Each block starts without history,
/// which costs a little compression; at this size the loss is negligible.
const BLOCK: usize = 1 << 20;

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

/// Writes `parts`, taken as one run of bytes, to `out` as a gzip file.
pub fn write<W: Write>(out: &mut W, parts: &[&[u8]], level: u8) -> io::Result<()> {
    // Magic, deflate, no flags, no timestamp, no extra flags, unknown OS.
    out.write_all(&[0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255])?;

    let mut blocks: Vec<&[u8]> = parts.iter().flat_map(|part| part.chunks(BLOCK)).collect();
    if blocks.is_empty() {
        blocks.push(&[]);
    }
    let last_index = blocks.len() - 1;
    let mut checksum = crc32fast::Hasher::new();
    let mut length = 0u64;
    // In batches, so the compressed data held in memory stays small.
    let batch_len = rayon::current_num_threads().max(1) * 4;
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
        // Compressible but not trivial, and not a multiple of the block size.
        let data: Vec<u8> = (0..(3 * BLOCK + 12345) as u32)
            .map(|i| (i.wrapping_mul(2654435761) >> 27) as u8 ^ (i >> 9) as u8)
            .collect();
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
        let with_threads = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let mut file = Vec::new();
            pool.install(|| write(&mut file, &[&data], 6)).unwrap();
            file
        };
        assert_eq!(with_threads(1), with_threads(4));
    }
}
