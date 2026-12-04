//! Positioned file reads: many threads can read one open file at once.

use std::fs::File;
use std::io;

use rayon::prelude::*;

/// Bytes per task when a large read is spread over the thread pool.
const PARALLEL_READ: usize = 4 << 20;

/// Reads at most `out.len()` bytes at `offset`; 0 means end of file.
fn read_some_at(file: &File, out: &mut [u8], offset: u64) -> io::Result<usize> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::read_at(file, out, offset)
    }
    #[cfg(windows)]
    {
        std::os::windows::fs::FileExt::seek_read(file, out, offset)
    }
}

/// Fills `out` from `offset`, failing with `UnexpectedEof` if the file is too short.
pub fn read_exact_at(file: &File, out: &mut [u8], offset: u64) -> io::Result<()> {
    let mut done = 0;
    while done < out.len() {
        match read_some_at(file, &mut out[done..], offset + done as u64) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => done += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// [`read_exact_at`] with a large read split across the thread pool.
pub fn read_exact_at_parallel(file: &File, out: &mut [u8], offset: u64) -> io::Result<()> {
    if out.len() <= PARALLEL_READ {
        return read_exact_at(file, out, offset);
    }
    out.par_chunks_mut(PARALLEL_READ)
        .enumerate()
        .try_for_each(|(i, chunk)| read_exact_at(file, chunk, offset + (i * PARALLEL_READ) as u64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_ranges_and_reports_short_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bytes");
        let data: Vec<u8> = (0..(PARALLEL_READ * 2 + 77) as u32)
            .map(|i| (i % 253) as u8)
            .collect();
        std::fs::write(&path, &data).unwrap();
        let file = File::open(&path).unwrap();
        let mut out = vec![0; data.len() - 5];
        read_exact_at_parallel(&file, &mut out, 5).unwrap();
        assert_eq!(out, data[5..]);
        let mut past = [0u8; 8];
        let error = read_exact_at(&file, &mut past, data.len() as u64 - 3).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    }
}
