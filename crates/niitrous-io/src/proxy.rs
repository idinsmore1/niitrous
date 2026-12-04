//! Voxel data that stays in its file until it is asked for.
//!
//! Ports `arrayproxy.ArrayProxy`: where in a file an array lies, how it is stored, and
//! the scaling that turns stored values into real ones. Nothing is read until one of
//! the `read` methods is called, and nothing is cached.
//!
//! The `read_slice` methods port `fileslice.fileslice`: only the bytes a slice needs
//! are read, or one span around them when they lie close together.

use std::sync::Arc;

use rayon::prelude::*;

use crate::compress::{Codec, Source};
use crate::dtype::{DType, VoxelData};
use crate::error::{Error, Result};
use crate::scaling;

/// What to take along one axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Slicer {
    /// One position; the axis is dropped from the result.
    Index(usize),
    /// `count` positions: `start`, `start + step`, ... `step` is not zero.
    Range {
        start: usize,
        step: isize,
        count: usize,
    },
}

impl Slicer {
    /// The whole of an axis of length `len`.
    pub fn full(len: usize) -> Self {
        Self::Range {
            start: 0,
            step: 1,
            count: len,
        }
    }
}

/// One axis of a slice, with a positive step.
#[derive(Debug, Clone, Copy)]
struct Axis {
    start: usize,
    step: usize,
    count: usize,
}

/// Blocks smaller than this are read together with the gaps between them rather than
/// one at a time (`fileslice`'s `skip_thresh`).
const SKIP_THRESHOLD: usize = 4096;
/// A slice whose bytes lie within this many times its own size is read as one span.
const SPAN_FACTOR: usize = 4;
/// From a compressed file, a span up to this size is read whole in any case: reading
/// around the gaps would inflate the same blocks again and again.
const COMPRESSED_SPAN: usize = 64 << 20;

/// Reverses `bytes`, an array in Fortran order whose axes have lengths `counts` and
/// whose elements are `size` bytes, along `axis`.
fn flip(bytes: &mut [u8], counts: &[usize], size: usize, axis: usize) {
    let block = counts[..axis].iter().product::<usize>() * size;
    let n = counts[axis];
    if block == 0 || n < 2 {
        return;
    }
    bytes.par_chunks_mut(block * n).for_each(|chunk| {
        let (mut low, mut high) = (0, n - 1);
        while low < high {
            let (head, tail) = chunk.split_at_mut(high * block);
            head[low * block..(low + 1) * block].swap_with_slice(&mut tail[..block]);
            low += 1;
            high -= 1;
        }
    });
}

/// An array stored in a file.
#[derive(Debug, Clone)]
pub struct ArrayProxy {
    source: Arc<Source>,
    dtype: DType,
    shape: Vec<usize>,
    offset: u64,
    /// The file's byte order is not this machine's.
    swap: bool,
    slope: f64,
    inter: f64,
}

impl ArrayProxy {
    /// `scaling` is `(slope, inter)`, or `None` if stored values are the real ones.
    pub fn new(
        source: Arc<Source>,
        dtype: DType,
        shape: Vec<usize>,
        offset: u64,
        swap: bool,
        scaling: Option<(f64, f64)>,
    ) -> Result<Self> {
        let (slope, inter) = scaling.unwrap_or((1.0, 0.0));
        let proxy = Self {
            source,
            dtype,
            shape,
            offset,
            swap,
            slope,
            inter,
        };
        let bytes = proxy.byte_len()?;
        if let Some(len) = proxy.source.uncompressed_len() {
            if proxy.offset + bytes > len {
                return Err(Error::format(format!(
                    "{}: the file holds {} bytes of data, but shape {:?} of {} needs {bytes}",
                    proxy.source.path().display(),
                    len.saturating_sub(proxy.offset),
                    proxy.shape,
                    dtype.name()
                )));
            }
        }
        Ok(proxy)
    }

    pub fn source(&self) -> &Arc<Source> {
        &self.source
    }

    /// Element type as stored.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn offset(&self) -> u64 {
        self.offset
    }

    pub fn swapped(&self) -> bool {
        self.swap
    }

    pub fn slope(&self) -> f64 {
        self.slope
    }

    pub fn inter(&self) -> f64 {
        self.inter
    }

    /// Whether reading applies a scaling.
    pub fn is_scaled(&self) -> bool {
        !scaling::is_identity(self.slope, self.inter)
    }

    /// Element type [`ArrayProxy::read`] gives: the stored type, or double precision
    /// when a scaling applies.
    pub fn scaled_dtype(&self) -> DType {
        match (self.is_scaled(), self.dtype.is_complex()) {
            (false, _) => self.dtype,
            (true, false) => DType::F64,
            (true, true) => DType::C128,
        }
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn byte_len(&self) -> Result<u64> {
        self.shape
            .iter()
            .try_fold(self.dtype.size() as u64, |total, &n| {
                total.checked_mul(n as u64)
            })
            .ok_or_else(|| Error::format(format!("shape {:?} is too large", self.shape)))
    }

    pub(crate) fn read_error(&self, error: std::io::Error) -> Error {
        if error.kind() == std::io::ErrorKind::UnexpectedEof {
            Error::format(format!(
                "{}: the file ends before the image data does",
                self.source.path().display()
            ))
        } else {
            Error::Io(error)
        }
    }

    /// The stored values, in this machine's byte order, without scaling
    /// (`get_unscaled`).
    pub fn read_unscaled(&self) -> Result<VoxelData> {
        let mut data = VoxelData::zeros(self.dtype, self.len());
        self.source
            .read_at(self.offset, data.as_bytes_mut())
            .map_err(|e| self.read_error(e))?;
        if self.swap {
            data.byteswap();
        }
        Ok(data)
    }

    /// The array as nibabel's `np.asarray(img.dataobj)` gives it: the stored values if
    /// there is no scaling, else scaled, in double precision.
    pub fn read(&self) -> Result<VoxelData> {
        if self.is_scaled() {
            self.read_float(false)
        } else {
            self.read_unscaled()
        }
    }

    /// The array as floating point, scaled (`get_fdata`): `float64`, or `float32` with
    /// `single`. Complex data stays complex.
    pub fn read_float(&self, single: bool) -> Result<VoxelData> {
        let wanted = match (self.dtype.is_complex(), single) {
            (false, false) => DType::F64,
            (false, true) => DType::F32,
            (true, false) => DType::C128,
            (true, true) => DType::C64,
        };
        if !self.is_scaled() && self.dtype == wanted {
            return self.read_unscaled();
        }
        let mut bytes = vec![0u8; self.byte_len()? as usize];
        self.source
            .read_at(self.offset, &mut bytes)
            .map_err(|e| self.read_error(e))?;
        scaling::to_float(
            &bytes, self.dtype, self.swap, self.slope, self.inter, single,
        )
    }

    /// Fills `out` with the stored bytes of a slice; returns the shape of the result.
    fn fill_slice(&self, slicers: &[Slicer], out: &mut Vec<u8>) -> Result<Vec<usize>> {
        if slicers.len() != self.shape.len() {
            return Err(Error::format(format!(
                "{} slicers for an array of {} dimensions",
                slicers.len(),
                self.shape.len()
            )));
        }
        let mut axes = Vec::with_capacity(slicers.len());
        let mut reversed = Vec::new();
        let mut shape = Vec::new();
        for (axis, (&slicer, &len)) in slicers.iter().zip(&self.shape).enumerate() {
            let (start, step, count) = match slicer {
                Slicer::Index(index) => (index, 1, 1),
                Slicer::Range { start, step, count } => (start, step, count),
            };
            let last = start as i128 + step as i128 * (count as i128 - 1).max(0);
            if step == 0 || (count > 0 && (start >= len || last < 0 || last >= len as i128)) {
                return Err(Error::format(format!(
                    "{slicer:?} is out of bounds for axis {axis} of length {len}"
                )));
            }
            if matches!(slicer, Slicer::Range { .. }) {
                shape.push(count);
            }
            // Read forwards, turn round afterwards.
            if step < 0 && count > 1 {
                reversed.push(axis);
            }
            axes.push(if count == 0 {
                Axis {
                    start: 0,
                    step: 1,
                    count: 0,
                }
            } else if step < 0 {
                Axis {
                    start: last as usize,
                    step: step.unsigned_abs(),
                    count,
                }
            } else {
                Axis {
                    start,
                    step: step as usize,
                    count,
                }
            });
        }
        let size = self.dtype.size();
        let counts: Vec<usize> = axes.iter().map(|a| a.count).collect();
        out.clear();
        out.resize(counts.iter().product::<usize>() * size, 0);
        self.gather(&axes, out)?;
        for axis in reversed {
            flip(out, &counts, size, axis);
        }
        Ok(shape)
    }

    /// Reads the elements `axes` select into `out`, in Fortran order.
    fn gather(&self, axes: &[Axis], out: &mut [u8]) -> Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        let size = self.dtype.size();
        // Bytes from one element to the next along each axis.
        let strides: Vec<usize> = self
            .shape
            .iter()
            .scan(size, |stride, &len| {
                let this = *stride;
                *stride *= len;
                Some(this)
            })
            .collect();
        // Leading axes taken whole are read as blocks.
        let whole = axes
            .iter()
            .zip(&self.shape)
            .take_while(|(axis, len)| axis.start == 0 && axis.step == 1 && axis.count == **len)
            .count();
        if whole == axes.len() {
            return self
                .source
                .read_at(self.offset, out)
                .map_err(|e| self.read_error(e));
        }
        let block = strides[whole];
        let inner = axes[whole];
        let outer = &axes[whole + 1..];
        let outer_strides = &strides[whole + 1..];
        let position = |pick: fn(&Axis) -> usize| -> usize {
            axes.iter()
                .zip(&strides)
                .skip(whole)
                .map(|(axis, stride)| pick(axis) * stride)
                .sum()
        };
        let first = position(|a| a.start);
        let span = position(|a| a.start + (a.count - 1) * a.step) + block - first;
        // Where the inner axis starts for the `index`th combination of the outer ones.
        let origin = |mut index: usize| -> usize {
            let mut at = inner.start * block;
            for (axis, stride) in outer.iter().zip(outer_strides) {
                at += (axis.start + index % axis.count * axis.step) * stride;
                index /= axis.count;
            }
            at
        };
        let chunk = block * inner.count;
        let plain = self.source.codec() == Codec::None;

        if span <= out.len().saturating_mul(SPAN_FACTOR) || (!plain && span <= COMPRESSED_SPAN) {
            let mut bytes = vec![0u8; span];
            self.source
                .read_at(self.offset + first as u64, &mut bytes)
                .map_err(|e| self.read_error(e))?;
            out.par_chunks_mut(chunk).enumerate().for_each(|(i, out)| {
                let at = origin(i) - first;
                for (j, out) in out.chunks_mut(block).enumerate() {
                    out.copy_from_slice(&bytes[at + j * inner.step * block..][..block]);
                }
            });
            return Ok(());
        }

        let read = |i: usize, out: &mut [u8]| -> std::io::Result<()> {
            let at = self.offset + origin(i) as u64;
            if inner.step == 1 {
                self.source.read_at(at, out)
            } else if block < SKIP_THRESHOLD {
                let mut bytes = vec![0u8; ((inner.count - 1) * inner.step + 1) * block];
                self.source.read_at(at, &mut bytes)?;
                for (j, out) in out.chunks_mut(block).enumerate() {
                    out.copy_from_slice(&bytes[j * inner.step * block..][..block]);
                }
                Ok(())
            } else {
                out.chunks_mut(block).enumerate().try_for_each(|(j, out)| {
                    self.source
                        .read_at(at + (j * inner.step * block) as u64, out)
                })
            }
        };
        if self.source.is_seekable() {
            out.par_chunks_mut(chunk)
                .enumerate()
                .try_for_each(|(i, out)| read(i, out))
        } else {
            // A stream only goes forwards, and these reads are in file order.
            out.chunks_mut(chunk)
                .enumerate()
                .try_for_each(|(i, out)| read(i, out))
        }
        .map_err(|e| self.read_error(e))
    }

    /// Part of the stored values, without scaling, with the shape of the result: one
    /// slicer per axis, and an axis taken by index is dropped.
    pub fn read_slice_unscaled(&self, slicers: &[Slicer]) -> Result<(VoxelData, Vec<usize>)> {
        let mut bytes = Vec::new();
        let shape = self.fill_slice(slicers, &mut bytes)?;
        let mut data = VoxelData::from_bytes(self.dtype, &bytes)
            .expect("a slice holds a whole number of elements");
        if self.swap {
            data.byteswap();
        }
        Ok((data, shape))
    }

    /// Part of the array as [`ArrayProxy::read`] gives it (`proxy[slices]`).
    pub fn read_slice(&self, slicers: &[Slicer]) -> Result<(VoxelData, Vec<usize>)> {
        if !self.is_scaled() {
            return self.read_slice_unscaled(slicers);
        }
        let mut bytes = Vec::new();
        let shape = self.fill_slice(slicers, &mut bytes)?;
        let data = scaling::to_float(&bytes, self.dtype, self.swap, self.slope, self.inter, false)?;
        Ok((data, shape))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compress::{self, Compression, WriteOptions};

    const SHAPE: [usize; 4] = [7, 5, 6, 3];
    const OFFSET: usize = 13;

    fn values() -> Vec<i16> {
        (0..SHAPE.iter().product::<usize>() as i16)
            .map(|i| i.wrapping_mul(31) - 400)
            .collect()
    }

    /// The slice, taken the slow way from the whole array.
    fn expected(values: &[i16], slicers: &[Slicer]) -> (Vec<i16>, Vec<usize>) {
        let picks: Vec<Vec<usize>> = slicers
            .iter()
            .map(|s| match *s {
                Slicer::Index(i) => vec![i],
                Slicer::Range { start, step, count } => (0..count as isize)
                    .map(|k| (start as isize + k * step) as usize)
                    .collect(),
            })
            .collect();
        let shape = slicers
            .iter()
            .zip(&picks)
            .filter(|(s, _)| matches!(s, Slicer::Range { .. }))
            .map(|(_, p)| p.len())
            .collect();
        let mut out = Vec::new();
        for &l in &picks[3] {
            for &k in &picks[2] {
                for &j in &picks[1] {
                    for &i in &picks[0] {
                        out.push(values[i + SHAPE[0] * (j + SHAPE[1] * (k + SHAPE[2] * l))]);
                    }
                }
            }
        }
        (out, shape)
    }

    fn range(start: usize, step: isize, count: usize) -> Slicer {
        Slicer::Range { start, step, count }
    }

    #[test]
    fn slices_match_the_whole_array() {
        let dir = tempfile::tempdir().unwrap();
        let values = values();
        let mut bytes = vec![0xAAu8; OFFSET];
        bytes.extend_from_slice(bytemuck::cast_slice(&values));
        let per_axis = |len: usize| {
            vec![
                Slicer::full(len),
                Slicer::Index(0),
                Slicer::Index(len - 1),
                range(1, 1, len - 2),
                range(0, 2, len.div_ceil(2)),
                range(len - 1, -1, len),
                range(len - 1, -2, len.div_ceil(2)),
                range(1, 1, 0),
            ]
        };
        for (name, indexed) in [("a.raw", false), ("a.raw.gz", false), ("b.raw.gz", true)] {
            let path = dir.path().join(name);
            let options = WriteOptions {
                compression: Compression::from_path(&path),
                gzip_indexed: indexed,
                ..WriteOptions::default()
            };
            compress::write_file(&path, &[&bytes], &options).unwrap();
            let source = Arc::new(Source::open(&path).unwrap());
            let proxy = ArrayProxy::new(
                source,
                DType::I16,
                SHAPE.to_vec(),
                OFFSET as u64,
                false,
                None,
            )
            .unwrap();
            for a in per_axis(SHAPE[0]) {
                for b in per_axis(SHAPE[1]) {
                    for c in per_axis(SHAPE[2]) {
                        for d in per_axis(SHAPE[3]) {
                            let slicers = [a, b, c, d];
                            let (data, shape) = proxy.read_slice(&slicers).unwrap();
                            let (want, want_shape) = expected(&values, &slicers);
                            assert_eq!(shape, want_shape, "{name} {slicers:?}");
                            assert_eq!(data, VoxelData::I16(want), "{name} {slicers:?}");
                        }
                    }
                }
            }
            assert!(
                proxy
                    .read_slice(&[Slicer::Index(7), a_full(), a_full(), a_full()])
                    .is_err()
            );
            assert!(proxy.read_slice(&[a_full(); 3]).is_err());
        }
    }

    fn a_full() -> Slicer {
        Slicer::Index(0)
    }

    #[test]
    fn sparse_slices_of_a_large_array_read_around_the_gaps() {
        // Large enough that the span rule does not apply and blocks pass the threshold.
        let shape = [64usize, 64, 40];
        let values: Vec<u16> = (0..shape.iter().product::<usize>())
            .map(|i| (i * 7 % 65521) as u16)
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("big.raw");
        std::fs::write(&path, bytemuck::cast_slice::<u16, u8>(&values)).unwrap();
        let source = Arc::new(Source::open(&path).unwrap());
        let proxy = ArrayProxy::new(
            source,
            DType::U16,
            shape.to_vec(),
            0,
            false,
            Some((2.0, 1.0)),
        )
        .unwrap();
        let at = |i: usize, j: usize, k: usize| values[i + 64 * (j + 64 * k)];

        let (data, out_shape) = proxy
            .read_slice(&[Slicer::full(64), Slicer::full(64), range(39, -13, 4)])
            .unwrap();
        assert_eq!(out_shape, [64, 64, 4]);
        let VoxelData::F64(data) = data else {
            panic!("scaled data is float64")
        };
        assert_eq!(data[5 + 64 * 9], f64::from(at(5, 9, 39)) * 2.0 + 1.0);
        assert_eq!(
            data[5 + 64 * (9 + 64 * 3)],
            f64::from(at(5, 9, 0)) * 2.0 + 1.0
        );

        let (data, out_shape) = proxy
            .read_slice_unscaled(&[range(0, 9, 8), Slicer::Index(63), range(0, 39, 2)])
            .unwrap();
        assert_eq!(out_shape, [8, 2]);
        let want: Vec<u16> = [0, 39]
            .iter()
            .flat_map(|&k| (0..8).map(move |i| (i * 9, k)))
            .map(|(i, k)| at(i, 63, k))
            .collect();
        assert_eq!(data, VoxelData::U16(want));
    }
}
