# niitrous

Fast DICOM to NIfTI conversion, and fast reading and writing of the images: a Rust
rewrite of [dicom2nifti](https://github.com/icometrix/dicom2nifti) and of the
volumetric core of [nibabel](https://github.com/nipy/nibabel), with a Python API.

> **Status: every dicom2nifti conversion path is ported.** Anatomical,
> fMRI and DTI series from Siemens, GE, Philips and Hitachi, classic and enhanced
> (multiframe), compressed and colour, match dicom2nifti voxel for voxel on its test
> data, with `.bval` / `.bvec` for diffusion. Gantry-tilted and unevenly spaced
> series can be resampled to a regular grid (`resample=true`). See
> [Porting checklist](#porting-checklist).
>
> **Images: a first pass at nibabel's volumetric core.** NIfTI-1 and NIfTI-2,
> Analyze / SPM99 / SPM2 and MGH / MGZ are read and written, lazily and in slices,
> with orientations and the common image functions, checked against nibabel on its own
> test files. See [Images](#images).

## Python API

```python
import niitrous as nt

for series in nt.scan("study/"):            # list series; headers only
    print(series.number, series.description_normalized, series.vendor, series.n_files)

volume = nt.read("study/t1/")               # one series, in memory
volume.data, volume.affine, volume.meta     # numpy array, 4x4 affine, all DICOM headers
volume.save("t1.nii.gz")                    # NIfTI plus t1.json sidecar
volume.bvals, volume.bvecs                  # diffusion series only; else None

report = nt.convert("study/", "out/", orientation="LAS", strict=False)
for result in report.failed:
    print(result.series.uid, result.error)

nt.convert("study/t1/", "sub-01_T1w.nii.gz")    # one series, to the name you give
```

- `src` can be a directory, a file, or a list of either. Inputs are read in place.
- `out` is a directory, where files are named by `output_naming`, or a `.nii` /
  `.nii.gz` path when `src` holds one series. A file path is used as given: its
  extension decides the compression, and the sidecar and `.bval` / `.bvec` files go
  next to it under the same name.
- Any setting can be passed to a call as a keyword argument, or applied to a block with
  `with nt.settings.override(...)`. There is no global state to toggle.
- `convert` never hides failures: each series gets a result with `.ok`, `.path` and
  `.error`. Errors carry the dicom2nifti code (`.code`) and name the setting that
  relaxes the check (`.setting`).
- `convert(..., progress=True)` prints a counter; pass a function to get
  `progress(done, total)` calls instead.
- `niitrous.compat` has `dicom_series_to_nifti` and `convert_directory` with
  dicom2nifti's signatures, for migrating scripts by changing one import.

## Images

```python
import niitrous as nt

img = nt.load("scan.nii.gz")                # header now; voxels when asked for
img.shape, img.dtype, img.affine, img.zooms, img.axcodes
img.header["descrip"], img.header.zooms, img.header.get_qform()

img.dataobj[..., 0]                         # reads only that volume, scaled
img.numpy()                                 # whole array: stored type, or float64 if scaled
img.numpy(scaled=False)                     # stored values
img.get_fdata(dtype="float32")              # floats, converted in one pass

ras = img.reorient("RAS")                   # or img.as_closest_canonical()
ras.save("ras.nii.gz")
nt.Image(array, affine).save("new.nii.gz", dtype="int16")   # scaled to fit, as nibabel does
img.save("copy.mgz")                        # the name picks the format
```

| Extension | Format | Notes |
|---|---|---|
| `.nii` | NIfTI-1, NIfTI-2 | header extensions kept as raw bytes; either byte order |
| `.hdr` + `.img` | NIfTI pair, Analyze 7.5, SPM99, SPM2 | Analyze files read as SPM2, as in nibabel; SPM affines in `.mat` files |
| `.mgh`, `.mgz` | FreeSurfer MGH | footer (TR, flip angle, TE, TI, FOV) kept |

Any of them may be followed by `.gz`, `.zst` or, for reading, `.bz2`. What a file is
gets told from its content, not its name.

- **Lazy.** `load` reads the header. `img.dataobj` is an `ArrayProxy`; indexing it
  with integers, slices and `...` reads just the bytes that needs, from uncompressed
  files and from the gzip files niitrous writes. Other compressed files are inflated
  up to the last byte needed.
- **No forced float64.** Unscaled data comes back in its stored type. Scaling, byte
  swapping and conversion to float happen in one parallel pass over the file's bytes.
- **Saving.** A loaded file is copied as it is stored, scaling included. An array is
  written in its own type; `dtype=` picks another, with slope and intercept worked out
  as nibabel does (whole-number floats that fit are stored exactly, unscaled). A header
  of another format is converted: `nt.load("a.nii").save("a.mgz")`.
- **Headers.** `nt.Header("nifti1" | "nifti2" | "analyze" | "spm99" | "spm2" | "mgh")`;
  fields by their standard names, `header.to_bytes()`, `header.convert(format)`.
  Unknown bytes survive a round trip.
- **Orientation.** `niitrous.orient` has nibabel's `io_orientation`, `aff2axcodes`,
  `axcodes2ornt`, `ornt_transform`, `apply_orientation` and `inv_ornt_aff`.
- **Functions.** `nt.squeeze`, `nt.concat`, `nt.four_to_three`.
- **Threads.** Reading, decompressing and writing use one thread per core.
  `img.numpy(threads=4)`, `img.get_fdata(threads=4)` and `img.save(path, threads=4)`
  limit one call; `nt.set_threads(4)` limits every call that does not say, DICOM
  conversion included (`nt.set_threads(0)` undoes it, `nt.get_threads()` reports it).
- A converted DICOM series becomes an image with `volume.to_image()`.

The API is niitrous's own, not a drop-in for nibabel, though names match where that
costs nothing. From Rust, the same is in the `niitrous-io` crate: `Image::load`,
`ArrayProxy::read_slice`, `orient`, `funcs`; threads through
`WriteOptions::threads`, `pool::set_threads` and `pool::install`.

## Settings

Defaults live in `~/.config/niitrous/settings.json` (or `$NIITROUS_CONFIG`, or
`$XDG_CONFIG_HOME/niitrous/settings.json`). Create it with every setting listed:

```bash
niitrous config init
```

The file may hold only the settings you want to change. Precedence: built-in defaults,
then the file, then `settings.override(...)`, then arguments to the call.

| Setting | Default | Meaning |
|---|---|---|
| `strict` | `true` | `false` turns off every `validate_*` check |
| `validate_slicecount` | `true` | reject series with fewer than 4 slices |
| `validate_orientation` | `true` | require all slices to be parallel |
| `validate_orthogonal` | `true` | reject gantry-tilted volumes |
| `validate_slice_increment` | `true` | require constant slice spacing |
| `validate_instance_number` | `false` | require instance numbers to follow position |
| `validate_multiframe_implicit` | `true` | reject implicit-VR enhanced DICOM |
| `read_force` | `false` | read files that lack a DICOM preamble |
| `orientation` | `"RAS"` | `"RAS"` (RAS+), `"LAS"` (what dicom2nifti writes) or `"native"` (as acquired) |
| `resample` | `false` | resample gantry-tilted or unevenly spaced 3D volumes to a regular grid (needs `validate_orthogonal` / `validate_slice_increment` off) |
| `resample_padding` | `0` | fill value for resampled voxels outside the volume |
| `resample_spline_order` | `0` | 0 nearest, 1 linear, 3 cubic |
| `compression` | `"gzip"` | `"gzip"` (`.nii.gz`), `"zstd"` (`.nii.zst`; faster to read, but not understood by FSL or SPM) or `"none"` (`.nii`) |
| `gzip_level` | `6` | 1 (fastest) to 9 (smallest) |
| `gzip_indexed` | `true` | write `.nii.gz` as independent gzip members, which niitrous reads back in parallel; still ordinary gzip to other tools. `false` writes a single member |
| `zstd_level` | `3` | 1 (fastest) to 22 (smallest) |
| `output_naming` | `"{series_number}_{series_description_normalized}"` | file name template |
| `sidecar` | `true` | write a JSON sidecar next to each NIfTI |
| `sidecar_per_instance` | `true` | include headers that differ between slices |
| `sidecar_exclude` | `[]` | keywords or `(GGGG,EEEE)` tags to leave out |
| `sidecar_deidentify` | `false` | leave out the common patient identifiers |
| `on_error` | `"skip"` | `"skip"` a failed series, or `"raise"` |
| `threads` | `0` | worker threads; 0 is `nt.set_threads`, else one per core |
| `log_level` | `"warning"` | `off`, `error`, `warning`, `info`, `debug` |

Naming placeholders: `series_number`, `series_description_normalized`,
`series_description_legacy`, `series_uid`, `protocol_name`, `sequence_name`, `modality`.

### File names

`series_description_normalized` is the series description with spaces turned into
underscores, accents stripped, lower-cased and punctuation removed, as dicom2nifti
did, except that periods are kept: `Body Ax 1.0` gives `body_ax_1.0` (dicom2nifti:
`body_ax_10`). It is also available as `nt.normalize_name()`.

### Sidecar

```json
{
  "niitrous": { "version": "0.1.0", "vendor": "siemens", "orientation": "RAS", "shape": [256, 256, 180], "n_files": 180, "source": "study/t1" },
  "series_description_normalized": "body_ax_1.0",
  "dicom": { "SeriesDescription": "Body Ax 1.0", "(0019,100C)": 1000 },
  "dicom_per_instance": { "InstanceNumber": [1, 2, 3] }
}
```

`dicom` holds every header element that is identical across the series, and
`dicom_per_instance` those that vary, one entry per slice in order of slice position.
Pixel data is left out, and large binary elements are summarized. The same content is
on `Volume.meta`.

The sidecar contains patient identifiers unless you remove them. `sidecar_deidentify`
drops the common direct identifiers (name, ID, birth date, physicians, institution);
it is not a full DICOM PS3.15 de-identification, and dates, UIDs and private elements
remain.

## Command line

```bash
niitrous scan study/
```

```bash
niitrous convert study/ out/ --orientation LAS --set gzip_level=1
niitrous convert study/t1/ sub-01_T1w.nii.gz
```

```bash
niitrous info scan.nii.gz --header
```

```bash
niitrous config show
```

## Benchmark

Time to convert one series to a LAS `.nii.gz`, niitrous against dicom2nifti 2.6.2, best
of 3 runs on an Apple M5 Pro (18 cores). The first row is a synthetic 300-slice volume;
the rest are from dicom2nifti's test data, where series are small and fixed overhead
counts for more.

| Series | dicom2nifti ms | niitrous ms | Speed-up |
|---|---:|---:|---:|
| synthetic 300×512×512 | 1653.1 | 181.8 | 9.1× |
| `siemens/dti/001` (mosaic) | 107.6 | 13.3 | 8.1× |
| `hitachi/anatomical/001` | 11.7 | 1.5 | 8.0× |
| `ge/dti/002` | 28.8 | 3.9 | 7.5× |
| `philips/anatomical/002` | 245.2 | 37.0 | 6.6× |
| `sirona_multiframe/anatomical/001` | 78.5 | 12.4 | 6.3× |
| `philips/dti/002` | 76.3 | 13.4 | 5.7× |
| `siemens/anatomical/001` | 20.1 | 6.1 | 3.3× |
| `generic/compressed_j2k/001` | 30.7 | 12.1 | 2.5× |
| `philips_enhanced/anatomical/001` | 32.5 | 15.6 | 2.1× |
| `philips_enhanced/fmri/001` | 15.2 | 9.5 | 1.6× |

Across all 47 convertible test series the speed-up is 1.6× to 8.1×; enhanced
(multiframe) Philips files gain least.

```bash
uv run python bench/bench_vs_legacy.py --repeat 3 --synthetic 300
```

### Threads

The same conversion with niitrous limited to a number of threads (the `threads`
setting; the default uses every core). Threads split the work inside a series, and
with several series each also takes a series.

| | One series, 300×512×512 | | 16 series, 60×512×512 each | |
|---|---:|---:|---:|---:|
| | ms | vs dicom2nifti | ms | vs dicom2nifti |
| dicom2nifti | 1652.5 | | 5301.9 | |
| niitrous, 1 thread | 1513.3 | 1.1× | 4998.0 | 1.1× |
| niitrous, 2 threads | 802.9 | 2.1× | 2634.7 | 2.0× |
| niitrous, 4 threads | 446.3 | 3.7× | 1391.0 | 3.8× |
| niitrous, 8 threads | 273.0 | 6.1× | 799.7 | 6.6× |
| niitrous, 16 threads | 181.8 | 9.1× | 547.2 | 9.7× |

On one thread niitrous is only just ahead, because it spends most of its time
compressing at gzip level 6 where dicom2nifti uses level 1. From there it scales close
to linearly: 16 threads are 8.3× and 9.1× faster than one.

```bash
uv run python bench/bench_vs_legacy.py --scaling --threads 1,2,4,8,16
```

### File size

Size of the `.nii.gz` and time to convert, for two synthetic 300×512×512 int16 volumes
(157.3 MB uncompressed) on all cores. "Phantom" is CT-like: noisy tissue in an ellipse
surrounded by constant air. "Walk" is a random walk along each row, with no flat areas.

| | Phantom MB | of raw | ms | Walk MB | of raw | ms |
|---|---:|---:|---:|---:|---:|---:|
| dicom2nifti (level 1) | 29.1 | 18.5% | 1082.9 | 59.7 | 37.9% | 1696.0 |
| niitrous, level 1 | 42.1 | 26.8% | 65.1 | 94.8 | 60.3% | 80.4 |
| niitrous, level 6 (default) | 28.0 | 17.8% | 93.1 | 51.5 | 32.7% | 173.6 |
| niitrous, level 9 | 27.6 | 17.5% | 186.1 | 56.5 | 35.9% | 271.3 |

At the default level niitrous files are 4% to 14% smaller than dicom2nifti's. Level 1 is
not the same trade-off in the two tools: niitrous uses zlib-rs, whose level 1 is faster
and compresses less than zlib's, so its level 1 files are about 50% larger. Level 9
costs twice the time of level 6 for little or no gain.

```bash
uv run python bench/bench_vs_legacy.py --sizes
```

## Development

Needs a Rust toolchain and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

builds the extension into `.venv` and installs the dev tools. Then:

```bash
uv run pytest
```

```bash
cargo test
```

```bash
cargo clippy --workspace --all-targets -- -D warnings
```

Layout:

| Path | What |
|---|---|
| `crates/niitrous-io` | image layer: voxel types, affines, compression, headers, NIfTI / Analyze / MGH files, lazy arrays, orientations, resampling; no DICOM. Pure Rust except the optional `zstd` and `libdeflate` features |
| `crates/niitrous-core` | the DICOM conversion engine; pure Rust, built on `niitrous-io` |
| `crates/niitrous-cli` | the `niitrous` command (library + binary) |
| `crates/niitrous-py` | PyO3 extension module `niitrous._core` |
| `python/niitrous` | the Python package: public API, result and exception classes |
| `tests` | pytest suite, including parity tests against dicom2nifti's ground truth and against nibabel |
| `bench` | timing against dicom2nifti and nibabel |
| `legacy/dicom2nifti` | reference implementation and test data; not tracked in git |

Parity tests and benchmarks need the reference checkout:

```bash
git clone https://github.com/icometrix/dicom2nifti legacy/dicom2nifti
```

The parity tests compare against the stored ground-truth files, and against dicom2nifti
itself when it is installed. That, and the benchmark, need the `bench` group:

```bash
uv sync --group bench
```

```bash
uv run python bench/bench_vs_legacy.py --synthetic 300
```

On an 18-core Mac, the test series (a few slices each) convert 2 to 7 times faster than
with dicom2nifti, and a 300-slice 512x512 series about 9 times faster (0.17 s against
1.65 s). Most of the remaining time is gzip, which runs on all cores.

```bash
uv run python bench/bench_io.py
```

Reading and writing a 256x256x160x4 `int16` image (80 MiB), same machine, files in the
page cache, niitrous against nibabel 5:

| File | Whole array | As float32 | One slice | Save |
|---|---|---|---|---|
| `.nii` | 1.7 ms (nibabel maps the file: 0.6 ms) | 4.4 ms, 3x | 0.1 ms, 4x | 95 ms, 1x |
| `.nii.gz` from other tools | 48 ms, 1.1x | 52 ms, 1.2x | 47 ms, 1.4x | 177 ms, 2.5x |
| `.nii.gz` from niitrous | 6.7 ms, 8x | 9.2 ms, 7x | 1.8 ms, 39x | 174 ms, 2.5x |
| `.nii.zst` | 57 ms, 1.1x | 60 ms, 1.2x | 53 ms, 1.1x | 119 ms, 2.3x |

A gzip file is one stream unless its writer says otherwise, and one stream is inflated
on one core; that is the second row, where libdeflate buys a little. niitrous writes
gzip as independent, indexed members (still a plain `.gz` to everything else), which
is the third row: inflated on all cores, and only the members a slice touches.

The `codecs` cargo feature adds JPEG 2000 (OpenJPEG) and JPEG-LS (CharLS) decoding;
both are C/C++ libraries built from source, so it needs a C++ compiler. `zstd` adds Zstandard and `libdeflate` faster reading of
gzip files from other tools; both are C, built from source. Python wheels are built
with all three; for the Rust crates pass `--features codecs,zstd,libdeflate`.

## Porting checklist

Each Rust module's doc comment lists the dicom2nifti functions it replaces.

| dicom2nifti | niitrous-core | Status |
|---|---|---|
| `settings.py` | `config.rs` | done |
| `convert_dir._remove_accents` | `naming.rs` | done |
| `exceptions.py` | `error.rs` | done |
| (new) JSON sidecar | `sidecar.rs` | done |
| `common.py` reading, `convert_dir.py` grouping | `dicom/read.rs` | done |
| `common.py` pixel decoding and rescaling | `dicom/pixels.rs` | done |
| `common.py` sorting, affine | `dicom/sort.rs` | done |
| `common.py` validation | `dicom/validate.rs` | done |
| `convert_generic.py` | `vendor/generic.rs` | done |
| `image_reorientation.py`, `image_volume.py` | `niitrous-io`: `nifti/reorient.rs` | done |
| nibabel writing, bval/bvec | `niitrous-io`: `nifti/write.rs`, `compress/gzip.rs` | done |
| `convert_siemens.py` | `vendor/siemens.rs` | done |
| `convert_ge.py` | `vendor/ge.rs` | done |
| `convert_philips.py` | `vendor/philips.rs` | done |
| `convert_hitachi.py` | `vendor/hitachi.rs` | done (anatomical only, as in dicom2nifti) |
| `resample.py` | `niitrous-io`: `resample.rs` | done (3D only; no scipy needed) |

Each entry in `NOT_PORTED` in `tests/test_parity.py` is an expected failure; taking one
out is the acceptance test for porting that kind of series.

Known differences from dicom2nifti:

- Output is RAS+ by default. dicom2nifti writes LAS; pass `orientation="LAS"` (or use
  `niitrous.compat`) for the same voxel order and affine.
- Enhanced Philips anatomical series come out 3D, not 4D with a time axis of length one.
- gzip output is written at level 6 (nibabel: 1), so files are a little smaller; see
  [File size](#file-size).
- `.nii.gz` files are written as many small gzip members rather than one (see
  `gzip_indexed`). Every gzip reader sees the same bytes; niitrous itself can inflate
  the members in parallel and jump to any of them.
- GE 4D series in implicit VR get `.bval` / `.bvec` files only when a b-value is
  non-zero. dicom2nifti misreads the b-value there and writes them for every such
  series, fMRI included.
- Resampled volumes keep the voxels that lie exactly on the outer faces of the input.
  dicom2nifti fills some of them with padding, depending on floating-point rounding.
- Resampling a 4D series, or an enhanced (multiframe) file with uneven slice spacing,
  is an error, not a silently unresampled result.

Kept the same as dicom2nifti, and worth knowing:

- Siemens mosaic pixels are not rescaled (RescaleSlope/Intercept are ignored there).
- Philips diffusion series lose their last volume when its b-value is zero (Philips
  appends a computed image there), b-values are truncated to whole numbers, and
  gradient directions are written as stored.
- Siemens gradient directions (`.bvec`) are computed along the acquired image axes with
  the phase axis reversed, and are not changed when the volume is reoriented. They suit
  an axial acquisition written as LAS or RAS (FSL reads the same `.bvec` for both);
  check them for other orientations.

### nibabel

Each `niitrous-io` module's doc comment lists the nibabel functions it replaces. Tests
compare against the installed nibabel on its bundled test files, and by writing files
with each and reading them with the other.

| nibabel | niitrous-io | Status |
|---|---|---|
| `affines.py`, `quaternions.py` (subset) | `affine.rs` | done |
| data type codes, `casting.py` (subset) | `dtype.rs`, `header/mod.rs` | done; no float16, float128 or bit types |
| `openers.py`, `_compression.py` | `compress/` | done: gzip, indexed gzip, zstd, bz2 (read) |
| `filename_parser.py` | `filename.rs` | done |
| `volumeutils.apply_read_scaling`, `array_from_file` | `scaling.rs`, `proxy.rs` | done |
| `arraywriters.py`, `array_to_file` | `scaling.rs` | done (slope and intercept; float32 scaling factors) |
| `arrayproxy.py`, `fileslice.py` | `proxy.rs` | done for integers, slices and ellipsis; other indices read the whole array |
| `nifti1.py`, `nifti2.py` headers | `header/nifti.rs` | done; `dim_info`, intent and slice-timing helpers are fields only |
| NIfTI extensions | `extension.rs` | raw bytes, round-tripped; no DICOM or JSON decoding |
| `nifti1.py`, `nifti2.py` images, pairs | `formats/nifti.rs` | done |
| `analyze.py`, `spm99analyze.py`, `spm2analyze.py` | `header/analyze.rs`, `formats/analyze.rs` | done; `.mat` files in MATLAB v4 only (what nibabel writes), v5 ignored |
| `freesurfer/mghformat.py` | `header/mgh.rs`, `formats/mgh.rs` | done; tags after the footer are not kept |
| `loadsave.py`, `imageclasses.py` | `formats/mod.rs` | done; format told from content |
| `spatialimages.py`, `dataobj_images.py` | `image.rs` | done as one `Image` type |
| `orientations.py` | `orient.rs` | done for 4x4 affines |
| `funcs.py` | `funcs.rs`, `image.rs` | done |
| `processing.py` | `resample.rs` | B-spline `affine_transform` only |
| `batteryrunners.py`, `wrapstruct.py` | | not ported: headers are fixed on load, without reports |

Future compatibility goals, not started: GIFTI, CIFTI-2 (its NIfTI-2 files load, with
the XML as an extension's raw bytes), FreeSurfer surfaces, annotations and morphometry,
streamlines (TRK, TCK), MINC 1 and 2, PAR/REC, AFNI BRIK/HEAD, ECAT, and nibabel's
`nicom`.

Known differences from nibabel:

- One `Image` class and one `Header` class for every format; the format is a property.
- `img.numpy()` and `np.asarray(img.dataobj)` agree with nibabel; there is no array
  cache, so each call reads the file. Keep the array, or call `img.load_data()`.
- A loaded image's header keeps `vox_offset`, `scl_slope` and `scl_inter` as the file
  has them. nibabel clears them.
- An image loaded and saved without changes keeps its stored values and scaling
  exactly. nibabel rescales.
- `save(dtype=...)` stores whole-number floats that fit the integer type exactly;
  nibabel always scales floats to the full integer range.
- Uncompressed files are read, not memory-mapped (the crates forbid `unsafe`).
- SPM `.mat` files in MATLAB v5 format are not read; the affine then comes from the
  header's voxel sizes and origin.
- `Image.reorient` does not update NIfTI `dim_info` (frequency, phase and slice axes).

## License

MIT. niitrous is derived from dicom2nifti, © icometrix NV, also MIT.
