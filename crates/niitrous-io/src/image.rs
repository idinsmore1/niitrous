//! An image: a header, an affine and an array, in memory or still in its file.
//!
//! The counterpart of nibabel's `SpatialImage` and `DataobjImage`, without the class
//! tree: one struct, with the format in the [`Header`] it carries.

use std::path::Path;
use std::sync::Arc;

use crate::affine::Affine;
use crate::compress::WriteOptions;
use crate::dtype::{DType, VoxelData};
use crate::error::{Error, Result};
use crate::extension::Extension;
use crate::header::analyze::Flavor;
use crate::header::nifti::Version;
use crate::header::{AnalyzeHeader, Endian, MghHeader, NiftiHeader, Value};
use crate::orient::{self, Ornt};
use crate::proxy::ArrayProxy;
use crate::resample::Interpolation;

/// The header of an image, by format.
// One header per image: boxing the larger ones would save nothing worth the hop.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum Header {
    Nifti(NiftiHeader),
    Analyze(AnalyzeHeader),
    Mgh(MghHeader),
}

/// The names [`Header::new`] takes.
pub const FORMATS: [&str; 6] = ["nifti1", "nifti2", "analyze", "spm99", "spm2", "mgh"];

impl Header {
    /// An empty header of a format, by name: one of [`FORMATS`].
    pub fn new(format: &str) -> Result<Self> {
        Ok(match format {
            "nifti1" => Self::Nifti(NiftiHeader::default()),
            "nifti2" => Self::Nifti(NiftiHeader {
                version: Version::Two,
                ..NiftiHeader::default()
            }),
            "mgh" => Self::Mgh(MghHeader::new()),
            other => match Flavor::from_name(other) {
                Some(flavor) => Self::Analyze(AnalyzeHeader::new(flavor)),
                None => {
                    return Err(Error::header(format!(
                        "'{other}' is not a header format; use one of {FORMATS:?}"
                    )));
                }
            },
        })
    }

    /// Parses raw header bytes, detecting the format automatically (matching
    /// [`crate::formats::load`]). Analyze headers are read as SPM2.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if NiftiHeader::sniff(bytes).is_some() {
            NiftiHeader::parse(bytes).map(Self::Nifti)
        } else if MghHeader::sniff(bytes) {
            let footer = bytes.get(crate::header::mgh::LEN..).unwrap_or_default();
            MghHeader::parse(bytes, footer).map(Self::Mgh)
        } else if AnalyzeHeader::sniff(bytes) {
            AnalyzeHeader::parse(bytes, Flavor::Spm2).map(Self::Analyze)
        } else {
            Err(Error::format("unrecognized image header format"))
        }
    }

    /// The header as file bytes. For MGH, the 284 bytes before the voxel data.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        match self {
            Self::Nifti(h) => h.to_bytes(),
            Self::Analyze(h) => Ok(h.to_bytes()),
            Self::Mgh(h) => Ok(h.to_bytes()),
        }
    }

    /// A short name for the format: one of [`FORMATS`].
    pub fn format(&self) -> &'static str {
        match self {
            Self::Nifti(h) => match h.version {
                Version::One => "nifti1",
                Version::Two => "nifti2",
            },
            Self::Analyze(h) => h.flavor.name(),
            Self::Mgh(_) => "mgh",
        }
    }

    /// Byte order of the file the header describes.
    pub fn endian(&self) -> Endian {
        match self {
            Self::Nifti(h) => h.endian,
            Self::Analyze(h) => h.endian,
            Self::Mgh(_) => MghHeader::ENDIAN,
        }
    }

    /// Field names, in file order.
    pub fn fields(&self) -> Vec<&'static str> {
        match self {
            Self::Nifti(_) => NiftiHeader::FIELDS.to_vec(),
            Self::Analyze(h) => h.fields(),
            Self::Mgh(h) => h.fields(),
        }
    }

    /// One field by name.
    pub fn get(&self, name: &str) -> Option<Value> {
        match self {
            Self::Nifti(h) => h.get(name),
            Self::Analyze(h) => h.get(name),
            Self::Mgh(h) => h.get(name),
        }
    }

    /// Sets one field by name.
    pub fn set(&mut self, name: &str, value: &Value) -> Result<()> {
        match self {
            Self::Nifti(h) => h.set(name, value),
            Self::Analyze(h) => h.set(name, value),
            Self::Mgh(h) => h.set(name, value),
        }
    }

    /// Array shape.
    pub fn shape(&self) -> Result<Vec<usize>> {
        match self {
            Self::Nifti(h) => h.shape(),
            Self::Analyze(h) => h.shape(),
            Self::Mgh(h) => h.shape(),
        }
    }

    pub fn set_shape(&mut self, shape: &[usize]) -> Result<()> {
        match self {
            Self::Nifti(h) => h.set_shape(shape),
            Self::Analyze(h) => h.set_shape(shape),
            Self::Mgh(h) => h.set_shape(shape),
        }
    }

    /// Element type of the stored voxels.
    pub fn dtype(&self) -> Result<DType> {
        match self {
            Self::Nifti(h) => h.dtype(),
            Self::Analyze(h) => h.dtype(),
            Self::Mgh(h) => h.dtype(),
        }
    }

    /// Sets the element type; fails if the format has no code for it.
    pub fn set_dtype(&mut self, dtype: DType) -> Result<()> {
        match self {
            Self::Nifti(h) => {
                h.set_dtype(dtype);
                Ok(())
            }
            Self::Analyze(h) => h.set_dtype(dtype),
            Self::Mgh(h) => h.set_dtype(dtype),
        }
    }

    /// Voxel sizes, one per dimension.
    pub fn zooms(&self) -> Vec<f64> {
        match self {
            Self::Nifti(h) => h.zooms(),
            Self::Analyze(h) => h.zooms(),
            Self::Mgh(h) => h.zooms(),
        }
    }

    pub fn set_zooms(&mut self, zooms: &[f64]) -> Result<()> {
        match self {
            Self::Nifti(h) => h.set_zooms(zooms),
            Self::Analyze(h) => h.set_zooms(zooms),
            Self::Mgh(h) => h.set_zooms(zooms),
        }
    }

    /// The scaling to apply to stored values, or `None`.
    pub fn slope_inter(&self) -> Result<Option<(f64, f64)>> {
        match self {
            Self::Nifti(h) => h.slope_inter(),
            Self::Analyze(h) => Ok(h.slope_inter()),
            Self::Mgh(_) => Ok(None),
        }
    }

    /// Sets the scaling; fails if the format has nowhere to keep it.
    pub fn set_slope_inter(&mut self, scaling: Option<(f64, f64)>) -> Result<()> {
        match self {
            Self::Nifti(h) => {
                h.set_slope_inter(scaling);
                Ok(())
            }
            Self::Analyze(h) => h.set_slope_inter(scaling),
            Self::Mgh(_) => match scaling {
                None => Ok(()),
                Some((slope, inter)) if slope == 1.0 && inter == 0.0 => Ok(()),
                Some(_) => Err(Error::unsupported(
                    "MGH cannot store a scaling; use float32, or NIfTI",
                )),
            },
        }
    }

    /// The affine an image with this header has.
    pub fn best_affine(&self) -> Affine {
        match self {
            Self::Nifti(h) => h.best_affine(),
            Self::Analyze(h) => h.best_affine(),
            Self::Mgh(h) => h.affine(),
        }
    }

    /// Stores an affine, as far as the format can hold one. Set the shape first.
    pub fn set_affine(&mut self, affine: &Affine) {
        match self {
            Self::Nifti(h) => h.set_affine(affine),
            Self::Analyze(h) => h.set_affine(affine),
            Self::Mgh(h) => h.set_affine(affine),
        }
    }

    pub fn as_nifti(&self) -> Option<&NiftiHeader> {
        match self {
            Self::Nifti(h) => Some(h),
            _ => None,
        }
    }

    pub fn as_nifti_mut(&mut self) -> Option<&mut NiftiHeader> {
        match self {
            Self::Nifti(h) => Some(h),
            _ => None,
        }
    }

    /// This header in another format (`Header.from_header`): the shape, element type,
    /// voxel sizes, scaling and description carry over, and so does the affine as far
    /// as the format holds one. Fails if the format cannot store the element type or
    /// the scaling. Asking for the format the header has returns it unchanged.
    pub fn convert(&self, format: &str) -> Result<Self> {
        if self.format() == format {
            return Ok(self.clone());
        }
        self.convert_as(format, self.dtype()?, self.slope_inter()?)
    }

    /// [`Header::convert`], for voxels of another element type and scaling than the
    /// header now describes.
    pub(crate) fn convert_as(
        &self,
        format: &str,
        dtype: DType,
        scaling: Option<(f64, f64)>,
    ) -> Result<Self> {
        let mut out = Self::new(format)?;
        match (self, &mut out) {
            // One layout, read differently.
            (Self::Nifti(from), Self::Nifti(to)) => {
                *to = NiftiHeader {
                    version: to.version,
                    ..from.clone()
                };
            }
            (Self::Analyze(from), Self::Analyze(to)) => {
                *to = AnalyzeHeader::parse(&from.to_bytes(), to.flavor)?;
            }
            _ => {
                let shape = self.shape()?;
                out.set_shape(&shape)?;
                let zooms = self.zooms();
                match &out {
                    // Three voxel sizes and a repetition time, if there are any yet.
                    Self::Mgh(_) if zooms.len() >= 3 => {
                        out.set_zooms(&zooms[..zooms.len().min(4)])?;
                    }
                    Self::Mgh(_) => {}
                    _ => out.set_zooms(&zooms)?,
                }
                out.set_affine(&self.best_affine());
                if let Some(Value::Text(text)) = self.get("descrip") {
                    // NIfTI and Analyze both have 80 characters for it.
                    let _ = out.set("descrip", &Value::Text(text));
                }
            }
        }
        out.set_dtype(dtype)?;
        out.set_slope_inter(scaling)?;
        Ok(out)
    }
}

/// The voxels of an image.
#[derive(Debug, Clone)]
pub enum Data {
    /// Still in the file.
    Lazy(ArrayProxy),
    /// In memory, as real (already scaled) values in Fortran order. Shared, so an
    /// image can be handed on without copying its voxels.
    Loaded(Arc<VoxelData>),
}

/// An image.
#[derive(Debug, Clone)]
pub struct Image {
    pub header: Header,
    /// Voxel-to-world transform. Authoritative: on saving it is written to the header
    /// if the header does not already hold it.
    pub affine: Affine,
    shape: Vec<usize>,
    data: Data,
    /// NIfTI header extensions, kept as raw bytes.
    pub extensions: Vec<Extension>,
}

impl Image {
    /// An image from an array in memory, with a fresh NIfTI-1 header, as
    /// `Nifti1Image(data, affine)` makes one. `data` is in Fortran order over `shape`.
    pub fn new(data: VoxelData, shape: &[usize], affine: Affine) -> Result<Self> {
        if data.len() != shape.iter().product::<usize>() {
            return Err(Error::unsupported(format!(
                "{} voxels do not fill shape {shape:?}",
                data.len()
            )));
        }
        let header = NiftiHeader::for_image(shape, data.dtype(), &affine)?;
        Ok(Self {
            header: Header::Nifti(header),
            affine,
            shape: shape.to_vec(),
            data: Data::Loaded(Arc::new(data)),
            extensions: Vec::new(),
        })
    }

    /// [`Image::from_parts`] around voxels that are shared rather than copied.
    pub fn from_shared(
        header: Header,
        affine: Affine,
        data: Arc<VoxelData>,
        shape: &[usize],
        extensions: Vec<Extension>,
    ) -> Result<Self> {
        if data.len() != shape.iter().product::<usize>() {
            return Err(Error::unsupported(format!(
                "{} voxels do not fill shape {shape:?}",
                data.len()
            )));
        }
        Ok(Self {
            header,
            affine,
            shape: shape.to_vec(),
            data: Data::Loaded(data),
            extensions,
        })
    }

    /// The voxels in memory, shared; `None` while they are still in the file.
    pub fn shared(&self) -> Option<Arc<VoxelData>> {
        match &self.data {
            Data::Lazy(_) => None,
            Data::Loaded(data) => Some(Arc::clone(data)),
        }
    }

    /// An image in memory with a header of the caller's choosing. The header's shape
    /// and element type are brought into line with the data when the image is saved.
    pub fn from_parts(
        header: Header,
        affine: Affine,
        data: VoxelData,
        shape: &[usize],
        extensions: Vec<Extension>,
    ) -> Result<Self> {
        let mut image = Self::new(data, shape, affine)?;
        image.header = header;
        image.extensions = extensions;
        Ok(image)
    }

    /// An image whose data is still in its file.
    pub fn lazy(
        header: Header,
        affine: Affine,
        proxy: ArrayProxy,
        extensions: Vec<Extension>,
    ) -> Self {
        Self {
            header,
            affine,
            shape: proxy.shape().to_vec(),
            data: Data::Lazy(proxy),
            extensions,
        }
    }

    /// Reads an image; the data stays in the file until asked for. See
    /// [`crate::formats::load`].
    pub fn load(path: &Path) -> Result<Self> {
        crate::formats::load(path)
    }

    /// Writes the image; the file name chooses the format and compression. See
    /// [`crate::formats::save`].
    pub fn save(&self, path: &Path, options: &WriteOptions) -> Result<()> {
        crate::formats::save(self, path, options)
    }

    /// [`Image::save`] with the voxels stored as `dtype`. See
    /// [`crate::formats::save_as`].
    pub fn save_as(&self, path: &Path, options: &WriteOptions, dtype: DType) -> Result<()> {
        crate::formats::save_as(self, path, options, Some(dtype))
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Element type of the voxels as stored: in the file for a lazy image, in memory
    /// otherwise.
    pub fn dtype(&self) -> DType {
        match &self.data {
            Data::Lazy(proxy) => proxy.dtype(),
            Data::Loaded(data) => data.dtype(),
        }
    }

    pub fn data(&self) -> &Data {
        &self.data
    }

    /// The proxy, if the data is still in its file.
    pub fn proxy(&self) -> Option<&ArrayProxy> {
        match &self.data {
            Data::Lazy(proxy) => Some(proxy),
            Data::Loaded(_) => None,
        }
    }

    /// Whether the data is in memory.
    pub fn in_memory(&self) -> bool {
        matches!(self.data, Data::Loaded(_))
    }

    /// Replaces the data with an array in memory; the shape may change.
    pub fn set_data(&mut self, data: VoxelData, shape: &[usize]) -> Result<()> {
        if data.len() != shape.iter().product::<usize>() {
            return Err(Error::unsupported(format!(
                "{} voxels do not fill shape {shape:?}",
                data.len()
            )));
        }
        self.shape = shape.to_vec();
        self.data = Data::Loaded(Arc::new(data));
        Ok(())
    }

    /// The voxel values: stored values where there is no scaling, else scaled, in
    /// double precision. Reads the file for a lazy image.
    pub fn read(&self) -> Result<VoxelData> {
        match &self.data {
            Data::Lazy(proxy) => proxy.read(),
            Data::Loaded(data) => Ok(VoxelData::clone(data)),
        }
    }

    /// [`Image::read`] without copying voxels that are already in memory.
    fn voxels(&self) -> Result<std::borrow::Cow<'_, VoxelData>> {
        Ok(match &self.data {
            Data::Lazy(proxy) => std::borrow::Cow::Owned(proxy.read()?),
            Data::Loaded(data) => std::borrow::Cow::Borrowed(&**data),
        })
    }

    /// The voxel values as floating point (`get_fdata`): `float64`, or `float32` with
    /// `single`.
    pub fn read_float(&self, single: bool) -> Result<VoxelData> {
        match &self.data {
            Data::Lazy(proxy) => proxy.read_float(single),
            Data::Loaded(data) => {
                if data.dtype().is_colour() {
                    return Err(Error::unsupported(
                        "color voxels cannot be converted to floating point",
                    ));
                }
                let wanted = match (data.dtype().is_complex(), single) {
                    (false, false) => DType::F64,
                    (false, true) => DType::F32,
                    (true, false) => DType::C128,
                    (true, true) => DType::C64,
                };
                Ok(VoxelData::clone(data).cast(wanted))
            }
        }
    }

    /// Reads a lazy image's data into memory, scaled; does nothing if it is there.
    pub fn load_data(&mut self) -> Result<()> {
        if let Data::Lazy(proxy) = &self.data {
            self.data = Data::Loaded(Arc::new(proxy.read()?));
        }
        Ok(())
    }

    /// Letters for the directions the voxel axes point in, such as `RAS`
    /// (`aff2axcodes`).
    pub fn axcodes(&self) -> Result<String> {
        orient::axcodes(&self.affine)
    }

    /// The image with its axes flipped and reordered (`as_reoriented`): the data is
    /// read, moved, and given the affine that keeps every voxel where it was in the
    /// world. The result is in memory.
    pub fn reoriented(&self, ornt: &Ornt) -> Result<Self> {
        let data = self.voxels()?;
        let (data, shape) = orient::apply_orientation(&data, &self.shape, ornt)?;
        let affine = orient::reoriented_affine(&self.affine, ornt, &self.shape);
        let mut header = self.header.clone();
        if *ornt != orient::CANONICAL {
            // Voxel sizes move with their axes.
            header.set_shape(&shape)?;
            header.set_affine(&affine);
        }
        Self::from_parts(header, affine, data, &shape, self.extensions.clone())
    }

    /// The image with voxel axes pointing as `axcodes` says, for example `LPS`.
    pub fn reorient(&self, axcodes: &str) -> Result<Self> {
        let transform = orient::ornt_transform(
            &orient::io_orientation(&self.affine)?,
            &orient::axcodes_to_ornt(axcodes)?,
        )?;
        self.reoriented(&transform)
    }

    /// The image resampled to new voxel sizes, in mm along its first three axes, on
    /// the same axes and with voxel 0 where it was. Volumes of a 4D image are
    /// resampled one by one. With `labels` the values are treated as labels and never
    /// blended. See [`crate::resample::resample_spacing`]. The result is in memory.
    pub fn resample(
        &self,
        spacing: [f64; 3],
        interpolation: Interpolation,
        labels: bool,
    ) -> Result<Self> {
        if self.shape.len() < 3 {
            return Err(Error::unsupported(
                "only images with three or more dimensions can be resampled",
            ));
        }
        let data = self.voxels()?;
        // On the threads `set_threads` allows, like reading and writing.
        let (data, spatial, affine) = crate::pool::install(0, || {
            crate::resample::resample_spacing(
                crate::resample::Image {
                    data: &data,
                    shape: [self.shape[0], self.shape[1], self.shape[2]],
                    affine: &self.affine,
                },
                spacing,
                interpolation,
                labels,
            )
        })??;
        let mut shape = self.shape.clone();
        shape[..3].copy_from_slice(&spatial);
        let mut header = self.header.clone();
        header.set_shape(&shape)?;
        header.set_affine(&affine);
        // The axes are the ones the image had, so what its affines were said to be
        // (scanner, aligned, ...) still holds.
        let codes = self.header.as_nifti().map(|h| (h.sform_code, h.qform_code));
        if let (Some(nifti), Some((sform, qform))) = (header.as_nifti_mut(), codes)
            && (sform, qform) != (0, 0)
        {
            nifti.set_sform(&affine, sform);
            nifti.set_qform(&affine, qform);
        }
        Self::from_parts(header, affine, data, &shape, self.extensions.clone())
    }

    /// The image with voxel axes as close to RAS as flips and reordering get them
    /// (`funcs.as_closest_canonical`). With `enforce_diag`, fails unless the result's
    /// affine is then free of rotation.
    pub fn as_closest_canonical(&self, enforce_diag: bool) -> Result<Self> {
        let image = self.reoriented(&orient::io_orientation(&self.affine)?)?;
        if enforce_diag && !orient::is_diagonal(&image.affine) {
            return Err(Error::unsupported(
                "the affine is not diagonal once the axes are in RAS order",
            ));
        }
        Ok(image)
    }
}
