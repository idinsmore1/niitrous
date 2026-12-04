//! An image: a header, an affine and an array, in memory or still in its file.
//!
//! The counterpart of nibabel's `SpatialImage` and `DataobjImage`, without the class
//! tree: one struct, with the format in the [`Header`] it carries.

use std::path::Path;

use crate::affine::Affine;
use crate::compress::WriteOptions;
use crate::dtype::{DType, VoxelData};
use crate::error::{Error, Result};
use crate::extension::Extension;
use crate::header::NiftiHeader;
use crate::proxy::ArrayProxy;

/// The header of an image, by format.
#[derive(Debug, Clone, PartialEq)]
pub enum Header {
    Nifti(NiftiHeader),
}

impl Header {
    /// A short name for the format: `nifti1`, `nifti2`.
    pub fn format(&self) -> &'static str {
        match self {
            Self::Nifti(h) => match h.version {
                crate::header::nifti::Version::One => "nifti1",
                crate::header::nifti::Version::Two => "nifti2",
            },
        }
    }

    /// Voxel sizes, one per dimension.
    pub fn zooms(&self) -> Vec<f64> {
        match self {
            Self::Nifti(h) => h.zooms(),
        }
    }
}

/// The voxels of an image.
#[derive(Debug, Clone)]
pub enum Data {
    /// Still in the file.
    Lazy(ArrayProxy),
    /// In memory, as real (already scaled) values in Fortran order.
    Loaded(VoxelData),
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
            data: Data::Loaded(data),
            extensions: Vec::new(),
        })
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
        self.data = Data::Loaded(data);
        Ok(())
    }

    /// The voxel values: stored values where there is no scaling, else scaled, in
    /// double precision. Reads the file for a lazy image.
    pub fn read(&self) -> Result<VoxelData> {
        match &self.data {
            Data::Lazy(proxy) => proxy.read(),
            Data::Loaded(data) => Ok(data.clone()),
        }
    }

    /// The voxel values as floating point (`get_fdata`): `float64`, or `float32` with
    /// `single`.
    pub fn read_float(&self, single: bool) -> Result<VoxelData> {
        match &self.data {
            Data::Lazy(proxy) => proxy.read_float(single),
            Data::Loaded(data) => {
                if data.dtype().is_colour() {
                    return Err(Error::unsupported(
                        "colour voxels cannot be converted to floating point",
                    ));
                }
                let wanted = match (data.dtype().is_complex(), single) {
                    (false, false) => DType::F64,
                    (false, true) => DType::F32,
                    (true, false) => DType::C128,
                    (true, true) => DType::C64,
                };
                Ok(data.clone().cast(wanted))
            }
        }
    }

    /// Reads a lazy image's data into memory, scaled; does nothing if it is there.
    pub fn load_data(&mut self) -> Result<()> {
        if let Data::Lazy(proxy) = &self.data {
            self.data = Data::Loaded(proxy.read()?);
        }
        Ok(())
    }
}
