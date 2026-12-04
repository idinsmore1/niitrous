//! Operations on whole images.
//!
//! Ports `funcs.py`: `squeeze_image`, `concat_images` and `four_to_three`.
//! `as_closest_canonical` is [`Image::as_closest_canonical`].

use crate::affine::close;
use crate::dtype::VoxelData;
use crate::error::{Error, Result};
use crate::image::Image;

fn rebuilt(like: &Image, data: VoxelData, shape: &[usize]) -> Result<Image> {
    Image::from_parts(
        like.header.clone(),
        like.affine,
        data,
        shape,
        like.extensions.clone(),
    )
}

/// The image without its trailing axes of length one, down to three axes
/// (`squeeze_image`): shape (10, 20, 30, 1, 1) becomes (10, 20, 30), and
/// (1, 1, 5, 1, 2, 1) becomes (1, 1, 5, 1, 2).
pub fn squeeze(image: &Image) -> Result<Image> {
    let mut shape = image.shape().to_vec();
    while shape.len() > 3 && shape.last() == Some(&1) {
        shape.pop();
    }
    if shape.len() == image.shape().len() {
        return Ok(image.clone());
    }
    rebuilt(image, image.read()?, &shape)
}

/// One image from several (`concat_images`). With `axis` `None` the images are stacked
/// along a new last axis, and must have the same shape; otherwise they are joined along
/// that axis, and must agree on the others. The header and affine are the first
/// image's; with `check_affines` the others must have the same affine.
pub fn concat(images: &[&Image], axis: Option<usize>, check_affines: bool) -> Result<Image> {
    let first = *images
        .first()
        .ok_or_else(|| Error::unsupported("no images to concatenate"))?;
    let ndim = first.ndim();
    if axis.is_some_and(|axis| axis >= ndim) {
        return Err(Error::unsupported(format!(
            "axis {} is out of range for images of {ndim} dimensions",
            axis.unwrap_or_default()
        )));
    }
    let mut dtype = first.dtype();
    for (index, image) in images.iter().enumerate() {
        let same_shape = image.ndim() == ndim
            && (0..ndim).all(|a| Some(a) == axis || image.shape()[a] == first.shape()[a]);
        if !same_shape {
            return Err(Error::unsupported(format!(
                "image {index} has shape {:?}, which is incompatible with {:?}",
                image.shape(),
                first.shape()
            )));
        }
        if check_affines && !close(&image.affine, &first.affine, 1e-8) {
            return Err(Error::unsupported(format!(
                "image {index} has a different affine from image 0"
            )));
        }
        dtype = dtype.promote(image.dtype());
    }
    // A scaled image reads as float64, whatever it is stored as.
    let parts: Vec<VoxelData> = images
        .iter()
        .map(|image| image.read())
        .collect::<Result<_>>()?;
    let dtype = parts.iter().fold(dtype, |d, part| d.promote(part.dtype()));
    let parts: Vec<VoxelData> = parts.into_iter().map(|part| part.cast(dtype)).collect();

    let mut shape = first.shape().to_vec();
    let size = dtype.size();
    // Bytes of each image that go together before the next image's turn.
    let (blocks, outer): (Vec<usize>, usize) = match axis {
        None => {
            shape.push(images.len());
            (parts.iter().map(|p| p.len() * size).collect(), 1)
        }
        Some(axis) => {
            shape[axis] = images.iter().map(|image| image.shape()[axis]).sum();
            let below: usize = first.shape()[..axis].iter().product();
            let above: usize = first.shape()[axis + 1..].iter().product();
            let blocks = images
                .iter()
                .map(|image| below * image.shape()[axis] * size)
                .collect();
            (blocks, above)
        }
    };
    let mut out = VoxelData::zeros(dtype, shape.iter().product());
    let mut at = 0;
    {
        let bytes = out.as_bytes_mut();
        for step in 0..outer {
            for (part, &block) in parts.iter().zip(&blocks) {
                bytes[at..at + block]
                    .copy_from_slice(&part.as_bytes()[step * block..(step + 1) * block]);
                at += block;
            }
        }
    }
    rebuilt(first, out, &shape)
}

/// The volumes of a four-dimensional image, as three-dimensional images
/// (`four_to_three`).
pub fn four_to_three(image: &Image) -> Result<Vec<Image>> {
    let shape = image.shape();
    if shape.len() != 4 {
        return Err(Error::unsupported(format!(
            "an image of shape {shape:?} is not four-dimensional"
        )));
    }
    let data = image.read()?;
    let volume = shape[..3].iter().product::<usize>() * data.dtype().size();
    (0..shape[3])
        .map(|index| {
            let bytes = &data.as_bytes()[index * volume..(index + 1) * volume];
            let part = VoxelData::from_bytes(data.dtype(), bytes)
                .expect("a volume is a whole number of elements");
            rebuilt(image, part, &shape[..3])
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::affine::IDENTITY;
    use crate::dtype::DType;

    fn image(values: Vec<i16>, shape: &[usize]) -> Image {
        Image::new(VoxelData::I16(values), shape, IDENTITY).unwrap()
    }

    #[test]
    fn squeezing() {
        let squeezed = squeeze(&image((0..6).collect(), &[1, 2, 3, 1, 1])).unwrap();
        assert_eq!(squeezed.shape(), [1, 2, 3]);
        assert_eq!(squeezed.read().unwrap(), VoxelData::I16((0..6).collect()));
        assert_eq!(
            squeeze(&image(vec![0; 2], &[2, 1, 1])).unwrap().shape(),
            [2, 1, 1]
        );
        let inner = squeeze(&image(vec![0; 10], &[1, 1, 5, 1, 2, 1])).unwrap();
        assert_eq!(inner.shape(), [1, 1, 5, 1, 2]);
    }

    #[test]
    fn stacking_and_splitting() {
        let a = image((0..6).collect(), &[1, 2, 3]);
        let b = image((10..16).collect(), &[1, 2, 3]);
        let stacked = concat(&[&a, &b], None, true).unwrap();
        assert_eq!(stacked.shape(), [1, 2, 3, 2]);
        let volumes = four_to_three(&stacked).unwrap();
        assert_eq!(volumes.len(), 2);
        assert_eq!(volumes[1].read().unwrap(), b.read().unwrap());
        assert_eq!(volumes[0].shape(), [1, 2, 3]);
        assert!(four_to_three(&a).is_err());

        // Along the middle axis: rows of `a`, then rows of `b`, within each slice.
        let joined = concat(&[&a, &b], Some(1), true).unwrap();
        assert_eq!(joined.shape(), [1, 4, 3]);
        assert_eq!(
            joined.read().unwrap(),
            VoxelData::I16(vec![0, 1, 10, 11, 2, 3, 12, 13, 4, 5, 14, 15])
        );
        let longer = image((0..9).collect(), &[1, 3, 3]);
        assert_eq!(
            concat(&[&a, &longer], Some(1), true).unwrap().shape(),
            [1, 5, 3]
        );
        assert!(concat(&[&a, &longer], None, true).is_err());
        assert!(concat(&[&a, &b], Some(3), true).is_err());
        assert!(concat(&[], None, true).is_err());
    }

    #[test]
    fn types_and_affines() {
        let a = image((0..6).collect(), &[1, 2, 3]);
        let mut b = Image::new(VoxelData::F32(vec![0.5; 6]), &[1, 2, 3], IDENTITY).unwrap();
        assert_eq!(concat(&[&a, &b], None, true).unwrap().dtype(), DType::F32);
        b.affine[0][3] = 4.0;
        assert!(concat(&[&a, &b], None, true).is_err());
        assert!(concat(&[&a, &b], None, false).is_ok());
    }
}
