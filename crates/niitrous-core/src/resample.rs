//! Resampling gantry-tilted volumes onto an orthogonal grid. Ports `resample.py`
//! (`resample_single_nifti`, `resample_nifti_images`), which uses
//! `scipy.ndimage.affine_transform`; spline orders 0, 1 and 3 are the ones to support
//! first.
