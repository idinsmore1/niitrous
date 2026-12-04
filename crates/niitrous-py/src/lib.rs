//! `niitrous._core`: the Python extension module.
//!
//! The DICOM side is kept thin: the Python package (`python/niitrous`) owns that API,
//! its result classes and the exception classes, and this module moves data across the
//! boundary and releases the GIL around the Rust work.

mod array;
mod dicom;
mod errors;
mod image;
mod io;
mod orient;
mod settings;
mod util;

use niitrous_core::naming;
use pyo3::prelude::*;

/// Runs the `niitrous` command line; returns the exit status.
#[pyfunction]
fn cli_main(py: Python<'_>, argv: Vec<String>) -> u8 {
    py.detach(|| niitrous_cli::run_status(argv))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", niitrous_core::VERSION)?;
    m.add("HAS_CODECS", niitrous_core::HAS_CODECS)?;
    m.add("HAS_ZSTD", niitrous_io::compress::HAS_ZSTD)?;
    m.add("HAS_LIBDEFLATE", niitrous_io::compress::HAS_LIBDEFLATE)?;
    m.add("DEFAULT_NAMING", naming::DEFAULT_TEMPLATE)?;
    m.add("NAMING_PLACEHOLDERS", naming::PLACEHOLDERS.to_vec())?;
    m.add(
        "IDENTIFYING_KEYWORDS",
        niitrous_core::sidecar::IDENTIFYING_KEYWORDS.to_vec(),
    )?;
    m.add_class::<settings::PySettings>()?;
    m.add_function(wrap_pyfunction!(settings::_settings_from_json, m)?)?;
    m.add_function(wrap_pyfunction!(settings::config_path, m)?)?;
    m.add_function(wrap_pyfunction!(settings::load_settings, m)?)?;
    m.add_function(wrap_pyfunction!(settings::save_settings, m)?)?;
    m.add_function(wrap_pyfunction!(dicom::normalize_name, m)?)?;
    m.add_function(wrap_pyfunction!(dicom::scan, m)?)?;
    m.add_function(wrap_pyfunction!(dicom::read, m)?)?;
    m.add_function(wrap_pyfunction!(dicom::convert, m)?)?;
    m.add_function(wrap_pyfunction!(io::write_nifti, m)?)?;
    m.add_function(wrap_pyfunction!(io::write_diffusion, m)?)?;
    m.add_function(wrap_pyfunction!(cli_main, m)?)?;
    m.add_class::<image::PyImage>()?;
    m.add_class::<image::PyHeader>()?;
    m.add_class::<image::PyArrayProxy>()?;
    m.add_function(wrap_pyfunction!(image::load, m)?)?;
    m.add_function(wrap_pyfunction!(image::set_threads, m)?)?;
    m.add_function(wrap_pyfunction!(image::get_threads, m)?)?;
    m.add_function(wrap_pyfunction!(orient::io_orientation, m)?)?;
    m.add_function(wrap_pyfunction!(orient::ornt_transform, m)?)?;
    m.add_function(wrap_pyfunction!(orient::ornt2axcodes, m)?)?;
    m.add_function(wrap_pyfunction!(orient::axcodes2ornt, m)?)?;
    m.add_function(wrap_pyfunction!(orient::inv_ornt_aff, m)?)?;
    m.add_function(wrap_pyfunction!(orient::apply_orientation, m)?)?;
    m.add_function(wrap_pyfunction!(orient::squeeze, m)?)?;
    m.add_function(wrap_pyfunction!(orient::concat, m)?)?;
    m.add_function(wrap_pyfunction!(orient::four_to_three, m)?)?;
    Ok(())
}
