//! User settings.
//!
//! Defaults live in `~/.config/niitrous/settings.json`. Precedence, lowest to highest:
//! built-in defaults, the settings file, then per-call overrides.
//!
//! [`Settings`] is an immutable value: overrides produce a new one via
//! [`Settings::with_overrides`]. There is no global state in this crate.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{Error, Result};
use crate::naming;

/// Environment variable that points at a settings file, overriding the default location.
pub const ENV_CONFIG: &str = "NIITROUS_CONFIG";

/// Keys allowed in the settings file that are not settings.
const IGNORED_KEYS: [&str; 1] = ["$schema"];

pub use niitrous_io::compress::Compression;
pub use niitrous_io::orient::Orientation;

/// What `convert` does when one series out of several fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OnError {
    /// Record the failure in the report and continue with the remaining series.
    Skip,
    /// Stop at the first failure.
    Raise,
}

/// Ordered from quietest to most verbose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LogLevel {
    Off,
    Error,
    Warning,
    Info,
    Debug,
}

/// All user-configurable behavior. Field names match the JSON keys and Python keyword
/// arguments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    // --- validation -------------------------------------------------------------------
    /// Master switch: setting this to `false` disables all `validate_*` checks.
    pub strict: bool,
    /// Reject series with fewer than 4 slices (usually localizers).
    pub validate_slicecount: bool,
    /// Require all slices to be parallel.
    pub validate_orientation: bool,
    /// Reject non-orthogonal volumes (e.g., gantry tilt). When disabled, the tilt is
    /// preserved in the affine.
    pub validate_orthogonal: bool,
    /// Require a constant distance between slices.
    pub validate_slice_increment: bool,
    /// Require instance numbers to follow slice position. Off by default, as in dicom2nifti.
    pub validate_instance_number: bool,
    /// Reject enhanced multiframe files written with implicit VR.
    pub validate_multiframe_implicit: bool,
    /// Try to read files that lack a DICOM preamble (pydicom's `force=True`).
    pub read_force: bool,

    // --- geometry ---------------------------------------------------------------------
    pub orientation: Orientation,
    /// Resample gantry-tilted volumes onto an orthogonal grid.
    pub resample: bool,
    /// Value written into voxels that fall outside the original volume when resampling.
    pub resample_padding: f64,
    /// Spline order used when resampling: 0 nearest, 1 linear, 3 cubic.
    pub resample_spline_order: u8,

    // --- output -----------------------------------------------------------------------
    /// Store the voxels in the smallest type that holds every value exactly, such as
    /// int16 for CT that DICOM rescaling turned into float64. `false` keeps the type
    /// dicom2nifti gives.
    pub narrow_dtype: bool,
    /// Write data that DICOM rescaling made fractional (Philips MR, PET) as the stored
    /// integers, with RescaleSlope / RescaleIntercept as `scl_slope` / `scl_inter`, when
    /// every value comes back exactly. `false` writes floats, as dicom2nifti does.
    pub integer_scaling: bool,
    pub compression: Compression,
    /// gzip level, 1 (fastest) to 9 (smallest).
    pub gzip_level: u8,
    /// Write `.nii.gz` files as independent gzip members so niitrous can seek and
    /// decompress them in parallel while remaining standard gzip for other readers.
    /// Set to `false` to write a single member.
    pub gzip_indexed: bool,
    /// Zstandard level, 1 (fastest) to 22 (smallest), for `compression = "zstd"`.
    pub zstd_level: u8,
    /// Filename template, without extension. See [`naming::PLACEHOLDERS`].
    pub output_naming: String,
    /// Write a JSON sidecar with the DICOM headers next to each NIfTI.
    pub sidecar: bool,
    /// Include headers that differ between slices, as one array per element.
    pub sidecar_per_instance: bool,
    /// DICOM keywords or `(GGGG,EEEE)` tags to exclude from the sidecar.
    pub sidecar_exclude: Vec<String>,
    /// Exclude common patient-identifying DICOM elements from the sidecar.
    pub sidecar_deidentify: bool,
    /// Filename template for the sidecar, without extension. `None` uses the NIfTI's stem.
    pub sidecar_naming: Option<String>,
    /// Write a header-only reference DICOM (`.dcm`, without pixel data) next to each
    /// NIfTI to serve as a metadata template when converting back to DICOM.
    pub reference_dicom: bool,
    /// Filename template for the reference DICOM, without extension. `None` uses the
    /// NIfTI's stem.
    pub reference_naming: Option<String>,

    // --- runtime ----------------------------------------------------------------------
    pub on_error: OnError,
    /// Number of worker threads (0 uses one per CPU core).
    pub threads: usize,
    pub log_level: LogLevel,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            strict: true,
            validate_slicecount: true,
            validate_orientation: true,
            validate_orthogonal: true,
            validate_slice_increment: true,
            validate_instance_number: false,
            validate_multiframe_implicit: true,
            read_force: false,
            orientation: Orientation::Ras,
            resample: false,
            resample_padding: 0.0,
            resample_spline_order: 0,
            narrow_dtype: true,
            integer_scaling: true,
            compression: Compression::Gzip,
            gzip_level: 6,
            gzip_indexed: true,
            zstd_level: 3,
            output_naming: naming::DEFAULT_TEMPLATE.to_owned(),
            sidecar: true,
            sidecar_per_instance: true,
            sidecar_exclude: Vec::new(),
            sidecar_deidentify: false,
            sidecar_naming: None,
            reference_dicom: false,
            reference_naming: None,
            on_error: OnError::Skip,
            threads: 0,
            log_level: LogLevel::Warning,
        }
    }
}

/// Effective validation checks after applying `strict`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Checks {
    pub slicecount: bool,
    pub orientation: bool,
    pub orthogonal: bool,
    pub slice_increment: bool,
    pub instance_number: bool,
    pub multiframe_implicit: bool,
}

/// Settings loaded from disk along with file status and any unrecognized keys.
#[derive(Debug, Clone, PartialEq)]
pub struct Loaded {
    pub settings: Settings,
    pub path: PathBuf,
    /// `false` when the file does not exist and the defaults were used.
    pub exists: bool,
    /// Keys in the file that are not settings (typos, or keys from another version).
    pub unknown_keys: Vec<String>,
}

impl Settings {
    /// The JSON keys, in declaration order.
    pub fn field_names() -> Vec<String> {
        Self::default().to_map().keys().cloned().collect()
    }

    pub fn checks(&self) -> Checks {
        let s = self.strict;
        Checks {
            slicecount: s && self.validate_slicecount,
            orientation: s && self.validate_orientation,
            orthogonal: s && self.validate_orthogonal,
            slice_increment: s && self.validate_slice_increment,
            instance_number: s && self.validate_instance_number,
            multiframe_implicit: s && self.validate_multiframe_implicit,
        }
    }

    pub fn to_map(&self) -> Map<String, Value> {
        match serde_json::to_value(self) {
            Ok(Value::Object(map)) => map,
            _ => unreachable!("Settings always serializes to a JSON object"),
        }
    }

    pub fn to_json_pretty(&self) -> String {
        let mut text = serde_json::to_string_pretty(self).expect("Settings is always serializable");
        text.push('\n');
        text
    }

    /// A copy with `overrides` applied. Unknown keys and invalid values are errors that
    /// name the offending key.
    pub fn with_overrides(&self, overrides: &Map<String, Value>) -> Result<Self> {
        let (settings, unknown) = self.apply(overrides)?;
        if let Some(key) = unknown.first() {
            return Err(Error::Config(format!(
                "unknown setting `{key}`. Valid settings: {}",
                Self::field_names().join(", ")
            )));
        }
        Ok(settings)
    }

    /// Parses the text of a settings file on top of the defaults. Unknown keys are
    /// returned, not rejected, so a file written by a newer version still loads.
    pub fn from_json_str(text: &str) -> Result<(Self, Vec<String>)> {
        let value: Value = serde_json::from_str(text)
            .map_err(|e| Error::Config(format!("not valid JSON: {e}")))?;
        let Value::Object(map) = value else {
            return Err(Error::Config("the top level must be a JSON object".into()));
        };
        Self::default().apply(&map)
    }

    /// Loads the user's settings file from [`config_path`], returning defaults if the
    /// file does not exist.
    pub fn load() -> Result<Loaded> {
        Self::load_from(&config_path()?)
    }

    pub fn load_from(path: &Path) -> Result<Loaded> {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Loaded {
                    settings: Self::default(),
                    path: path.to_owned(),
                    exists: false,
                    unknown_keys: Vec::new(),
                });
            }
            Err(e) => {
                return Err(Error::Config(format!(
                    "cannot read {}: {e}",
                    path.display()
                )));
            }
        };
        let (settings, unknown_keys) =
            Self::from_json_str(&text).map_err(|e| with_path(e, path))?;
        Ok(Loaded {
            settings,
            path: path.to_owned(),
            exists: true,
            unknown_keys,
        })
    }

    /// Writes the settings as pretty JSON, creating parent directories.
    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, self.to_json_pretty())?;
        Ok(())
    }

    /// How image files are compressed, for the writers in `niitrous-io`.
    pub fn write_options(&self) -> niitrous_io::WriteOptions {
        niitrous_io::WriteOptions {
            compression: self.compression,
            gzip_level: self.gzip_level,
            gzip_indexed: self.gzip_indexed,
            zstd_level: self.zstd_level,
            threads: self.threads,
        }
    }

    /// Checks the constraints that the types alone do not express.
    pub fn validate(&self) -> Result<()> {
        if !(1..=9).contains(&self.gzip_level) {
            return Err(Error::Config(format!(
                "invalid value for `gzip_level`: {} is not between 1 and 9",
                self.gzip_level
            )));
        }
        if !(1..=22).contains(&self.zstd_level) {
            return Err(Error::Config(format!(
                "invalid value for `zstd_level`: {} is not between 1 and 22",
                self.zstd_level
            )));
        }
        if self.resample_spline_order > 5 {
            return Err(Error::Config(format!(
                "invalid value for `resample_spline_order`: {} is not between 0 and 5",
                self.resample_spline_order
            )));
        }
        if !self.resample_padding.is_finite() {
            return Err(Error::Config(
                "invalid value for `resample_padding`: must be a finite number".into(),
            ));
        }
        naming::validate_template(&self.output_naming)
            .map_err(|e| Error::Config(format!("invalid value for `output_naming`: {e}")))?;
        for (key, template) in [
            ("sidecar_naming", &self.sidecar_naming),
            ("reference_naming", &self.reference_naming),
        ] {
            if let Some(template) = template {
                naming::validate_template(template)
                    .map_err(|e| Error::Config(format!("invalid value for `{key}`: {e}")))?;
            }
        }
        Ok(())
    }

    /// Applies keys one at a time, so an error can name the key that caused it.
    fn apply(&self, overrides: &Map<String, Value>) -> Result<(Self, Vec<String>)> {
        let mut map = self.to_map();
        let mut unknown = Vec::new();
        for (key, value) in overrides {
            if IGNORED_KEYS.contains(&key.as_str()) {
                continue;
            }
            if !map.contains_key(key) {
                unknown.push(key.clone());
                continue;
            }
            map.insert(key.clone(), value.clone());
            if let Err(e) = serde_json::from_value::<Self>(Value::Object(map.clone())) {
                return Err(Error::Config(format!("invalid value for `{key}`: {e}")));
            }
        }
        let settings: Self =
            serde_json::from_value(Value::Object(map)).map_err(|e| Error::Config(e.to_string()))?;
        settings.validate()?;
        Ok((settings, unknown))
    }
}

fn with_path(error: Error, path: &Path) -> Error {
    match error {
        Error::Config(message) => Error::Config(format!("{}: {message}", path.display())),
        other => other,
    }
}

/// Returns the settings file path, checking `$NIITROUS_CONFIG`, then
/// `$XDG_CONFIG_HOME/niitrous/settings.json`, and finally
/// `~/.config/niitrous/settings.json`.
///
/// `~/.config` is used on every platform, macOS included, so the path is the same
/// everywhere and easy to find.
pub fn config_path() -> Result<PathBuf> {
    resolve_config_path(|name| std::env::var_os(name), std::env::home_dir())
}

fn resolve_config_path(
    env: impl Fn(&str) -> Option<OsString>,
    home: Option<PathBuf>,
) -> Result<PathBuf> {
    let non_empty = |name: &str| env(name).filter(|v| !v.is_empty());
    if let Some(explicit) = non_empty(ENV_CONFIG) {
        return Ok(PathBuf::from(explicit));
    }
    let config_dir = match non_empty("XDG_CONFIG_HOME") {
        Some(xdg) => PathBuf::from(xdg),
        None => home
            .ok_or_else(|| {
                Error::Config(format!(
                    "cannot determine the home directory. Set {ENV_CONFIG} to specify the settings file path."
                ))
            })?
            .join(".config"),
    };
    Ok(config_dir.join("niitrous").join("settings.json"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn obj(value: Value) -> Map<String, Value> {
        value.as_object().expect("object").clone()
    }

    #[test]
    fn defaults_match_dicom2nifti() {
        let s = Settings::default();
        assert!(s.validate_slicecount && s.validate_orientation && s.validate_orthogonal);
        assert!(s.validate_slice_increment && s.validate_multiframe_implicit);
        assert!(!s.validate_instance_number && !s.read_force && !s.resample);
        assert_eq!(s.orientation, Orientation::Ras);
        assert_eq!(s.resample_spline_order, 0);
        s.validate().unwrap();
    }

    #[test]
    fn json_round_trip() {
        let s = Settings::default();
        let (back, unknown) = Settings::from_json_str(&s.to_json_pretty()).unwrap();
        assert_eq!(back, s);
        assert!(unknown.is_empty());
    }

    #[test]
    fn partial_file_keeps_other_defaults() {
        let (s, _) = Settings::from_json_str(r#"{"orientation": "RAS", "gzip_level": 1}"#).unwrap();
        assert_eq!(s.orientation, Orientation::Ras);
        assert_eq!(s.gzip_level, 1);
        assert_eq!(s.threads, 0);
    }

    #[test]
    fn unknown_file_keys_are_reported_not_fatal() {
        let (s, unknown) =
            Settings::from_json_str(r#"{"$schema": "x", "sidcar": false, "threads": 2}"#).unwrap();
        assert_eq!(unknown, ["sidcar"]);
        assert_eq!(s.threads, 2);
        assert!(s.sidecar);
    }

    #[test]
    fn unknown_override_is_an_error_listing_valid_keys() {
        let err = Settings::default()
            .with_overrides(&obj(json!({"reorient": true})))
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("unknown setting `reorient`"), "{msg}");
        assert!(msg.contains("orientation"), "{msg}");
    }

    #[test]
    fn bad_values_name_the_key() {
        for (bad, key) in [
            (json!({"orientation": "LPS"}), "orientation"),
            (json!({"threads": 4, "gzip_level": "high"}), "gzip_level"),
            (json!({"gzip_level": 0}), "gzip_level"),
            (json!({"resample_spline_order": 6}), "resample_spline_order"),
            (json!({"output_naming": "{nope}"}), "output_naming"),
            (json!({"sidecar_exclude": "PatientName"}), "sidecar_exclude"),
        ] {
            let msg = Settings::default()
                .with_overrides(&obj(bad))
                .unwrap_err()
                .to_string();
            assert!(msg.contains(&format!("`{key}`")), "{msg}");
        }
    }

    #[test]
    fn overrides_do_not_mutate_the_original() {
        let base = Settings::default();
        let changed = base.with_overrides(&obj(json!({"strict": false}))).unwrap();
        assert!(base.strict);
        assert!(!changed.strict);
    }

    #[test]
    fn strict_false_disables_every_check() {
        let s = Settings {
            strict: false,
            validate_instance_number: true,
            ..Settings::default()
        };
        let c = s.checks();
        assert!(!(c.slicecount || c.orientation || c.orthogonal));
        assert!(!(c.slice_increment || c.instance_number || c.multiframe_implicit));

        let c = Settings::default().checks();
        assert!(c.slicecount && c.orthogonal && !c.instance_number);
    }

    #[test]
    fn not_json_and_not_object_are_errors() {
        assert!(Settings::from_json_str("{").is_err());
        assert!(Settings::from_json_str("[]").is_err());
    }

    #[test]
    fn path_resolution_order() {
        let home = Some(PathBuf::from("/home/u"));
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |name: &str| {
                pairs
                    .iter()
                    .find(|(k, _)| *k == name)
                    .map(|(_, v)| OsString::from(v))
            }
        };

        let p = resolve_config_path(env(&[]), home.clone()).unwrap();
        assert_eq!(p, PathBuf::from("/home/u/.config/niitrous/settings.json"));

        let p = resolve_config_path(env(&[("XDG_CONFIG_HOME", "/xdg")]), home.clone()).unwrap();
        assert_eq!(p, PathBuf::from("/xdg/niitrous/settings.json"));

        let both: &[(&str, &str)] = &[("XDG_CONFIG_HOME", "/xdg"), (ENV_CONFIG, "/tmp/s.json")];
        let p = resolve_config_path(env(both), home.clone()).unwrap();
        assert_eq!(p, PathBuf::from("/tmp/s.json"));

        // Empty variables count as unset.
        let p =
            resolve_config_path(env(&[(ENV_CONFIG, ""), ("XDG_CONFIG_HOME", "")]), home).unwrap();
        assert_eq!(p, PathBuf::from("/home/u/.config/niitrous/settings.json"));

        assert!(resolve_config_path(env(&[]), None).is_err());
    }
}
