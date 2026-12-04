//! Settings files on disk.

use niitrous_core::Settings;
use niitrous_core::config::{Compression, Orientation};

#[test]
fn missing_file_is_defaults() {
    let dir = tempfile::tempdir().unwrap();
    let loaded = Settings::load_from(&dir.path().join("settings.json")).unwrap();
    assert!(!loaded.exists);
    assert_eq!(loaded.settings, Settings::default());
}

#[test]
fn save_creates_directories_and_round_trips() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("niitrous").join("settings.json");
    let settings = Settings {
        orientation: Orientation::Native,
        compression: Compression::None,
        sidecar_exclude: vec!["PatientName".into()],
        ..Settings::default()
    };
    settings.save_to(&path).unwrap();

    let loaded = Settings::load_from(&path).unwrap();
    assert!(loaded.exists);
    assert!(loaded.unknown_keys.is_empty());
    assert_eq!(loaded.settings, settings);
}

#[test]
fn errors_name_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    std::fs::write(&path, r#"{"gzip_level": 12}"#).unwrap();
    let message = Settings::load_from(&path).unwrap_err().to_string();
    assert!(message.contains(path.to_str().unwrap()), "{message}");
    assert!(message.contains("`gzip_level`"), "{message}");
}

#[test]
fn hand_edited_partial_file_with_unknown_key() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    std::fs::write(
        &path,
        "{\n  \"orientation\": \"RAS\",\n  \"future_option\": 1\n}\n",
    )
    .unwrap();
    let loaded = Settings::load_from(&path).unwrap();
    assert_eq!(loaded.settings.orientation, Orientation::Ras);
    assert_eq!(loaded.unknown_keys, ["future_option"]);
}
