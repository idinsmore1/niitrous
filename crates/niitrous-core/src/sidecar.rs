//! The JSON sidecar written next to each NIfTI.
//!
//! ```json
//! {
//!   "niitrous": { "version": "0.1.0", "vendor": "siemens", "orientation": "RAS", ... },
//!   "series_description_normalized": "body_ax_1.0",
//!   "dicom": { "SeriesDescription": "Body Ax 1.0", "(0019,100C)": 1000, ... },
//!   "dicom_per_instance": { "InstanceNumber": [1, 2, 3], ... }
//! }
//! ```
//!
//! `dicom` contains every header element shared across all instances in the series, and
//! `dicom_per_instance` contains varying elements as arrays in output slice order.
//! Together they include every header element except pixel data.
//!
//! Values: numbers for numeric VRs (including DS and IS), strings otherwise, arrays for
//! multi-valued elements, nested arrays of objects for sequences, `null` for empty
//! elements. Binary elements become `{"vr", "length", "hex"}`, without `hex` above
//! [`BULK_THRESHOLD_BYTES`].

use dicom_core::dictionary::{DataDictionary, DataDictionaryEntry};
use dicom_core::value::{PrimitiveValue, Value as DicomValue};
use dicom_core::{Tag, VR};
use dicom_dictionary_std::StandardDataDictionary;
use dicom_object::mem::InMemElement;
use dicom_object::{DefaultDicomObject, InMemDicomObject};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::config::{Orientation, Settings};
use crate::vendor::Vendor;

/// Binary elements (OB, OW, UN, ...) longer than this many bytes are summarized as
/// `{"vr": "OB", "length": N}`.
pub const BULK_THRESHOLD_BYTES: usize = 1024;

/// PixelData, FloatPixelData, and DoubleFloatPixelData are always omitted from the sidecar.
pub(crate) const PIXEL_DATA_TAGS: [Tag; 3] = [
    Tag(0x7FE0, 0x0010),
    Tag(0x7FE0, 0x0008),
    Tag(0x7FE0, 0x0009),
];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sidecar {
    pub niitrous: Provenance,
    pub series_description_normalized: String,
    pub dicom: Map<String, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dicom_per_instance: Option<Map<String, Value>>,
}

/// How the NIfTI was produced.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Provenance {
    pub version: String,
    pub vendor: Vendor,
    pub orientation: Orientation,
    pub shape: Vec<usize>,
    /// Voxel data type: a NumPy dtype name, or `rgba` for color.
    pub dtype: String,
    pub n_files: usize,
    pub source: String,
}

/// Patient-identifying elements dropped by `sidecar_deidentify`.
///
/// This is a convenience list of the usual direct identifiers. It does not implement the
/// full DICOM PS3.15 de-identification profile: dates, UIDs, free-text fields, and
/// private elements are retained and may still identify a patient.
pub const IDENTIFYING_KEYWORDS: [&str; 30] = [
    "PatientName",
    "PatientID",
    "IssuerOfPatientID",
    "OtherPatientIDs",
    "OtherPatientIDsSequence",
    "OtherPatientNames",
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientBirthName",
    "PatientMotherBirthName",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "PatientComments",
    "AdditionalPatientHistory",
    "EthnicGroup",
    "Occupation",
    "MedicalRecordLocator",
    "AccessionNumber",
    "StudyID",
    "ReferringPhysicianName",
    "PerformingPhysicianName",
    "PhysiciansOfRecord",
    "NameOfPhysiciansReadingStudy",
    "RequestingPhysician",
    "OperatorsName",
    "InstitutionName",
    "InstitutionAddress",
    "InstitutionalDepartmentName",
    "StationName",
    "DeviceSerialNumber",
];

/// The sidecar key for an element: its DICOM keyword, or `(GGGG,EEEE)` for private and
/// unknown tags.
pub fn key_for(tag: Tag) -> String {
    let private = tag.group() % 2 == 1;
    match StandardDataDictionary.by_tag(tag) {
        Some(entry) if !private => entry.alias().to_owned(),
        _ => tag_key(tag),
    }
}

/// Formats a tag as `(GGGG,EEEE)` using uppercase hex digits.
pub fn tag_key(tag: Tag) -> String {
    format!("({:04X},{:04X})", tag.group(), tag.element())
}

/// Returns whether an element is excluded from the sidecar under the given settings.
/// Entries of `sidecar_exclude` match the keyword or the `(GGGG,EEEE)` form, ignoring
/// case and spaces.
pub fn is_excluded(tag: Tag, settings: &Settings) -> bool {
    let key = key_for(tag);
    if settings.sidecar_deidentify && IDENTIFYING_KEYWORDS.contains(&key.as_str()) {
        return true;
    }
    let tag_form = tag_key(tag);
    settings.sidecar_exclude.iter().any(|entry| {
        let entry: String = entry.chars().filter(|c| !c.is_whitespace()).collect();
        entry.eq_ignore_ascii_case(&key) || entry.eq_ignore_ascii_case(&tag_form)
    })
}

/// Splits per-instance headers into the elements shared by every instance and those that
/// vary. A varying element becomes an array with one entry per instance (`null` where
/// the instance lacks it). Keys preserve their order of first appearance.
pub fn split_constant_and_varying(
    instances: &[Map<String, Value>],
) -> (Map<String, Value>, Map<String, Value>) {
    let mut constant = Map::new();
    let mut varying = Map::new();
    let Some(first) = instances.first() else {
        return (constant, varying);
    };

    let mut keys: Vec<&String> = first.keys().collect();
    for instance in &instances[1..] {
        keys.extend(instance.keys().filter(|k| !first.contains_key(*k)));
    }
    let mut seen = std::collections::HashSet::new();
    keys.retain(|k| seen.insert(*k));

    for key in keys {
        let reference = first.get(key);
        if reference.is_some() && instances.iter().all(|i| i.get(key) == reference) {
            constant.insert(key.clone(), reference.cloned().unwrap_or(Value::Null));
        } else {
            let values = instances
                .iter()
                .map(|i| i.get(key).cloned().unwrap_or(Value::Null));
            varying.insert(key.clone(), Value::Array(values.collect()));
        }
    }
    (constant, varying)
}

fn one_or_many(mut values: Vec<Value>) -> Value {
    match values.len() {
        0 => Value::Null,
        1 => values.remove(0),
        _ => Value::Array(values),
    }
}

fn clean(text: &str) -> &str {
    text.trim_matches(|c: char| c == '\0' || c.is_whitespace())
}

fn strings(element: &InMemElement) -> Value {
    match element.to_multi_str() {
        Ok(values) => one_or_many(values.iter().map(|s| Value::from(clean(s))).collect()),
        Err(_) => Value::Null,
    }
}

/// Encodes a binary element: as a string if it is printable ASCII with `VR::UN`, or as
/// a `{"vr", "length"}` object (including `"hex"` up to [`BULK_THRESHOLD_BYTES`]).
fn binary(element: &InMemElement) -> Value {
    let Ok(bytes) = element.to_bytes() else {
        return Value::Null;
    };
    let text = bytes.strip_suffix(&[0]).unwrap_or(&bytes);
    let printable = !text.is_empty() && text.iter().all(|b| (0x20..0x7f).contains(b));
    if element.vr() == VR::UN && printable {
        return Value::from(clean(&String::from_utf8_lossy(text)));
    }
    let mut summary = Map::new();
    summary.insert("vr".into(), Value::from(element.vr().to_string()));
    summary.insert("length".into(), Value::from(bytes.len()));
    if bytes.len() <= BULK_THRESHOLD_BYTES {
        let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        summary.insert("hex".into(), Value::from(hex));
    }
    Value::Object(summary)
}

/// One element as JSON, or `None` for encapsulated pixel data.
fn element_json(element: &InMemElement, settings: &Settings) -> Option<Value> {
    let primitive = match element.value() {
        DicomValue::Sequence(sequence) => {
            let items = sequence
                .items()
                .iter()
                .map(|item| Value::Object(object_json(item, settings)));
            return Some(Value::Array(items.collect()));
        }
        DicomValue::PixelSequence(_) => return None,
        DicomValue::Primitive(primitive) => primitive,
    };
    if matches!(primitive, PrimitiveValue::Empty) {
        return Some(Value::Null);
    }
    let integers = || match element.to_multi_int::<i64>() {
        Ok(values) => one_or_many(values.into_iter().map(Value::from).collect()),
        Err(_) => strings(element),
    };
    let floats = || match element.to_multi_float64() {
        Ok(values) => one_or_many(values.into_iter().map(Value::from).collect()),
        Err(_) => strings(element),
    };
    Some(match element.vr() {
        VR::OB | VR::OW | VR::OD | VR::OF | VR::OL | VR::OV | VR::UN => binary(element),
        VR::IS | VR::US | VR::SS | VR::UL | VR::SL | VR::UV | VR::SV => integers(),
        VR::DS | VR::FL | VR::FD => floats(),
        VR::AT => match primitive {
            PrimitiveValue::Tags(tags) => {
                one_or_many(tags.iter().map(|t| Value::from(tag_key(*t))).collect())
            }
            _ => strings(element),
        },
        _ => strings(element),
    })
}

/// Every element of a dataset as JSON, minus pixel data and excluded elements.
fn object_json(obj: &InMemDicomObject, settings: &Settings) -> Map<String, Value> {
    let mut map = Map::new();
    for element in obj.iter() {
        let tag = element.header().tag;
        if PIXEL_DATA_TAGS.contains(&tag) || is_excluded(tag, settings) {
            continue;
        }
        if let Some(value) = element_json(element, settings) {
            map.insert(key_for(tag), value);
        }
    }
    map
}

/// The headers of one file: the file meta information first, then the dataset.
pub fn instance_json(obj: &DefaultDicomObject, settings: &Settings) -> Map<String, Value> {
    let meta = obj.meta();
    let mut map = Map::new();
    let mut put = |key: &str, value: &str| {
        map.insert(key.to_owned(), Value::from(clean(value)));
    };
    put("MediaStorageSOPClassUID", &meta.media_storage_sop_class_uid);
    put(
        "MediaStorageSOPInstanceUID",
        &meta.media_storage_sop_instance_uid,
    );
    put("TransferSyntaxUID", &meta.transfer_syntax);
    put("ImplementationClassUID", &meta.implementation_class_uid);
    if let Some(version) = &meta.implementation_version_name {
        put("ImplementationVersionName", version);
    }
    map.extend(object_json(obj, settings));
    map
}

/// Builds the sidecar for a converted series from its files, given in slice order.
///
/// An enhanced multiframe series is a single file, so all of its headers land in
/// `dicom`, with the per-frame functional groups as a nested array.
pub fn build(
    provenance: Provenance,
    series_description_normalized: String,
    objects: &[&DefaultDicomObject],
    settings: &Settings,
) -> Sidecar {
    let instances: Vec<Map<String, Value>> = objects
        .par_iter()
        .map(|obj| instance_json(obj, settings))
        .collect();
    let (dicom, varying) = split_constant_and_varying(&instances);
    Sidecar {
        niitrous: provenance,
        series_description_normalized,
        dicom,
        dicom_per_instance: settings.sidecar_per_instance.then_some(varying),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn obj(value: Value) -> Map<String, Value> {
        value.as_object().expect("object").clone()
    }

    #[test]
    fn keys() {
        assert_eq!(key_for(Tag(0x0008, 0x103E)), "SeriesDescription");
        assert_eq!(key_for(Tag(0x0010, 0x0010)), "PatientName");
        assert_eq!(key_for(Tag(0x0019, 0x100C)), "(0019,100C)");
        assert_eq!(key_for(Tag(0x0029, 0x1010)), "(0029,1010)");
    }

    #[test]
    fn identifying_keywords_exist_in_the_dictionary() {
        for keyword in IDENTIFYING_KEYWORDS {
            assert!(
                StandardDataDictionary.by_name(keyword).is_some(),
                "{keyword}"
            );
        }
    }

    #[test]
    fn exclusion() {
        let name = Tag(0x0010, 0x0010);
        let description = Tag(0x0008, 0x103E);
        let private = Tag(0x0019, 0x100C);

        let default = Settings::default();
        assert!(!is_excluded(name, &default));

        let deidentify = Settings {
            sidecar_deidentify: true,
            ..Settings::default()
        };
        assert!(is_excluded(name, &deidentify));
        assert!(!is_excluded(description, &deidentify));

        let custom = Settings {
            sidecar_exclude: vec!["seriesdescription".into(), "(0019, 100c)".into()],
            ..Settings::default()
        };
        assert!(is_excluded(description, &custom));
        assert!(is_excluded(private, &custom));
        assert!(!is_excluded(name, &custom));
    }

    #[test]
    fn split() {
        let instances = [
            obj(json!({"Modality": "MR", "InstanceNumber": 1, "Pos": [0, 0, 0], "OnlyFirst": 1})),
            obj(json!({"Modality": "MR", "InstanceNumber": 2, "Pos": [0, 0, 1], "OnlyLast": "x"})),
        ];
        let (constant, varying) = split_constant_and_varying(&instances);
        assert_eq!(Value::Object(constant), json!({"Modality": "MR"}));
        assert_eq!(
            Value::Object(varying),
            json!({
                "InstanceNumber": [1, 2],
                "Pos": [[0, 0, 0], [0, 0, 1]],
                "OnlyFirst": [1, null],
                "OnlyLast": [null, "x"],
            })
        );
    }

    #[test]
    fn split_single_and_empty() {
        let (constant, varying) = split_constant_and_varying(&[obj(json!({"A": 1}))]);
        assert_eq!(constant.len(), 1);
        assert!(varying.is_empty());
        let (constant, varying) = split_constant_and_varying(&[]);
        assert!(constant.is_empty() && varying.is_empty());
    }

    #[test]
    fn per_instance_section_is_optional_in_json() {
        let sidecar = Sidecar {
            niitrous: Provenance {
                version: "0.1.0".into(),
                vendor: Vendor::Generic,
                orientation: Orientation::Las,
                shape: vec![2, 2, 2],
                dtype: "int16".into(),
                n_files: 2,
                source: "in".into(),
            },
            series_description_normalized: "body_ax_1.0".into(),
            dicom: Map::new(),
            dicom_per_instance: None,
        };
        let text = serde_json::to_string(&sidecar).unwrap();
        assert!(!text.contains("dicom_per_instance"));
        assert_eq!(serde_json::from_str::<Sidecar>(&text).unwrap(), sidecar);
    }
}
