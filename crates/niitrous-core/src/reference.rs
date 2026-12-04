//! Header-only reference DICOM written alongside a converted NIfTI.
//!
//! Preserves exact DICOM tags, VRs, sequences, and binary/private elements from the
//! first sorted instance of a series, with pixel data stripped and the transfer syntax
//! normalized to Explicit VR Little Endian (`1.2.840.10008.1.2.1`). It gets a new SOP
//! Instance UID, so it never shares one with the image it was copied from.
//!
//! `sidecar_exclude` and `sidecar_deidentify` drop the same elements as in the sidecar.
//! De-identification drops only the direct identifiers in
//! [`sidecar::IDENTIFYING_KEYWORDS`]: dates, UIDs, free text and private elements stay,
//! in full, and can still identify the patient.

use std::hash::{BuildHasher, Hasher, RandomState};
use std::sync::atomic::{AtomicU64, Ordering};

use dicom_core::value::{DataSetSequence, Value as DicomValue};
use dicom_core::{DataElement, PrimitiveValue, VR};
use dicom_dictionary_std::tags;
use dicom_object::mem::InMemElement;
use dicom_object::{DefaultDicomObject, FileMetaTableBuilder, InMemDicomObject};

use crate::config::Settings;
use crate::error::{Error, Result};
use crate::sidecar;

/// Explicit VR Little Endian transfer syntax UID.
const EXPLICIT_VR_LITTLE_ENDIAN: &str = "1.2.840.10008.1.2.1";

/// A new UID under the `2.25` root (PS3.5 B.2): a 128-bit number from the process's
/// random hash keys, the clock and a counter.
// shortcut: not a cryptographic random source, which UIDs do not need; use a UUID
// crate if one becomes a dependency anyway.
fn new_uid() -> String {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let count = COUNT.fetch_add(1, Ordering::Relaxed);
    let half = |salt: u64| {
        let mut h = RandomState::new().build_hasher();
        h.write_u128(nanos);
        h.write_u64(count);
        h.write_u32(std::process::id());
        h.write_u64(salt);
        u128::from(h.finish())
    };
    format!("2.25.{}", half(0) << 64 | half(1))
}

/// Recursively copies `obj`, dropping pixel data and excluded elements.
fn filter_object(obj: &InMemDicomObject, settings: &Settings) -> InMemDicomObject {
    let mut out = InMemDicomObject::new_empty();
    for element in obj.iter() {
        let tag = element.header().tag;
        if tag.group() == 0x0002
            || sidecar::PIXEL_DATA_TAGS.contains(&tag)
            || sidecar::is_excluded(tag, settings)
        {
            continue;
        }
        let filtered: InMemElement = match element.value() {
            DicomValue::PixelSequence(_) => continue,
            DicomValue::Sequence(sequence) => {
                let items: Vec<InMemDicomObject> = sequence
                    .items()
                    .iter()
                    .map(|item| filter_object(item, settings))
                    .collect();
                DataElement::new(
                    tag,
                    element.vr(),
                    DicomValue::Sequence(DataSetSequence::from(items)),
                )
            }
            DicomValue::Primitive(_) => element.clone(),
        };
        out.put(filtered);
    }
    out
}

/// Serializes `obj` as a header-only Explicit VR Little Endian DICOM file.
pub fn build(obj: &DefaultDicomObject, settings: &Settings) -> Result<Vec<u8>> {
    let mut dataset = filter_object(obj, settings);
    dataset.put(DataElement::new(
        tags::SOP_INSTANCE_UID,
        VR::UI,
        PrimitiveValue::from(new_uid()),
    ));
    // `with_meta` takes the SOP class and instance from the data set; the class from the
    // source's file meta is the fallback. dicom-rs names itself as the implementation.
    let source_class = obj
        .meta()
        .media_storage_sop_class_uid
        .trim_end_matches(['\0', ' ']);
    let builder = FileMetaTableBuilder::new()
        .transfer_syntax(EXPLICIT_VR_LITTLE_ENDIAN)
        .media_storage_sop_class_uid(source_class);
    let file_obj = dataset
        .with_meta(builder)
        .map_err(|e| Error::Io(std::io::Error::other(e)))?;
    let mut bytes = Vec::new();
    file_obj
        .write_all(&mut bytes)
        .map_err(|e| Error::Io(std::io::Error::other(e)))?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dicom_core::Tag;
    use dicom_object::from_reader;

    fn sample_object() -> DefaultDicomObject {
        let mut obj = InMemDicomObject::new_empty();
        obj.put(DataElement::new(
            tags::MODALITY,
            VR::CS,
            PrimitiveValue::from("MR"),
        ));
        obj.put(DataElement::new(
            tags::PATIENT_NAME,
            VR::PN,
            PrimitiveValue::from("Doe^Jane"),
        ));
        obj.put(DataElement::new(
            tags::SERIES_DESCRIPTION,
            VR::LO,
            PrimitiveValue::from("Body Ax 1.0"),
        ));
        // Private binary tag larger than sidecar::BULK_THRESHOLD_BYTES.
        obj.put(DataElement::new(
            Tag(0x0029, 0x1010),
            VR::OB,
            PrimitiveValue::from(vec![0xABu8; 2048]),
        ));
        // Sequence containing a nested identifying tag and a non-identifying tag.
        let mut item = InMemDicomObject::new_empty();
        item.put(DataElement::new(
            tags::INSTITUTION_NAME,
            VR::LO,
            PrimitiveValue::from("General Hospital"),
        ));
        item.put(DataElement::new(
            tags::CODE_MEANING,
            VR::LO,
            PrimitiveValue::from("Brain"),
        ));
        obj.put(DataElement::new(
            tags::REFERENCED_SERIES_SEQUENCE,
            VR::SQ,
            DicomValue::Sequence(DataSetSequence::from(vec![item])),
        ));
        obj.put(DataElement::new(
            tags::PIXEL_DATA,
            VR::OW,
            PrimitiveValue::from(vec![1u8, 2, 3, 4]),
        ));
        // Pretend the input came from a compressed transfer syntax (JPEG 2000).
        let meta = FileMetaTableBuilder::new()
            .media_storage_sop_class_uid("1.2.840.10008.5.1.4.1.1.4")
            .media_storage_sop_instance_uid("1.2.3.4.5")
            .transfer_syntax("1.2.840.10008.1.2.4.90");
        obj.with_meta(meta).unwrap()
    }

    #[test]
    fn strips_pixel_data_and_normalizes_transfer_syntax() {
        let src = sample_object();
        let bytes = build(&src, &Settings::default()).unwrap();
        let parsed = from_reader(&bytes[..]).unwrap();

        assert_eq!(parsed.meta().transfer_syntax(), EXPLICIT_VR_LITTLE_ENDIAN);
        assert_eq!(
            parsed
                .meta()
                .media_storage_sop_class_uid
                .trim_end_matches('\0'),
            "1.2.840.10008.5.1.4.1.1.4"
        );
        // A new SOP Instance UID, the same in the data set and the file meta.
        let uid = parsed
            .element(tags::SOP_INSTANCE_UID)
            .unwrap()
            .to_str()
            .unwrap();
        assert!(uid.starts_with("2.25.") && uid.len() <= 64, "{uid}");
        assert_eq!(
            parsed
                .meta()
                .media_storage_sop_instance_uid
                .trim_end_matches('\0'),
            uid
        );
        let again = from_reader(&build(&src, &Settings::default()).unwrap()[..]).unwrap();
        assert_ne!(
            again
                .element(tags::SOP_INSTANCE_UID)
                .unwrap()
                .to_str()
                .unwrap(),
            uid
        );
        assert!(parsed.element_opt(tags::PIXEL_DATA).unwrap().is_none());
        assert_eq!(
            parsed.element(tags::MODALITY).unwrap().to_str().unwrap(),
            "MR"
        );
        assert_eq!(
            parsed
                .element(tags::PATIENT_NAME)
                .unwrap()
                .to_str()
                .unwrap(),
            "Doe^Jane"
        );
        // Large private binary tag is preserved verbatim.
        let priv_bytes = parsed
            .element(Tag(0x0029, 0x1010))
            .unwrap()
            .to_bytes()
            .unwrap();
        assert_eq!(priv_bytes.len(), 2048);
        assert!(priv_bytes.iter().all(|&b| b == 0xAB));
    }

    #[test]
    fn honors_deidentify_and_exclude_including_sequences() {
        let src = sample_object();
        let settings = Settings {
            sidecar_deidentify: true,
            sidecar_exclude: vec!["SeriesDescription".into(), "(0029,1010)".into()],
            ..Settings::default()
        };
        let bytes = build(&src, &settings).unwrap();
        let parsed = from_reader(&bytes[..]).unwrap();

        assert!(parsed.element_opt(tags::PATIENT_NAME).unwrap().is_none());
        assert!(
            parsed
                .element_opt(tags::SERIES_DESCRIPTION)
                .unwrap()
                .is_none()
        );
        assert!(parsed.element_opt(Tag(0x0029, 0x1010)).unwrap().is_none());
        assert_eq!(
            parsed.element(tags::MODALITY).unwrap().to_str().unwrap(),
            "MR"
        );
        let seq = parsed
            .element(tags::REFERENCED_SERIES_SEQUENCE)
            .unwrap()
            .items()
            .unwrap();
        assert_eq!(seq.len(), 1);
        assert!(
            seq[0]
                .element_opt(tags::INSTITUTION_NAME)
                .unwrap()
                .is_none()
        );
        assert_eq!(
            seq[0]
                .element(tags::CODE_MEANING)
                .unwrap()
                .to_str()
                .unwrap(),
            "Brain"
        );
    }
}
