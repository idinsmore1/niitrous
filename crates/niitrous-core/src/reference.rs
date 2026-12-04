//! Header-only reference DICOM written alongside a converted NIfTI.
//!
//! Preserves exact DICOM tags, VRs, sequences, and binary/private elements from the
//! first sorted instance of a series, with pixel data stripped and the transfer syntax
//! normalized to Explicit VR Little Endian (`1.2.840.10008.1.2.1`). Also honors
//! `sidecar_deidentify` and `sidecar_exclude` so patient identifiers are not leaked
//! when de-identification is enabled.

use dicom_core::value::{DataSetSequence, Value as DicomValue};
use dicom_core::{DataElement, Tag};
use dicom_object::mem::InMemElement;
use dicom_object::{DefaultDicomObject, FileMetaTableBuilder, InMemDicomObject};

use crate::config::Settings;
use crate::error::{Error, Result};
use crate::sidecar;

/// Explicit VR Little Endian transfer syntax UID.
const EXPLICIT_VR_LITTLE_ENDIAN: &str = "1.2.840.10008.1.2.1";

/// PixelData, FloatPixelData, and DoubleFloatPixelData are always stripped.
const PIXEL_DATA_TAGS: [Tag; 3] = [
    Tag(0x7FE0, 0x0010),
    Tag(0x7FE0, 0x0008),
    Tag(0x7FE0, 0x0009),
];

fn clean(text: &str) -> &str {
    text.trim_matches(|c: char| c == '\0' || c.is_whitespace())
}

/// Recursively copies `obj`, dropping pixel data and excluded elements.
fn filter_object(obj: &InMemDicomObject, settings: &Settings) -> InMemDicomObject {
    let mut out = InMemDicomObject::new_empty();
    for element in obj.iter() {
        let tag = element.header().tag;
        if tag.group() == 0x0002
            || PIXEL_DATA_TAGS.contains(&tag)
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
    let dataset = filter_object(obj, settings);
    let src_meta = obj.meta();
    let mut builder = FileMetaTableBuilder::new().transfer_syntax(EXPLICIT_VR_LITTLE_ENDIAN);
    let sop_class = clean(&src_meta.media_storage_sop_class_uid);
    if !sop_class.is_empty() {
        builder = builder.media_storage_sop_class_uid(sop_class);
    }
    let sop_instance = clean(&src_meta.media_storage_sop_instance_uid);
    if !sop_instance.is_empty() {
        builder = builder.media_storage_sop_instance_uid(sop_instance);
    }
    let impl_class = clean(&src_meta.implementation_class_uid);
    if !impl_class.is_empty() {
        builder = builder.implementation_class_uid(impl_class);
    }
    if let Some(version) = &src_meta.implementation_version_name {
        let version = clean(version);
        if !version.is_empty() {
            builder = builder.implementation_version_name(version);
        }
    }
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
    use dicom_core::{PrimitiveValue, VR};
    use dicom_dictionary_std::tags;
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
            clean(&parsed.meta().media_storage_sop_class_uid),
            "1.2.840.10008.5.1.4.1.1.4"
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
        assert!(
            parsed
                .element_opt(Tag(0x0029, 0x1010))
                .unwrap()
                .is_none()
        );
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
        assert!(seq[0].element_opt(tags::INSTITUTION_NAME).unwrap().is_none());
        assert_eq!(
            seq[0].element(tags::CODE_MEANING).unwrap().to_str().unwrap(),
            "Brain"
        );
    }
}
