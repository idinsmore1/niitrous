//! Output filenames.
//!
//! [`normalize`] is dicom2nifti's `_remove_accents` (`convert_dir.py`) with one change:
//! periods are preserved, so `"Body Ax 1.0"` becomes `body_ax_1.0`, not `body_ax_10`.

use unicode_normalization::UnicodeNormalization;

/// Default for `Settings::output_naming`.
pub const DEFAULT_TEMPLATE: &str = "{series_number}_{series_description_normalized}";

/// Placeholders accepted in a naming template.
pub const PLACEHOLDERS: [&str; 7] = [
    "series_number",
    "series_description_normalized",
    // Legacy dicom2nifti naming with periods removed, used by `niitrous.compat`.
    "series_description_legacy",
    "series_uid",
    "protocol_name",
    "sequence_name",
    "modality",
];

/// Makes a string safe and tidy for use in a file name, keeping periods.
///
/// The steps, in dicom2nifti's order:
/// 1. spaces become `_`
/// 2. NFKD-normalize and drop everything that is not ASCII (this strips accents)
/// 3. trim whitespace, lowercase
/// 4. drop every character except `[a-z0-9_]`, whitespace, `-`, and `.`
/// 5. collapse each run of `-` and whitespace into one `-`
///
/// Then, beyond dicom2nifti: leading and trailing periods are trimmed, so the result is
/// never a hidden file or a `..` path component.
pub fn normalize(text: &str) -> String {
    normalize_impl(text, true)
}

/// Exactly dicom2nifti's `_remove_accents`: like [`normalize`], but periods are dropped.
/// Used by the compatibility layer so migrated scripts produce identical filenames.
pub fn normalize_legacy(text: &str) -> String {
    normalize_impl(text, false)
}

fn normalize_impl(text: &str, keep_periods: bool) -> String {
    let ascii: String = text
        .chars()
        .map(|c| if c == ' ' { '_' } else { c })
        .nfkd()
        .filter(char::is_ascii)
        .collect();
    let trimmed = ascii.trim_matches(is_py_space).to_ascii_lowercase();

    let mut out = String::with_capacity(trimmed.len());
    let mut in_separator_run = false;
    for c in trimmed.chars() {
        if c == '-' || is_py_space(c) {
            if !in_separator_run {
                out.push('-');
            }
            in_separator_run = true;
        } else if c.is_ascii_alphanumeric() || c == '_' || (keep_periods && c == '.') {
            out.push(c);
            in_separator_run = false;
        }
        // Anything else is dropped without ending a separator run, as in the two
        // successive regex substitutions of the original.
    }

    if keep_periods {
        out.trim_matches('.').to_owned()
    } else {
        out
    }
}

/// ASCII characters matched by Python's `\s` and stripped by `str.strip()`.
fn is_py_space(c: char) -> bool {
    matches!(
        c,
        ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c' | '\x1c'..='\x1f'
    )
}

/// Header values a template can refer to. Values are normalized when rendered.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NameFields {
    pub series_number: Option<i64>,
    pub series_description: Option<String>,
    pub series_uid: String,
    pub protocol_name: Option<String>,
    pub sequence_name: Option<String>,
    pub modality: Option<String>,
}

impl NameFields {
    /// The normalized description. Like dicom2nifti, falls back to the sequence name and
    /// then the protocol name when there is no series description.
    pub fn description_normalized(&self) -> String {
        self.description_with(normalize)
    }

    fn description_with(&self, normalize: fn(&str) -> String) -> String {
        [
            &self.series_description,
            &self.sequence_name,
            &self.protocol_name,
        ]
        .into_iter()
        .flatten()
        .map(|s| normalize(s))
        .find(|s| !s.is_empty())
        .unwrap_or_default()
    }

    fn value(&self, placeholder: &str) -> Option<String> {
        let opt = |s: &Option<String>| normalize(s.as_deref().unwrap_or_default());
        Some(match placeholder {
            "series_number" => self
                .series_number
                .map(|n| n.to_string())
                .unwrap_or_default(),
            "series_description_normalized" => self.description_normalized(),
            "series_description_legacy" => self.description_with(normalize_legacy),
            "series_uid" => normalize(&self.series_uid),
            "protocol_name" => opt(&self.protocol_name),
            "sequence_name" => opt(&self.sequence_name),
            "modality" => opt(&self.modality),
            _ => return None,
        })
    }
}

/// Validates that a template is well-formed and uses only known placeholders.
pub fn validate_template(template: &str) -> Result<(), String> {
    render_with(template, |name| {
        PLACEHOLDERS.contains(&name).then(String::new)
    })
    .map(drop)
}

/// Renders a file name (no extension) for a series.
///
/// Separators left dangling by missing values are trimmed. If nothing is left, the
/// series UID is used, as dicom2nifti does for series without a number.
pub fn render(template: &str, fields: &NameFields) -> Result<String, String> {
    let raw = render_with(template, |name| fields.value(name))?;
    let name = raw.trim_matches(['_', '-', '.']);
    if !name.is_empty() {
        return Ok(name.to_owned());
    }
    let uid = normalize(&fields.series_uid);
    Ok(if uid.is_empty() {
        "series".to_owned()
    } else {
        uid
    })
}

fn render_with(template: &str, lookup: impl Fn(&str) -> Option<String>) -> Result<String, String> {
    if template.trim().is_empty() {
        return Err("the template is empty".into());
    }
    let mut out = String::new();
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        let literal = &rest[..open];
        check_literal(literal)?;
        out.push_str(literal);
        let after = &rest[open + 1..];
        let close = after.find('}').ok_or("unclosed `{`")?;
        let name = &after[..close];
        let value = lookup(name).ok_or_else(|| {
            format!(
                "unknown placeholder `{{{name}}}`. Valid placeholders: {}",
                PLACEHOLDERS.join(", ")
            )
        })?;
        out.push_str(&value);
        rest = &after[close + 1..];
    }
    check_literal(rest)?;
    out.push_str(rest);
    Ok(out)
}

fn check_literal(literal: &str) -> Result<(), String> {
    match literal
        .chars()
        .find(|c| matches!(c, '/' | '\\' | '}') || c.is_control())
    {
        Some('}') => Err("unmatched `}`".into()),
        Some(c) => Err(format!("character {c:?} is not allowed in a file name")),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_periods() {
        assert_eq!(normalize("Body Ax 1.0"), "body_ax_1.0");
        assert_eq!(normalize_legacy("Body Ax 1.0"), "body_ax_10");
    }

    /// Reference outputs from the original Python implementation. `normalize_legacy`
    /// must match them exactly, and `normalize` may differ only by retaining periods.
    #[test]
    fn matches_remove_accents() {
        for (input, legacy, ours) in [
            ("T1 MPRAGE", "t1_mprage", "t1_mprage"),
            ("Séquence Été", "sequence_ete", "sequence_ete"),
            ("  padded  ", "__padded__", "__padded__"),
            ("\tAX T2\n", "ax_t2", "ax_t2"),
            (
                "ep2d--diff - b1000",
                "ep2d-diff_-_b1000",
                "ep2d-diff_-_b1000",
            ),
            ("a\tb\n\nc", "a-b-c", "a-b-c"),
            ("t2*/FLAIR (3mm)", "t2flair_3mm", "t2flair_3mm"),
            ("a-!-b", "a-b", "a-b"),
            ("UPPER_lower-123", "upper_lower-123", "upper_lower-123"),
            ("ﬁeld №5 ½", "field_no5_12", "field_no5_12"),
            ("日本語", "", ""),
            ("", "", ""),
            ("CT 2.5mm B30f", "ct_25mm_b30f", "ct_2.5mm_b30f"),
            ("v1.2.3", "v123", "v1.2.3"),
        ] {
            assert_eq!(normalize_legacy(input), legacy, "legacy({input:?})");
            assert_eq!(normalize(input), ours, "normalize({input:?})");
        }
    }

    #[test]
    fn edge_periods_are_trimmed() {
        assert_eq!(normalize(".hidden"), "hidden");
        assert_eq!(normalize(".."), "");
        assert_eq!(normalize("../../etc"), "etc");
        assert_eq!(normalize("a/../b"), "a..b");
        assert_eq!(normalize("scan 1."), "scan_1");
    }

    #[test]
    fn output_is_always_filename_safe() {
        let nasty = "a/b\\c:d*e?f\"g<h>i|j\0k";
        let n = normalize(nasty);
        assert!(
            n.chars()
                .all(|c| c.is_ascii_alphanumeric() || "_-.".contains(c)),
            "{n}"
        );
    }

    fn fields() -> NameFields {
        NameFields {
            series_number: Some(4),
            series_description: Some("Body Ax 1.0".into()),
            series_uid: "1.2.840.1".into(),
            protocol_name: Some("Abdomen".into()),
            sequence_name: None,
            modality: Some("CT".into()),
        }
    }

    #[test]
    fn default_template() {
        assert_eq!(
            render(DEFAULT_TEMPLATE, &fields()).unwrap(),
            "4_body_ax_1.0"
        );
    }

    #[test]
    fn legacy_template() {
        let name = render("{series_number}_{series_description_legacy}", &fields()).unwrap();
        assert_eq!(name, "4_body_ax_10");
    }

    #[test]
    fn custom_template() {
        let name = render("{modality}-{series_number}-{protocol_name}", &fields()).unwrap();
        assert_eq!(name, "ct-4-abdomen");
    }

    #[test]
    fn description_falls_back_like_dicom2nifti() {
        let mut f = fields();
        f.series_description = None;
        assert_eq!(render(DEFAULT_TEMPLATE, &f).unwrap(), "4_abdomen");
        f.sequence_name = Some("*tfl3d1".into());
        assert_eq!(render(DEFAULT_TEMPLATE, &f).unwrap(), "4_tfl3d1");
    }

    #[test]
    fn missing_values_fall_back_to_uid() {
        let f = NameFields {
            series_uid: "1.2.840.1".into(),
            ..NameFields::default()
        };
        assert_eq!(render(DEFAULT_TEMPLATE, &f).unwrap(), "1.2.840.1");
        assert_eq!(
            render(DEFAULT_TEMPLATE, &NameFields::default()).unwrap(),
            "series"
        );
    }

    #[test]
    fn dangling_separators_are_trimmed() {
        let mut f = fields();
        f.series_number = None;
        assert_eq!(render(DEFAULT_TEMPLATE, &f).unwrap(), "body_ax_1.0");
    }

    #[test]
    fn bad_templates() {
        assert!(validate_template(DEFAULT_TEMPLATE).is_ok());
        assert!(
            validate_template("{series_description}")
                .unwrap_err()
                .contains("unknown")
        );
        assert!(
            validate_template("{series_number")
                .unwrap_err()
                .contains("unclosed")
        );
        assert!(validate_template("a}b").unwrap_err().contains("unmatched"));
        assert!(
            validate_template("sub/{series_number}")
                .unwrap_err()
                .contains("not allowed")
        );
        assert!(validate_template("  ").is_err());
    }
}
