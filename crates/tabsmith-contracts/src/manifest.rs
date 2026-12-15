//! Inference Bundle manifest.
//!
//! ```text
//! bundle/
//!   manifest.json        this file: versions, provenance, file hashes
//!   input.schema.json    named, typed input fields and policies
//!   output.schema.json   labels, probability meaning, threshold
//!   transform.json       frozen standard transform state
//!   model.config.json    engine-neutral architecture
//!   model.safetensors    F32 weights
//!   evaluation.json      evaluation evidence the bundle was built from
//!   examples/input.json  synthetic example records (no training rows)
//!   examples/expected.json outputs the build produced for those records
//! ```

use serde::{Deserialize, Serialize};

use crate::hash::sha256_hex;

pub const MANIFEST_FILE: &str = "manifest.json";
pub const INPUT_SCHEMA_FILE: &str = "input.schema.json";
pub const OUTPUT_SCHEMA_FILE: &str = "output.schema.json";
pub const TRANSFORM_FILE: &str = "transform.json";
pub const MODEL_CONFIG_FILE: &str = "model.config.json";
pub const MODEL_WEIGHTS_FILE: &str = "model.safetensors";
pub const EVALUATION_FILE: &str = "evaluation.json";
pub const EXAMPLES_INPUT_FILE: &str = "examples/input.json";
pub const EXAMPLES_EXPECTED_FILE: &str = "examples/expected.json";

/// Optional: split conformal prediction, calibrated when the bundle was built.
pub const CONFORMAL_FILE: &str = "conformal.json";
/// Optional: permutation importance of the input fields on the validation split.
pub const IMPORTANCE_FILE: &str = "importance.json";

/// Files every bundle of format 1 must contain.
pub const REQUIRED_FILES: &[&str] = &[
    INPUT_SCHEMA_FILE,
    OUTPUT_SCHEMA_FILE,
    TRANSFORM_FILE,
    MODEL_CONFIG_FILE,
    MODEL_WEIGHTS_FILE,
    EVALUATION_FILE,
    EXAMPLES_INPUT_FILE,
    EXAMPLES_EXPECTED_FILE,
];

/// `conformal.json`: split conformal prediction. On rows distributed like the
/// calibration rows, a regression interval `[value − quantile, value + quantile]`
/// contains the true value, and a classification set (the labels whose score,
/// `1 − probability`, is at most `quantile`) contains the true label, with probability about
/// `1 − alpha`. The calibration rows are the validation split, which also selected
/// the model, so the guarantee is approximate rather than exact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Conformal {
    /// The target miscoverage (0.1: 90 % coverage).
    pub alpha: f64,
    /// Which split calibrated it (`valid`).
    pub calibration_split: String,
    /// Rows the quantile was taken from.
    pub n_calibration: usize,
    /// Regression: the half-width of the interval, in the target's units.
    /// Classification: a label is in the set when its score, `1 - probability`, is at most
    /// `quantile`, computed as the calibration computed it.
    pub quantile: f64,
    /// The share of calibration rows their own interval or set covers (at least
    /// `1 - alpha` by construction).
    pub calibration_coverage: f64,
    /// `split-conformal/absolute-residual` (regression) or `split-conformal/lac`
    /// (classification: least ambiguous sets).
    pub method: String,
    pub note: String,
}

/// `importance.json`: how much the model's quality on the validation split drops
/// when one input field is shuffled (permutation importance), per field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Importance {
    /// The selection metric the drop is measured in.
    pub metric: String,
    /// Which split (`valid`).
    pub split: String,
    pub n_rows: usize,
    /// Shuffles per field; `importance` is their mean and `std` their spread.
    pub repeats: usize,
    /// The metric without shuffling.
    pub baseline: f64,
    /// Every input field the model uses, largest drop first.
    pub fields: Vec<FieldImportance>,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldImportance {
    pub name: String,
    /// The drop of the metric (in its own units, positive when shuffling hurts).
    pub importance: f64,
    pub std: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileEntry {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeRequirements {
    /// Oldest `tabsmith-runtime` version that can load this bundle.
    pub min_runtime_version: String,
    pub transform_version: String,
    pub model_format: String,
    /// Devices the bundle was checked for at build time.
    pub devices: Vec<String>,
    pub precision: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleProvenance {
    pub run_id: String,
    pub candidate: String,
    pub snapshot_id: String,
    pub split_id: String,
    pub transform_id: String,
    pub config_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleManifest {
    pub bundle_format: u32,
    /// Content id: hash over the sorted file entries (excludes the manifest itself).
    pub bundle_id: String,
    pub name: String,
    pub created_at: String,
    pub recipe: String,
    pub tabsmith_version: String,
    pub provenance: BundleProvenance,
    pub runtime: RuntimeRequirements,
    pub files: Vec<FileEntry>,
    /// True when every file needed for prediction is inside the bundle.
    pub self_contained: bool,
    pub contains_training_data: bool,
    pub contains_optimizer_state: bool,
    /// `evaluated` when built from a test evaluation; `unevaluated-candidate` otherwise.
    pub evaluation_status: String,
}

/// Content of `evaluation.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BundleEvaluation {
    /// `evaluated`, `unevaluated-candidate`, or `imported` (a model trained by another
    /// library, which Tabsmith did not evaluate).
    pub status: String,
    /// Held-out test evaluation of the source run (absent for unevaluated candidates).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test: Option<crate::evaluation::EvaluationRecord>,
    /// Validation metrics recorded by the source run; absent for an imported model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid: Option<crate::evaluation::Metrics>,
    #[serde(default)]
    pub notes: Vec<String>,
}

/// `examples/input.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExampleInputs {
    /// Synthetic records built from transform statistics; never copies of training rows.
    pub records: Vec<serde_json::Value>,
    pub note: String,
}

/// One expected prediction in `examples/expected.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpectedPrediction {
    pub label: String,
    /// Binary: P(positive). Multiclass: P(label). Regression: 0.
    pub probability: f64,
    /// Multiclass: the probability of every class.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub probabilities: Vec<f64>,
    /// Regression: the predicted value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
}

/// `examples/expected.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExampleExpected {
    pub predictions: Vec<ExpectedPrediction>,
    /// Absolute tolerance on probabilities.
    pub tolerance: f64,
}

/// Bundle id = sha256 over `path\0sha256\n` lines of the sorted file entries,
/// followed by the canonical JSON of the manifest's claims (everything except
/// `bundle_id` and `created_at`). Editing a file or a claim changes the id.
pub fn compute_bundle_id(files: &[FileEntry], claims: &serde_json::Value) -> String {
    let mut sorted: Vec<&FileEntry> = files.iter().collect();
    sorted.sort_by(|a, b| a.path.cmp(&b.path));
    let mut text = String::new();
    for f in sorted {
        text.push_str(&f.path);
        text.push('\0');
        text.push_str(&f.sha256);
        text.push('\n');
    }
    text.push_str(&crate::hash::canonical_hash(claims));
    format!("b-{}", &sha256_hex(text.as_bytes())[..16])
}

impl BundleManifest {
    /// The manifest fields covered by the bundle id.
    pub fn claims(&self) -> serde_json::Value {
        let mut v = serde_json::to_value(self).expect("manifest serializes");
        if let Some(o) = v.as_object_mut() {
            o.remove("bundle_id");
            o.remove("created_at");
            o.remove("files");
        }
        v
    }

    pub fn expected_id(&self) -> String {
        compute_bundle_id(&self.files, &self.claims())
    }
}

/// Parses a strict `major.minor.patch` version.
pub fn parse_version(v: &str) -> Option<[u64; 3]> {
    let mut parts = v.split('.');
    let mut out = [0u64; 3];
    for slot in &mut out {
        let p = parts.next()?;
        if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        *slot = p.parse().ok()?;
    }
    if parts.next().is_some() {
        return None;
    }
    Some(out)
}

/// `have >= need` for strict `major.minor.patch` versions; `None` if either is malformed.
pub fn version_at_least(have: &str, need: &str) -> Option<bool> {
    Some(parse_version(have)? >= parse_version(need)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_id_is_order_independent_and_covers_claims() {
        let a = FileEntry {
            path: "a".into(),
            sha256: "1".into(),
            bytes: 1,
        };
        let b = FileEntry {
            path: "b".into(),
            sha256: "2".into(),
            bytes: 1,
        };
        let c = serde_json::json!({"evaluation_status": "evaluated"});
        assert_eq!(
            compute_bundle_id(&[a.clone(), b.clone()], &c),
            compute_bundle_id(&[b.clone(), a.clone()], &c)
        );
        let d = serde_json::json!({"evaluation_status": "unevaluated-candidate"});
        assert_ne!(compute_bundle_id(&[a.clone(), b.clone()], &c), compute_bundle_id(&[a, b], &d));
    }

    #[test]
    fn versions() {
        assert_eq!(version_at_least("0.1.0", "0.1.0"), Some(true));
        assert_eq!(version_at_least("0.2.0", "0.1.9"), Some(true));
        assert_eq!(version_at_least("0.1.0", "0.1.1"), Some(false));
        assert_eq!(version_at_least("0.1.0", "banana"), None);
        assert_eq!(version_at_least("0.1.0", "v0.2.0"), None);
        assert_eq!(version_at_least("0.1.0", "1.0"), None);
    }
}
