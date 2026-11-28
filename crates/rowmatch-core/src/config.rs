//! The configuration of a run. The same structure is read from TOML by the command line and
//! from JSON by the Python package.

use serde::{Deserialize, Serialize};

use crate::compare::Metric;
use crate::error::{Error, Result};
use crate::model::{MAX_FIELDS, MAX_LEVELS};
use crate::normalize::Normalizer;

/// One compared field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldConfig {
    /// The column to compare.
    pub column: String,
    #[serde(default)]
    pub compare: Metric,
    #[serde(default)]
    pub normalize: Normalizer,
    /// Similarity cut-offs between levels, strictly increasing, each in `(0, 1)`.
    /// Defaults depend on the metric.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thresholds: Option<Vec<f64>>,
}

impl FieldConfig {
    pub fn new(column: impl Into<String>, compare: Metric) -> Self {
        Self {
            column: column.into(),
            compare,
            normalize: Normalizer::default(),
            thresholds: None,
        }
    }

    pub fn normalize(mut self, normalizer: Normalizer) -> Self {
        self.normalize = normalizer;
        self
    }

    pub fn thresholds(mut self, thresholds: Vec<f64>) -> Self {
        self.thresholds = Some(thresholds);
        self
    }
}

/// One part of a key rule: a whole column, or its first `prefix` characters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeyConfig {
    pub column: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix: Option<usize>,
}

/// One blocking rule. Exactly one of `keys`, `tokens` and `minhash` must be set.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlockingConfig {
    /// Rows must agree on all of these.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keys: Vec<KeyConfig>,
    /// Rows must share a word of this column.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<String>,
    /// Rows must have similar character trigrams in this column.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minhash: Option<String>,
    /// MinHash bands. More bands find less similar pairs, at the cost of more candidates.
    #[serde(default = "default_bands")]
    pub bands: usize,
    /// MinHash rows per band. More rows demand more similarity for a pair to be found.
    #[serde(default = "default_rows")]
    pub rows: usize,
}

impl BlockingConfig {
    pub fn keys(keys: Vec<KeyConfig>) -> Self {
        Self {
            keys,
            bands: default_bands(),
            rows: default_rows(),
            ..Self::default()
        }
    }

    pub fn tokens(column: impl Into<String>) -> Self {
        Self {
            tokens: Some(column.into()),
            bands: default_bands(),
            rows: default_rows(),
            ..Self::default()
        }
    }

    pub fn minhash(column: impl Into<String>) -> Self {
        Self {
            minhash: Some(column.into()),
            bands: default_bands(),
            rows: default_rows(),
            ..Self::default()
        }
    }
}

/// Everything a run needs to know.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub fields: Vec<FieldConfig>,
    /// Blocking rules. When empty, rules are derived from the fields and the data: every field
    /// whose values are selective enough (an identifier or a name, not a category) gets MinHash
    /// if it is fuzzy and an exact key if it is `exact`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocking: Vec<BlockingConfig>,
    /// Pairs at or above this probability are matches and end up in the same cluster.
    #[serde(default = "default_threshold")]
    pub threshold: f64,
    /// How well two groups of rows must hold together to become one cluster: the share of the
    /// pairs between them that have to be matches. 0 joins groups on a single match, which lets
    /// one wrong match chain them. See [`crate::cluster::cohesive_clusters`].
    #[serde(default = "default_cohesion")]
    pub cohesion: f64,
    /// Pairs at or above this probability are kept in the result, for review.
    #[serde(default = "default_keep_pairs_above")]
    pub keep_pairs_above: f64,
    /// Blocks with more rows than this are skipped.
    #[serde(default = "default_max_block_size")]
    pub max_block_size: usize,
    /// How many random pairs are sampled to measure `u`. The sample is held in memory, so the
    /// most is [`MAX_U_SAMPLE_PAIRS`].
    #[serde(default = "default_u_sample_pairs")]
    pub u_sample_pairs: usize,
    /// Seed for the random pairs. The same seed gives the same result.
    #[serde(default = "default_seed")]
    pub seed: u64,
}

/// The most MinHash bands a rule may ask for, and the most rows per band. Every band is one
/// more key per row, and beyond a few rows per band nothing but equal values would share one.
pub const MAX_BANDS: usize = 256;
pub const MAX_BAND_ROWS: usize = 16;

/// The most random pairs that may be sampled: enough for any table, and about a gigabyte.
pub const MAX_U_SAMPLE_PAIRS: usize = 50_000_000;

fn default_bands() -> usize {
    16
}
fn default_rows() -> usize {
    3
}
fn default_threshold() -> f64 {
    0.9
}
fn default_cohesion() -> f64 {
    0.3
}
fn default_keep_pairs_above() -> f64 {
    0.5
}
fn default_max_block_size() -> usize {
    500
}
fn default_u_sample_pairs() -> usize {
    200_000
}
fn default_seed() -> u64 {
    42
}

impl Config {
    /// A configuration with the given fields and every other setting at its default.
    pub fn new(fields: Vec<FieldConfig>) -> Self {
        Self {
            fields,
            blocking: Vec::new(),
            threshold: default_threshold(),
            cohesion: default_cohesion(),
            keep_pairs_above: default_keep_pairs_above(),
            max_block_size: default_max_block_size(),
            u_sample_pairs: default_u_sample_pairs(),
            seed: default_seed(),
        }
    }

    /// Checks everything that can be checked without the table.
    pub fn validate(&self) -> Result<()> {
        let fail = |message: String| Err(Error::Config(message));
        if self.fields.is_empty() {
            return fail("at least one field is required".into());
        }
        if self.fields.len() > MAX_FIELDS {
            return fail(format!(
                "{} fields; the limit is {MAX_FIELDS}",
                self.fields.len()
            ));
        }
        for (i, field) in self.fields.iter().enumerate() {
            if field.column.is_empty() {
                return fail(format!("field {i} has an empty column name"));
            }
            if self.fields[..i].iter().any(|f| f.column == field.column) {
                return fail(format!(
                    "column `{}` is listed twice in fields",
                    field.column
                ));
            }
            if let Some(thresholds) = &field.thresholds {
                if field.compare == Metric::Exact && !thresholds.is_empty() {
                    return fail(format!(
                        "field `{}`: `exact` takes no thresholds",
                        field.column
                    ));
                }
                if thresholds.len() + 4 > MAX_LEVELS {
                    return fail(format!(
                        "field `{}`: at most {} thresholds",
                        field.column,
                        MAX_LEVELS - 4
                    ));
                }
                let in_range = thresholds.iter().all(|t| *t > 0.0 && *t < 1.0);
                let increasing = thresholds.windows(2).all(|w| w[0] < w[1]);
                if !in_range || !increasing {
                    return fail(format!(
                        "field `{}`: thresholds must be strictly increasing and between 0 and 1",
                        field.column
                    ));
                }
            }
        }
        for (name, value) in [
            ("threshold", self.threshold),
            ("keep_pairs_above", self.keep_pairs_above),
        ] {
            if !(value > 0.0 && value < 1.0) {
                return fail(format!("{name} must be between 0 and 1, got {value}"));
            }
        }
        if !(0.0..=1.0).contains(&self.cohesion) {
            return fail(format!(
                "cohesion must be between 0 and 1, got {}",
                self.cohesion
            ));
        }
        if self.max_block_size < 2 {
            return fail("max_block_size must be at least 2".into());
        }
        if self.u_sample_pairs == 0 || self.u_sample_pairs > MAX_U_SAMPLE_PAIRS {
            return fail(format!(
                "u_sample_pairs must be between 1 and {MAX_U_SAMPLE_PAIRS}, got {}",
                self.u_sample_pairs
            ));
        }
        for (i, rule) in self.blocking.iter().enumerate() {
            let kinds = usize::from(!rule.keys.is_empty())
                + usize::from(rule.tokens.is_some())
                + usize::from(rule.minhash.is_some());
            if kinds != 1 {
                return fail(format!(
                    "blocking rule {i} must set exactly one of keys, tokens, minhash"
                ));
            }
            if rule.keys.iter().any(|k| k.prefix == Some(0)) {
                return fail(format!("blocking rule {i}: prefix must be positive"));
            }
            if rule.minhash.is_some()
                && !((1..=MAX_BANDS).contains(&rule.bands)
                    && (1..=MAX_BAND_ROWS).contains(&rule.rows))
            {
                return fail(format!(
                    "blocking rule {i}: bands must be between 1 and {MAX_BANDS} and rows between 1 \
                     and {MAX_BAND_ROWS}"
                ));
            }
            let named = rule
                .keys
                .iter()
                .map(|k| &k.column)
                .chain(&rule.tokens)
                .chain(&rule.minhash);
            if named.into_iter().any(String::is_empty) {
                return fail(format!("blocking rule {i} has an empty column name"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> Config {
        Config::new(vec![
            FieldConfig::new("name", Metric::JaroWinkler),
            FieldConfig::new("city", Metric::Exact),
        ])
    }

    #[test]
    fn defaults_are_valid() {
        assert_eq!(base().validate(), Ok(()));
    }

    #[test]
    fn rejects_bad_settings() {
        type Change = Box<dyn Fn(&mut Config)>;
        let cases: Vec<(&str, Change)> = vec![
            ("no fields", Box::new(|c| c.fields.clear())),
            (
                "duplicate column",
                Box::new(|c| c.fields.push(FieldConfig::new("name", Metric::Exact))),
            ),
            ("threshold of 1", Box::new(|c| c.threshold = 1.0)),
            (
                "threshold not a number",
                Box::new(|c| c.threshold = f64::NAN),
            ),
            (
                "decreasing thresholds",
                Box::new(|c| c.fields[0].thresholds = Some(vec![0.9, 0.8])),
            ),
            (
                "threshold out of range",
                Box::new(|c| c.fields[0].thresholds = Some(vec![1.0])),
            ),
            (
                "thresholds on exact",
                Box::new(|c| c.fields[1].thresholds = Some(vec![0.5])),
            ),
            ("tiny blocks", Box::new(|c| c.max_block_size = 1)),
            (
                "empty rule",
                Box::new(|c| c.blocking.push(BlockingConfig::default())),
            ),
            (
                "two kinds in one rule",
                Box::new(|c| {
                    let mut rule = BlockingConfig::tokens("name");
                    rule.minhash = Some("name".into());
                    c.blocking.push(rule);
                }),
            ),
        ];
        for (name, change) in cases {
            let mut config = base();
            change(&mut config);
            assert!(
                matches!(config.validate(), Err(Error::Config(_))),
                "{name} was accepted"
            );
        }
    }
}
