//! Turning two values of a field into a comparison level.
//!
//! The model does not work with raw similarities. Each field has a few ordered levels, for
//! example "different", "similar", "very similar" and "equal", and the model learns how much
//! more often each level appears among matches than among non-matches.

use serde::{Deserialize, Serialize};

use crate::similarity;

/// The similarity measure behind a field's levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Metric {
    /// Equal or not, nothing in between. For identifiers.
    Exact,
    /// Good default for names: forgiving of typos, favours a shared start.
    #[default]
    JaroWinkler,
    /// Edit distance relative to length. For codes and short strings.
    Levenshtein,
    /// Shared words, ignoring order. For values whose words get reordered or dropped.
    TokenSet,
}

impl Metric {
    /// Similarity cut-offs used when the configuration gives none.
    pub fn default_thresholds(self) -> Vec<f64> {
        match self {
            Self::Exact => Vec::new(),
            Self::JaroWinkler => vec![0.88, 0.94],
            Self::Levenshtein => vec![0.75, 0.9],
            Self::TokenSet => vec![0.5, 0.8],
        }
    }
}

/// Level 0 always means that at least one of the two values is missing.
pub const MISSING: u8 = 0;

/// A field's metric and the cut-offs that split its similarity into levels.
///
/// The levels are: 0 missing, 1 below every threshold, `1 + k` at or above the k-th threshold,
/// and two for values that are equal after normalization: the last one, and below it one for
/// equal values that many rows share ([`Comparator::common_level`]). Two rows that both say
/// "unknown" or "London" agree far more often by chance than two rows with the same rare name,
/// and the model can only tell if they are different levels. Which values are common depends on
/// the table, so the pipeline decides; [`Comparator::level`] never returns the common level.
#[derive(Debug, Clone, PartialEq)]
pub struct Comparator {
    pub metric: Metric,
    /// Strictly increasing, each in `(0, 1)`. Empty for [`Metric::Exact`].
    pub thresholds: Vec<f64>,
}

impl Comparator {
    pub fn new(metric: Metric, thresholds: Option<Vec<f64>>) -> Self {
        let thresholds = match metric {
            Metric::Exact => Vec::new(),
            _ => thresholds.unwrap_or_else(|| metric.default_thresholds()),
        };
        Self { metric, thresholds }
    }

    /// How many levels the field has, level 0 (missing) included.
    pub fn num_levels(&self) -> usize {
        self.thresholds.len() + 4
    }

    /// The level for values that are equal after normalization.
    pub fn top_level(&self) -> u8 {
        (self.thresholds.len() + 3) as u8
    }

    /// The level for equal values that many rows share.
    pub fn common_level(&self) -> u8 {
        self.top_level() - 1
    }

    pub fn similarity(&self, a: &str, b: &str) -> f64 {
        match self.metric {
            Metric::Exact => f64::from(u8::from(a == b)),
            Metric::JaroWinkler => similarity::jaro_winkler(a, b),
            Metric::Levenshtein => similarity::levenshtein_similarity(a, b),
            Metric::TokenSet => similarity::token_set_similarity(a, b),
        }
    }

    /// The level of a pair of normalized values, and their similarity when both are present.
    pub fn level(&self, a: &str, b: &str) -> (u8, Option<f64>) {
        if a.is_empty() || b.is_empty() {
            return (MISSING, None);
        }
        if a == b {
            return (self.top_level(), Some(1.0));
        }
        if self.metric == Metric::Exact {
            return (1, Some(0.0));
        }
        let s = self.similarity(a, b);
        let passed = self.thresholds.iter().filter(|t| s >= **t).count();
        (1 + passed as u8, Some(s))
    }

    /// A short description of a level, for explanations.
    pub fn level_label(&self, level: u8) -> String {
        if level == MISSING {
            "missing".to_string()
        } else if level == self.top_level() {
            "equal".to_string()
        } else if level == self.common_level() {
            "equal, on a value many rows share".to_string()
        } else if level == 1 {
            match self.thresholds.first() {
                Some(t) => format!("similarity below {t}"),
                None => "different".to_string(),
            }
        } else {
            format!(
                "similarity at least {}",
                self.thresholds[level as usize - 2]
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_has_different_and_two_equal_levels() {
        let c = Comparator::new(Metric::Exact, Some(vec![0.5]));
        assert_eq!(c.num_levels(), 4);
        assert_eq!((c.common_level(), c.top_level()), (2, 3));
        assert_eq!(c.level("a", "a"), (3, Some(1.0)));
        assert_eq!(c.level("a", "b"), (1, Some(0.0)));
        assert_eq!(c.level("", "b"), (MISSING, None));
    }

    #[test]
    fn fuzzy_levels_follow_thresholds() {
        let c = Comparator::new(Metric::JaroWinkler, None);
        assert_eq!(c.num_levels(), 6);
        assert_eq!(c.level("alfa construct", "alfa construct").0, 5);
        assert_eq!(c.level("alfa construct", "alfa constrct").0, 3);
        assert_eq!(c.level("alfa construct", "beta trans").0, 1);
        assert_eq!(c.level("alfa construct", "").0, MISSING);
    }

    #[test]
    fn labels_cover_every_level() {
        let c = Comparator::new(Metric::Levenshtein, Some(vec![0.6, 0.8]));
        let labels: Vec<String> = (0..c.num_levels() as u8)
            .map(|l| c.level_label(l))
            .collect();
        assert_eq!(
            labels,
            [
                "missing",
                "similarity below 0.6",
                "similarity at least 0.6",
                "similarity at least 0.8",
                "equal, on a value many rows share",
                "equal"
            ]
        );
        assert_eq!(
            Comparator::new(Metric::Exact, None).level_label(1),
            "different"
        );
    }
}
