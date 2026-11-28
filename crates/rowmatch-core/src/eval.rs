//! Measuring a clustering against the truth, when the truth is known.

use rustc_hash::FxHashMap;
use serde::Serialize;

/// Pairwise quality of a clustering.
///
/// Every pair of rows put in the same cluster is a predicted match. `precision` is the share of
/// predicted matches that are real; `recall` the share of real matches that were predicted.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct PairwiseScore {
    pub true_pairs: u64,
    pub predicted_pairs: u64,
    pub correct_pairs: u64,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
}

fn pairs_in(sizes: impl Iterator<Item = u64>) -> u64 {
    sizes.map(|n| n * n.saturating_sub(1) / 2).sum()
}

/// Compares predicted cluster ids with true entity ids, row by row.
///
/// With nothing predicted, precision is 1 (no wrong claims); with nothing to find, recall is 1.
pub fn pairwise_score<P, T>(predicted: &[P], truth: &[T]) -> PairwiseScore
where
    P: std::hash::Hash + Eq,
    T: std::hash::Hash + Eq,
{
    assert_eq!(
        predicted.len(),
        truth.len(),
        "one predicted id and one true id per row"
    );
    let mut by_predicted: FxHashMap<&P, u64> = FxHashMap::default();
    let mut by_truth: FxHashMap<&T, u64> = FxHashMap::default();
    let mut by_both: FxHashMap<(&P, &T), u64> = FxHashMap::default();
    for (p, t) in predicted.iter().zip(truth) {
        *by_predicted.entry(p).or_default() += 1;
        *by_truth.entry(t).or_default() += 1;
        *by_both.entry((p, t)).or_default() += 1;
    }
    let predicted_pairs = pairs_in(by_predicted.values().copied());
    let true_pairs = pairs_in(by_truth.values().copied());
    let correct_pairs = pairs_in(by_both.values().copied());
    let precision = if predicted_pairs == 0 {
        1.0
    } else {
        correct_pairs as f64 / predicted_pairs as f64
    };
    let recall = if true_pairs == 0 {
        1.0
    } else {
        correct_pairs as f64 / true_pairs as f64
    };
    let f1 = if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    };
    PairwiseScore {
        true_pairs,
        predicted_pairs,
        correct_pairs,
        precision,
        recall,
        f1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perfect_clustering() {
        let score = pairwise_score(&[0, 0, 2, 3, 3, 3], &["a", "a", "b", "c", "c", "c"]);
        assert_eq!(
            (score.true_pairs, score.predicted_pairs, score.correct_pairs),
            (4, 4, 4)
        );
        assert_eq!((score.precision, score.recall, score.f1), (1.0, 1.0, 1.0));
    }

    #[test]
    fn over_merging_costs_precision_and_splitting_costs_recall() {
        let merged = pairwise_score(&[0, 0, 0, 0], &["a", "a", "b", "b"]);
        assert_eq!((merged.correct_pairs, merged.predicted_pairs), (2, 6));
        assert_eq!(merged.recall, 1.0);
        assert!((merged.precision - 1.0 / 3.0).abs() < 1e-12);

        let split = pairwise_score(&[0, 1, 2, 3], &["a", "a", "b", "b"]);
        assert_eq!((split.precision, split.recall, split.f1), (1.0, 0.0, 0.0));
    }

    #[test]
    fn nothing_to_find() {
        let score = pairwise_score(&[0, 1, 2], &[10, 11, 12]);
        assert_eq!((score.precision, score.recall), (1.0, 1.0));
    }
}
