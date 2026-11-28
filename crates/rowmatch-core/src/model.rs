//! The Fellegi-Sunter model: scoring a comparison pattern, and learning its parameters.
//!
//! For every field and level the model holds two probabilities:
//!
//! * `m`: how often the level appears among pairs that are the same entity;
//! * `u`: how often it appears among pairs that are not.
//!
//! A level that is common among matches and rare otherwise (two equal tax ids) is strong
//! evidence; one that is about as common in both (the same big city) is weak. The evidence of a
//! field is `log2(m / u)` bits, the fields are assumed independent given the match status, and
//! the bits add up. Together with the prior `lambda`, the share of pairs that are matches, they
//! give the probability that a pair is a match.
//!
//! No labelled data is needed. The model describes every pair of rows in the table, not only
//! the ones blocking proposed ([`fit_all_pairs`]):
//!
//! * `u` comes from the whole table. Lower levels are measured on random pairs. The number of
//!   pairs with equal values is counted exactly, and the pairs the model takes for matches are
//!   subtracted from it, so an identifier that only duplicates share gets its full weight.
//!   Equal values that many rows share ("unknown", a big city) are counted as a level of their
//!   own, so that they do not cheapen the agreement of rare values, and nothing is subtracted
//!   from that level.
//! * `lambda` is the expected number of matches over the number of all pairs.
//! * `m` is found by expectation-maximization on the candidate pairs. Pairs that blocking did
//!   not propose are taken to be non-matches.
//!
//! Anchoring `u` to the whole table is what keeps the estimate stable. Learning `u` from the
//! candidates as well looks natural, but then nothing says which of the two classes is the
//! matches: a table without duplicates gets an invented class of "matches" made of rows that
//! merely look alike, and the answer changes with the blocking rules. Anchored, such a table
//! gets a `lambda` near zero, and blocking only decides how much work is done.

use serde::Serialize;

/// Bits used per field when a comparison pattern is packed into a `u64`.
pub const BITS_PER_FIELD: u32 = 4;
/// The most fields a pattern can hold.
pub const MAX_FIELDS: usize = (u64::BITS / BITS_PER_FIELD) as usize;
/// The most levels a field can have, level 0 (missing) included.
pub const MAX_LEVELS: usize = 1 << BITS_PER_FIELD;

/// The level of field `field` inside a packed pattern.
#[inline]
pub fn level_of(pattern: u64, field: usize) -> usize {
    ((pattern >> (BITS_PER_FIELD * field as u32)) & (MAX_LEVELS as u64 - 1)) as usize
}

/// Packs one level per field into a pattern.
#[inline]
pub fn pack_levels(levels: impl IntoIterator<Item = u8>) -> u64 {
    levels
        .into_iter()
        .enumerate()
        .fold(0u64, |acc, (field, level)| {
            acc | (u64::from(level) << (BITS_PER_FIELD * field as u32))
        })
}

/// Learned parameters. `m[f][l]` and `u[f][l]` are indexed by field and level; index 0 (missing)
/// is unused and holds 1 so that it never changes a product.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Model {
    /// Estimated share of all pairs of rows that are matches.
    pub lambda: f64,
    pub m: Vec<Vec<f64>>,
    pub u: Vec<Vec<f64>>,
    /// True when at most one field had values that vary, so nothing could corroborate it. Rows
    /// are then matched when that field is equal, and the parameters state that rule instead of
    /// being estimates. See [`equal_means_same`].
    pub equal_only: bool,
    /// EM iterations run.
    pub iterations: usize,
    /// Whether EM stopped because the scores of the patterns stopped changing, rather than at
    /// the iteration limit.
    pub converged: bool,
}

impl Model {
    /// Evidence, in bits, that the prior alone gives for a match. Negative when matches are rare.
    pub fn prior_weight(&self) -> f64 {
        (self.lambda / (1.0 - self.lambda)).log2()
    }

    /// Evidence, in bits, that a field at a level adds. Zero for a missing value.
    pub fn field_weight(&self, field: usize, level: usize) -> f64 {
        if level == 0 {
            0.0
        } else {
            (self.m[field][level] / self.u[field][level]).log2()
        }
    }

    /// Total evidence for a pattern, prior included.
    pub fn weight(&self, pattern: u64) -> f64 {
        (0..self.m.len()).fold(self.prior_weight(), |acc, f| {
            acc + self.field_weight(f, level_of(pattern, f))
        })
    }

    /// The probability that a pair with this pattern is a match.
    pub fn probability(&self, pattern: u64) -> f64 {
        probability_from_weight(self.weight(pattern))
    }
}

/// Converts evidence in bits into a probability: `2^w / (1 + 2^w)`.
pub fn probability_from_weight(weight: f64) -> f64 {
    1.0 / (1.0 + (-weight).exp2())
}

/// Counts of each level per field, turned into probabilities with a small pseudo-count so that
/// a level never seen in the sample does not get probability zero (and an infinite weight).
pub fn level_frequencies(counts: &[Vec<f64>], pseudo_count: f64) -> Vec<Vec<f64>> {
    counts
        .iter()
        .map(|field| {
            let observed = field.len() - 1;
            let total: f64 = field[1..].iter().sum::<f64>() + pseudo_count * observed as f64;
            let mut out = vec![1.0; field.len()];
            for (level, count) in field.iter().enumerate().skip(1) {
                out[level] = (count + pseudo_count) / total;
            }
            out
        })
        .collect()
}

/// The prior on `m`, and its starting point. It encodes one assumption: among matches, higher levels are more
/// likely. Each level gets three times the mass of the one below it.
fn initial_m(levels: &[usize]) -> Vec<Vec<f64>> {
    levels
        .iter()
        .map(|&n| {
            let mut field = vec![1.0; n];
            let total: f64 = (1..n).map(|l| 3f64.powi(l as i32)).sum();
            for (level, value) in field.iter_mut().enumerate().skip(1) {
                *value = 3f64.powi(level as i32) / total;
            }
            field
        })
        .collect()
}

/// What is known about every pair of rows, candidates or not, for one field.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FieldPopulation {
    /// Pairs of rows whose values are equal after normalization and not common, counted
    /// exactly.
    pub equal_pairs: f64,
    /// Pairs of rows whose values are equal and shared by many rows.
    pub common_equal_pairs: f64,
    /// Pairs of rows in which both values are present.
    pub present_pairs: f64,
}

impl FieldPopulation {
    /// Whether the field can tell rows apart: it has values, and they are not all the same.
    pub fn varies(&self) -> bool {
        self.present_pairs >= 1.0 && self.equal_pairs + self.common_equal_pairs < self.present_pairs
    }
}

/// Options for [`fit_all_pairs`].
#[derive(Debug, Clone, Copy)]
pub struct AllPairsOptions {
    pub max_iterations: usize,
    /// Stop when no pattern's match probability moved by more than this in an iteration.
    /// Scores are what the run uses, and unlike `lambda` they settle even when the table has
    /// no duplicates and `lambda` keeps shrinking towards zero.
    pub tolerance: f64,
    /// A first guess of how many pairs of rows are matches. The result does not depend on it
    /// within a few orders of magnitude.
    pub initial_matches: f64,
}

impl Default for AllPairsOptions {
    fn default() -> Self {
        Self {
            max_iterations: 10_000,
            tolerance: 1e-6,
            initial_matches: 1.0,
        }
    }
}

/// How many pairs the prior on `m` is worth. The prior is [`initial_m`]: matches mostly agree.
/// With plenty of matches it does not matter; with few or none it keeps the match class from
/// drifting towards pairs that merely look alike in one field.
const PRIOR_PAIRS: f64 = 10.0;

/// The prior on how often two different entities have equal values in a field: one pair in a
/// hundred, also worth [`PRIOR_PAIRS`] pairs. In a table of any size the counts swamp it. In a
/// table of a handful of rows it stands in for the counts that are not there, and it keeps the
/// estimate above zero for an identifier that no two entities share.
const PRIOR_EQUAL_SHARE: f64 = 0.01;

/// `sampled`, with the shares of the two equal levels replaced and the lower levels scaled to
/// fit.
fn with_equal_shares(sampled: &[f64], common_share: f64, top_share: f64) -> Vec<f64> {
    let top = sampled.len() - 1;
    let common = top - 1;
    let top_share = top_share.clamp(f64::MIN_POSITIVE, 0.5 - 1e-12);
    let common_share = common_share.clamp(f64::MIN_POSITIVE, 0.5 - 1e-12);
    let lower: f64 = sampled[1..common].iter().sum();
    let mut out = vec![1.0; sampled.len()];
    out[top] = top_share;
    out[common] = common_share;
    for level in 1..common {
        out[level] = (1.0 - top_share - common_share) * sampled[level] / lower;
    }
    out
}

/// The lowest `lambda` worth telling apart from zero: a thousandth of a pair.
fn lambda_floor(total_pairs: f64) -> f64 {
    1e-3 / total_pairs.max(1.0)
}

/// Estimates the model of every pair of rows from the candidate pairs.
///
/// `patterns` are the distinct comparison patterns among the candidates with their counts,
/// `sampled_u` the level frequencies of random pairs, `population` the exact counts per field
/// and `total_pairs` the number of pairs of rows in the table.
///
/// Each iteration computes the probability `w` that each pattern is a match, then sets
/// `lambda` to the expected matches over `total_pairs`, `m` to the share of match weight on
/// each level (with a weak prior that matches agree), and the `u` of the equal level to the
/// pairs equal on a rare value that are not expected matches.
pub fn fit_all_pairs(
    patterns: &[(u64, u64)],
    levels: &[usize],
    sampled_u: &[Vec<f64>],
    population: &[FieldPopulation],
    total_pairs: f64,
    options: AllPairsOptions,
) -> Model {
    let prior_m = initial_m(levels);
    // Only the pairs equal on a rare value are taken out of `u` as matches are found. A value
    // that many rows share keeps every one of its pairs: if a placeholder such as "0000000000"
    // sits on six hundred rows, treating those pairs as matches would make the placeholder look
    // like an identifier that only duplicates share, and the six hundred rows one entity.
    let u_for = |field: usize, matched_equal: f64| -> Vec<f64> {
        let pop = population[field];
        if pop.present_pairs < 1.0 {
            return sampled_u[field].clone();
        }
        let share = |pairs: f64| {
            (pairs + PRIOR_PAIRS * PRIOR_EQUAL_SHARE) / (pop.present_pairs + PRIOR_PAIRS)
        };
        with_equal_shares(
            &sampled_u[field],
            share(pop.common_equal_pairs),
            share((pop.equal_pairs - matched_equal).max(0.0)),
        )
    };
    let floor = lambda_floor(total_pairs);
    let mut model = Model {
        lambda: (options.initial_matches / total_pairs.max(1.0)).clamp(floor, 0.5),
        m: prior_m.clone(),
        u: (0..levels.len()).map(|f| u_for(f, 0.0)).collect(),
        equal_only: false,
        iterations: 0,
        converged: false,
    };
    if patterns.is_empty() {
        // Nothing was compared, so nothing was found: what the first iteration would conclude.
        model.lambda = floor;
        model.converged = true;
        return model;
    }

    let mut scores = vec![0.0; patterns.len()];
    for iteration in 1..=options.max_iterations {
        let mut match_mass = 0.0;
        let mut change: f64 = 0.0;
        let mut m_counts: Vec<Vec<f64>> = levels.iter().map(|&n| vec![0.0; n]).collect();
        for (&(pattern, count), score) in patterns.iter().zip(&mut scores) {
            let mut p_match = model.lambda;
            let mut p_non_match = 1.0 - model.lambda;
            for field in 0..levels.len() {
                let level = level_of(pattern, field);
                if level != 0 {
                    p_match *= model.m[field][level];
                    p_non_match *= model.u[field][level];
                }
            }
            let denominator = p_match + p_non_match;
            let w = if denominator > 0.0 {
                p_match / denominator
            } else {
                0.0
            };
            change = change.max((w - *score).abs());
            *score = w;
            let mass = count as f64 * w;
            match_mass += mass;
            for (field, counts) in m_counts.iter_mut().enumerate() {
                let level = level_of(pattern, field);
                if level != 0 {
                    counts[level] += mass;
                }
            }
        }

        model.lambda = (match_mass / total_pairs).clamp(floor, 1.0 - 1e-9);
        for field in 0..levels.len() {
            let counts = &m_counts[field];
            let top = levels[field] - 1;
            let present: f64 = counts[1..].iter().sum();
            for level in 1..=top {
                model.m[field][level] =
                    (counts[level] + PRIOR_PAIRS * prior_m[field][level]) / (present + PRIOR_PAIRS);
            }
            model.u[field] = u_for(field, counts[top]);
        }
        model.iterations = iteration;
        // The first iteration compares against no scores at all.
        if iteration > 1 && change < options.tolerance {
            model.converged = true;
            break;
        }
    }
    model
}

/// The model for a table in which at most one field can be relied on: equal values are the
/// same entity.
///
/// With one field there is nothing to corroborate it. The pairs with equal values could all be
/// coincidences or all be duplicates, and every split in between fits the data equally well, so
/// no estimate exists. This takes the reading a person would: rows with the same value are the
/// same thing, and rows that are merely similar are not. `field` is the one field that counts;
/// the others get no weight. With `None` nothing can be matched.
pub fn equal_means_same(
    patterns: &[(u64, u64)],
    levels: &[usize],
    sampled_u: &[Vec<f64>],
    field: Option<usize>,
    total_pairs: f64,
) -> Model {
    /// Share of matches allowed below the equal levels, and non-match odds of equal values.
    const SLACK: f64 = 1e-3;
    const EQUAL_ODDS_AGAINST: f64 = 1e-12;

    let mut model = Model {
        lambda: lambda_floor(total_pairs),
        m: sampled_u.to_vec(),
        u: sampled_u.to_vec(),
        equal_only: true,
        iterations: 0,
        converged: true,
    };
    let Some(field) = field else {
        return model;
    };
    let top = levels[field] - 1;
    let common = top - 1;
    let equal: u64 = patterns
        .iter()
        .filter(|&&(pattern, _)| level_of(pattern, field) >= common)
        .map(|&(_, count)| count)
        .sum();
    model.lambda = ((equal.max(1) as f64) / total_pairs.max(1.0)).clamp(model.lambda, 0.5);
    let equal_share = EQUAL_ODDS_AGAINST * model.lambda / 2.0;
    model.u[field] = with_equal_shares(&sampled_u[field], equal_share, equal_share);
    // Below the equal levels a match looks like a non-match, only a thousand times rarer, so a
    // similar pair can never score above SLACK, however rare its level.
    for level in 1..common {
        model.m[field][level] = SLACK * model.u[field][level];
    }
    let rest: f64 = 1.0 - model.m[field][1..common].iter().sum::<f64>();
    model.m[field][common] = rest / 2.0;
    model.m[field][top] = rest / 2.0;
    model
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns_round_trip() {
        let pattern = pack_levels([3, 0, 2, 15]);
        assert_eq!(
            (0..4).map(|f| level_of(pattern, f)).collect::<Vec<_>>(),
            [3, 0, 2, 15]
        );
        assert_eq!(level_of(pattern, 4), 0);
    }

    #[test]
    fn probability_and_weight_agree() {
        assert_eq!(probability_from_weight(0.0), 0.5);
        assert!((probability_from_weight(1.0) - 2.0 / 3.0).abs() < 1e-12);
        assert!((probability_from_weight(-1.0) - 1.0 / 3.0).abs() < 1e-12);
        assert!(probability_from_weight(60.0) > 0.999_999);
        assert!(probability_from_weight(-2000.0) == 0.0);
    }

    #[test]
    fn level_frequencies_sum_to_one_and_avoid_zero() {
        let freq = level_frequencies(&[vec![0.0, 90.0, 10.0, 0.0]], 0.5);
        assert_eq!(freq[0][0], 1.0);
        assert!((freq[0][1..].iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(freq[0][3] > 0.0);
    }

    #[test]
    fn missing_values_carry_no_evidence() {
        let model = Model {
            lambda: 0.5,
            m: vec![vec![1.0, 0.1, 0.9]],
            u: vec![vec![1.0, 0.9, 0.1]],
            equal_only: false,
            iterations: 0,
            converged: true,
        };
        assert_eq!(model.weight(pack_levels([0])), 0.0);
        assert!(model.weight(pack_levels([2])) > 3.0);
        assert!(model.weight(pack_levels([1])) < -3.0);
    }

    #[test]
    fn no_candidates_means_nothing_was_found() {
        let population = [FieldPopulation {
            equal_pairs: 3.0,
            common_equal_pairs: 0.0,
            present_pairs: 45.0,
        }];
        let model = fit_all_pairs(
            &[],
            &[4],
            &[vec![1.0, 0.9, 0.05, 0.05]],
            &population,
            45.0,
            AllPairsOptions::default(),
        );
        assert!(model.converged);
        assert!(model.probability(pack_levels([3])) < 0.01);
    }

    /// A table of a hundred million pairs, two in a thousand of them matches, with three fields
    /// that are independent among the non-matches. EM has no `u` to start from except the
    /// counts of the whole table, which include the matches, and should still find the mixture.
    /// Levels: 1 different, 2 equal on a common value (unused here), 3 equal.
    #[test]
    fn all_pairs_em_recovers_a_known_mixture() {
        let total: f64 = 100_000_000.0;
        let lambda: f64 = 0.002;
        let m: [f64; 3] = [0.9, 0.8, 0.7];
        let u: [f64; 3] = [0.0004, 0.0008, 0.02];
        let mut patterns = Vec::new();
        let mut equal = [0.0; 3];
        for code in 0..8u8 {
            let agrees = [code & 1 == 1, (code >> 1) & 1 == 1, (code >> 2) & 1 == 1];
            let p = |agree: [f64; 3]| -> f64 {
                (0..3)
                    .map(|f| if agrees[f] { agree[f] } else { 1.0 - agree[f] })
                    .product()
            };
            let count = (total * (lambda * p(m) + (1.0 - lambda) * p(u))).round();
            patterns.push((
                pack_levels(agrees.map(|agree| if agree { 3 } else { 1 })),
                count as u64,
            ));
            for field in 0..3 {
                if agrees[field] {
                    equal[field] += count;
                }
            }
        }
        let population: Vec<FieldPopulation> = equal
            .iter()
            .map(|&equal_pairs| FieldPopulation {
                equal_pairs,
                common_equal_pairs: 0.0,
                present_pairs: total,
            })
            .collect();
        let sampled = vec![vec![1.0, 0.99, 0.005, 0.005]; 3];
        let model = fit_all_pairs(
            &patterns,
            &[4, 4, 4],
            &sampled,
            &population,
            total,
            AllPairsOptions::default(),
        );
        assert!(model.converged, "{} iterations", model.iterations);
        assert!(
            (model.lambda / lambda - 1.0).abs() < 0.05,
            "lambda = {}",
            model.lambda
        );
        for field in 0..3 {
            assert!(
                (model.m[field][3] - m[field]).abs() < 0.02,
                "m{field} = {}",
                model.m[field][3]
            );
            assert!(
                (model.u[field][3] / u[field] - 1.0).abs() < 0.05,
                "u{field} = {}",
                model.u[field][3]
            );
        }
    }

    /// Fields that agree exactly as often as chance predicts hold no matches.
    #[test]
    fn all_pairs_em_finds_nothing_in_independent_fields() {
        let total: f64 = 10_000_000.0;
        let agree: [f64; 2] = [0.01, 0.02];
        let mut patterns = Vec::new();
        for a in [1u8, 3] {
            for b in [1u8, 3] {
                let pa = if a == 3 { agree[0] } else { 1.0 - agree[0] };
                let pb = if b == 3 { agree[1] } else { 1.0 - agree[1] };
                patterns.push((pack_levels([a, b]), (total * pa * pb).round() as u64));
            }
        }
        let population: Vec<FieldPopulation> = agree
            .iter()
            .map(|&share| FieldPopulation {
                equal_pairs: total * share,
                common_equal_pairs: 0.0,
                present_pairs: total,
            })
            .collect();
        let sampled: Vec<Vec<f64>> = agree
            .iter()
            .map(|&a| vec![1.0, 1.0 - a, a / 2.0, a / 2.0])
            .collect();
        let model = fit_all_pairs(
            &patterns,
            &[4, 4],
            &sampled,
            &population,
            total,
            AllPairsOptions::default(),
        );
        assert!(model.converged);
        assert!(model.probability(pack_levels([3, 3])) < 0.5);
    }

    /// A value that many rows share is a level of its own: however many pairs agree on it, the
    /// agreement of rare values keeps its weight.
    #[test]
    fn common_values_do_not_cheapen_rare_ones() {
        let total: f64 = 10_000_000.0;
        let patterns = [
            (pack_levels([3, 3]), 5_000),
            (pack_levels([3, 1]), 40),
            (pack_levels([1, 3]), 60),
            (pack_levels([1, 1]), 3_000_000),
        ];
        let fit = |common_pairs: f64| {
            let population = [
                FieldPopulation {
                    equal_pairs: 5_040.0,
                    common_equal_pairs: common_pairs,
                    present_pairs: total,
                },
                FieldPopulation {
                    equal_pairs: 5_060.0,
                    common_equal_pairs: 0.0,
                    present_pairs: total,
                },
            ];
            let sampled = vec![vec![1.0, 0.99, 0.005, 0.005]; 2];
            fit_all_pairs(
                &patterns,
                &[4, 4],
                &sampled,
                &population,
                total,
                AllPairsOptions::default(),
            )
        };
        let (without, with) = (fit(0.0), fit(125_000.0));
        assert!((without.field_weight(0, 3) - with.field_weight(0, 3)).abs() < 0.1);
        assert!(with.field_weight(0, 2) < with.field_weight(0, 3) - 5.0);
    }

    /// Levels: 1 different, 2 similar, 3 equal on a common value, 4 equal.
    #[test]
    fn with_one_field_equal_values_match_and_similar_ones_do_not() {
        let patterns = [
            (pack_levels([4]), 40),
            (pack_levels([2]), 300),
            (pack_levels([1]), 9000),
        ];
        let sampled = vec![vec![1.0, 0.98, 0.015, 0.0025, 0.0025]];
        let model = equal_means_same(&patterns, &[5], &sampled, Some(0), 1e8);
        assert!(model.equal_only && model.converged);
        // Above any threshold a configuration may ask for.
        assert!(model.probability(pack_levels([4])) > 0.999_999_999);
        assert!(model.probability(pack_levels([3])) > 0.999_999_999);
        assert!(model.probability(pack_levels([2])) < 0.01);
        assert!(model.probability(pack_levels([1])) < 0.01);
        assert!((model.probability(pack_levels([0])) - model.lambda).abs() < 1e-12);

        let nothing = equal_means_same(&patterns, &[5], &sampled, None, 1e8);
        assert!(nothing.probability(pack_levels([4])) < 1e-6);
    }

    /// When most pairs are equal, lambda is large; a similar pair must still not match, however
    /// rare its level is among random pairs.
    #[test]
    fn the_one_field_rule_never_matches_similar_values() {
        let patterns = [(pack_levels([4]), 80_000), (pack_levels([2]), 1)];
        let sampled = vec![vec![1.0, 0.59998, 0.00002, 0.2, 0.2]];
        let model = equal_means_same(&patterns, &[5], &sampled, Some(0), 500_000.0);
        assert!(model.lambda > 0.1);
        assert!(model.probability(pack_levels([2])) < 0.01);
    }
}
