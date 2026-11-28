//! The whole run: normalize, block, compare, learn, score, cluster.

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Serialize;

use crate::blocking::{self, KeyPart, Rule};
use crate::cluster::cohesive_clusters;
use crate::compare::{Comparator, Metric};
use crate::config::{BlockingConfig, Config, KeyConfig};
use crate::error::{Error, Result};
use crate::model::{self, AllPairsOptions, FieldPopulation, Model};
use crate::normalize::Normalizer;
use crate::rng::SplitMix64;
use crate::table::Table;

/// Pseudo-count per level when `u` is measured on random pairs.
const U_PSEUDO_COUNT: f64 = 0.5;

/// A configured deduplication, ready to run on tables.
#[derive(Debug, Clone)]
pub struct Deduper {
    config: Config,
}

/// A pair of rows and how sure the model is that they are the same entity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ScoredPair {
    /// The lower row index.
    pub a: u32,
    /// The higher row index.
    pub b: u32,
    pub probability: f64,
}

/// Numbers that describe a run.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Stats {
    pub rows: usize,
    /// Every pair of rows there is: `rows * (rows - 1) / 2`.
    pub total_pairs: u64,
    /// Pairs that blocking let through and that were actually compared.
    pub candidate_pairs: usize,
    /// Distinct comparison patterns among the candidates.
    pub distinct_patterns: usize,
    /// Blocks skipped for being larger than `max_block_size`.
    pub oversized_blocks: usize,
    /// Pairs at or above the match threshold.
    pub matched_pairs: usize,
    /// Matched pairs whose rows are in different clusters all the same: the clusters they would
    /// have joined have too few matches between them (see `cohesion`).
    pub unfollowed_matches: usize,
    /// Distinct entities found: clusters, counting rows that matched nothing.
    pub clusters: usize,
    /// Clusters with more than one row.
    pub duplicate_clusters: usize,
    /// Rows that belong to a cluster with more than one row.
    pub duplicate_rows: usize,
    pub largest_cluster: usize,
}

/// One field of an [`Explanation`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FieldExplanation {
    pub column: String,
    pub value_a: String,
    pub value_b: String,
    pub normalized_a: String,
    pub normalized_b: String,
    /// Absent when a value is missing.
    pub similarity: Option<f64>,
    pub level: String,
    /// How often this level appears among matches. Absent when a value is missing.
    pub m: Option<f64>,
    /// How often this level appears among non-matches. Absent when a value is missing.
    pub u: Option<f64>,
    /// Evidence in bits: positive supports a match, negative argues against, zero says nothing.
    pub weight: f64,
}

/// Why two rows did or did not match.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Explanation {
    pub row_a: usize,
    pub row_b: usize,
    pub probability: f64,
    /// `prior_weight` plus the weight of every field.
    pub weight: f64,
    /// Evidence from the prior alone: how rare matches are among the pairs the model describes.
    pub prior_weight: f64,
    pub threshold: f64,
    /// Whether the run matched these two rows directly: they were compared and scored at or
    /// above the threshold.
    pub is_match: bool,
    /// True when the score is high enough for the pair to have been kept, yet blocking never
    /// proposed it, so the run did not compare these rows. The usual reasons are a block larger
    /// than `max_block_size` and blocking rules that do not cover the fields these rows share.
    pub not_compared: bool,
    /// Whether the two rows ended up in the same cluster, possibly through other rows.
    pub same_cluster: bool,
    pub fields: Vec<FieldExplanation>,
}

/// A value is common when more rows than this share it. Two rows agreeing on such a value is
/// weaker evidence than two rows agreeing on a rare one, so it is a comparison level of its
/// own. The line is the same one that decides whether a field is selective enough to block on.
const COMMON_VALUE_ROWS: u64 = MAX_ROWS_PER_KEY as u64;

/// A field has to be filled in for at least this share of the pairs of rows to corroborate
/// another field: about one row in seven. Below that, almost no pair can be checked against it.
const MIN_PRESENT_SHARE: f64 = 0.02;

#[derive(Debug, Clone)]
struct PreparedField {
    column: String,
    comparator: Comparator,
    raw: Vec<String>,
    normalized: Vec<String>,
    /// For every row, whether its value is shared by more than [`COMMON_VALUE_ROWS`] rows.
    common: Vec<bool>,
}

impl PreparedField {
    fn new(
        column: String,
        comparator: Comparator,
        raw: Vec<String>,
        normalized: Vec<String>,
    ) -> Self {
        let mut occurrences: FxHashMap<&str, u64> = FxHashMap::default();
        for value in normalized.iter().filter(|v| !v.is_empty()) {
            *occurrences.entry(value.as_str()).or_default() += 1;
        }
        let common = normalized
            .iter()
            .map(|value| {
                occurrences
                    .get(value.as_str())
                    .is_some_and(|&n| n > COMMON_VALUE_ROWS)
            })
            .collect();
        Self {
            column,
            comparator,
            raw,
            normalized,
            common,
        }
    }

    /// The comparison level of two rows, and their similarity when both values are present.
    fn level(&self, a: usize, b: usize) -> (u8, Option<f64>) {
        let (level, similarity) = self
            .comparator
            .level(&self.normalized[a], &self.normalized[b]);
        if level == self.comparator.top_level() && self.common[a] {
            (self.comparator.common_level(), similarity)
        } else {
            (level, similarity)
        }
    }
}

/// The result of a run.
#[derive(Debug, Clone)]
pub struct Dedupe {
    /// One id per row. Rows with the same id are the same entity; the id is the lowest row
    /// index of the cluster.
    pub cluster_ids: Vec<u32>,
    /// Compared pairs at or above `keep_pairs_above` (or the threshold, if that is lower),
    /// ordered by row indices.
    pub pairs: Vec<ScoredPair>,
    pub model: Model,
    pub stats: Stats,
    threshold: f64,
    /// The lowest probability a compared pair needed to be kept in `pairs`.
    kept_from: f64,
    fields: Vec<PreparedField>,
}

impl Deduper {
    /// Fails if the configuration is invalid.
    pub fn new(config: Config) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Finds the rows of `table` that describe the same entity.
    pub fn dedupe(&self, table: &Table) -> Result<Dedupe> {
        let config = &self.config;
        let n = table.n_rows();

        let fields: Vec<PreparedField> = config
            .fields
            .iter()
            .map(|field| {
                let raw = table.column(&field.column)?.to_vec();
                let normalized = raw.par_iter().map(|v| field.normalize.apply(v)).collect();
                Ok(PreparedField::new(
                    field.column.clone(),
                    Comparator::new(field.compare, field.thresholds.clone()),
                    raw,
                    normalized,
                ))
            })
            .collect::<Result<_>>()?;

        // Blocking may use columns that are not compared; those get the plain text normalizer.
        let blocking = if config.blocking.is_empty() {
            default_blocking(&fields)
        } else {
            config.blocking.clone()
        };
        let mut extra: Vec<(String, Vec<String>)> = Vec::new();
        for rule in &blocking {
            let columns = rule
                .keys
                .iter()
                .map(|k| &k.column)
                .chain(&rule.tokens)
                .chain(&rule.minhash);
            for column in columns {
                let known = fields.iter().any(|f| &f.column == column)
                    || extra.iter().any(|(c, _)| c == column);
                if !known {
                    let values = table
                        .column(column)?
                        .par_iter()
                        .map(|v| Normalizer::Text.apply(v))
                        .collect();
                    extra.push((column.clone(), values));
                }
            }
        }
        let lookup = |column: &str| -> &[String] {
            fields
                .iter()
                .find(|f| f.column == column)
                .map(|f| f.normalized.as_slice())
                .or_else(|| {
                    extra
                        .iter()
                        .find(|(c, _)| c == column)
                        .map(|(_, v)| v.as_slice())
                })
                .expect("every blocking column was prepared above")
        };
        let rules: Vec<Rule<'_>> = blocking
            .iter()
            .map(|rule| {
                if let Some(column) = &rule.tokens {
                    Rule::Tokens(lookup(column))
                } else if let Some(column) = &rule.minhash {
                    Rule::MinHash {
                        values: lookup(column),
                        bands: rule.bands,
                        rows: rule.rows,
                    }
                } else {
                    Rule::Keys(
                        rule.keys
                            .iter()
                            .map(|k| KeyPart {
                                values: lookup(&k.column),
                                prefix: k.prefix,
                            })
                            .collect(),
                    )
                }
            })
            .collect();

        let candidates = blocking::candidate_pairs(&rules, config.max_block_size);
        let pattern_of = |a: usize, b: usize| -> u64 {
            model::pack_levels(fields.iter().map(|f| f.level(a, b).0))
        };
        let patterns: Vec<u64> = candidates
            .pairs
            .par_iter()
            .map(|&pair| {
                let (a, b) = blocking::unpack(pair);
                pattern_of(a as usize, b as usize)
            })
            .collect();

        // The model learns from the pairs that selective blocks proposed; see
        // `blocking::LEARN_BLOCK_SIZE`. Every candidate is scored all the same.
        let mut counts: FxHashMap<u64, u64> = FxHashMap::default();
        match &candidates.selective {
            None => {
                for &pattern in &patterns {
                    *counts.entry(pattern).or_default() += 1;
                }
            }
            Some(selective) => {
                // Both lists are sorted, so one walk finds the selective pairs among all.
                let mut wanted = selective.iter().copied().peekable();
                for (&pair, &pattern) in candidates.pairs.iter().zip(&patterns) {
                    if wanted.next_if_eq(&pair).is_some() {
                        *counts.entry(pattern).or_default() += 1;
                    }
                }
            }
        }
        // Sorted so that floating-point sums in EM run in the same order on every run.
        let mut distinct: Vec<(u64, u64)> = counts.into_iter().collect();
        distinct.sort_unstable();

        let levels: Vec<usize> = fields.iter().map(|f| f.comparator.num_levels()).collect();
        let total_pairs = (n as u64) * (n as u64).saturating_sub(1) / 2;
        let u = measure_u(n, total_pairs, &levels, config, &pattern_of);
        let population = field_populations(&fields);
        // A field can back another one up only if it tells rows apart and is filled in often
        // enough for pairs to be checked against it.
        let reliable: Vec<usize> = (0..fields.len())
            .filter(|&f| {
                population[f].varies()
                    && population[f].present_pairs >= MIN_PRESENT_SHARE * total_pairs as f64
            })
            .collect();
        let model = if reliable.len() <= 1 {
            // Nothing can corroborate a single field: see `model::equal_means_same`.
            let field = reliable
                .first()
                .copied()
                .or_else(|| population.iter().position(|p| p.varies()))
                .or_else(|| population.iter().position(|p| p.present_pairs >= 1.0));
            model::equal_means_same(&distinct, &levels, &u, field, total_pairs as f64)
        } else {
            model::fit_all_pairs(
                &distinct,
                &levels,
                &u,
                &population,
                total_pairs as f64,
                AllPairsOptions {
                    // Roughly one duplicate for every four rows; the fit is not sensitive to it.
                    initial_matches: (0.25 * n as f64).max(1.0),
                    ..AllPairsOptions::default()
                },
            )
        };

        let kept_from = config.keep_pairs_above.min(config.threshold);
        // Every pattern among the candidates, including those the model did not learn from.
        let mut probability: FxHashMap<u64, f64> = FxHashMap::default();
        for &pattern in &patterns {
            probability
                .entry(pattern)
                .or_insert_with(|| model.probability(pattern));
        }
        let pairs: Vec<ScoredPair> = candidates
            .pairs
            .iter()
            .zip(&patterns)
            .filter_map(|(&pair, pattern)| {
                let probability = probability[pattern];
                (probability >= kept_from).then(|| {
                    let (a, b) = blocking::unpack(pair);
                    ScoredPair { a, b, probability }
                })
            })
            .collect();
        let matches: Vec<(u32, u32, f64)> = pairs
            .iter()
            .filter(|p| p.probability >= config.threshold)
            .map(|p| (p.a, p.b, p.probability))
            .collect();
        let matched_pairs = matches.len();
        let cluster_ids = cohesive_clusters(n, &matches, config.cohesion);
        let unfollowed_matches = matches
            .iter()
            .filter(|&&(a, b, _)| cluster_ids[a as usize] != cluster_ids[b as usize])
            .count();

        let mut sizes: FxHashMap<u32, usize> = FxHashMap::default();
        for &id in &cluster_ids {
            *sizes.entry(id).or_default() += 1;
        }
        let stats = Stats {
            rows: n,
            total_pairs,
            candidate_pairs: candidates.pairs.len(),
            distinct_patterns: distinct.len(),
            oversized_blocks: candidates.oversized_blocks,
            matched_pairs,
            unfollowed_matches,
            clusters: sizes.len(),
            duplicate_clusters: sizes.values().filter(|&&s| s > 1).count(),
            duplicate_rows: sizes.values().filter(|&&s| s > 1).sum(),
            largest_cluster: sizes.values().copied().max().unwrap_or(0),
        };

        Ok(Dedupe {
            cluster_ids,
            pairs,
            model,
            stats,
            threshold: config.threshold,
            kept_from,
            fields,
        })
    }
}

/// A field is blocked on by default only if a value is shared by at most this many rows on
/// average.
const MAX_ROWS_PER_KEY: usize = 20;

/// Blocking rules for a configuration that gives none.
///
/// A field is used when its values are selective: at most [`MAX_ROWS_PER_KEY`] rows per
/// distinct value on average, like a name or a tax id. Fuzzy fields then get MinHash and
/// `exact` fields a key rule. A category such as a city is left out whatever its metric:
/// blocking on it would propose every pair of rows in the same city, a flood of candidates
/// that costs time and finds nothing the other rules miss.
fn default_blocking(fields: &[PreparedField]) -> Vec<BlockingConfig> {
    let mut rules: Vec<BlockingConfig> = fields
        .iter()
        .filter_map(|field| {
            let present: Vec<&str> = field
                .normalized
                .iter()
                .map(String::as_str)
                .filter(|v| !v.is_empty())
                .collect();
            let distinct: FxHashSet<&str> = present.iter().copied().collect();
            if present.is_empty() || distinct.len() * MAX_ROWS_PER_KEY < present.len() {
                return None;
            }
            Some(if field.comparator.metric == Metric::Exact {
                BlockingConfig::keys(vec![KeyConfig {
                    column: field.column.clone(),
                    prefix: None,
                }])
            } else {
                BlockingConfig::minhash(field.column.clone())
            })
        })
        .collect();
    if rules.is_empty() {
        // Only categories to go on: require all of them to agree at once. A field without any
        // value is left out, or no row would have a key.
        let keys: Vec<KeyConfig> = fields
            .iter()
            .filter(|f| f.normalized.iter().any(|v| !v.is_empty()))
            .map(|f| KeyConfig {
                column: f.column.clone(),
                prefix: None,
            })
            .collect();
        if !keys.is_empty() {
            rules.push(BlockingConfig::keys(keys));
        }
    }
    rules
}

/// Counts, for every field, the pairs of rows with both values present and those with equal
/// values, common and not. All follow from how often each value occurs, so no pair is
/// enumerated.
fn field_populations(fields: &[PreparedField]) -> Vec<FieldPopulation> {
    fields
        .par_iter()
        .map(|field| {
            let mut occurrences: FxHashMap<&str, u64> = FxHashMap::default();
            for value in field.normalized.iter().filter(|v| !v.is_empty()) {
                *occurrences.entry(value.as_str()).or_default() += 1;
            }
            let present: u64 = occurrences.values().sum();
            let pairs = |count: u64| count * (count - 1) / 2;
            let (mut equal, mut common_equal) = (0u64, 0u64);
            for &count in occurrences.values() {
                if count > COMMON_VALUE_ROWS {
                    common_equal += pairs(count);
                } else {
                    equal += pairs(count);
                }
            }
            FieldPopulation {
                equal_pairs: equal as f64,
                common_equal_pairs: common_equal as f64,
                present_pairs: (present * present.saturating_sub(1) / 2) as f64,
            }
        })
        .collect()
}

/// Measures the level frequencies of random pairs of rows.
///
/// In any realistic table a random pair is almost never the same entity, so the level
/// frequencies of random pairs are the non-match frequencies. When the table is small enough,
/// every pair is used instead of a sample.
fn measure_u(
    n: usize,
    total_pairs: u64,
    levels: &[usize],
    config: &Config,
    pattern_of: &(impl Fn(usize, usize) -> u64 + Sync),
) -> Vec<Vec<f64>> {
    let sample: Vec<(usize, usize)> = if total_pairs <= config.u_sample_pairs as u64 {
        (0..n)
            .flat_map(|a| (a + 1..n).map(move |b| (a, b)))
            .collect()
    } else {
        let mut rng = SplitMix64::new(config.seed);
        (0..config.u_sample_pairs)
            .map(|_| {
                let a = rng.below(n as u64) as usize;
                // Drawing from the other n - 1 rows keeps `b` uniform and different from `a`.
                let b = (a + 1 + rng.below(n as u64 - 1) as usize) % n;
                (a, b)
            })
            .collect()
    };
    let patterns: Vec<u64> = sample.par_iter().map(|&(a, b)| pattern_of(a, b)).collect();
    let mut counts: Vec<Vec<f64>> = levels.iter().map(|&l| vec![0.0; l]).collect();
    for pattern in patterns {
        for (field, field_counts) in counts.iter_mut().enumerate() {
            field_counts[model::level_of(pattern, field)] += 1.0;
        }
    }
    model::level_frequencies(&counts, U_PSEUDO_COUNT)
}

impl Dedupe {
    /// The probability at or above which a pair counts as a match.
    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    /// Breaks the score of two different rows down by field.
    ///
    /// Works for any two rows, including pairs that blocking never proposed: the answer to
    /// "why were these not matched?" is often that they were never compared, which
    /// [`Explanation::not_compared`] reports.
    pub fn explain(&self, row_a: usize, row_b: usize) -> Result<Explanation> {
        let rows = self.cluster_ids.len();
        for row in [row_a, row_b] {
            if row >= rows {
                return Err(Error::RowOutOfRange { row, rows });
            }
        }
        if row_a == row_b {
            return Err(Error::SameRow(row_a));
        }
        let prior_weight = self.model.prior_weight();
        let mut weight = prior_weight;
        let fields = self
            .fields
            .iter()
            .enumerate()
            .map(|(index, field)| {
                let (a, b) = (&field.normalized[row_a], &field.normalized[row_b]);
                let (level, similarity) = field.level(row_a, row_b);
                let field_weight = self.model.field_weight(index, level as usize);
                weight += field_weight;
                let present = level != crate::compare::MISSING;
                FieldExplanation {
                    column: field.column.clone(),
                    value_a: field.raw[row_a].clone(),
                    value_b: field.raw[row_b].clone(),
                    normalized_a: a.clone(),
                    normalized_b: b.clone(),
                    similarity,
                    level: field.comparator.level_label(level),
                    m: present.then(|| self.model.m[index][level as usize]),
                    u: present.then(|| self.model.u[index][level as usize]),
                    weight: field_weight,
                }
            })
            .collect();
        let probability = model::probability_from_weight(weight);
        // `pairs` is ordered by (a, b) and holds every compared pair that scored `kept_from` or
        // more, so a pair with such a score that is not in it was never compared.
        let key = (row_a.min(row_b) as u32, row_a.max(row_b) as u32);
        let compared = self
            .pairs
            .binary_search_by_key(&key, |p| (p.a, p.b))
            .is_ok();
        Ok(Explanation {
            row_a,
            row_b,
            probability,
            weight,
            prior_weight,
            threshold: self.threshold,
            is_match: compared && probability >= self.threshold,
            not_compared: !compared && probability >= self.kept_from,
            same_cluster: self.cluster_ids[row_a] == self.cluster_ids[row_b],
            fields,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::FieldConfig;

    fn table(rows: &[[&str; 3]]) -> Table {
        Table::from_rows(
            vec!["name".into(), "city".into(), "tax_id".into()],
            rows.iter()
                .map(|r| r.iter().map(|v| v.to_string()).collect())
                .collect(),
        )
        .unwrap()
    }

    fn config() -> Config {
        Config::new(vec![
            FieldConfig::new("name", Metric::JaroWinkler).normalize(Normalizer::Company),
            FieldConfig::new("city", Metric::Exact),
            FieldConfig::new("tax_id", Metric::Exact).normalize(Normalizer::Digits),
        ])
    }

    #[test]
    fn unknown_column_is_reported_by_name() {
        let mut config = config();
        config.fields.push(FieldConfig::new("phone", Metric::Exact));
        let err = Deduper::new(config)
            .unwrap()
            .dedupe(&table(&[["a", "b", "c"]]))
            .unwrap_err();
        assert_eq!(err, Error::MissingColumn("phone".into()));

        let mut config = self::config();
        config.blocking.push(BlockingConfig::keys(vec![KeyConfig {
            column: "country".into(),
            prefix: None,
        }]));
        let err = Deduper::new(config)
            .unwrap()
            .dedupe(&table(&[["a", "b", "c"]]))
            .unwrap_err();
        assert_eq!(err, Error::MissingColumn("country".into()));
    }

    #[test]
    fn default_blocking_uses_identifiers_but_not_categories() {
        let rows: Vec<[String; 3]> = (0..100)
            .map(|i| {
                [
                    format!("Firma {i}"),
                    format!("Oras {}", i % 3),
                    format!("{}", 500 + i),
                ]
            })
            .collect();
        let rows: Vec<[&str; 3]> = rows
            .iter()
            .map(|r| [r[0].as_str(), r[1].as_str(), r[2].as_str()])
            .collect();
        let table = table(&rows);
        let fields: Vec<PreparedField> = config()
            .fields
            .iter()
            .map(|f| {
                PreparedField::new(
                    f.column.clone(),
                    Comparator::new(f.compare, None),
                    Vec::new(),
                    table
                        .column(&f.column)
                        .unwrap()
                        .iter()
                        .map(|v| f.normalize.apply(v))
                        .collect(),
                )
            })
            .collect();
        let rules = default_blocking(&fields);
        assert_eq!(rules.len(), 2);
        assert_eq!(rules[0].minhash.as_deref(), Some("name"));
        assert_eq!(
            rules[1].keys,
            [KeyConfig {
                column: "tax_id".into(),
                prefix: None
            }]
        );

        // With nothing but categories, all of them must agree.
        let only_city = default_blocking(&fields[1..2]);
        assert_eq!(only_city.len(), 1);
        assert_eq!(only_city[0].keys.len(), 1);
    }

    #[test]
    fn empty_and_single_row_tables_work() {
        let deduper = Deduper::new(config()).unwrap();
        let empty = deduper.dedupe(&table(&[])).unwrap();
        assert!(empty.cluster_ids.is_empty());
        assert_eq!(empty.stats.clusters, 0);
        let one = deduper
            .dedupe(&table(&[["Alfa SRL", "Cluj", "123"]]))
            .unwrap();
        assert_eq!(one.cluster_ids, [0]);
        assert_eq!(one.stats.total_pairs, 0);
    }

    #[test]
    fn explain_adds_up_and_checks_rows() {
        let rows: Vec<[String; 3]> = (0..200)
            .map(|i| {
                [
                    format!("Firma {i:03} Construct SRL"),
                    format!("Oras {}", i % 7),
                    format!("{}", 1000 + i),
                ]
            })
            .collect();
        let mut rows: Vec<[&str; 3]> = rows
            .iter()
            .map(|r| [r[0].as_str(), r[1].as_str(), r[2].as_str()])
            .collect();
        rows.push(["S.C. FIRMA 005 CONSTRUCT S.R.L.", "oras 5", "RO 1005"]);
        let result = Deduper::new(config())
            .unwrap()
            .dedupe(&table(&rows))
            .unwrap();

        let explanation = result.explain(5, 200).unwrap();
        let sum: f64 =
            explanation.prior_weight + explanation.fields.iter().map(|f| f.weight).sum::<f64>();
        assert!((sum - explanation.weight).abs() < 1e-9);
        assert_eq!(explanation.fields[0].normalized_b, "firma 005 construct");
        assert_eq!(explanation.fields[2].normalized_b, "1005");
        assert_eq!(explanation.fields[2].level, "equal");
        assert!(explanation.is_match && explanation.same_cluster);
        assert_eq!(result.cluster_ids[200], 5);

        let other = result.explain(5, 6).unwrap();
        assert!(!other.is_match && !other.same_cluster && !other.not_compared);
        assert_eq!(
            result.explain(5, 999),
            Err(Error::RowOutOfRange {
                row: 999,
                rows: 201
            })
        );
        assert_eq!(result.explain(5, 5), Err(Error::SameRow(5)));
    }

    /// Two rows that the model would match but that no blocking rule proposes: the explanation
    /// must agree with the clusters (no match was made) and say why.
    #[test]
    fn explain_tells_a_pair_that_was_never_compared() {
        let rows: Vec<[String; 3]> = (0..300)
            .map(|i| {
                [
                    format!("Firma {i:03} Construct SRL"),
                    format!("Oras {}", i % 7),
                    format!("{}", 1000 + i),
                ]
            })
            .collect();
        let mut rows: Vec<[&str; 3]> = rows
            .iter()
            .map(|r| [r[0].as_str(), r[1].as_str(), r[2].as_str()])
            .collect();
        rows.push(["Firma 005 Construct", "Oras 5", "1005"]);
        rows.push(["Firma 006 Construct", "Oras 6", ""]);
        let mut config = config();
        // Only rows with the same tax id are compared, so row 301 meets nobody.
        config.blocking = vec![BlockingConfig::keys(vec![KeyConfig {
            column: "tax_id".into(),
            prefix: None,
        }])];
        let result = Deduper::new(config).unwrap().dedupe(&table(&rows)).unwrap();

        let compared = result.explain(5, 300).unwrap();
        assert!(compared.is_match && compared.same_cluster && !compared.not_compared);

        let missed = result.explain(6, 301).unwrap();
        assert!(missed.probability >= 0.5, "{}", missed.probability);
        assert!(!missed.is_match && !missed.same_cluster);
        assert!(missed.not_compared);
    }

    #[test]
    fn a_single_varying_field_matches_on_equality() {
        // The city is the same everywhere and the tax id is never filled in.
        let rows: Vec<[String; 3]> = (0..60)
            .map(|i| [format!("Firma {:02}", i % 50), "Cluj".into(), String::new()])
            .collect();
        let rows: Vec<[&str; 3]> = rows
            .iter()
            .map(|r| [r[0].as_str(), r[1].as_str(), r[2].as_str()])
            .collect();
        let result = Deduper::new(config())
            .unwrap()
            .dedupe(&table(&rows))
            .unwrap();
        assert!(result.model.equal_only);
        assert_eq!(result.stats.clusters, 50);
        assert_eq!(result.stats.duplicate_clusters, 10);
        assert_eq!(result.cluster_ids[50], 0);
        assert!(result.explain(0, 50).unwrap().is_match);
    }

    #[test]
    fn missing_values_do_not_count_for_or_against() {
        let result = Deduper::new(config())
            .unwrap()
            .dedupe(&table(&[
                ["Alfa", "Cluj", ""],
                ["Alfa", "", "77"],
                ["Beta", "Iasi", "88"],
            ]))
            .unwrap();
        let explanation = result.explain(0, 1).unwrap();
        assert_eq!(explanation.fields[1].weight, 0.0);
        assert_eq!(explanation.fields[2].weight, 0.0);
        assert_eq!(explanation.fields[1].similarity, None);
        assert_eq!(explanation.fields[1].level, "missing");
    }

    #[test]
    fn runs_are_reproducible() {
        let synth = crate::synth::generate(&crate::synth::SynthOptions {
            entities: 400,
            ..Default::default()
        });
        let deduper = Deduper::new(config()).unwrap();
        let first = deduper.dedupe(&synth.table).unwrap();
        let second = deduper.dedupe(&synth.table).unwrap();
        assert_eq!(first.cluster_ids, second.cluster_ids);
        assert_eq!(first.model, second.model);
        assert_eq!(first.pairs, second.pairs);
    }
}
