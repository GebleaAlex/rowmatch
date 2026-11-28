//! End-to-end quality on synthetic data with a known answer.
//!
//! These are regression guards, not benchmarks: the bars sit a little below what the engine
//! reaches today, so a change that quietly hurts precision or recall fails here.

use rowmatch_core::eval::{PairwiseScore, pairwise_score};
use rowmatch_core::synth::{Synth, SynthOptions, generate};
use rowmatch_core::{
    BlockingConfig, Config, Dedupe, Deduper, FieldConfig, KeyConfig, Metric, Normalizer, Table,
};

fn name() -> FieldConfig {
    FieldConfig::new("name", Metric::JaroWinkler).normalize(Normalizer::Company)
}

fn city() -> FieldConfig {
    FieldConfig::new("city", Metric::Exact)
}

fn tax_id() -> FieldConfig {
    FieldConfig::new("tax_id", Metric::Exact).normalize(Normalizer::Digits)
}

fn company_config() -> Config {
    Config::new(vec![name(), city(), tax_id()])
}

fn companies(entities: usize, seed: u64, duplicate_share: f64) -> Synth {
    generate(&SynthOptions {
        entities,
        seed,
        duplicate_share,
        ..SynthOptions::default()
    })
}

fn run(config: Config, synth: &Synth) -> (Dedupe, PairwiseScore) {
    let result = Deduper::new(config).unwrap().dedupe(&synth.table).unwrap();
    let score = pairwise_score(&result.cluster_ids, &synth.truth);
    (result, score)
}

#[test]
fn finds_duplicate_companies_with_default_blocking() {
    for seed in [1, 2, 3] {
        let (result, score) = run(company_config(), &companies(5000, seed, 0.3));
        assert!(
            score.precision > 0.99,
            "seed {seed}: precision {}",
            score.precision
        );
        assert!(score.recall > 0.96, "seed {seed}: recall {}", score.recall);
        assert!(result.model.converged, "seed {seed}");
        // Blocking should have removed almost all of the possible comparisons.
        assert!((result.stats.candidate_pairs as u64) < result.stats.total_pairs / 20);
        assert!(
            result.stats.largest_cluster <= 10,
            "a cluster of {}",
            result.stats.largest_cluster
        );
    }
}

/// The model describes every pair of rows, so which rules proposed the candidates should not
/// change what is found: three very different sets of rules, the same clusters.
#[test]
fn the_result_does_not_depend_on_the_blocking_rules() {
    let synth = companies(5000, 1, 0.3);
    let key = |column: &str, prefix| KeyConfig {
        column: column.into(),
        prefix,
    };
    let (_, default) = run(company_config(), &synth);

    let mut config = company_config();
    config.blocking = vec![
        BlockingConfig::tokens("name"),
        BlockingConfig::keys(vec![key("tax_id", None)]),
        BlockingConfig::keys(vec![key("city", None), key("name", Some(6))]),
    ];
    let (_, explicit) = run(config, &synth);

    // Blocking on the city proposes every pair of rows in the same city.
    let mut config = company_config();
    config.max_block_size = 1_000_000;
    config.blocking = vec![
        BlockingConfig::keys(vec![key("city", None)]),
        BlockingConfig::minhash("name"),
    ];
    let (_, flooded) = run(config, &synth);

    for (label, score) in [("explicit", explicit), ("flooded", flooded)] {
        assert!(
            (score.precision - default.precision).abs() < 0.005,
            "{label}: precision {} against {}",
            score.precision,
            default.precision
        );
        assert!(
            (score.recall - default.recall).abs() < 0.005,
            "{label}: recall {} against {}",
            score.recall,
            default.recall
        );
    }
}

/// A table with nothing to find, at several sizes and seeds. A model that has to explain the
/// candidates somehow will invent a class of matches here; this one must not.
#[test]
fn a_clean_table_stays_unmerged() {
    let cases = [(100, 1..=6), (300, 1..=6), (3000, 1..=12), (20_000, 1..=2)];
    for (entities, seeds) in cases {
        for seed in seeds {
            let (result, _) = run(company_config(), &companies(entities, seed, 0.0));
            assert_eq!(
                result.stats.duplicate_rows, 0,
                "{entities} companies, seed {seed}: {} rows were merged",
                result.stats.duplicate_rows
            );
            assert!(result.model.converged, "{entities} companies, seed {seed}");
        }
    }
}

/// One company in two hundred has a duplicate. What is found must still be right, even though
/// less of it is found: with matches this rare, a similar name and a shared city are no longer
/// enough on their own.
#[test]
fn rare_duplicates_are_found_without_false_ones() {
    for seed in [1, 2, 3] {
        let (_, score) = run(company_config(), &companies(20_000, seed, 0.005));
        assert!(
            score.precision > 0.98,
            "seed {seed}: precision {}",
            score.precision
        );
        assert!(score.recall > 0.7, "seed {seed}: recall {}", score.recall);
    }
}

#[test]
fn two_fields_are_enough_to_learn_from() {
    for fields in [vec![name(), tax_id()], vec![name(), city()]] {
        let (result, score) = run(Config::new(fields), &companies(5000, 1, 0.3));
        assert!(result.model.converged && !result.model.equal_only);
        assert!(score.precision > 0.96, "precision {}", score.precision);
        assert!(score.recall > 0.88, "recall {}", score.recall);
    }
}

/// With one field nothing can corroborate it, so the rule is plain: equal values are the same.
#[test]
fn one_field_matches_equal_values_only() {
    let synth = companies(5000, 1, 0.3);
    let (result, score) = run(Config::new(vec![tax_id()]), &synth);
    assert!(result.model.equal_only);
    assert_eq!(score.precision, 1.0);
    // Every pair of rows with the same tax id, and nothing else.
    let tax = synth.table.column("tax_id").unwrap();
    for pair in &result.pairs {
        let digits = |row: u32| Normalizer::Digits.apply(&tax[row as usize]);
        assert_eq!(digits(pair.a), digits(pair.b));
    }
    assert!(score.recall > 0.75, "recall {}", score.recall);

    // A fuzzy field alone: equal after normalization matches, merely similar does not.
    let (result, _) = run(Config::new(vec![name()]), &synth);
    assert!(result.model.equal_only);
    let names = synth.table.column("name").unwrap();
    assert!(result.stats.matched_pairs > 0);
    for pair in result.pairs.iter().filter(|p| p.probability >= 0.9) {
        let normal = |row: u32| Normalizer::Company.apply(&names[row as usize]);
        assert_eq!(normal(pair.a), normal(pair.b));
    }
}

#[test]
fn identical_rows_are_one_entity() {
    // With and without a field that is empty everywhere.
    for tax_id in ["RO123456", ""] {
        for copies in [2, 3, 10, 21, 100] {
            let rows = vec![
                vec![
                    "Alfa Construct SRL".to_string(),
                    "Cluj".to_string(),
                    tax_id.to_string()
                ];
                copies
            ];
            let table = Table::from_rows(vec!["name".into(), "city".into(), "tax_id".into()], rows)
                .unwrap();
            let result = Deduper::new(company_config())
                .unwrap()
                .dedupe(&table)
                .unwrap();
            assert_eq!(
                result.stats.clusters, 1,
                "{copies} copies, tax id {tax_id:?}"
            );
        }
    }
}

/// Joining clusters on a single match lets one wrong match merge two companies, and a few of
/// them chain many. Asking the two sides to hold together must cost next to nothing in what is
/// found and remove wrong merges.
#[test]
fn cohesion_removes_wrong_merges_without_losing_right_ones() {
    for seed in [1, 2, 3] {
        let synth = companies(5000, seed, 0.3);
        let mut transitive = company_config();
        transitive.cohesion = 0.0;
        let (plain, plain_score) = run(transitive, &synth);
        let (cohesive, score) = run(company_config(), &synth);

        assert_eq!(plain.stats.unfollowed_matches, 0);
        assert_eq!(plain.stats.matched_pairs, cohesive.stats.matched_pairs);
        assert!(
            score.precision >= plain_score.precision,
            "seed {seed}: precision {} against {}",
            score.precision,
            plain_score.precision
        );
        assert!(
            score.recall > plain_score.recall - 0.002,
            "seed {seed}: recall {} against {}",
            score.recall,
            plain_score.recall
        );
        assert!(cohesive.stats.largest_cluster <= plain.stats.largest_cluster);

        // Every matched pair that was not followed is reported as such, and explained as one.
        let apart: Vec<_> = cohesive
            .pairs
            .iter()
            .filter(|p| p.probability >= 0.9)
            .filter(|p| cohesive.cluster_ids[p.a as usize] != cohesive.cluster_ids[p.b as usize])
            .collect();
        assert_eq!(apart.len(), cohesive.stats.unfollowed_matches);
        for pair in apart.iter().take(20) {
            let explanation = cohesive.explain(pair.a as usize, pair.b as usize).unwrap();
            assert!(explanation.is_match && !explanation.same_cluster);
        }
    }
}

/// The rows of `synth` followed by `extra` rows, and the truth with a new entity for each.
fn with_rows(synth: &Synth, extra: Vec<[String; 3]>) -> Synth {
    let mut rows: Vec<Vec<String>> = (0..synth.table.n_rows())
        .map(|row| {
            (0..3)
                .map(|c| synth.table.value(row, c).to_string())
                .collect()
        })
        .collect();
    let mut truth = synth.truth.clone();
    let first_new = truth.iter().copied().max().unwrap_or(0) + 1;
    for (i, row) in extra.into_iter().enumerate() {
        rows.push(row.to_vec());
        truth.push(first_new + i as u32);
    }
    Synth {
        table: Table::from_rows(synth.table.columns().to_vec(), rows).unwrap(),
        truth,
    }
}

/// Real tables carry placeholders: hundreds of rows that say "Unknown", or share a made-up tax
/// id, or are blank copies of each other. They must neither be merged for sharing the
/// placeholder nor change what is found among the other rows.
#[test]
fn placeholder_values_leave_the_other_rows_alone() {
    let synth = companies(5000, 1, 0.3);
    let scored = synth.truth.len();
    let (_, clean) = run(company_config(), &synth);
    let others = companies(600, 99, 0.0);
    let other = |i: usize, c: usize| others.table.value(i, c).to_string();

    let cases: [(&str, Vec<[String; 3]>); 3] = [
        (
            "600 rows named Unknown",
            (0..600)
                .map(|i| {
                    [
                        "Unknown".to_string(),
                        format!("Town {i}"),
                        format!("77{i:07}"),
                    ]
                })
                .collect(),
        ),
        (
            "600 rows with the tax id 0000000000",
            (0..600)
                .map(|i| [other(i, 0), other(i, 1), "0000000000".to_string()])
                .collect(),
        ),
        (
            "600 identical rows",
            (0..600)
                .map(|_| {
                    [
                        "Placeholder Holding SRL".to_string(),
                        "Nowhere".to_string(),
                        "RO999999999".to_string(),
                    ]
                })
                .collect(),
        ),
    ];
    for (label, extra) in cases {
        let noisy = with_rows(&synth, extra);
        let result = Deduper::new(company_config())
            .unwrap()
            .dedupe(&noisy.table)
            .unwrap();
        let score = pairwise_score(&result.cluster_ids[..scored], &noisy.truth[..scored]);
        assert!(
            (score.recall - clean.recall).abs() < 0.005,
            "{label}: recall {} against {}",
            score.recall,
            clean.recall
        );
        assert!(
            score.precision > clean.precision - 0.005,
            "{label}: precision {}",
            score.precision
        );
        // None of the added rows were merged with anything.
        let merged = (scored..noisy.truth.len())
            .filter(|&row| {
                let id = result.cluster_ids[row];
                id as usize != row || result.cluster_ids[row + 1..].contains(&id)
            })
            .count();
        assert_eq!(merged, 0, "{label}: {merged} of the added rows were merged");
    }
}

/// Adding a field must not take matches away because it is mostly empty: with a tax id on two
/// rows, or on one row in a hundred, the result is the one the name alone gives.
#[test]
fn a_nearly_empty_field_does_not_remove_matches() {
    let synth = companies(5000, 1, 0.3);
    let (alone, _) = run(Config::new(vec![name()]), &synth);
    for filled in [2, synth.truth.len() / 100, synth.truth.len() / 10] {
        let rows: Vec<Vec<String>> = (0..synth.table.n_rows())
            .map(|row| {
                vec![
                    synth.table.value(row, 0).to_string(),
                    synth.table.value(row, 1).to_string(),
                    if row < filled {
                        synth.table.value(row, 2).to_string()
                    } else {
                        String::new()
                    },
                ]
            })
            .collect();
        let table = Table::from_rows(synth.table.columns().to_vec(), rows).unwrap();
        let result = Deduper::new(Config::new(vec![name(), tax_id()]))
            .unwrap()
            .dedupe(&table)
            .unwrap();
        assert!(result.model.equal_only, "{filled} rows with a tax id");
        assert_eq!(
            result.stats.matched_pairs, alone.stats.matched_pairs,
            "{filled} rows with a tax id"
        );
    }
}
