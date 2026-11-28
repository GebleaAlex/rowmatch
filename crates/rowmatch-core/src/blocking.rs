//! Blocking: choosing which pairs of rows are worth comparing.
//!
//! A table of a million rows has half a trillion pairs, almost all of them obvious non-matches.
//! A blocking rule gives each row one or more keys; only rows that share a key become a
//! candidate pair. Several rules can be combined, and a pair is a candidate if any rule
//! proposes it.

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::rng::mix64;

/// One way of giving rows keys. All values are expected to be normalized already.
#[derive(Debug, Clone)]
pub enum Rule<'a> {
    /// Rows agree on every part. A part is a whole value or its first `n` characters.
    /// A row with any part missing gets no key.
    Keys(Vec<KeyPart<'a>>),
    /// Rows share at least one word.
    Tokens(&'a [String]),
    /// Rows have similar sets of trigrams, found with MinHash and banding.
    MinHash {
        values: &'a [String],
        bands: usize,
        rows: usize,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct KeyPart<'a> {
    pub values: &'a [String],
    pub prefix: Option<usize>,
}

/// The candidate pairs, and how much the size limit removed.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Candidates {
    /// Sorted, without repeats. Each pair is packed with [`pack`]; the lower row index is first.
    pub pairs: Vec<u64>,
    /// The pairs proposed by at least one block of no more than [`LEARN_BLOCK_SIZE`] rows, in
    /// the same form. `None` when that is all of them.
    pub selective: Option<Vec<u64>>,
    /// Blocks dropped for holding more rows than the limit.
    pub oversized_blocks: usize,
}

#[inline]
pub fn pack(a: u32, b: u32) -> u64 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    (u64::from(lo) << 32) | u64::from(hi)
}

#[inline]
pub fn unpack(pair: u64) -> (u32, u32) {
    ((pair >> 32) as u32, pair as u32)
}

/// A block larger than this is not something to learn from. A key shared by that many rows says
/// little about identity, and its pairs are so many that they would decide what the model takes
/// a match to look like. When `max_block_size` allows such blocks they are still compared and
/// scored; they just do not shape the model.
pub const LEARN_BLOCK_SIZE: usize = 500;

/// Collects packed pairs and keeps them free of repeats along the way. Rows that look alike are
/// proposed again and again, by several rules and by most MinHash bands, so the repeats are
/// removed whenever the list has doubled; memory stays within about twice the distinct pairs.
#[derive(Default)]
struct PairSet {
    pairs: Vec<u64>,
    distinct: usize,
}

impl PairSet {
    fn add_block(&mut self, members: &[u32]) {
        for (i, &a) in members.iter().enumerate() {
            for &b in &members[i + 1..] {
                self.pairs.push(pack(a, b));
            }
        }
        if self.pairs.len() >= COMPACT_AFTER.max(2 * self.distinct) {
            compact(&mut self.pairs, self.distinct);
            self.distinct = self.pairs.len();
        }
    }

    fn finish(mut self) -> Vec<u64> {
        compact(&mut self.pairs, self.distinct);
        self.pairs.shrink_to_fit();
        self.pairs
    }
}

/// Applies every rule and returns the union of the pairs they propose.
///
/// A block with more than `max_block_size` rows is skipped: a key shared by that many rows says
/// little about identity, and comparing all its pairs would cost the most for the least gain.
pub fn candidate_pairs(rules: &[Rule<'_>], max_block_size: usize) -> Candidates {
    let mut selective = PairSet::default();
    let mut loose = PairSet::default();
    let mut oversized_blocks = 0;
    for rule in rules {
        let blocks = match rule {
            Rule::Keys(parts) => key_blocks(parts),
            Rule::Tokens(values) => token_blocks(values),
            Rule::MinHash {
                values,
                bands,
                rows,
            } => minhash_blocks(values, *bands, *rows),
        };
        for members in blocks.values() {
            if members.len() < 2 {
                continue;
            }
            if members.len() > max_block_size {
                oversized_blocks += 1;
            } else if members.len() > LEARN_BLOCK_SIZE {
                loose.add_block(members);
            } else {
                selective.add_block(members);
            }
        }
    }
    let selective = selective.finish();
    let loose = loose.finish();
    if loose.is_empty() {
        return Candidates {
            pairs: selective,
            selective: None,
            oversized_blocks,
        };
    }
    let mut pairs = Vec::with_capacity(selective.len() + loose.len());
    pairs.extend_from_slice(&selective);
    pairs.extend_from_slice(&loose);
    // Two sorted runs: the stable sort merges them in one pass.
    pairs.sort();
    pairs.dedup();
    pairs.shrink_to_fit();
    Candidates {
        pairs,
        selective: Some(selective),
        oversized_blocks,
    }
}

/// Repeated pairs are removed once this many have piled up (and the list has doubled).
const COMPACT_AFTER: usize = 1 << 22;

/// Sorts `pairs` and removes repeats. The first `sorted` of them are already in that state, so
/// only the rest is sorted and the two runs are merged, which the standard stable sort does in
/// one pass when it finds them.
fn compact(pairs: &mut Vec<u64>, sorted: usize) {
    pairs[sorted..].par_sort_unstable();
    if sorted > 0 {
        pairs.sort();
    }
    pairs.dedup();
}

type Blocks = FxHashMap<u64, Vec<u32>>;

fn key_blocks(parts: &[KeyPart<'_>]) -> Blocks {
    let mut blocks = Blocks::default();
    let n_rows = parts.first().map_or(0, |p| p.values.len());
    'rows: for row in 0..n_rows {
        // The hash is this crate's own, so keys do not change with the Rust release.
        let mut key = mix64(0x6B65_7973);
        for part in parts {
            let value = part.values[row].as_str();
            if value.is_empty() {
                continue 'rows;
            }
            let end = match part.prefix {
                Some(n) => value.char_indices().nth(n).map_or(value.len(), |(i, _)| i),
                None => value.len(),
            };
            key = mix64(key ^ fnv1a(&value.as_bytes()[..end]));
        }
        blocks.entry(key).or_default().push(row as u32);
    }
    blocks
}

fn token_blocks(values: &[String]) -> Blocks {
    let mut blocks = Blocks::default();
    for (row, value) in values.iter().enumerate() {
        for token in value.split_whitespace() {
            let members = blocks.entry(fnv1a(token.as_bytes())).or_default();
            // A word repeated inside one value must not add the row twice.
            if members.last() != Some(&(row as u32)) {
                members.push(row as u32);
            }
        }
    }
    blocks
}

/// MinHash with banding (locality-sensitive hashing for Jaccard similarity).
///
/// Each value is the set of its trigrams, taken over its bytes. A MinHash signature of `bands * rows`
/// numbers is cut into `bands` groups of `rows`; two values become candidates when any group is
/// identical. For trigram sets with Jaccard similarity `s` that happens with probability
/// `1 - (1 - s^rows)^bands`: close to 1 for similar values, close to 0 for unrelated ones.
///
/// Values are padded at both ends before they are cut into trigrams, so that every character
/// sits in three of them, the first and the last included. Without padding a five-letter name
/// has three trigrams and one wrong letter can change them all; with it the name has seven and
/// keeps at least four.
fn minhash_blocks(values: &[String], bands: usize, rows: usize) -> Blocks {
    let keys: Vec<Vec<u64>> = values
        .par_iter()
        .map(|v| band_keys(v, bands, rows))
        .collect();
    let mut blocks = Blocks::default();
    for (row, row_keys) in keys.iter().enumerate() {
        for &key in row_keys {
            blocks.entry(key).or_default().push(row as u32);
        }
    }
    blocks
}

fn band_keys(value: &str, bands: usize, rows: usize) -> Vec<u64> {
    if value.is_empty() {
        return Vec::new();
    }
    // Two control characters mark the start and two others the end.
    let padded: Vec<u8> = [b"\x02\x02", value.as_bytes(), b"\x03\x03"].concat();
    let shingles: Vec<u64> = padded.windows(3).map(fnv1a).collect();
    (0..bands)
        .map(|band| {
            let mut key = mix64(band as u64 ^ 0x5EED_B10C);
            for row in 0..rows {
                let seed = mix64((band * rows + row + 1) as u64);
                let minimum = shingles.iter().map(|s| mix64(s ^ seed)).min().unwrap_or(0);
                key = mix64(key ^ minimum);
            }
            key
        })
        .collect()
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|v| v.to_string()).collect()
    }

    fn pairs_of(candidates: &Candidates) -> Vec<(u32, u32)> {
        candidates.pairs.iter().map(|&p| unpack(p)).collect()
    }

    #[test]
    fn pack_orders_the_pair() {
        assert_eq!(unpack(pack(7, 3)), (3, 7));
        assert_eq!(pack(3, 7), pack(7, 3));
    }

    #[test]
    fn exact_keys_group_equal_values_and_skip_missing() {
        let city = strings(&["cluj", "iasi", "cluj", "", "", "cluj"]);
        let rule = Rule::Keys(vec![KeyPart {
            values: &city,
            prefix: None,
        }]);
        let found = candidate_pairs(&[rule], 100);
        assert_eq!(pairs_of(&found), [(0, 2), (0, 5), (2, 5)]);
    }

    #[test]
    fn prefix_keys_respect_character_boundaries() {
        let name = strings(&["alfa construct", "alfa trans", "beta", "al"]);
        let rule = Rule::Keys(vec![KeyPart {
            values: &name,
            prefix: Some(4),
        }]);
        assert_eq!(pairs_of(&candidate_pairs(&[rule], 100)), [(0, 1)]);
        let unicode = strings(&["ășț-1", "ășț-2"]);
        let rule = Rule::Keys(vec![KeyPart {
            values: &unicode,
            prefix: Some(3),
        }]);
        assert_eq!(pairs_of(&candidate_pairs(&[rule], 100)), [(0, 1)]);
    }

    #[test]
    fn combined_parts_must_all_agree() {
        let city = strings(&["cluj", "cluj", "iasi"]);
        let name = strings(&["alfa one", "alfa two", "alfa three"]);
        let rule = Rule::Keys(vec![
            KeyPart {
                values: &city,
                prefix: None,
            },
            KeyPart {
                values: &name,
                prefix: Some(4),
            },
        ]);
        assert_eq!(pairs_of(&candidate_pairs(&[rule], 100)), [(0, 1)]);
    }

    #[test]
    fn tokens_link_rows_sharing_a_word() {
        let name = strings(&["alfa construct", "construct alfa alfa", "beta trans", ""]);
        let found = candidate_pairs(&[Rule::Tokens(&name)], 100);
        assert_eq!(pairs_of(&found), [(0, 1)]);
    }

    #[test]
    fn oversized_blocks_are_skipped_and_counted() {
        let city = strings(&["cluj"; 10]);
        let rule = Rule::Keys(vec![KeyPart {
            values: &city,
            prefix: None,
        }]);
        let found = candidate_pairs(&[rule], 5);
        assert!(found.pairs.is_empty());
        assert_eq!(found.oversized_blocks, 1);
    }

    #[test]
    fn rules_are_unioned_without_duplicates() {
        let name = strings(&["alfa construct", "alfa construct", "beta"]);
        let rules = [
            Rule::Keys(vec![KeyPart {
                values: &name,
                prefix: None,
            }]),
            Rule::Tokens(&name),
        ];
        assert_eq!(pairs_of(&candidate_pairs(&rules, 100)), [(0, 1)]);
    }

    #[test]
    fn minhash_finds_near_duplicates_and_ignores_unrelated_values() {
        let name = strings(&[
            "alfa construct international",
            "alfa constrct international",
            "zzz qqq www yyy",
            "",
        ]);
        let rule = Rule::MinHash {
            values: &name,
            bands: 16,
            rows: 3,
        };
        assert_eq!(pairs_of(&candidate_pairs(&[rule], 100)), [(0, 1)]);
    }

    #[test]
    fn minhash_is_deterministic() {
        assert_eq!(
            band_keys("alfa construct", 16, 3),
            band_keys("alfa construct", 16, 3)
        );
        assert_ne!(
            band_keys("alfa construct", 16, 3),
            band_keys("beta trans", 16, 3)
        );
        assert!(band_keys("", 16, 3).is_empty());
        assert_eq!(band_keys("ab", 16, 3).len(), 16);
    }

    /// One wrong letter in a short name must not hide the pair from MinHash: over many such
    /// pairs, most are proposed.
    #[test]
    fn minhash_finds_typos_in_short_values() {
        let mut rng = crate::rng::SplitMix64::new(7);
        let mut word = |length: usize| -> String {
            (0..length)
                .map(|_| char::from(b'a' + rng.below(26) as u8))
                .collect()
        };
        for (length, at_least) in [(5, 0.5), (8, 0.85)] {
            let mut found = 0;
            let trials = 400;
            for _ in 0..trials {
                let original = word(length);
                let mut typo = original.clone().into_bytes();
                let position = 1 + (typo[0] as usize) % (length - 2);
                typo[position] = if typo[position] == b'z' {
                    b'a'
                } else {
                    typo[position] + 1
                };
                let typo = String::from_utf8(typo).unwrap();
                let shared = band_keys(&original, 16, 3)
                    .iter()
                    .zip(band_keys(&typo, 16, 3))
                    .any(|(a, b)| *a == b);
                found += usize::from(shared);
            }
            let share = found as f64 / trials as f64;
            assert!(share > at_least, "length {length}: {share}");
        }
    }

    #[test]
    fn large_blocks_are_compared_but_marked_as_not_to_learn_from() {
        let mut city = vec!["big".to_string(); LEARN_BLOCK_SIZE + 1];
        city.extend(["small".to_string(), "small".to_string()]);
        let rule = || {
            Rule::Keys(vec![KeyPart {
                values: &city,
                prefix: None,
            }])
        };
        let n = LEARN_BLOCK_SIZE + 1;
        let capped = candidate_pairs(&[rule()], LEARN_BLOCK_SIZE);
        assert_eq!((capped.pairs.len(), capped.oversized_blocks), (1, 1));
        assert_eq!(capped.selective, None);

        let open = candidate_pairs(&[rule()], 10 * LEARN_BLOCK_SIZE);
        assert_eq!(open.pairs.len(), n * (n - 1) / 2 + 1);
        assert_eq!(open.selective, Some(vec![pack(n as u32, n as u32 + 1)]));
        assert!(open.pairs.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn repeats_are_removed_while_pairs_are_collected() {
        // Every rule proposes the same pairs; far more than COMPACT_AFTER go by in total.
        let key = strings(&["same"; 400]);
        let rules: Vec<Rule<'_>> = (0..80)
            .map(|_| {
                Rule::Keys(vec![KeyPart {
                    values: &key,
                    prefix: None,
                }])
            })
            .collect();
        let found = candidate_pairs(&rules, 500);
        assert_eq!(found.pairs.len(), 400 * 399 / 2);
        assert!(found.pairs.windows(2).all(|w| w[0] < w[1]));
    }
}
