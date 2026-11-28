//! String similarity measures, written from scratch.
//!
//! Every `*_similarity` function and [`jaro`] / [`jaro_winkler`] return a value in `[0, 1]`:
//! 1 for equal strings, 0 for nothing in common. All are symmetric.

/// Levenshtein edit distance: the fewest single-character insertions, deletions and
/// substitutions that turn `a` into `b`. Counted in Unicode scalar values.
///
/// ASCII strings up to 64 characters (after normalization, nearly all of them) take the
/// bit-parallel path, which processes a whole column of the edit matrix per machine word.
pub fn levenshtein(a: &str, b: &str) -> usize {
    if a == b {
        return 0;
    }
    if a.is_ascii() && b.is_ascii() {
        let (short, long) = if a.len() <= b.len() {
            (a.as_bytes(), b.as_bytes())
        } else {
            (b.as_bytes(), a.as_bytes())
        };
        return match short.len() {
            0 => long.len(),
            1..=64 => myers(short, long),
            _ => wagner_fischer(short, long),
        };
    }
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let (short, long) = if a.len() <= b.len() {
        (&a, &b)
    } else {
        (&b, &a)
    };
    if short.is_empty() {
        return long.len();
    }
    wagner_fischer(short, long)
}

/// Myers' bit-vector algorithm (1999) in Hyyrö's formulation, for a pattern of 1 to 64 bytes.
///
/// `pv` and `mv` hold, for one column of the edit matrix, the rows where the value goes up or
/// down by one compared with the row above. Each text character updates the whole column with
/// a handful of word operations.
fn myers(pattern: &[u8], text: &[u8]) -> usize {
    debug_assert!(!pattern.is_empty() && pattern.len() <= 64);
    let mut peq = [0u64; 256];
    for (i, &c) in pattern.iter().enumerate() {
        peq[c as usize] |= 1 << i;
    }
    let last = 1u64 << (pattern.len() - 1);
    let mut pv = !0u64;
    let mut mv = 0u64;
    let mut score = pattern.len();
    for &c in text {
        let eq = peq[c as usize];
        let xv = eq | mv;
        let xh = (((eq & pv).wrapping_add(pv)) ^ pv) | eq;
        let mut ph = mv | !(xh | pv);
        let mut mh = pv & xh;
        if ph & last != 0 {
            score += 1;
        }
        if mh & last != 0 {
            score -= 1;
        }
        ph = (ph << 1) | 1;
        mh <<= 1;
        pv = mh | !(xv | ph);
        mv = ph & xv;
    }
    score
}

/// The textbook dynamic program, one row at a time. The reference the fast path is tested against.
fn wagner_fischer<T: PartialEq>(short: &[T], long: &[T]) -> usize {
    let mut row: Vec<usize> = (0..=short.len()).collect();
    for (i, lc) in long.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, sc) in short.iter().enumerate() {
            let substitution = if lc == sc { diagonal } else { diagonal + 1 };
            diagonal = row[j + 1];
            row[j + 1] = substitution.min(diagonal + 1).min(row[j] + 1);
        }
    }
    row[short.len()]
}

/// `1 - distance / length of the longer string`. Two empty strings are equal, so 1.
pub fn levenshtein_similarity(a: &str, b: &str) -> f64 {
    let longest = a.chars().count().max(b.chars().count());
    if longest == 0 {
        return 1.0;
    }
    1.0 - levenshtein(a, b) as f64 / longest as f64
}

/// Jaro similarity: rewards characters that appear in both strings at nearby positions,
/// and penalizes those that appear in a different order.
pub fn jaro(a: &str, b: &str) -> f64 {
    if a.is_ascii() && b.is_ascii() {
        jaro_slices(a.as_bytes(), b.as_bytes())
    } else {
        let a: Vec<char> = a.chars().collect();
        let b: Vec<char> = b.chars().collect();
        jaro_slices(&a, &b)
    }
}

fn jaro_slices<T: PartialEq + Copy>(a: &[T], b: &[T]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let window = (a.len().max(b.len()) / 2).saturating_sub(1);
    let mut b_taken = vec![false; b.len()];
    let mut a_matched: Vec<T> = Vec::with_capacity(a.len());
    for (i, &ca) in a.iter().enumerate() {
        let lo = i.saturating_sub(window);
        let hi = (i + window + 1).min(b.len());
        for j in lo..hi {
            if !b_taken[j] && b[j] == ca {
                b_taken[j] = true;
                a_matched.push(ca);
                break;
            }
        }
    }
    let matches = a_matched.len();
    if matches == 0 {
        return 0.0;
    }
    let b_matched = b
        .iter()
        .zip(&b_taken)
        .filter(|(_, taken)| **taken)
        .map(|(c, _)| *c);
    let out_of_order = a_matched
        .iter()
        .zip(b_matched)
        .filter(|(x, y)| **x != *y)
        .count();
    let m = matches as f64;
    let transpositions = (out_of_order / 2) as f64;
    (m / a.len() as f64 + m / b.len() as f64 + (m - transpositions) / m) / 3.0
}

/// Jaro-Winkler similarity: [`jaro`], raised for strings that share a prefix of up to four
/// characters. Typos are rarer at the start of a name, so a shared start is extra evidence.
pub fn jaro_winkler(a: &str, b: &str) -> f64 {
    const PREFIX_SCALE: f64 = 0.1;
    const BOOST_ABOVE: f64 = 0.7;
    let base = jaro(a, b);
    if base <= BOOST_ABOVE {
        return base;
    }
    let prefix = a
        .chars()
        .zip(b.chars())
        .take(4)
        .take_while(|(x, y)| x == y)
        .count();
    base + prefix as f64 * PREFIX_SCALE * (1.0 - base)
}

/// Jaccard similarity of the two sets of whitespace-separated words: shared words divided by
/// all distinct words. Word order and repeats do not matter.
pub fn token_set_similarity(a: &str, b: &str) -> f64 {
    let mut ta: Vec<&str> = a.split_whitespace().collect();
    let mut tb: Vec<&str> = b.split_whitespace().collect();
    ta.sort_unstable();
    ta.dedup();
    tb.sort_unstable();
    tb.dedup();
    if ta.is_empty() && tb.is_empty() {
        return 1.0;
    }
    let (mut i, mut j, mut shared) = (0, 0, 0usize);
    while i < ta.len() && j < tb.len() {
        match ta[i].cmp(tb[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                shared += 1;
                i += 1;
                j += 1;
            }
        }
    }
    shared as f64 / (ta.len() + tb.len() - shared) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn reference_levenshtein(a: &str, b: &str) -> usize {
        let a: Vec<char> = a.chars().collect();
        let b: Vec<char> = b.chars().collect();
        let (short, long) = if a.len() <= b.len() {
            (&a, &b)
        } else {
            (&b, &a)
        };
        wagner_fischer(short, long)
    }

    #[test]
    fn levenshtein_known_values() {
        assert_eq!(levenshtein("kitten", "sitting"), 3);
        assert_eq!(levenshtein("flaw", "lawn"), 2);
        assert_eq!(levenshtein("", "abc"), 3);
        assert_eq!(levenshtein("abc", ""), 3);
        assert_eq!(levenshtein("same", "same"), 0);
        assert_eq!(levenshtein("iași", "iasi"), 1);
    }

    #[test]
    fn levenshtein_long_strings_use_the_fallback() {
        let a = "a".repeat(100);
        let b = format!("{}b", "a".repeat(99));
        assert_eq!(levenshtein(&a, &b), 1);
    }

    #[test]
    fn jaro_known_values() {
        // The classic examples from Winkler's papers.
        assert!((jaro("martha", "marhta") - 0.9444).abs() < 1e-4);
        assert!((jaro("dixon", "dicksonx") - 0.7667).abs() < 1e-4);
        assert!((jaro("jellyfish", "smellyfish") - 0.8963).abs() < 1e-4);
        assert!((jaro_winkler("martha", "marhta") - 0.9611).abs() < 1e-4);
        assert!((jaro_winkler("dixon", "dicksonx") - 0.8133).abs() < 1e-4);
        assert_eq!(jaro("", ""), 1.0);
        assert_eq!(jaro("abc", ""), 0.0);
        assert_eq!(jaro("abc", "xyz"), 0.0);
    }

    #[test]
    fn token_set_known_values() {
        assert_eq!(
            token_set_similarity("alfa construct", "construct alfa"),
            1.0
        );
        assert_eq!(
            token_set_similarity("alfa construct", "alfa trans"),
            1.0 / 3.0
        );
        assert_eq!(token_set_similarity("alfa", "beta"), 0.0);
        assert_eq!(token_set_similarity("", ""), 1.0);
        assert_eq!(token_set_similarity("alfa alfa", "alfa"), 1.0);
    }

    proptest! {
        #[test]
        fn fast_levenshtein_matches_reference(a in "[a-d ]{0,70}", b in "[a-d ]{0,70}") {
            prop_assert_eq!(levenshtein(&a, &b), reference_levenshtein(&a, &b));
        }

        #[test]
        fn unicode_levenshtein_matches_reference(a in "\\PC{0,20}", b in "\\PC{0,20}") {
            prop_assert_eq!(levenshtein(&a, &b), reference_levenshtein(&a, &b));
        }

        #[test]
        fn levenshtein_is_a_metric(a in "[a-c]{0,12}", b in "[a-c]{0,12}", c in "[a-c]{0,12}") {
            prop_assert_eq!(levenshtein(&a, &b), levenshtein(&b, &a));
            prop_assert!(levenshtein(&a, &c) <= levenshtein(&a, &b) + levenshtein(&b, &c));
            prop_assert_eq!(levenshtein(&a, &b) == 0, a == b);
        }

        #[test]
        fn similarities_are_symmetric_and_bounded(a in "\\PC{0,24}", b in "\\PC{0,24}") {
            for f in [levenshtein_similarity, jaro, jaro_winkler, token_set_similarity] {
                let ab = f(&a, &b);
                prop_assert!((0.0..=1.0).contains(&ab), "{} out of range", ab);
                prop_assert_eq!(ab, f(&b, &a));
            }
        }

        #[test]
        fn equal_strings_score_one(a in "\\PC{0,24}") {
            for f in [levenshtein_similarity, jaro, jaro_winkler, token_set_similarity] {
                prop_assert_eq!(f(&a, &a), 1.0);
            }
        }

        #[test]
        fn winkler_never_lowers_jaro(a in "[a-e]{0,16}", b in "[a-e]{0,16}") {
            prop_assert!(jaro_winkler(&a, &b) >= jaro(&a, &b));
        }
    }
}
