//! Text normalization: make formatting differences disappear before anything is compared.

use deunicode::deunicode;
use serde::{Deserialize, Serialize};

/// How the values of a field are cleaned before blocking and comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Normalizer {
    /// Only trim surrounding whitespace. For identifiers where case and punctuation matter.
    None,
    /// Lowercase ASCII words separated by single spaces. See [`text`].
    #[default]
    Text,
    /// [`text`], then drop legal forms such as "SRL" or "Ltd". See [`company`].
    Company,
    /// Keep only the digits. For tax ids and phone numbers written with prefixes and
    /// separators: `"RO 123-456"` becomes `"123456"`.
    Digits,
}

impl Normalizer {
    pub fn apply(self, input: &str) -> String {
        match self {
            Self::None => input.trim().to_string(),
            Self::Text => text(input),
            Self::Company => company(input),
            Self::Digits => input.chars().filter(char::is_ascii_digit).collect(),
        }
    }
}

/// Lowercases, transliterates to ASCII and turns every run of other characters into one space.
///
/// `"  Cluj-Napoca "` and `"CLUJ NAPOCA"` both become `"cluj napoca"`; `"Iași"` becomes `"iasi"`.
pub fn text(input: &str) -> String {
    let ascii = deunicode(input);
    let mut out = String::with_capacity(ascii.len());
    let mut gap = false;
    for ch in ascii.chars() {
        if ch.is_ascii_alphanumeric() {
            if gap && !out.is_empty() {
                out.push(' ');
            }
            gap = false;
            out.push(ch.to_ascii_lowercase());
        } else {
            gap = true;
        }
    }
    out
}

/// Legal forms dropped from the end of a company name.
const TRAILING_FORMS: &[&str] = &[
    "srl",
    "srld",
    "sa",
    "sca",
    "scs",
    "snc",
    "pfa",
    "ii",
    "ifn", // Romania
    "ltd",
    "limited",
    "llc",
    "llp",
    "plc",
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "co",
    "company",
    "gmbh",
    "ag",
    "kg",
    "ug",
    "ohg", // Germany, Austria, Switzerland
    "bv",
    "nv",
    "sarl",
    "sas",
    "sasu",
    "spa",
    "srls",
    "sl", // Benelux, France, Italy, Spain
    "oy",
    "ab",
    "as",
    "aps",
    "kft",
    "zrt",
    "doo",
    "ood",
    "eood",
    "sro",
];

/// Legal forms dropped from the start of a company name ("SC Alfa SRL").
const LEADING_FORMS: &[&str] = &["sc"];

/// [`text`], with legal forms removed from both ends.
///
/// Dotted abbreviations are joined first, so `"S.C. Alfa Construct S.R.L."`, `"Alfa Construct
/// SRL"` and `"alfa construct"` all become `"alfa construct"`. A name is never reduced to
/// nothing: `"SA"` on its own stays `"sa"`.
///
/// What is joined is decided on the text as written. Letters separated by dots inside one word
/// are one abbreviation (`"U.S.A."` is `usa`, `"S.C.ALFA"` is `sc alfa`), and so are single
/// dotted letters in a row (`"S. R. L."`). A letter standing on its own is a word: in
/// `"Grup A S.A."` the name is `grup a` and the form is `sa`.
pub fn company(input: &str) -> String {
    let mut tokens: Vec<String> = Vec::new();
    // Whether the last token is a run of single dotted letters that the next one may extend.
    let mut open_run = false;
    for word in input.split_whitespace() {
        let dotted_letter = {
            let mut chars = word.chars();
            matches!(
                (chars.next(), chars.next(), chars.next()),
                (Some(letter), Some('.'), None) if letter.is_alphabetic()
            )
        };
        // Inside one written word, single letters were separated by dots: glue them back.
        let mut run = String::new();
        let mut parts: Vec<String> = Vec::new();
        for part in text(word).split(' ').filter(|p| !p.is_empty()) {
            if part.len() == 1 && part.as_bytes()[0].is_ascii_alphabetic() {
                run.push_str(part);
            } else {
                if !run.is_empty() {
                    parts.push(std::mem::take(&mut run));
                }
                parts.push(part.to_string());
            }
        }
        if !run.is_empty() {
            parts.push(run);
        }
        if dotted_letter && open_run && parts.len() == 1 {
            tokens
                .last_mut()
                .expect("a run is open")
                .push_str(&parts[0]);
        } else {
            tokens.extend(parts);
        }
        open_run = dotted_letter;
    }

    let mut start = 0;
    let mut end = tokens.len();
    while end - start > 1 && LEADING_FORMS.contains(&tokens[start].as_str()) {
        start += 1;
    }
    while end - start > 1 && TRAILING_FORMS.contains(&tokens[end - 1].as_str()) {
        end -= 1;
    }
    tokens[start..end].join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_handles_case_punctuation_and_diacritics() {
        assert_eq!(text("  Cluj-Napoca "), "cluj napoca");
        assert_eq!(text("CLUJ   NAPOCA"), "cluj napoca");
        assert_eq!(text("Iași"), "iasi");
        assert_eq!(text("Târgu Mureș"), "targu mures");
        assert_eq!(text("München"), "munchen");
        assert_eq!(text("---"), "");
        assert_eq!(text(""), "");
    }

    #[test]
    fn company_variants_collapse() {
        for variant in [
            "SC Alfa Construct SRL",
            "Alfa Construct",
            "ALFA CONSTRUCT S.R.L.",
            "S.C. Alfa Construct S.R.L.",
            "alfa construct srl",
        ] {
            assert_eq!(company(variant), "alfa construct", "{variant}");
        }
    }

    #[test]
    fn company_keeps_words_in_the_middle() {
        assert_eq!(company("Co Operative Bank Ltd"), "co operative bank");
        assert_eq!(company("SA Breweries plc"), "sa breweries");
    }

    #[test]
    fn company_keeps_one_letter_words_apart_from_dotted_forms() {
        assert_eq!(company("Grup A SA"), "grup a");
        assert_eq!(company("Grup A S.A."), "grup a");
        assert_eq!(company("Vitamin C S.R.L."), "vitamin c");
        assert_eq!(company("SC A Plus SRL"), "a plus");
        assert_eq!(company("S.C. A Plus S.R.L."), "a plus");
        // Written as one word, it is a word.
        assert_eq!(company("Casa"), "casa");
        assert_eq!(company("Alfa Asa"), "alfa asa");
        assert_eq!(company("Scala Trans SRL"), "scala trans");
    }

    #[test]
    fn company_reads_dotted_abbreviations_as_written() {
        // An acronym that happens to end in a legal form is not cut.
        assert_eq!(company("Trans U.S.A."), "trans usa");
        assert_eq!(company("Trans USA"), "trans usa");
        assert_eq!(company("N.A.S.A."), "nasa");
        assert_eq!(company("S.C.M. Group"), "scm group");
        assert_eq!(company("Casa D.A.S."), "casa das");
        // Dots with spaces after them, and dots with no space before the name.
        assert_eq!(company("Alfa Construct S. R. L."), "alfa construct");
        assert_eq!(company("S.C.ALFA CONSTRUCT S.R.L."), "alfa construct");
        assert_eq!(company("A. Popescu S.R.L."), "a popescu");
        assert_eq!(company("Ș.C. Țară Nouă S.R.L."), "tara noua");
    }

    #[test]
    fn company_never_empties_a_name() {
        assert_eq!(company("SA"), "sa");
        assert_eq!(company("S.R.L."), "srl");
        assert_eq!(company("SC SRL"), "srl");
        assert_eq!(company(""), "");
    }

    #[test]
    fn none_only_trims() {
        assert_eq!(Normalizer::None.apply("  RO 123-A "), "RO 123-A");
    }

    #[test]
    fn digits_drops_everything_else() {
        assert_eq!(Normalizer::Digits.apply("RO 123-456"), "123456");
        assert_eq!(Normalizer::Digits.apply("+40 (721) 000 111"), "40721000111");
        assert_eq!(Normalizer::Digits.apply("n/a"), "");
    }
}
