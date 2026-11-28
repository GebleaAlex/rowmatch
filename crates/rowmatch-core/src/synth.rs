//! Synthetic company records with known duplicates.
//!
//! Real data with a trustworthy answer key is rare. This generator makes tables that look like
//! a customer list merged from several systems: the same company written in different ways,
//! with typos, missing values and reformatted identifiers, plus different companies whose
//! names collide. Because the true entity of every row is known, quality can be measured.

use crate::rng::SplitMix64;
use crate::table::Table;

const FIRST: &[&str] = &[
    "Alfa", "Beta", "Gama", "Delta", "Omega", "Sigma", "Nord", "Sud", "Vest", "Est", "Euro",
    "Trans", "Agro", "Tehno", "Global", "Prima", "Atlas", "Carpat", "Danubius", "Mures", "Olt",
    "Central", "Smart", "Green", "Blue", "Rapid", "Total", "Maxi", "Mini", "Top", "Nova", "Terra",
    "Aqua", "Solar", "Urban", "Rural", "Magic", "Royal", "Star", "Vector", "Optim", "Prest",
    "Mobil", "Unic", "Activ", "Expert", "Profi", "Eco",
];
const SECOND: &[&str] = &[
    "Construct",
    "Trans",
    "Com",
    "Impex",
    "Serv",
    "Prod",
    "Invest",
    "Logistic",
    "Software",
    "Consulting",
    "Design",
    "Media",
    "Farm",
    "Auto",
    "Electric",
    "Instal",
    "Food",
    "Tech",
    "Grup",
    "Trading",
    "Distribution",
    "Solutions",
    "Systems",
    "Energy",
    "Metal",
    "Lemn",
    "Textil",
    "Plast",
    "Chim",
    "Print",
    "Security",
    "Clean",
    "Travel",
    "Estate",
    "Capital",
    "Engineering",
];
const THIRD: &[&str] = &[
    "International",
    "Romania",
    "Company",
    "Partners",
    "Network",
    "Industries",
    "Holding",
    "Center",
    "Express",
    "Service",
    "Market",
    "Studio",
    "Factory",
    "Team",
    "Line",
    "Plus",
    "Premium",
    "Standard",
    "Expert",
    "Direct",
    "Online",
    "Local",
    "Regional",
    "National",
    "Europe",
    "Balkan",
    "Transilvania",
    "Moldova",
    "Muntenia",
    "Banat",
    "Dobrogea",
    "Oltenia",
    "Crisana",
    "Maramures",
    "Bucovina",
    "Apuseni",
];
const FOURTH: &[&str] = &[
    "2000", "2010", "2020", "One", "Two", "Trei", "Nova", "Prim", "Max", "Est", "Vest", "Nord",
    "Sud", "Alba", "Rosu", "Verde", "Azur", "Aur", "Argint", "Fier", "Piatra", "Lac", "Munte",
    "Deal",
];
const CITIES: &[&str] = &[
    "București",
    "Cluj-Napoca",
    "Timișoara",
    "Iași",
    "Constanța",
    "Craiova",
    "Brașov",
    "Galați",
    "Ploiești",
    "Oradea",
    "Brăila",
    "Arad",
    "Pitești",
    "Sibiu",
    "Bacău",
    "Târgu Mureș",
    "Baia Mare",
    "Buzău",
    "Botoșani",
    "Satu Mare",
    "Râmnicu Vâlcea",
    "Suceava",
    "Piatra Neamț",
    "Drobeta-Turnu Severin",
    "Târgu Jiu",
    "Târgoviște",
    "Focșani",
    "Bistrița",
    "Reșița",
    "Tulcea",
    "Slatina",
    "Călărași",
    "Alba Iulia",
    "Giurgiu",
    "Deva",
    "Hunedoara",
    "Zalău",
    "Sfântu Gheorghe",
    "Vaslui",
    "Roman",
];
const FORMS: &[&str] = &["SRL", "SRL", "SRL", "SRL", "SA", "PFA"];

/// What to generate.
#[derive(Debug, Clone, PartialEq)]
pub struct SynthOptions {
    /// Distinct companies.
    pub entities: usize,
    /// Share of companies that appear more than once.
    pub duplicate_share: f64,
    /// The most extra copies a duplicated company gets. It always gets at least one.
    pub max_extra_copies: usize,
    /// Chance that a copy has a typo in its name.
    pub typo_rate: f64,
    /// Chance that a copy has its city or its tax id missing (each decided separately).
    pub missing_rate: f64,
    pub seed: u64,
}

impl Default for SynthOptions {
    fn default() -> Self {
        Self {
            entities: 1000,
            duplicate_share: 0.3,
            max_extra_copies: 3,
            typo_rate: 0.3,
            missing_rate: 0.15,
            seed: 1,
        }
    }
}

/// A generated table and its answer key.
#[derive(Debug, Clone)]
pub struct Synth {
    /// Columns `name`, `city` and `tax_id`.
    pub table: Table,
    /// The true company of each row. Rows with the same value are the same company.
    pub truth: Vec<u32>,
}

struct Entity {
    name: String,
    form: &'static str,
    city: &'static str,
    tax_id: String,
}

/// Generates a table. The same options always give the same table.
pub fn generate(options: &SynthOptions) -> Synth {
    let mut rng = SplitMix64::new(options.seed);
    let mut rows: Vec<(u32, [String; 3])> = Vec::new();

    for id in 0..options.entities as u32 {
        let mut name = format!("{} {}", rng.pick(FIRST), rng.pick(SECOND));
        if rng.chance(0.9) {
            name.push(' ');
            name.push_str(rng.pick::<&str>(THIRD));
        }
        if rng.chance(0.3) {
            name.push(' ');
            name.push_str(rng.pick::<&str>(FOURTH));
        }
        let entity = Entity {
            name,
            form: rng.pick::<&str>(FORMS),
            city: rng.pick::<&str>(CITIES),
            // Unique by construction: the entity number is part of the id.
            tax_id: format!("{}{:05}", 1 + rng.below(9), id),
        };
        // The first record of a company is clean; only its formatting varies.
        rows.push((id, render(&entity, &mut rng, 0.0, 0.0)));
        if rng.chance(options.duplicate_share) {
            let copies = 1 + rng.below(options.max_extra_copies.max(1) as u64);
            for _ in 0..copies {
                rows.push((
                    id,
                    render(&entity, &mut rng, options.typo_rate, options.missing_rate),
                ));
            }
        }
    }

    // Shuffle, so that duplicates are not next to each other.
    for i in (1..rows.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        rows.swap(i, j);
    }

    let truth = rows.iter().map(|(id, _)| *id).collect();
    let table = Table::from_rows(
        vec!["name".into(), "city".into(), "tax_id".into()],
        rows.into_iter()
            .map(|(_, values)| values.to_vec())
            .collect(),
    )
    .expect("generated rows all have three values");
    Synth { table, truth }
}

fn render(entity: &Entity, rng: &mut SplitMix64, typo_rate: f64, missing_rate: f64) -> [String; 3] {
    let mut name = entity.name.clone();
    if rng.chance(typo_rate) {
        name = typo(&name, rng);
    }
    let dotted: String = entity.form.chars().flat_map(|c| [c, '.']).collect();
    let name = match rng.below(7) {
        0 => format!("SC {name} {}", entity.form),
        1 => format!("{name} {}", entity.form),
        2 => format!("{name} {dotted}"),
        3 => name,
        4 => format!("{} {}", name.to_uppercase(), entity.form),
        5 => format!("S.C. {name} {dotted}"),
        _ => format!("{} {}", name.to_lowercase(), entity.form.to_lowercase()),
    };

    let city = if rng.chance(missing_rate) {
        String::new()
    } else {
        match rng.below(4) {
            0 => entity.city.to_string(),
            1 => deunicode::deunicode(entity.city),
            2 => entity.city.to_uppercase(),
            _ => deunicode::deunicode(entity.city)
                .replace('-', " ")
                .to_lowercase(),
        }
    };

    let tax_id = if rng.chance(missing_rate) {
        String::new()
    } else {
        match rng.below(3) {
            0 => entity.tax_id.clone(),
            1 => format!("RO{}", entity.tax_id),
            _ => format!("RO {}", entity.tax_id),
        }
    };

    [name, city, tax_id]
}

/// One keyboard-style mistake: two letters swapped, one dropped, one doubled or one replaced.
fn typo(name: &str, rng: &mut SplitMix64) -> String {
    let mut chars: Vec<char> = name.chars().collect();
    let letters: Vec<usize> = (0..chars.len())
        .filter(|&i| chars[i].is_ascii_alphabetic())
        .collect();
    if letters.len() < 4 {
        return name.to_string();
    }
    // Skip the first letter: mistakes there are rare, and the generator should not be harder
    // on the matcher than real data is.
    let at = letters[1 + rng.below(letters.len() as u64 - 1) as usize];
    match rng.below(4) {
        0 if at + 1 < chars.len() && chars[at + 1].is_ascii_alphabetic() => chars.swap(at, at + 1),
        1 => {
            chars.remove(at);
        }
        2 => chars.insert(at, chars[at]),
        _ => chars[at] = (b'a' + rng.below(26) as u8) as char,
    }
    chars.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_options_same_table() {
        let options = SynthOptions {
            entities: 200,
            ..Default::default()
        };
        let (a, b) = (generate(&options), generate(&options));
        assert_eq!(a.table, b.table);
        assert_eq!(a.truth, b.truth);
        let other = generate(&SynthOptions { seed: 2, ..options });
        assert_ne!(a.table, other.table);
    }

    #[test]
    fn every_entity_appears_and_some_repeat() {
        let options = SynthOptions {
            entities: 500,
            ..Default::default()
        };
        let synth = generate(&options);
        assert_eq!(synth.table.n_rows(), synth.truth.len());
        let mut seen = vec![0usize; 500];
        for &id in &synth.truth {
            seen[id as usize] += 1;
        }
        assert!(
            seen.iter()
                .all(|&count| count >= 1 && count <= 1 + options.max_extra_copies)
        );
        let repeated = seen.iter().filter(|&&count| count > 1).count();
        assert!(
            (100..200).contains(&repeated),
            "{repeated} of 500 entities repeat"
        );
    }

    #[test]
    fn tax_ids_identify_entities() {
        let synth = generate(&SynthOptions {
            entities: 300,
            ..Default::default()
        });
        let tax_ids = synth.table.column("tax_id").unwrap();
        let mut owner = std::collections::HashMap::new();
        for (row, raw) in tax_ids.iter().enumerate() {
            let digits: String = raw.chars().filter(char::is_ascii_digit).collect();
            if !digits.is_empty() {
                assert_eq!(
                    *owner.entry(digits).or_insert(synth.truth[row]),
                    synth.truth[row]
                );
            }
        }
    }
}
