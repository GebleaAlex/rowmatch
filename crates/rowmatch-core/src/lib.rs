//! `rowmatch-core` finds the rows of a table that describe the same real-world thing.
//!
//! The pipeline has four stages, each in its own module:
//!
//! 1. [`normalize`]: clean text so that formatting differences disappear.
//! 2. [`blocking`]: pick candidate pairs without comparing every row with every other row.
//! 3. [`compare`] and [`model`]: turn each candidate pair into a comparison pattern and score
//!    it with a Fellegi-Sunter model whose parameters are estimated from the data itself.
//! 4. [`cluster`]: group rows connected by matches.
//!
//! [`Deduper`] runs all four. [`Dedupe::explain`] shows why two rows did or did not match.
//!
//! ```
//! use rowmatch_core::{Config, Deduper, FieldConfig, Metric, Normalizer, Table};
//!
//! let table = Table::from_rows(
//!     vec!["name".into(), "city".into()],
//!     vec![
//!         vec!["SC Alfa Construct SRL".into(), "Cluj-Napoca".into()],
//!         vec!["Alfa Construct S.R.L.".into(), "Cluj Napoca".into()],
//!         vec!["Beta Trans SA".into(), "Iași".into()],
//!     ],
//! )
//! .unwrap();
//!
//! let config = Config::new(vec![
//!     FieldConfig::new("name", Metric::JaroWinkler).normalize(Normalizer::Company),
//!     FieldConfig::new("city", Metric::Exact),
//! ]);
//! let result = Deduper::new(config).unwrap().dedupe(&table).unwrap();
//! // The first two rows are one company; a cluster is named after its first row.
//! assert_eq!(result.cluster_ids, [0, 0, 2]);
//! ```

pub mod blocking;
pub mod cluster;
pub mod compare;
pub mod config;
pub mod error;
pub mod eval;
pub mod model;
pub mod normalize;
pub mod pipeline;
pub mod rng;
pub mod similarity;
pub mod synth;
pub mod table;

pub use compare::{Comparator, Metric};
pub use config::{BlockingConfig, Config, FieldConfig, KeyConfig};
pub use error::{Error, Result};
pub use model::Model;
pub use normalize::Normalizer;
pub use pipeline::{Dedupe, Deduper, Explanation, FieldExplanation, ScoredPair, Stats};
pub use table::Table;
