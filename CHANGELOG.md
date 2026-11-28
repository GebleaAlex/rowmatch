# Changelog

## 0.1.0

First release. Deduplicates one table.

* **Engine** (`rowmatch-core`): text, company, digits normalizers; Jaro-Winkler, Levenshtein,
  token-set and exact comparisons; blocking by exact keys, prefixes, shared words and MinHash;
  a Fellegi-Sunter model fitted by expectation-maximization without labelled pairs, in which
  values shared by many rows count for less than rare ones; clusters that need cohesion, so a
  single wrong match cannot merge two groups of rows.
* **Explanations**: for any two rows, the evidence of every field in bits, and whether the pair
  was matched, never compared, or matched but kept in separate clusters.
* **Command line** (`rowmatch`): `dedupe`, `explain` and `synth`, reading CSV files separated by
  commas, semicolons or tabs.
* **Python package**: `Model`, `field`, `block`, with pandas and Polars DataFrames, pyarrow
  tables, dicts of lists and lists of dicts as input, and `cluster` to group matched pairs from
  any source with the same rule.
* **Benchmarks** against Splink and dedupe on the FEBRL sets and `historical_50k`.
