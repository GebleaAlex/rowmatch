# Contributing

Bug reports, datasets where rowmatch does badly, and pull requests are all welcome.

## Reporting a problem

The most useful report has three things: the smallest table that shows the problem (a few rows
of made-up data are enough), the configuration or command you ran, and what you expected instead.
If two rows were merged or left apart wrongly, add the output of `rowmatch explain` (or
`result.explain(a, b)` in Python) for that pair: it shows which field carried the decision.

Please do not attach real personal or company data.

## Building and testing

You need [Rust](https://rustup.rs) 1.88 or newer and Python 3.9 or newer.

```console
$ cargo test --release                  # the engine and the command line
$ python -m venv .venv                  # then activate it
$ pip install maturin pytest pandas ruff
$ maturin develop --release             # the Python package, into the virtual environment
$ pytest
```

Before opening a pull request, run what CI runs:

```console
$ cargo fmt --all --check
$ cargo clippy --workspace --exclude rowmatch-py --all-targets -- -D warnings
$ cargo test --release
$ ruff check python benchmarks
$ ruff format --check python benchmarks
$ pytest
```

## What a change needs

* **A test that fails without it.** Unit tests sit next to the code; `crates/rowmatch-core/tests/quality.rs`
  guards precision and recall end to end.
* **Numbers, if it touches the model, the blocking or the clustering.** These parts are easy to
  make better on one dataset and worse on another. Say what changed on the synthetic data
  (`rowmatch synth` with `--truth`) and, if you can, on the public datasets in
  [`benchmarks/`](benchmarks).
* **The documentation in the same change.** The README states what the tool does and what it
  measures; a change that makes a sentence there untrue should fix the sentence.

## Where things are

| path | what it holds |
|---|---|
| `crates/rowmatch-core` | the engine: normalizing, blocking, comparing, the model, clustering |
| `crates/rowmatch-cli` | the `rowmatch` command |
| `crates/rowmatch-py`, `python/rowmatch` | the Python package: a thin native module and the API on top of it |
| `benchmarks` | the comparison with Splink and dedupe |
