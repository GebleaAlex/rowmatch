# Benchmarks

rowmatch next to [Splink](https://github.com/moj-analytical-services/splink) and
[dedupe](https://github.com/dedupeio/dedupe) on public datasets with a known answer.

```console
$ maturin develop --release
$ pip install -r benchmarks/requirements.txt
$ python benchmarks/run.py --repeat 3 --skip-tools dedupe
$ python benchmarks/run.py --tools dedupe              # about two hours, so it is run on its own
$ python benchmarks/run.py --table benchmarks/results.json
```

[`results.json`](results.json) holds the measurements below; a run replaces the rows it measures
and keeps the others. [`run.py`](run.py) is the whole method; nothing is hidden elsewhere.

## Datasets

| dataset | rows | what it is |
|---|---:|---|
| `febrl1` | 1,000 | 500 people, each with one duplicate |
| `febrl2` | 5,000 | 4,000 people, 1,000 duplicates, up to five per person |
| `febrl3` | 5,000 | 2,000 people, 3,000 duplicates, up to five per person |
| `febrl4` | 10,000 | two files of 5,000 with one record per person in each, joined into one table |
| `historical_50k` | 50,578 | 5,156 historical people from Wikidata, about ten records each, with errors and many missing values |

The FEBRL sets are synthetic Australian person records from the Freely Extensible Biomedical
Record Linkage project, a standard benchmark, shipped with the `recordlinkage` package.
`historical_50k` is published by the Splink team and is much harder: half of the occupations and a
fifth of the birth dates and postcodes are missing, and there is no identifier.

rowmatch's own tests use a generator in `rowmatch-core`, which makes company records, not these
sets. Three choices were settled with `historical_50k` in view, though; see "Reading the results".

## What is the same for every tool

* The rows and the columns. FEBRL: given name, surname, address line, suburb, postcode, date of
  birth, social security id. Historical: first name, surname, birth place, occupation, date of
  birth, postcode.
* The comparison families: Jaro-Winkler at 0.88 and 0.94 for text, and Levenshtein at one and two
  edits for codes. Splink counts edits; rowmatch works with a similarity, so its cut-offs are set
  from the usual length of each column. That is exact where values have one length (all FEBRL
  codes, dates of birth). Historical postcodes have six to eight characters, and the cut-offs
  are exact for all but the 5% with six. dedupe has its own comparators and uses those.
* The match threshold: 0.9.
* The scoring. Rows in the same cluster are predicted pairs; precision and recall are counted over
  pairs by one function in `run.py`. A row that no tool clustered is an entity of its own.
* The clock: training, prediction and clustering, without loading the data or importing the tool.
  Every measurement runs in a process of its own, because a DuckDB instance left behind by one
  Splink run slows down whatever runs after it in the same process, Splink included. rowmatch and
  Splink were measured three times each and the run with the median time is the one reported.

## What differs, and why it matters

* **Blocking.** `rowmatch` uses its defaults, MinHash on every column that is selective enough, and
  needs no rules. Splink has no similarity-based blocking and needs exact-key rules, so it gets
  one for five of the columns (not the address line and suburb in FEBRL, not the occupation in the
  historical set). `rowmatch (key blocking)` is rowmatch with exactly those rules and no limit on
  the size of a block, so that it scores the same pairs as Splink (23.0 million on the
  historical set, within 0.1% of each other; the difference comes from the next point).
* **Normalization.** rowmatch lowercases and strips punctuation from the name columns before
  comparing; Splink compares the values as they are. This changes about 3% of the name values
  and, measured with normalization off, rowmatch's F1 by less than 0.001.
* **Clustering.** Splink's clusters are the ones its tutorial makes: everything connected by
  matches above the threshold. Splink 5 has no other clustering for deduplicating one table.
  rowmatch joins two groups only when enough of the pairs between them match (`cohesion`, 0.3 by
  default). To keep the two apart, every model is run with both: `(transitive clusters)` turns
  rowmatch's rule off, and `splink (cohesion clusters)` applies rowmatch's rule, through
  `rowmatch.cluster`, to the pairs Splink matched. dedupe has its own clustering.
* **Training input.** rowmatch takes the fields, with a comparison type for each, and no blocking
  or training rules. Splink also needs rules that are almost always right, with a guess of their
  recall, and a blocking rule per EM pass; these are listed in `SETUP` and follow its tutorials
  with small differences that do not disadvantage it (two of the tutorial's three prior rules,
  one to five million random pairs for `u` where the tutorial takes ten). dedupe learns from labelled pairs. A person normally
  answers its questions; here it is given every true pair in the dataset plus about 5,000 random
  pairs of different people (5,500 to 11,500 labels), **which the other tools never see**. Its
  scores are therefore scores on its own training labels.
* **`splink (tutorial settings)`** is Splink configured as its documentation recommends for
  `historical_50k`: combined name comparison, date-aware comparison, postcode comparison,
  term-frequency adjustments and ten hand-written blocking rules. Its tutorial clusters at 0.95;
  here the threshold is 0.9 like everywhere else, which costs it 0.004 of F1.

## Results

| dataset | rows | tool | time | precision | recall | F1 |
|---|---:|---|---:|---:|---:|---:|
| febrl1 | 1,000 | rowmatch | 0.04 s | 1.000 | 0.998 | 0.999 |
| febrl1 | 1,000 | rowmatch (transitive clusters) | 0.04 s | 1.000 | 0.998 | 0.999 |
| febrl1 | 1,000 | rowmatch (key blocking) | 0.02 s | 1.000 | 0.998 | 0.999 |
| febrl1 | 1,000 | rowmatch (key blocking + transitive clusters) | 0.02 s | 1.000 | 0.998 | 0.999 |
| febrl1 | 1,000 | splink | 0.93 s | 1.000 | 0.998 | 0.999 |
| febrl1 | 1,000 | splink (cohesion clusters) | 0.90 s | 1.000 | 0.998 | 0.999 |
| febrl1 | 1,000 | dedupe | 45.68 s | 1.000 | 0.998 | 0.999 |
| febrl2 | 5,000 | rowmatch | 0.16 s | 1.000 | 0.998 | 0.999 |
| febrl2 | 5,000 | rowmatch (transitive clusters) | 0.16 s | 1.000 | 0.998 | 0.999 |
| febrl2 | 5,000 | rowmatch (key blocking) | 0.04 s | 1.000 | 0.998 | 0.999 |
| febrl2 | 5,000 | rowmatch (key blocking + transitive clusters) | 0.04 s | 1.000 | 0.998 | 0.999 |
| febrl2 | 5,000 | splink | 2.16 s | 1.000 | 0.998 | 0.999 |
| febrl2 | 5,000 | splink (cohesion clusters) | 2.08 s | 1.000 | 0.998 | 0.999 |
| febrl2 | 5,000 | dedupe | 817 s | 0.997 | 0.995 | 0.996 |
| febrl3 | 5,000 | rowmatch | 0.16 s | 1.000 | 1.000 | 1.000 |
| febrl3 | 5,000 | rowmatch (transitive clusters) | 0.15 s | 0.999 | 1.000 | 1.000 |
| febrl3 | 5,000 | rowmatch (key blocking) | 0.04 s | 1.000 | 1.000 | 1.000 |
| febrl3 | 5,000 | rowmatch (key blocking + transitive clusters) | 0.04 s | 0.999 | 1.000 | 1.000 |
| febrl3 | 5,000 | splink | 1.49 s | 1.000 | 1.000 | 1.000 |
| febrl3 | 5,000 | splink (cohesion clusters) | 1.53 s | 1.000 | 1.000 | 1.000 |
| febrl3 | 5,000 | dedupe | 1,573 s | 0.997 | 0.998 | 0.998 |
| febrl4 | 10,000 | rowmatch | 0.45 s | 1.000 | 1.000 | 1.000 |
| febrl4 | 10,000 | rowmatch (transitive clusters) | 0.42 s | 1.000 | 1.000 | 1.000 |
| febrl4 | 10,000 | rowmatch (key blocking) | 0.07 s | 1.000 | 1.000 | 1.000 |
| febrl4 | 10,000 | rowmatch (key blocking + transitive clusters) | 0.07 s | 1.000 | 1.000 | 1.000 |
| febrl4 | 10,000 | splink | 2.27 s | 1.000 | 1.000 | 1.000 |
| febrl4 | 10,000 | splink (cohesion clusters) | 2.18 s | 1.000 | 1.000 | 1.000 |
| febrl4 | 10,000 | dedupe | 4,494 s | 0.999 | 1.000 | 1.000 |
| historical_50k | 50,578 | rowmatch | 2.20 s | 0.980 | 0.888 | 0.932 |
| historical_50k | 50,578 | rowmatch (transitive clusters) | 2.19 s | 0.314 | 0.926 | 0.469 |
| historical_50k | 50,578 | rowmatch (key blocking) | 1.25 s | 0.979 | 0.885 | 0.930 |
| historical_50k | 50,578 | rowmatch (key blocking + transitive clusters) | 1.23 s | 0.176 | 0.925 | 0.296 |
| historical_50k | 50,578 | splink | 10.28 s | 0.398 | 0.850 | 0.542 |
| historical_50k | 50,578 | splink (cohesion clusters) | 10.66 s | 0.983 | 0.798 | 0.881 |
| historical_50k | 50,578 | splink (tutorial settings) | 4.96 s | 0.893 | 0.766 | 0.824 |
| historical_50k | 50,578 | splink (tutorial settings + cohesion clusters) | 5.08 s | 0.979 | 0.700 | 0.817 |

The same dataset at a threshold of 0.99 ([`results-threshold-0.99.json`](results-threshold-0.99.json),
single runs):

| dataset | rows | tool | time | precision | recall | F1 |
|---|---:|---|---:|---:|---:|---:|
| historical_50k | 50,578 | rowmatch | 2.14 s | 0.992 | 0.830 | 0.904 |
| historical_50k | 50,578 | rowmatch (transitive clusters) | 2.17 s | 0.897 | 0.881 | 0.889 |
| historical_50k | 50,578 | rowmatch (key blocking) | 1.24 s | 0.993 | 0.822 | 0.899 |
| historical_50k | 50,578 | rowmatch (key blocking + transitive clusters) | 1.21 s | 0.891 | 0.874 | 0.882 |
| historical_50k | 50,578 | splink | 10.21 s | 0.979 | 0.758 | 0.854 |
| historical_50k | 50,578 | splink (cohesion clusters) | 10.44 s | 0.997 | 0.689 | 0.815 |
| historical_50k | 50,578 | splink (tutorial settings) | 4.87 s | 0.960 | 0.696 | 0.807 |
| historical_50k | 50,578 | splink (tutorial settings + cohesion clusters) | 5.16 s | 0.990 | 0.625 | 0.766 |

Measured on a 20-thread Intel Core i5-14600K under Windows 11, Python 3.14, on a desktop that was
in use. Splink's time on `historical_50k` was 5 s in one session and 10 s in another, so read the
times as rough. The versions in `results.json` are those of the last run. The dedupe rows are
single runs from an earlier session of the same script, with the same package versions and all
four datasets in one process; dedupe was not run on `historical_50k`, after needing 75 minutes
for 10,000 rows.

## Reading the results

* **On FEBRL every tool is close to perfect**, so these sets say little about quality. They do
  show that rowmatch reaches the same answers as two established tools from a field list alone,
  and that it does so in a fraction of a second.
* **Speed.** With its default blocking rowmatch is 5 to 26 times faster than Splink in these runs,
  and 8 to 49 times with the same key blocking. Against Splink's tuned configuration on
  `historical_50k` it is about twice as fast. Splink needs most of a second even for 1,000 rows,
  which points to a fixed start-up cost that matters less as tables grow; see the limits below
  before reading this as a general claim.
* **dedupe's times are for this setup, not for dedupe.** It was given thousands of labelled pairs,
  far more than a person would answer, and the clock covers learning from them as well as
  predicting. How the time splits between the two was not measured.

`historical_50k` is where the tools differ, and the eight rows are there to take the result
apart:

* **rowmatch's default is the best row in the table (0.932)**, and with Splink's blocking rules
  in place of its own it scores 0.930. The model learns from selective blocks only (500 rows at
  most), so being handed every pair of people with the same first name changes little: it
  matches 234,374 pairs with its own blocking and 234,338 with Splink's, 98.0% and 97.3% of
  them right.
* **Chaining is what ruins precision, for both tools.** The wrong matches, three quarters of
  them between different people born in the same place, join clusters of up to 996 rows with
  rowmatch's blocking and 1,559 with Splink's, and pairwise precision counts every pair inside a
  cluster. The cohesion rule takes the largest cluster down to 36 rows and precision from 0.314
  to 0.980, at a cost of four points of recall. Applied to Splink's matches it does the same:
  0.398 becomes 0.983.
* **Pair for pair, Splink is the more careful matcher.** On the same pairs and comparisons
  Splink matches 201,139 pairs and gets 3,207 wrong (98.4% right); rowmatch matches 234,338 and
  gets 6,292 wrong (97.3%). rowmatch finds about 30,000 more true pairs and makes twice the
  mistakes. With plain transitive clusters at 0.9, where each mistake can join two clusters,
  that leaves Splink ahead: 0.542 against 0.296. It is the one comparison of the six below in
  which it is (rowmatch first in each cell).

  | same pairs, same comparisons | threshold 0.9 | threshold 0.99 |
  |---|---:|---:|
  | transitive clusters: rowmatch / Splink | 0.296 / 0.542 | 0.882 / 0.854 |
  | cohesion rule: rowmatch / Splink | 0.930 / 0.881 | 0.899 / 0.815 |
  | best row with each tool's own clustering | 0.932 / 0.824 | 0.904 / 0.854 |

* **The threshold changes the picture.** At 0.99 Splink gets only 368 of 167,594 matches wrong,
  and plain transitive clusters give it 0.854, more than its tutorial configuration at 0.9.
  Stricter matches chain less, so the cohesion rule buys less: it then costs Splink recall
  without gaining much.
* **A tuned Splink reaches 0.824** with comparisons built for dates, postcodes and names and
  with term frequencies. It gets there with transitive clusters, which says its matches are
  cleaner still; the cohesion rule does not help it (0.817).

Three reasons not to read too much into rowmatch being ahead here:

* **Three choices were settled with this dataset in view.** The cohesion of 0.3: values from 0.2
  to 0.5 give F1 between 0.930 and 0.932 with default blocking and between 0.928 and 0.930 with
  key blocking, so the result does not hinge on it, but it was not chosen blind. Treating
  values shared by more than twenty rows as a level of their own, which was added to fix what
  placeholder values did on synthetic data and, with the other fixes of that round, moved the
  default from 0.893 to 0.932. And learning from selective blocks only, which was added after
  seeing key blocking score 0.867 here.
* **Nobody tuned Splink's threshold or clustering for it.** The 0.99 table shows how much there
  is to gain.
* **This is one dataset of one kind.**

## What this does not show

* **A sweep of the threshold.** Two values are not a curve. Tools place the same nominal
  probability at different points of their precision and recall.
* **Pairwise scores punish chaining.** One wrong link between two clusters of ten records adds a
  hundred wrong pairs. That is the right measure for a result used as is, and a harsh one for a
  result a person would review cluster by cluster.
* **Small data.** The largest set has 50,000 rows. Nothing here says how the tools compare at ten
  million rows, where Splink can move to Spark and rowmatch cannot.
* **Person records only.** No company, product or bibliographic data.
* **Configuration skill.** Both other tools can be tuned well beyond what is done here, by people
  who know them better.
