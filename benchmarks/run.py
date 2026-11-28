"""Run rowmatch, Splink and dedupe on the same public datasets and compare them.

    pip install -r benchmarks/requirements.txt
    python benchmarks/run.py                      # everything
    python benchmarks/run.py --datasets febrl3 --tools rowmatch,splink --out try.json

Every tool gets the same rows, the same columns and the same match threshold, and is scored by
the same function in this file. What differs is stated in benchmarks/README.md.
"""

from __future__ import annotations

import argparse
import importlib
import io
import json
import logging
import platform
import subprocess
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import pandas as pd

THRESHOLD = 0.9

# Columns compared in each dataset: (column, kind). "name" is free text with typos, "code" is a
# short identifier where a typo changes one character.
FEBRL_FIELDS = [
    ("given_name", "name"),
    ("surname", "name"),
    ("address_1", "name"),
    ("suburb", "name"),
    ("postcode", "code"),
    ("date_of_birth", "code"),
    ("soc_sec_id", "code"),
]
HISTORICAL_FIELDS = [
    ("first_name", "name"),
    ("surname", "name"),
    ("birth_place", "name"),
    ("occupation", "name"),
    ("dob", "code"),
    ("postcode_fake", "code"),
]

# What Splink needs beyond the fields. It has no similarity-based blocking, so it gets exact-key
# rules; it wants rules that are almost always right plus a guess of their recall, to set the
# prior; and it runs EM once per training rule. The choices follow Splink's own tutorials for
# these datasets.
SETUP = {
    "febrl": {
        "fields": FEBRL_FIELDS,
        "blocking": ["given_name", "surname", "postcode", "date_of_birth", "soc_sec_id"],
        "prior_rules": [["given_name", "surname", "date_of_birth"], ["soc_sec_id"]],
        "prior_recall": 0.9,
        "em_rules": [["given_name", "surname"], ["date_of_birth"]],
    },
    "historical": {
        "fields": HISTORICAL_FIELDS,
        "blocking": ["first_name", "surname", "dob", "postcode_fake", "birth_place"],
        "prior_rules": [["first_name", "surname", "dob"], ["dob", "postcode_fake"]],
        "prior_recall": 0.6,
        "em_rules": [["first_name", "surname"], ["dob"]],
    },
}


# --- datasets -----------------------------------------------------------------------------


def _febrl(frame: pd.DataFrame) -> pd.DataFrame:
    """FEBRL record ids look like rec-123-org and rec-123-dup-0; the number is the person."""
    frame = frame.reset_index()
    frame["entity"] = frame["rec_id"].str.extract(r"rec-(\d+)-", expand=False).astype(int)
    return frame.drop(columns="rec_id")


def load(name: str) -> tuple[pd.DataFrame, dict]:
    """A table with a `unique_id` column, an `entity` column (the truth) and text columns,
    and the setup for its family of datasets."""
    if name.startswith("febrl"):
        from recordlinkage import datasets

        if name == "febrl4":  # two files of 5,000 with one duplicate each, treated as one table
            frame = pd.concat([_febrl(part) for part in datasets.load_febrl4()], ignore_index=True)
        else:
            frame = _febrl(getattr(datasets, f"load_{name}")())
        setup = SETUP["febrl"]
    elif name == "historical_50k":
        from splink import splink_datasets

        frame = splink_datasets.historical_50k
        if not isinstance(frame, pd.DataFrame):  # Splink 5 hands out Arrow tables
            frame = frame.to_pandas()
        frame = frame.rename(columns={"cluster": "entity"}).drop(columns="unique_id")
        setup = SETUP["historical"]
    else:
        raise ValueError(f"unknown dataset {name!r}")

    columns = [column for column, _ in setup["fields"]]
    frame = frame[[*columns, "entity"]].copy()
    for column in columns:  # everything as text, missing as None
        frame[column] = frame[column].astype("string").str.strip().replace("", pd.NA)
        frame[column] = frame[column].astype(object).where(frame[column].notna(), None)
    frame.insert(0, "unique_id", range(len(frame)))
    return frame, setup


# --- scoring ------------------------------------------------------------------------------


def _pairs(counts) -> int:
    return sum(n * (n - 1) // 2 for n in counts)


def score(predicted: list, truth: list) -> dict[str, float]:
    """Pairwise precision, recall and F1 of a clustering against the true entities."""
    correct = _pairs(Counter(zip(predicted, truth)).values())
    claimed = _pairs(Counter(predicted).values())
    actual = _pairs(Counter(truth).values())
    precision = correct / claimed if claimed else 1.0
    recall = correct / actual if actual else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


# --- tools --------------------------------------------------------------------------------


def _levenshtein_cutoffs(frame: pd.DataFrame, column: str) -> list[float]:
    """Similarity cut-offs that mean "two edits" and "one edit" for values of this length."""
    length = int(frame[column].dropna().str.len().median())
    return [round(1 - 2 / length - 0.01, 3), round(1 - 1 / length - 0.01, 3)]


def run_rowmatch(frame, setup, *, key_blocking: bool = False, **options) -> list:
    import rowmatch as rm

    specs = []
    for column, kind in setup["fields"]:
        if kind == "name":
            specs.append(rm.field(column, "jaro_winkler", thresholds=[0.88, 0.94]))
        else:
            cutoffs = _levenshtein_cutoffs(frame, column)
            specs.append(rm.field(column, "levenshtein", normalize="none", thresholds=cutoffs))
    blocking = []
    if key_blocking:
        # The exact-key rules Splink gets, and like Splink no limit on the size of a block, so
        # that both tools score the same pairs.
        blocking = [rm.block(column) for column in setup["blocking"]]
        options["max_block_size"] = 10**9
    model = rm.Model(*specs, blocking=blocking, threshold=THRESHOLD, **options)
    return model.dedupe(frame).cluster_ids


def run_rowmatch_keys(frame, setup) -> list:
    return run_rowmatch(frame, setup, key_blocking=True)


def run_rowmatch_transitive(frame, setup) -> list:
    """rowmatch with plain transitive clusters, as Splink makes them: one match joins."""
    return run_rowmatch(frame, setup, cohesion=0.0)


def run_rowmatch_keys_transitive(frame, setup) -> list:
    """The like-for-like row against `splink`: its pairs, its comparisons, its clustering."""
    return run_rowmatch(frame, setup, key_blocking=True, cohesion=0.0)


def _splink_clusters(linker, predictions, frame, cohesion_rule: bool) -> list:
    """Clusters from Splink's predictions: its own, or rowmatch's rule applied to its links."""
    if cohesion_rule:
        import rowmatch as rm

        pairs = predictions.as_pandas_dataframe()
        pairs = pairs[pairs["match_probability"] >= THRESHOLD]
        links = zip(pairs["unique_id_l"], pairs["unique_id_r"], pairs["match_probability"])
        return rm.cluster(len(frame), links)  # unique_id is the row index
    clusters = linker.clustering.cluster_pairwise_predictions_at_threshold(
        predictions, threshold_match_probability=THRESHOLD
    ).as_pandas_dataframe()
    return clusters.set_index("unique_id")["cluster_id"].reindex(frame["unique_id"]).tolist()


def run_splink(frame, setup, *, cohesion_rule: bool = False) -> list:
    import splink.comparison_library as cl
    from splink import Linker, SettingsCreator, block_on
    from splink.backends.duckdb import DuckDBAPI

    comparisons = [
        cl.JaroWinklerAtThresholds(column, [0.94, 0.88])
        if kind == "name"
        else cl.LevenshteinAtThresholds(column, [1, 2])
        for column, kind in setup["fields"]
    ]
    settings = SettingsCreator(
        link_type="dedupe_only",
        comparisons=comparisons,
        blocking_rules_to_generate_predictions=[block_on(column) for column in setup["blocking"]],
    )
    table = DuckDBAPI().register(frame.drop(columns="entity"))
    linker = Linker(table, settings, log_level=logging.ERROR)

    # The steps of Splink's tutorials: a prior from rules that are almost always right, u from
    # random pairs, then m by EM under different blocking rules so every column gets estimated.
    linker.training.estimate_probability_two_random_records_match(
        [block_on(*rule) for rule in setup["prior_rules"]], recall=setup["prior_recall"]
    )
    linker.training.estimate_u_using_random_sampling(max_pairs=1e6, seed=1)
    for rule in setup["em_rules"]:
        linker.training.estimate_parameters_using_expectation_maximisation(block_on(*rule))

    predictions = linker.inference.predict(threshold_match_probability=0.5)
    return _splink_clusters(linker, predictions, frame, cohesion_rule)


def run_splink_cohesion(frame, setup) -> list:
    return run_splink(frame, setup, cohesion_rule=True)


def run_splink_tutorial_cohesion(frame, setup) -> list:
    return run_splink_tutorial(frame, setup, cohesion_rule=True)


def run_splink_tutorial(frame, setup, *, cohesion_rule: bool = False) -> list:
    """Splink configured as in its tutorial for the historical persons dataset.

    The plain `splink` run uses the same simple comparisons as rowmatch, which is the fair way to
    compare engines but not how Splink is meant to be used on this data. This run uses what its
    documentation recommends: a combined forename and surname comparison, a date-aware comparison
    for the date of birth, a postcode comparison, term-frequency adjustments, and blocking rules
    written for these columns. rowmatch has none of these features yet.
    """
    import splink.comparison_library as cl
    from splink import Linker, SettingsCreator, block_on
    from splink.backends.duckdb import DuckDBAPI

    if "first_name" not in frame.columns:
        raise NotImplementedError("tutorial settings exist only for historical_50k")
    table = frame.drop(columns="entity").copy()
    table["first_name_surname_concat"] = table["first_name"].str.cat(table["surname"], sep=" ")
    settings = SettingsCreator(
        link_type="dedupe_only",
        blocking_rules_to_generate_predictions=[
            block_on("substr(first_name,1,3)", "substr(surname,1,4)"),
            block_on("surname", "dob"),
            block_on("first_name", "dob"),
            block_on("postcode_fake", "first_name"),
            block_on("postcode_fake", "surname"),
            block_on("dob", "birth_place"),
            block_on("substr(postcode_fake,1,3)", "dob"),
            block_on("substr(postcode_fake,1,3)", "first_name"),
            block_on("substr(postcode_fake,1,3)", "surname"),
            block_on("substr(first_name,1,2)", "substr(surname,1,2)", "substr(dob,1,4)"),
        ],
        comparisons=[
            cl.ForenameSurnameComparison(
                "first_name", "surname", forename_surname_concat_col_name="first_name_surname_concat"
            ),
            cl.DateOfBirthComparison("dob", input_is_string=True),
            cl.PostcodeComparison("postcode_fake"),
            cl.ExactMatch("birth_place").configure(term_frequency_adjustments=True),
            cl.ExactMatch("occupation").configure(term_frequency_adjustments=True),
        ],
    )
    linker = Linker(DuckDBAPI().register(table), settings, log_level=logging.ERROR)
    linker.training.estimate_probability_two_random_records_match(
        [
            "l.first_name = r.first_name and l.surname = r.surname and l.dob = r.dob",
            (
                "substr(l.first_name,1,2) = substr(r.first_name,1,2) and l.surname = r.surname "
                "and substr(l.postcode_fake,1,2) = substr(r.postcode_fake,1,2)"
            ),
            "l.dob = r.dob and l.postcode_fake = r.postcode_fake",
        ],
        recall=0.6,
    )
    linker.training.estimate_u_using_random_sampling(max_pairs=5e6, seed=1)
    linker.training.estimate_parameters_using_expectation_maximisation(
        block_on("first_name", "surname"), estimate_without_term_frequencies=True
    )
    linker.training.estimate_parameters_using_expectation_maximisation(
        block_on("dob"), estimate_without_term_frequencies=True
    )
    predictions = linker.inference.predict(threshold_match_probability=0.5)
    return _splink_clusters(linker, predictions, frame, cohesion_rule)


def run_dedupe(frame, setup) -> list:
    import dedupe

    fields = setup["fields"]
    data = {
        row["unique_id"]: {**{column: row[column] for column, _ in fields}, "entity": row["entity"]}
        for row in frame.to_dict(orient="records")
    }
    variables = [dedupe.variables.String(column, has_missing=True) for column, _ in fields]
    model = dedupe.Dedupe(variables)
    # dedupe learns from labelled pairs, normally asked from a person. Here the labels come from
    # the truth, which the other two tools never see: every true pair, plus about 5,000 random
    # pairs of different entities.
    labelled = dedupe.training_data_dedupe(data, "entity", training_size=5000)
    # Existing labels are handed over as a training file, which also makes their records known
    # to the learner; marking pairs directly fails for records outside its sample.
    training_file = io.StringIO()
    dedupe.write_training(labelled, training_file)
    training_file.seek(0)
    model.prepare_training(data, training_file=training_file)
    model.train()
    cluster_of = {}
    for cluster_id, (members, _scores) in enumerate(model.partition(data, THRESHOLD)):
        for member in members:
            cluster_of[member] = cluster_id
    return [cluster_of.get(row_id, f"single-{row_id}") for row_id in frame["unique_id"]]


TOOLS = {
    "rowmatch": run_rowmatch,
    "rowmatch (transitive clusters)": run_rowmatch_transitive,
    "rowmatch (key blocking)": run_rowmatch_keys,
    "rowmatch (key blocking + transitive clusters)": run_rowmatch_keys_transitive,
    "splink": run_splink,
    "splink (cohesion clusters)": run_splink_cohesion,
    "splink (tutorial settings)": run_splink_tutorial,
    "splink (tutorial settings + cohesion clusters)": run_splink_tutorial_cohesion,
    "dedupe": run_dedupe,
}
DATASETS = ["febrl1", "febrl2", "febrl3", "febrl4", "historical_50k"]


def versions() -> dict[str, str]:
    from importlib.metadata import version

    found = {"python": platform.python_version(), "machine": platform.processor()}
    for package in ("rowmatch", "splink", "duckdb", "dedupe", "recordlinkage", "pandas"):
        try:
            found[package] = version(package)
        except Exception:  # noqa: BLE001 - a missing package just is not reported
            found[package] = "not installed"
    return found


def markdown(results: list[dict]) -> str:
    """The results as a Markdown table, one block of rows per dataset."""
    lines = [
        "| dataset | rows | tool | time | precision | recall | F1 |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in results:
        head = f"| {row['dataset']} | {row.get('rows', 0):,} | {row['tool']} |"
        if "error" in row:
            lines.append(f"{head} failed | | | |")
        else:
            seconds = row["seconds"]
            took = f"{seconds:.2f} s" if seconds < 100 else f"{seconds:,.0f} s"
            lines.append(f"{head} {took} | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} |")
    return "\n".join(lines)


def measure(dataset: str, tool: str) -> dict:
    """One tool on one dataset: the time it takes and how well it does."""
    # Loaded before the clock starts, so that no tool pays for its imports.
    importlib.import_module(tool.split()[0])
    if tool.startswith("splink"):
        importlib.import_module("splink.comparison_library")
        importlib.import_module("splink.backends.duckdb")
    row = {"dataset": dataset, "rows": 0, "tool": tool}
    try:
        frame, setup = load(dataset)
        truth = frame["entity"].tolist()
        row["rows"] = len(frame)
        started = time.perf_counter()
        clusters = TOOLS[tool](frame, setup)
        row["seconds"] = time.perf_counter() - started
        row.update(score(clusters, truth))
    except Exception as error:  # noqa: BLE001 - reported as a failed row, not a crash
        row["error"] = f"{type(error).__name__}: {error}"[:300]
    return row


def merged(old: list[dict], new: list[dict]) -> list[dict]:
    """`old` with every row that `new` measured again replaced, in dataset and tool order.

    dedupe needs hours where the others need seconds, so it is run on its own and merged in.
    """
    rows = {(row["dataset"], row["tool"]): row for row in [*old, *new] if row["tool"] in TOOLS}
    tools = list(TOOLS)
    return sorted(rows.values(), key=lambda row: (DATASETS.index(row["dataset"]), tools.index(row["tool"])))


def main() -> None:
    global THRESHOLD  # one setting, read by every tool function
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", type=Path, help="print a results file as a Markdown table and exit")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--tools", default=",".join(TOOLS))
    parser.add_argument("--skip-tools", default="", help="tools to leave out, for example dedupe")
    tutorial = [tool for tool in TOOLS if tool.startswith("splink (tutorial settings")]
    not_for_febrl = ",".join(f"{tool}:febrl{n}" for tool in tutorial for n in "1234")
    parser.add_argument(
        "--skip", default=f"dedupe:historical_50k,{not_for_febrl}", help="tool:dataset pairs to leave out"
    )
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results.json"))
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="start --out over; otherwise its rows are kept and only the pairs run now are replaced",
    )
    parser.add_argument("--merge", action="store_true", help=argparse.SUPPRESS)  # the default now
    parser.add_argument("--threshold", type=float, default=THRESHOLD, help="match threshold for every tool")
    parser.add_argument(
        "--repeat", type=int, default=1, help="measure this many times and keep the run with the median time"
    )
    parser.add_argument("--one", nargs=2, metavar=("DATASET", "TOOL"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.table:
        print(markdown(json.loads(args.table.read_text())["results"]))
        return
    warnings.filterwarnings("ignore")
    THRESHOLD = args.threshold
    if args.one:
        print(json.dumps(measure(*args.one)))
        return
    skipped = set(args.skip.split(",")) if args.skip else set()

    results = []
    for dataset in args.datasets.split(","):
        print(f"\n{dataset}", flush=True)
        for tool in args.tools.split(","):
            if f"{tool}:{dataset}" in skipped or tool in args.skip_tools.split(","):
                continue
            # A process of its own for every measurement: what one run leaves behind (a DuckDB
            # instance with its threads, for one) slows down whatever runs after it.
            rows = []
            for _ in range(args.repeat):
                child = subprocess.run(
                    [sys.executable, __file__, "--threshold", str(THRESHOLD), "--one", dataset, tool],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                try:
                    rows.append(json.loads(child.stdout.strip().splitlines()[-1]))
                except (IndexError, ValueError):
                    crash = child.stderr.strip()[-300:]
                    rows.append({"dataset": dataset, "rows": 0, "tool": tool, "error": crash})
            failed = [row for row in rows if "error" in row]
            timed = sorted((row for row in rows if "error" not in row), key=lambda row: row["seconds"])
            row = failed[0] if failed else timed[len(timed) // 2]
            if "error" in row:
                print(f"  {tool:<46} failed: {row['error']}", flush=True)
            else:
                print(
                    f"  {tool:<46} {row['seconds']:8.2f} s  precision {row['precision']:.3f}  "
                    f"recall {row['recall']:.3f}  F1 {row['f1']:.3f}",
                    flush=True,
                )
            results.append(row)

    if args.out.exists() and not args.fresh:
        earlier = json.loads(args.out.read_text())
        if earlier.get("threshold") != THRESHOLD:
            raise SystemExit(
                f"{args.out} was measured at threshold {earlier.get('threshold')}; use --fresh or --out"
            )
        results = merged(earlier["results"], results)
    args.out.write_text(
        json.dumps({"versions": versions(), "threshold": THRESHOLD, "results": results}, indent=2)
    )
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
