"""rowmatch: find the rows that describe the same real-world thing.

>>> import rowmatch as rm
>>> model = rm.Model(
...     rm.field("name", "jaro_winkler", normalize="company"),
...     rm.field("city", "exact"),
... )
>>> result = model.dedupe({"name": ["SC Alfa SRL", "Alfa S.R.L.", "Beta SA"],
...                        "city": ["Cluj", "cluj", "Iasi"]})
>>> len(result.cluster_ids)
3
"""

from __future__ import annotations

import json
import numbers
import operator
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from . import _rowmatch

__version__: str = _rowmatch.__version__
__all__ = ["Explanation", "FieldEvidence", "Model", "Result", "__version__", "block", "cluster", "field"]

METRICS = ("exact", "jaro_winkler", "levenshtein", "token_set")
NORMALIZERS = ("none", "text", "company", "digits")
OPTIONS = ("cohesion", "max_block_size", "keep_pairs_above", "u_sample_pairs", "seed")


def field(
    column: str,
    compare: str = "jaro_winkler",
    *,
    normalize: str = "text",
    thresholds: Sequence[float] | None = None,
) -> dict[str, Any]:
    """A column to compare.

    compare: "exact", "jaro_winkler" (names), "levenshtein" (codes) or "token_set" (reordered words).
    normalize: "text" (lowercase ASCII words), "company" (also drops legal forms such as SRL or Ltd),
        "digits" (keeps only digits, for tax ids and phone numbers) or "none".
    thresholds: similarity cut-offs between comparison levels, increasing, each between 0 and 1.
    """
    if compare not in METRICS:
        raise ValueError(f"compare must be one of {METRICS}, got {compare!r}")
    if normalize not in NORMALIZERS:
        raise ValueError(f"normalize must be one of {NORMALIZERS}, got {normalize!r}")
    spec: dict[str, Any] = {"column": column, "compare": compare, "normalize": normalize}
    if thresholds is not None:
        spec["thresholds"] = [float(t) for t in thresholds]
    return spec


def block(
    *keys: str | tuple[str, int],
    tokens: str | None = None,
    minhash: str | None = None,
    bands: int = 16,
    rows: int = 3,
) -> dict[str, Any]:
    """A blocking rule: which pairs of rows get compared at all.

    block("tax_id")                 rows with the same tax id
    block("city", ("name", 4))      same city and the same first four characters of the name
    block(tokens="name")            rows sharing a word of the name
    block(minhash="name")           rows whose names are spelled alike

    Give exactly one of: positional keys, tokens, minhash.
    """
    given = sum([bool(keys), tokens is not None, minhash is not None])
    if given != 1:
        raise ValueError("block() takes exactly one of: positional keys, tokens=, minhash=")
    rule: dict[str, Any] = {"bands": _whole("bands", bands), "rows": _whole("rows", rows)}
    if keys:
        rule["keys"] = [_key(k) for k in keys]
    elif tokens is not None:
        rule["tokens"] = _column_name("tokens", tokens)
    else:
        rule["minhash"] = _column_name("minhash", minhash)
    return rule


def _column_name(what: str, value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{what} takes the name of a column, got {value!r}")
    return value


def _key(key: Any) -> dict[str, Any]:
    """One part of a key rule: a column, or a column and how many leading characters count."""
    if isinstance(key, str) and key:
        return {"column": key}
    if isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], str) and key[0]:
        return {"column": key[0], "prefix": _whole("the prefix length", key[1])}
    raise TypeError(
        f"a key is a column name or a (column, prefix length) pair such as ('name', 4), got {key!r}"
    )


def _whole(what: str, value: Any) -> int:
    """`value` as a whole number, or an error that names the setting."""
    if isinstance(value, bool):
        raise TypeError(f"{what} must be a whole number, got {value!r}")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{what} must be a whole number, got {value!r}") from None


def _number(what: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{what} must be a number, got {value!r}")
    return float(value)


def cluster(rows: int, links: Iterable[tuple[int, int, float]], *, cohesion: float = 0.3) -> list[int]:
    """Cluster ids for `rows` rows, from pairs that someone has already decided are matches.

    links: (row_a, row_b, probability) for every matched pair, rows counted from 0. They can come
        from `Result.pairs`, from another tool, or from a person.
    cohesion: two groups of rows become one cluster only if at least this share of the pairs
        between them are links. 0 joins on a single link, which is plain transitive closure.

    Links are followed strongest first. Returns one id per row; the id of a cluster is the index
    of its first row, and a row without links is a cluster of its own.

    >>> cluster(5, [(0, 1, 0.99), (3, 4, 0.99), (1, 3, 0.91)])
    [0, 0, 2, 3, 3]
    >>> cluster(5, [(0, 1, 0.99), (3, 4, 0.99), (1, 3, 0.91)], cohesion=0)
    [0, 0, 2, 0, 0]
    """
    triples = [(operator.index(a), operator.index(b), float(p)) for a, b, p in links]
    for a, b, _ in triples:
        if a < 0 or b < 0:
            raise ValueError(f"a link names row {min(a, b)}; rows are counted from 0")
    return _rowmatch.cluster(operator.index(rows), triples, float(cohesion))


@dataclass(frozen=True)
class FieldEvidence:
    """What one field says about a pair of rows."""

    column: str
    value_a: str
    value_b: str
    normalized_a: str
    normalized_b: str
    similarity: float | None
    level: str
    m: float | None
    u: float | None
    weight: float


@dataclass(frozen=True)
class Explanation:
    """Why two rows did or did not match. Weights are in bits and add up to `weight`.

    is_match: the run compared these rows and scored them at or above the threshold. They can
        still be in different clusters, when their clusters have too little else in common.
    not_compared: the score is high enough to have been kept, yet blocking never proposed the
        pair, so the run did not compare these rows.
    same_cluster: the rows ended up in the same cluster, possibly through other rows.
    """

    row_a: int
    row_b: int
    probability: float
    weight: float
    prior_weight: float
    threshold: float
    is_match: bool
    not_compared: bool
    same_cluster: bool
    fields: tuple[FieldEvidence, ...]

    def __str__(self) -> str:
        if self.is_match and not self.same_cluster:
            verdict = (
                "match, but kept in separate clusters: too few of the pairs between the two clusters match"
            )
        elif self.is_match:
            verdict = "match"
        elif self.not_compared and self.probability >= self.threshold and self.same_cluster:
            verdict = (
                "not compared (blocking never proposed this pair), but in the same cluster through other rows"
            )
        elif self.not_compared and self.probability >= self.threshold:
            verdict = "not matched: blocking never proposed this pair, so the rows were not compared"
        elif self.same_cluster:
            verdict = "not a direct match, but in the same cluster through other rows"
        else:
            verdict = "no match"
        lines = [
            (
                f"rows {self.row_a} and {self.row_b}: {verdict}, "
                f"probability {self.probability:.4f} (threshold {self.threshold})"
            ),
            f"{self.prior_weight:+8.2f}  (prior)",
        ]
        for f in self.fields:
            lines.append(f"{f.weight:+8.2f}  {f.column}: {f.level}: {f.value_a!r} vs {f.value_b!r}")
        lines.append(f"{self.weight:+8.2f}  total")
        return "\n".join(lines)


class Result:
    """The outcome of `Model.dedupe`."""

    def __init__(self, native: Any) -> None:
        self._native = native
        self._cluster_ids: list[int] = native.cluster_ids
        self._pairs: list[tuple[int, int, float]] | None = None

    @property
    def cluster_ids(self) -> list[int]:
        """One id per input row. Rows with the same id are the same entity.

        The id of a cluster is the index of its first row. Each access returns a new list.
        """
        return list(self._cluster_ids)

    @property
    def pairs(self) -> list[tuple[int, int, float]]:
        """Compared pairs kept for review, as (row_a, row_b, probability).

        Each access returns a new list: keep it in a variable instead of indexing `result.pairs`
        in a loop.
        """
        if self._pairs is None:
            self._pairs = self._native.pairs
        return list(self._pairs)

    @property
    def threshold(self) -> float:
        """The probability at or above which two rows were matched."""
        return self._native.threshold

    @property
    def stats(self) -> dict[str, int]:
        """Counts that describe the run: rows, candidate pairs, clusters and so on."""
        return json.loads(self._native.stats_json())

    @property
    def model(self) -> dict[str, Any]:
        """The learned parameters: lambda, and m and u per field and level.

        `converged` says whether the estimate settled. `equal_only` is true when at most one
        field had values that differ between rows: nothing can back a single field up, so rows
        were matched when that field was equal and on nothing else.
        """
        return json.loads(self._native.model_json())

    def clusters(self, *, min_size: int = 2) -> list[list[int]]:
        """Row indices grouped by entity, largest group first. By default only the duplicates."""
        groups: dict[int, list[int]] = {}
        for row, cluster in enumerate(self._cluster_ids):
            groups.setdefault(cluster, []).append(row)
        found = [rows for rows in groups.values() if len(rows) >= min_size]
        found.sort(key=lambda rows: (-len(rows), rows[0]))
        return found

    def explain(self, row_a: int, row_b: int) -> Explanation:
        """Break the score of two rows down by field. Works for any two different rows."""
        rows = len(self._cluster_ids)
        row_a, row_b = operator.index(row_a), operator.index(row_b)
        for row in (row_a, row_b):
            if not 0 <= row < rows:
                raise IndexError(f"row {row} is out of range: the data has {rows} rows, counted from 0")
        if row_a == row_b:
            raise ValueError(f"explain() compares two different rows, got row {row_a} twice")
        data = json.loads(self._native.explain_json(row_a, row_b))
        fields = tuple(FieldEvidence(**f) for f in data.pop("fields"))
        return Explanation(fields=fields, **data)

    def __repr__(self) -> str:
        s = self.stats
        return (
            f"<rowmatch.Result rows={s['rows']} entities={s['clusters']} "
            f"duplicate_rows={s['duplicate_rows']} matched_pairs={s['matched_pairs']}>"
        )


class Model:
    """A configured deduplication.

    fields: what to compare, each made with `field(...)`. A bare column name means `field(name)`.
    blocking: which pairs to compare: one `block(...)` or a list of them. Leave empty for
        sensible defaults.
    threshold: probability at or above which two rows are the same entity.
    options: advanced settings passed through:
        cohesion (default 0.3): two groups of rows become one cluster only if at least this
            share of the pairs between them match. 0 joins them on a single match, which lets
            one wrong match chain clusters together.
        max_block_size (default 500): blocks with more rows than this are skipped.
        keep_pairs_above, u_sample_pairs, seed.

    Mistakes in any of these are reported here, before any data is read.
    """

    def __init__(
        self,
        *fields: Mapping[str, Any] | str,
        blocking: Iterable[Mapping[str, Any]] | Mapping[str, Any] = (),
        threshold: float = 0.9,
        **options: Any,
    ) -> None:
        if not fields:
            raise ValueError("give at least one field to compare, for example rm.field('name')")
        unknown = sorted(set(options) - set(OPTIONS))
        if unknown:
            raise TypeError(f"unknown option {unknown[0]!r}; the options are {', '.join(OPTIONS)}")
        if isinstance(blocking, Mapping):
            blocking = [blocking]
        if isinstance(blocking, (str, bytes)):
            raise TypeError(
                f"blocking takes rules made with rm.block(...): "
                f"to compare rows with the same {blocking!r}, pass blocking=rm.block({blocking!r})"
            )
        rules = list(blocking)
        for rule in rules:
            if not isinstance(rule, Mapping):
                raise TypeError(f"blocking rules are made with rm.block(...), got {rule!r}")
        for name in ("max_block_size", "u_sample_pairs", "seed"):
            if name in options:
                options[name] = _whole(name, options[name])
        for name in ("cohesion", "keep_pairs_above"):
            if name in options:
                options[name] = _number(name, options[name])
        self.config: dict[str, Any] = {
            "fields": [_field_spec(f) for f in fields],
            "blocking": [dict(rule) for rule in rules],
            "threshold": _number("threshold", threshold),
            **options,
        }
        _rowmatch.check_config(self._config_json())

    def _config_json(self) -> str:
        try:
            return json.dumps(self.config, default=_plain, allow_nan=False)
        except ValueError:
            raise ValueError("threshold and the other numeric settings must be finite numbers") from None

    def _columns(self) -> list[str]:
        columns = [f["column"] for f in self.config["fields"]]
        for rule in self.config["blocking"]:
            columns += [k["column"] for k in rule.get("keys", [])]
            columns += [c for c in (rule.get("tokens"), rule.get("minhash")) if c]
        return list(dict.fromkeys(columns))

    def dedupe(self, data: Any) -> Result:
        """Find the rows of `data` that are the same entity.

        data: a pandas or Polars DataFrame, a dict of column name to list of values,
            or a list of dicts (one per row).
        """
        columns = self._columns()
        values = [_to_strings(_column(data, name)) for name in columns]
        result = Result(_rowmatch.dedupe(columns, values, self._config_json()))
        model = result.model
        if not model["converged"]:
            warnings.warn(
                f"the model did not settle in {model['iterations']} iterations; treat the result with care",
                RuntimeWarning,
                stacklevel=2,
            )
        return result

    def __repr__(self) -> str:
        return f"rowmatch.Model({', '.join(f['column'] for f in self.config['fields'])})"


def _field_spec(spec: Any) -> dict[str, Any]:
    if isinstance(spec, str):
        return field(spec)
    if isinstance(spec, Mapping):
        return dict(spec)
    raise TypeError(f"fields are made with rm.field(...) or given as column names, got {spec!r}")


def _plain(value: Any) -> Any:
    """NumPy scalars in the settings, as plain Python numbers for JSON."""
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"{value!r} cannot be used as a setting")


def _column(data: Any, name: str) -> Iterable[Any]:
    """The values of one column, whatever container `data` is."""
    if isinstance(data, Mapping):
        if name not in data:
            raise ValueError(f"column {name!r} is not in the data")
        values = data[name]
        # A string would be read as one row per character.
        if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
            raise TypeError(f"column {name!r} must be a list of values, got {values!r}")
        return values
    if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        try:
            values = [row.get(name) for row in data]
            known = not data or any(name in row for row in data)
        except (AttributeError, TypeError):
            raise TypeError("a list of rows must hold one dict per row") from None
        if not known:
            raise ValueError(f"column {name!r} is not in the data")
        return values
    # pyarrow tables name their columns in `column_names`; pandas and Polars in `columns`.
    names = getattr(data, "column_names", None)
    if names is None:
        names = getattr(data, "columns", None)
    if names is not None:
        if name not in names:
            raise ValueError(f"column {name!r} is not in the data")
        column = data[name]
        if getattr(column, "ndim", 1) != 1:  # pandas hands back a frame for a repeated label
            raise ValueError(f"column {name!r} appears more than once in the data")
        for method in ("to_list", "to_pylist"):
            if hasattr(column, method):
                return getattr(column, method)()
        return list(column)
    raise TypeError(
        f"cannot read rows from {type(data).__name__}: pass a DataFrame, a dict of lists or a list of dicts"
    )


def _is_missing(value: Any) -> bool:
    """None, NaN in any numeric type, pandas.NA and NaT."""
    if value is None:
        return True
    try:
        # Only NaN-like values differ from themselves.
        return bool(value != value)  # noqa: PLR0124
    except TypeError:  # pandas.NA refuses to be read as true or false
        return True
    except ValueError:  # an array in a cell: not a scalar, so not a missing one
        return False


def _to_strings(values: Iterable[Any]) -> list[str | None]:
    """Everything becomes text; missing values become None.

    Whole numbers stored as floats are written without the ".0": pandas turns an integer column
    with gaps into floats, and 1001.0 should still read as 1001. Bytes are read as UTF-8.
    """
    out: list[str | None] = []
    for value in values:
        if isinstance(value, str):
            out.append(value)
        elif isinstance(value, (bytes, bytearray)):
            out.append(bytes(value).decode("utf-8", errors="replace"))
        elif _is_missing(value):
            out.append(None)
        elif isinstance(value, (bool, numbers.Integral)) or not isinstance(value, numbers.Real):
            out.append(str(value))
        else:  # a float of any width, NumPy's included
            number = float(value)
            out.append(str(int(number)) if number.is_integer() else str(value))
    return out
