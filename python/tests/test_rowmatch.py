import math
from decimal import Decimal

import pytest
import rowmatch as rm

COMPANIES = {
    "name": [
        "SC Alfa Construct SRL",
        "Beta Trans SA",
        "ALFA CONSTRUCT S.R.L.",
        "Gama Software SRL",
        "Alfa Constrct",
        "Delta Media International SRL",
        "beta trans s.a.",
        "Omega Farm SRL",
    ],
    "city": ["Cluj-Napoca", "Iași", "CLUJ NAPOCA", "Brașov", "Cluj-Napoca", "Sibiu", "Iasi", None],
    "tax_id": ["RO 1001", "2002", "1001", "3003", None, "4004", "RO2002", "5005"],
}


def companies(copies: int = 40) -> dict[str, list]:
    """The eight rows above, plus unrelated filler so the model has something to learn from."""
    data = {column: list(values) for column, values in COMPANIES.items()}
    for i in range(copies * 5):
        data["name"].append(f"Firma {i:04d} Impex SRL")
        data["city"].append(["Arad", "Oradea", "Bacău", "Galați", "Deva"][i % 5])
        data["tax_id"].append(str(900000 + i))
    return data


@pytest.fixture(scope="module")
def result() -> rm.Result:
    model = rm.Model(
        rm.field("name", "jaro_winkler", normalize="company"),
        rm.field("city", "exact"),
        rm.field("tax_id", "exact", normalize="digits"),
    )
    return model.dedupe(companies())


def test_duplicates_share_a_cluster(result: rm.Result) -> None:
    ids = result.cluster_ids
    assert len(ids) == 208
    assert ids[0] == ids[2] == 0
    assert ids[1] == ids[6] == 1
    assert ids[3] == 3 and ids[5] == 5 and ids[7] == 7
    assert [0, 2] in [c[:2] for c in result.clusters()]


def test_stats_and_repr(result: rm.Result) -> None:
    stats = result.stats
    assert stats["rows"] == 208
    assert stats["total_pairs"] == 208 * 207 // 2
    assert stats["candidate_pairs"] < stats["total_pairs"]
    assert "rows=208" in repr(result)
    assert 0 < result.model["lambda"] < 1


def test_pairs_are_ordered_and_scored(result: rm.Result) -> None:
    assert result.pairs
    for a, b, probability in result.pairs:
        assert a < b
        assert 0.5 <= probability <= 1


def test_explain_adds_up(result: rm.Result) -> None:
    explanation = result.explain(0, 2)
    assert explanation.is_match and explanation.same_cluster
    assert math.isclose(
        explanation.weight, explanation.prior_weight + sum(f.weight for f in explanation.fields)
    )
    name, city, tax_id = explanation.fields
    assert name.normalized_a == name.normalized_b == "alfa construct"
    assert city.normalized_b == "cluj napoca"
    assert tax_id.level == "equal" and tax_id.weight > 0
    assert "match" in str(explanation)

    missing = result.explain(0, 7)
    assert missing.fields[1].level == "missing" and missing.fields[1].weight == 0
    assert not missing.is_match

    with pytest.raises(IndexError, match="out of range"):
        result.explain(0, 10_000)
    with pytest.raises(IndexError, match="out of range"):
        result.explain(-1, 0)
    with pytest.raises(ValueError, match="two different rows"):
        result.explain(3, 3)


def test_explanation_says_when_rows_are_joined_through_others() -> None:
    explanation = rm.Explanation(
        row_a=0,
        row_b=1,
        probability=0.4,
        weight=-0.6,
        prior_weight=-0.6,
        threshold=0.9,
        is_match=False,
        not_compared=False,
        same_cluster=True,
        fields=(),
    )
    assert "same cluster through other rows" in str(explanation)
    never_compared = rm.Explanation(
        row_a=0,
        row_b=1,
        probability=0.97,
        weight=5.0,
        prior_weight=-9.0,
        threshold=0.9,
        is_match=False,
        not_compared=True,
        same_cluster=True,
        fields=(),
    )
    assert "not compared" in str(never_compared)
    assert "same cluster through other rows" in str(never_compared)


def test_a_match_between_loose_clusters_is_said_to_be_one() -> None:
    explanation = rm.Explanation(
        row_a=0,
        row_b=1,
        probability=0.95,
        weight=4.2,
        prior_weight=-9.0,
        threshold=0.9,
        is_match=True,
        not_compared=False,
        same_cluster=False,
        fields=(),
    )
    assert "kept in separate clusters" in str(explanation)


def test_cluster_groups_links_from_anywhere() -> None:
    two_groups = [(0, 1, 0.99), (1, 2, 0.99), (0, 2, 0.99), (3, 4, 0.99), (4, 5, 0.99), (3, 5, 0.99)]
    bridge = [(2, 3, 0.95)]
    assert rm.cluster(7, two_groups + bridge) == [0, 0, 0, 3, 3, 3, 6]
    assert rm.cluster(7, two_groups + bridge, cohesion=0) == [0, 0, 0, 0, 0, 0, 6]
    assert rm.cluster(3, []) == [0, 1, 2]
    assert rm.cluster(0, []) == []
    with pytest.raises(ValueError, match="names row 7"):
        rm.cluster(7, [(0, 7, 0.9)])
    with pytest.raises(ValueError, match="counted from 0"):
        rm.cluster(7, [(-1, 2, 0.9)])
    with pytest.raises(ValueError, match="to itself"):
        rm.cluster(7, [(2, 2, 0.9)])
    with pytest.raises(ValueError, match="cohesion must be between 0 and 1"):
        rm.cluster(7, bridge, cohesion=1.5)


def test_cluster_agrees_with_dedupe(result: rm.Result) -> None:
    links = [link for link in result.pairs if link[2] >= result.threshold]
    assert rm.cluster(len(result.cluster_ids), links) == result.cluster_ids


def test_one_field_matches_on_equality() -> None:
    result = rm.Model("name").dedupe({"name": ["Alfa", "alfa", "Alfa Construct", "Beta", "ALFA"]})
    assert result.cluster_ids == [0, 0, 2, 3, 0]
    assert result.model["equal_only"]


def test_a_pair_that_blocking_missed_is_reported() -> None:
    data = companies()
    data["name"] += ["Firma 0007 Impex", "Firma 0008 Impex"]
    data["city"] += ["Oradea", "Galați"]
    data["tax_id"] += ["900007", None]
    model = rm.Model(
        rm.field("name", normalize="company"),
        rm.field("city", "exact"),
        rm.field("tax_id", "exact", normalize="digits"),
        blocking=rm.block("tax_id"),
    )
    result = model.dedupe(data)
    assert result.explain(15, 208).is_match
    missed = result.explain(16, 209)
    assert missed.not_compared and not missed.is_match and not missed.same_cluster


def test_results_are_copies(result: rm.Result) -> None:
    ids = result.cluster_ids
    ids[0] = 999
    assert result.cluster_ids[0] == 0
    assert [0, 2] in [c[:2] for c in result.clusters()]
    pairs = result.pairs
    pairs.clear()
    assert result.pairs
    assert result.threshold == 0.9


def test_input_shapes_agree(result: rm.Result) -> None:
    data = companies()
    model = rm.Model(
        rm.field("name", "jaro_winkler", normalize="company"),
        rm.field("city", "exact"),
        rm.field("tax_id", "exact", normalize="digits"),
    )
    rows = [dict(zip(data, values)) for values in zip(*data.values())]
    assert model.dedupe(rows).cluster_ids == result.cluster_ids

    class Frame:
        """Stands in for a DataFrame: has `columns` and column access."""

        columns = tuple(data)

        def __getitem__(self, name: str) -> list:
            return data[name]

    assert model.dedupe(Frame()).cluster_ids == result.cluster_ids


def test_non_string_values_and_nan() -> None:
    model = rm.Model(rm.field("code", "exact"))
    result = model.dedupe({"code": [101, 202, 101, float("nan"), None, 303.5]})
    assert result.cluster_ids[0] == result.cluster_ids[2]
    assert len(set(result.cluster_ids)) == 5


class NotAvailable:
    """Behaves like pandas.NA: comparing gives itself back, and it has no truth value."""

    def __ne__(self, other: object) -> "NotAvailable":
        return self

    def __bool__(self) -> bool:
        raise TypeError("boolean value of NA is ambiguous")

    def __str__(self) -> str:
        return "<NA>"


def test_every_kind_of_missing_value_is_missing() -> None:
    model = rm.Model(rm.field("code", "exact"))
    missing = [None, float("nan"), Decimal("NaN"), NotAvailable(), NotAvailable(), None]
    result = model.dedupe({"code": ["a", "b", "a", *missing]})
    assert result.cluster_ids == [0, 1, 0, 3, 4, 5, 6, 7, 8]
    assert result.explain(3, 6).fields[0].level == "missing"


def test_bytes_and_narrow_floats_read_like_text_and_numbers() -> None:
    import numbers

    class Narrow:
        def __init__(self, value: float) -> None:
            self.value = value

        def __float__(self) -> float:
            return self.value

        def __ne__(self, other: object) -> bool:
            return False

        def __str__(self) -> str:
            return f"{self.value}"

    numbers.Real.register(Narrow)
    result = rm.Model(rm.field("code", "exact", normalize="digits")).dedupe(
        {"code": [b"RO1001", "RO1001", Narrow(1001.0), bytearray(b"1001"), Narrow(7.5)]}
    )
    assert result.cluster_ids == [0, 0, 0, 0, 4]
    assert result.explain(0, 2).fields[0].value_b == "1001"
    assert result.explain(0, 4).fields[0].value_b == "7.5"


def test_a_column_must_be_a_list_of_values() -> None:
    model = rm.Model("code")
    with pytest.raises(TypeError, match="column 'code' must be a list of values"):
        model.dedupe({"code": "abca"})
    with pytest.raises(TypeError, match="column 'code' must be a list of values"):
        model.dedupe({"code": 5})


def test_whole_floats_read_as_integers() -> None:
    result = rm.Model(rm.field("code", "exact", normalize="digits")).dedupe({"code": [1001.0, "1001", 7.5]})
    evidence = result.explain(0, 1).fields[0]
    assert (evidence.value_a, evidence.normalized_a, evidence.level) == ("1001", "1001", "equal")
    assert result.explain(0, 2).fields[0].value_b == "7.5"


def test_pandas_frames() -> None:
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"code": ["a", None, "b", None, None, "a"]}, index=list("uvwxyz"))
    model = rm.Model("code")
    expected = [0, 1, 2, 3, 4, 0]
    assert model.dedupe(frame).cluster_ids == expected
    assert model.dedupe(frame.astype("string")).cluster_ids == expected
    assert model.dedupe(frame.convert_dtypes()).cluster_ids == expected

    dates = pd.DataFrame({"code": pd.to_datetime(["2020-01-01", None, None, "2020-01-01"])})
    assert model.dedupe(dates).cluster_ids == [0, 1, 2, 0]

    numbers = pd.DataFrame({"code": pd.array([7, None, None, 7], dtype="Int64")})
    assert model.dedupe(numbers).cluster_ids == [0, 1, 2, 0]

    twice = pd.concat([frame, frame], axis=1)
    with pytest.raises(ValueError, match="more than once"):
        model.dedupe(twice)


def test_rows_may_leave_keys_out() -> None:
    rows = [{"name": "Alfa"}, {"name": "Beta", "city": "Cluj"}, {"city": "Iasi"}]
    result = rm.Model("name", "city").dedupe(rows)
    assert len(result.cluster_ids) == 3
    with pytest.raises(ValueError, match="'phone' is not in the data"):
        rm.Model("phone").dedupe(rows)
    with pytest.raises(TypeError, match="one dict per row"):
        rm.Model("name").dedupe([("Alfa",), ("Beta",)])


def test_shorthand_for_fields_and_blocking() -> None:
    model = rm.Model("name", rm.field("tax_id", "exact"), blocking=rm.block("tax_id"))
    assert model.config["fields"][0] == rm.field("name")
    assert model.config["blocking"] == [rm.block("tax_id")]


def test_explicit_blocking() -> None:
    model = rm.Model(
        rm.field("name", normalize="company"),
        rm.field("tax_id", "exact", normalize="digits"),
        blocking=[rm.block("tax_id"), rm.block(tokens="name"), rm.block("city", ("name", 4))],
        threshold=0.8,
    )
    result = model.dedupe(companies())
    assert result.cluster_ids[0] == result.cluster_ids[2]


def test_bad_input_is_reported_clearly() -> None:
    with pytest.raises(ValueError, match="at least one field"):
        rm.Model()
    with pytest.raises(ValueError, match="compare must be one of"):
        rm.field("name", "soundex")
    with pytest.raises(ValueError, match="normalize must be one of"):
        rm.field("name", normalize="upper")
    with pytest.raises(ValueError, match="exactly one of"):
        rm.block("city", tokens="name")
    model = rm.Model(rm.field("name"))
    with pytest.raises(ValueError, match="'phone' is not in the data"):
        rm.Model(rm.field("phone")).dedupe({"name": ["a"]})
    with pytest.raises(TypeError, match="cannot read rows"):
        model.dedupe(42)


def test_a_bad_model_is_reported_when_it_is_made() -> None:
    with pytest.raises(ValueError, match="threshold must be between 0 and 1"):
        rm.Model("name", threshold=1.5)
    with pytest.raises(ValueError, match="finite"):
        rm.Model("name", threshold=float("nan"))
    with pytest.raises(ValueError, match="cohesion must be between 0 and 1"):
        rm.Model("name", cohesion=2)
    assert rm.Model("name", cohesion=0).config["cohesion"] == 0
    with pytest.raises(TypeError, match="unknown option 'no_such_option'"):
        rm.Model("name", no_such_option=1)
    with pytest.raises(TypeError, match="unknown option 'fields'"):
        rm.Model("name", fields=[rm.field("city")])
    with pytest.raises(TypeError, match=r"made with rm.field"):
        rm.Model(42)
    with pytest.raises(TypeError, match=r"made with rm.block"):
        rm.Model("name", blocking=["city"])
    with pytest.raises(TypeError, match=r"pass blocking=rm.block\('tax_id'\)"):
        rm.Model("name", blocking="tax_id")
    with pytest.raises(TypeError, match="max_block_size must be a whole number, got 500.0"):
        rm.Model("name", max_block_size=500.0)
    with pytest.raises(TypeError, match="cohesion must be a number, got None"):
        rm.Model("name", cohesion=None)
    with pytest.raises(TypeError, match="threshold must be a number"):
        rm.Model("name", threshold="high")
    with pytest.raises(TypeError, match=r"a key is a column name or a \(column, prefix length\) pair"):
        rm.block(["city", "name"])
    with pytest.raises(TypeError, match="a key is a column name"):
        rm.block(("name",))
    with pytest.raises(TypeError, match="a key is a column name"):
        rm.block(3)
    with pytest.raises(TypeError, match="the prefix length must be a whole number"):
        rm.block(("name", "four"))
    with pytest.raises(TypeError, match="tokens takes the name of a column"):
        rm.block(tokens="")
    with pytest.raises(TypeError, match="bands must be a whole number"):
        rm.block(minhash="name", bands=2.5)
    with pytest.raises(ValueError, match="bands"):
        rm.Model("name", blocking=rm.block(minhash="name", bands=2**20))
    with pytest.raises(ValueError, match="listed twice") as error:
        rm.Model("name", "name")
    assert "line 1" not in str(error.value)
    with pytest.raises(ValueError, match="invalid configuration: unknown variant") as error:
        rm.Model({"column": "name", "compare": "soundex"})
    assert "line 1" not in str(error.value)
