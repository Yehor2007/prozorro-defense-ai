import io
from datetime import datetime, timedelta

import duckdb
import pandas as pd
import pytest
from PIL import Image

from prozorro.answer import Answer
from prozorro.charts import auto, data, style
from prozorro.charts.catalog import BY_ID, CHARTS, build_chart
from prozorro.charts.cpv import CPV_DIVISIONS, division_name
from prozorro.charts.data import ChartFilters

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
LATEST = datetime(2026, 8, 31)


def assert_png(blob: bytes, min_width=600):
    assert blob[:8] == PNG_MAGIC
    img = Image.open(io.BytesIO(blob))
    assert img.width >= min_width and img.height >= 300


# ------------------------------------------------------------------ fixtures
@pytest.fixture
def populated(empty_real_schema_db):
    """A small market: two buyers (one defense), three suppliers (one masked),
    several procurement types, old and recent tenders."""
    rows = []

    def add(i, *, days_ago=5, buyer="b1", kind="general", region="Київська область", supplier="s1",
            masked=False, amount=100.0, budget=120.0, method="priceQuotation", bids=2, cpv="33100000-1"):
        rows.append((
            f"t{i}", f"UA-2026-08-{(i % 28) + 1:02d}-{i:06d}-a", LATEST - timedelta(days=days_ago),
            method, bids, cpv, amount, budget,
            "Оборонний постачальник" if masked else f"Постачальник {supplier}",
            "99999999" if masked else f"EDR-{supplier}", f"Замовник {buyer}", f"BUY-{buyer}", kind, region,
        ))

    i = 0
    for _ in range(6):
        add(i := i + 1, supplier="s1", amount=1000.0)
    for _ in range(3):
        add(i := i + 1, supplier="s2", amount=5000.0, buyer="b2", kind="defense", region="Львівська область")
    for _ in range(4):
        add(i := i + 1, masked=True, amount=9000.0, buyer="b2", kind="defense")
    for _ in range(25):  # enough single/multi-bid tenders to pass the competition HAVING
        add(i := i + 1, method="aboveThreshold", bids=1 if i % 5 else 3, supplier="s3", amount=200.0, budget=100.0)
    for _ in range(4):
        add(i := i + 1, method="reporting", bids=0, amount=50.0, budget=50.0)
    add(i := i + 1, days_ago=400, supplier="s1", amount=300.0)  # outside any 30/90-day window
    con = duckdb.connect(str(empty_real_schema_db))
    con.executemany(
        "INSERT INTO tenders (tender_id, tender_number, date_created, procurement_method_type, n_bids, cpv_main, "
        "awarded_amount, budget_amount, supplier_name, supplier_edrpou, buyer_name, buyer_edrpou, buyer_kind, buyer_region) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows,
    )
    con.close()
    return empty_real_schema_db


def fetch(db, fn, f=None):
    con = duckdb.connect(str(db), read_only=True)
    try:
        return fn(con, f or ChartFilters())
    finally:
        con.close()


# --------------------------------------------------------------------- style
@pytest.mark.parametrize("value,expected", [
    (46_700_000, "46.7 млн грн"), (1_104_198_000, "1.1 млрд грн"), (1_000_000_000, "1 млрд грн"),
    (123_456_789, "123 млн грн"), (12_300, "12.3 тис. грн"), (950, "950 грн"), (0, "0 грн"),
])
def test_fmt_uah(value, expected):
    assert style.fmt_uah(value) == expected


def test_fmt_helpers():
    assert style.fmt_count(113777) == "113 777"
    assert style.fmt_pct(74.4) == "74%"
    assert style.fmt_uah(5_000_000, with_unit=False) == "5 млн"


def test_truncate_shortens_legal_forms_and_long_names():
    assert style.truncate("Товариство з обмеженою відповідальністю «Рога»") == "ТОВ «Рога»"
    assert style.truncate("Військова частина А4638") == "в/ч А4638"
    out = style.truncate("Х" * 100, 20)
    assert len(out) == 20 and out.endswith("…")
    assert style.truncate("  a \n b  ") == "a b"


def test_empty_chart_is_a_png():
    assert_png(style.empty_chart("Тест"))


# ------------------------------------------------------------------------ cpv
def test_division_name():
    assert division_name("33600000-6") == "33 · " + CPV_DIVISIONS["33"]
    assert division_name("99000000-7") == "99 · (інше)"
    assert division_name(None) == "н/д"


# -------------------------------------------------------------------- filters
def test_filters_build_safe_sql_and_describe_themselves():
    assert ChartFilters().where() == ""
    w = ChartFilters(30, True).where()
    assert "INTERVAL '30 days'" in w and "buyer_kind = 'defense'" in w
    assert ChartFilters(90).describe() == "за останні 90 днів"
    assert "лише оборонні" in ChartFilters(None, True).describe()


# ------------------------------------------------------------------ data layer
def test_period_is_relative_to_the_newest_tender_not_today(populated):
    all_time = fetch(populated, data.regions)["n"].sum()
    recent = fetch(populated, data.regions, ChartFilters(30))["n"].sum()
    assert all_time == recent + 1  # only the 400-day-old tender drops out


def test_defense_only_filters_buyers(populated):
    df = fetch(populated, data.top_buyers, ChartFilters(defense_only=True))
    assert list(df["name"]) == ["Замовник b2"]


def test_top_buyers_sorted_by_spend_and_grouped_by_edrpou(populated):
    df = fetch(populated, data.top_buyers)
    assert list(df["spend"]) == sorted(df["spend"], reverse=True)
    assert df["name"].is_unique


def test_suppliers_exclude_masked_bucket_and_group_by_edrpou(populated):
    d = fetch(populated, data.top_suppliers)
    for key in ("by_count", "by_spend"):
        assert not d[key]["name"].str.contains("Оборонний", case=False).any()
    assert d["by_count"].iloc[0]["name"] == "Постачальник s3"   # 25 wins
    assert d["by_spend"].iloc[0]["name"] == "Постачальник s2"   # s2: 3 x 5000 = 15 000 (s1: 6 300, s3: 5 000)


def test_competition_excludes_reporting_and_thin_groups(populated):
    df = fetch(populated, data.competition)
    assert list(df["method"]) == ["aboveThreshold"]      # 'reporting' (n_bids=0) and groups < 20 are out
    row = df.iloc[0]
    assert row["single"] + row["multi"] == 25 and row["single"] > row["multi"]


def test_competition_excludes_reporting_even_if_it_carried_bids(populated):
    """The exclusion is explicit, not an accident of n_bids being 0 on reporting rows today."""
    con = duckdb.connect(str(populated))
    con.executemany(
        "INSERT INTO tenders (tender_id, procurement_method_type, n_bids) VALUES (?, 'reporting', 2)",
        [(f"r{i}",) for i in range(30)],
    )
    con.close()
    assert list(fetch(populated, data.competition)["method"]) == ["aboveThreshold"]


def test_budget_bins_clip_extremes_and_skip_reporting(populated):
    df = fetch(populated, data.budget_vs_award)
    assert df["bin"].min() >= data.BUDGET_LOW - 1e-9 and df["bin"].max() < data.BUDGET_HIGH
    assert df["n"].sum() == 6 + 3 + 4 + 25 + 1           # everything except the 4 reporting rows


def test_buyer_kinds_ignores_defense_only(populated):
    only = fetch(populated, data.buyer_kinds, ChartFilters(defense_only=True))
    everyone = fetch(populated, data.buyer_kinds)
    assert set(only["kind"]) == set(everyone["kind"]) == {"general", "defense"}


def test_activity_granularity_follows_the_span(populated):
    month = fetch(populated, data.activity)
    day = fetch(populated, data.activity, ChartFilters(30))
    assert month["unit"] == "month" and day["unit"] == "day"
    assert month["partial_last"] is True    # latest tender is on the 26th of a 31-day month
    assert day["partial_last"] is False     # a day column is never "still filling up"
    con = duckdb.connect(str(populated))
    con.execute(
        "INSERT INTO tenders (tender_id, date_created) VALUES ('w1', ?), ('w2', ?)",
        [LATEST - timedelta(days=80), LATEST - timedelta(days=70)],
    )
    con.close()
    assert fetch(populated, data.activity, ChartFilters(90))["unit"] == "week"


def test_activity_drops_a_half_empty_first_bucket_inside_a_period_window(populated):
    con = duckdb.connect(str(populated))
    con.executemany(
        "INSERT INTO tenders (tender_id, date_created) VALUES (?, ?)",
        [(f"x{i}", LATEST - timedelta(days=d)) for i, d in enumerate([89, 83, 76, 70, 63, 56, 49])],
    )
    con.close()
    windowed = fetch(populated, data.activity, ChartFilters(90))
    assert windowed["unit"] == "week"
    window_start = pd.Timestamp(LATEST - timedelta(days=90))
    # every remaining bucket starts inside the window (the clipped first week is gone)
    assert (pd.to_datetime(windowed["df"]["bucket"]).dt.tz_localize(None) >= window_start.floor("D") - pd.Timedelta(days=0)).all()


def test_trim_negligible_leading_periods():
    from prozorro.charts.render import trim_negligible_leading

    df = pd.DataFrame({"bucket": range(6), "n": [1, 2, 500, 1, 900, 1000]})
    out, trimmed = trim_negligible_leading(df)
    assert trimmed == 2 and list(out["n"]) == [500, 1, 900, 1000]   # inner dips are real data, kept
    same, none = trim_negligible_leading(pd.DataFrame({"bucket": range(3), "n": [5, 6, 7]}))
    assert none == 0 and len(same) == 3


def test_activity_chart_trims_negligible_leading_periods_and_still_renders():
    from prozorro.charts.render import render_activity

    buckets = pd.date_range("2022-01-01", periods=40, freq="MS")
    counts = [1] * 30 + [900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800]
    blob = render_activity(
        {"df": pd.DataFrame({"bucket": buckets, "n": counts}), "unit": "month", "partial_last": True}, ChartFilters()
    )
    assert_png(blob)


# --------------------------------------------------------- every catalog chart
@pytest.mark.parametrize("spec", CHARTS, ids=lambda s: s.id)
@pytest.mark.parametrize("filters", [ChartFilters(), ChartFilters(30, True)], ids=["all", "30d-defense"])
def test_every_chart_renders_a_png_from_real_shaped_data(spec, filters, populated):
    assert_png(build_chart(spec.id, populated, filters))


@pytest.mark.parametrize("spec", CHARTS, ids=lambda s: s.id)
def test_every_chart_survives_an_empty_database(spec, empty_real_schema_db):
    assert_png(build_chart(spec.id, empty_real_schema_db, ChartFilters()))


def test_catalog_ids_are_unique_and_button_data_fits_telegram():
    assert len({c.id for c in CHARTS}) == len(CHARTS) == 9
    assert all(len(f"chart:show:{c.id}".encode()) <= 64 for c in CHARTS)
    assert set(BY_ID) == {c.id for c in CHARTS}


def test_unknown_chart_is_a_key_error(populated):
    with pytest.raises(KeyError):
        build_chart("nope", populated, ChartFilters())


# ------------------------------------------------------- SQL-answer auto-chart
def frame(**cols):
    return pd.DataFrame(cols)


@pytest.mark.parametrize("df,expected", [
    (frame(name=["a", "b", "c"], n=[3, 2, 1]), ("name", "n")),
    (frame(name=["a", "b", "c"], edrpou=["12345678", "23456789", "34567890"], wins=[3, 2, 1]), ("name", "wins")),
    (frame(name=list("abcdefghij"), total=[float(i) for i in range(10)]), ("name", "total")),
])
def test_chartable_results(df, expected):
    assert auto.pick_columns(df) == expected


@pytest.mark.parametrize("df,why", [
    (frame(name=["a", "b"], n=[2, 1]), "too few rows"),
    (frame(name=[str(i) + "x" for i in range(26)], n=range(26)), "too many rows"),
    (frame(name=["a", "b", "c"], n=[3, 2, 1], m=[1, 1, 1]), "two numeric columns"),
    (frame(name=["a", "b", "c"], n=[3, None, 1]), "missing value"),
    (frame(name=["a", "b", "c"], n=[3, -2, 1]), "negative value"),
    (frame(name=["a", "a", "b"], n=[3, 2, 1]), "duplicate labels"),
    (frame(n=[3, 2, 1]), "no label column"),
    (frame(num=["UA-2026-08-01-000001-a", "UA-2026-08-01-000002-a", "UA-2026-08-01-000003-a"], n=[3, 2, 1]),
     "tender numbers are identifiers, not labels"),
])
def test_results_that_are_not_charted(df, why):
    assert auto.pick_columns(df) is None, why


def test_auto_chart_returns_png_or_none():
    assert_png(auto.auto_chart(frame(buyer=["a", "b", "c"], total_amount=[3e9, 2e8, 1e6]), "Топ замовників"))
    assert auto.auto_chart(frame(name=["a", "b"], n=[2, 1]), "x") is None
    assert auto.auto_chart(None, "x") is None


def test_auto_chart_handles_the_maximum_row_count():
    assert_png(auto.auto_chart(frame(name=[f"Замовник {i}" for i in range(25)], n=range(25, 0, -1)), "Q"))


# -------------------------------------------------------------------- Answer
def test_answer_is_a_str_that_carries_its_table():
    table = frame(a=[1])
    ans = Answer("текст", table=table)
    assert ans == "текст" and isinstance(ans, str) and ans.table is table
    assert Answer("x").table is None
    assert str(ans) == "текст" and type(str(ans)) is str
