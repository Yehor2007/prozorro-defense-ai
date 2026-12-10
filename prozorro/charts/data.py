"""The queries behind each chart. Every chart is "fetch rows -> render PNG"; this
module is the fetch half, so the render half stays a pure function of a DataFrame.

All filters are built from integers and fixed strings (never user text), and the
period is relative to the newest tender in the database rather than today's date,
so a stale database still produces a full chart.
"""

from dataclasses import dataclass

import pandas as pd

MASKED_SUPPLIER = (
    "supplier_name NOT ILIKE '%оборонний постачальник%' AND supplier_name NOT ILIKE '%приховано%'"
)
PERIODS = {30: "за останні 30 днів", 90: "за останні 90 днів", None: "за весь період"}


@dataclass(frozen=True)
class ChartFilters:
    period_days: int | None = None   # None = all time
    defense_only: bool = False

    def where(self) -> str:
        """Extra AND-conditions (leading ' AND ' included, or empty)."""
        parts = []
        if self.period_days:
            days = int(self.period_days)
            parts.append(f"date_created >= (SELECT MAX(date_created) FROM tenders) - INTERVAL '{days} days'")
        if self.defense_only:
            parts.append("buyer_kind = 'defense'")
        return "".join(f" AND {p}" for p in parts)

    def describe(self) -> str:
        text = PERIODS.get(self.period_days, f"за останні {self.period_days} днів")
        return text + (" · лише оборонні замовники" if self.defense_only else "")


def _q(con, sql: str) -> pd.DataFrame:
    return con.execute(sql).fetchdf()


def top_buyers(con, f: ChartFilters) -> pd.DataFrame:
    return _q(con, f"""
        SELECT any_value(buyer_name) AS name, SUM(awarded_amount) AS spend, COUNT(*) AS n
        FROM tenders
        WHERE awarded_amount IS NOT NULL AND buyer_edrpou IS NOT NULL{f.where()}
        GROUP BY buyer_edrpou ORDER BY spend DESC LIMIT 10""")


def top_suppliers(con, f: ChartFilters) -> dict[str, pd.DataFrame]:
    base = f"""
        SELECT any_value(supplier_name) AS name, COUNT(*) AS n, SUM(awarded_amount) AS spend
        FROM tenders
        WHERE supplier_edrpou IS NOT NULL AND {MASKED_SUPPLIER}{f.where()}
        GROUP BY supplier_edrpou"""
    return {
        "by_count": _q(con, base + " ORDER BY n DESC, spend DESC NULLS LAST LIMIT 10"),
        "by_spend": _q(con, base + " HAVING SUM(awarded_amount) IS NOT NULL ORDER BY spend DESC LIMIT 10"),
    }


def cpv_divisions(con, f: ChartFilters) -> pd.DataFrame:
    return _q(con, f"""
        SELECT substr(cpv_main, 1, 2) AS division, SUM(awarded_amount) AS spend, COUNT(*) AS n
        FROM tenders
        WHERE cpv_main IS NOT NULL AND awarded_amount IS NOT NULL{f.where()}
        GROUP BY 1 ORDER BY spend DESC LIMIT 10""")


def procurement_types(con, f: ChartFilters) -> pd.DataFrame:
    return _q(con, f"""
        SELECT procurement_method_type AS method, COUNT(*) AS n
        FROM tenders WHERE procurement_method_type IS NOT NULL{f.where()}
        GROUP BY 1 ORDER BY n DESC LIMIT 8""")


def competition(con, f: ChartFilters) -> pd.DataFrame:
    # 'reporting' contracts have no bidding (n_bids is always 0), so they say nothing about competition.
    return _q(con, f"""
        SELECT procurement_method_type AS method,
               COUNT(*) FILTER (WHERE n_bids = 1) AS single,
               COUNT(*) FILTER (WHERE n_bids >= 2) AS multi
        FROM tenders
        WHERE n_bids >= 1 AND procurement_method_type IS NOT NULL
          AND procurement_method_type <> 'reporting'{f.where()}
        GROUP BY 1 HAVING COUNT(*) >= 20 ORDER BY COUNT(*) DESC LIMIT 6""")


def regions(con, f: ChartFilters) -> pd.DataFrame:
    return _q(con, f"""
        SELECT buyer_region AS region, COUNT(*) AS n
        FROM tenders WHERE buyer_region IS NOT NULL{f.where()}
        GROUP BY 1 ORDER BY n DESC LIMIT 12""")


DAY_SPAN_MAX = 45     # up to ~6 weeks: one column per day
WEEK_SPAN_MAX = 120   # up to ~4 months: per week; beyond that: per month


def activity(con, f: ChartFilters) -> dict:
    """New tenders per day / week / month — the granularity follows the span, so a
    30-day window gets ~30 columns instead of 4 and all-time gets one per month."""
    first, last = con.execute(
        f"SELECT MIN(date_created), MAX(date_created) FROM tenders WHERE date_created IS NOT NULL{f.where()}"
    ).fetchone()
    if first is None:
        return {"df": pd.DataFrame(columns=["bucket", "n"]), "unit": "month", "partial_last": False}
    span = (last - first).days
    unit = "day" if span <= DAY_SPAN_MAX else "week" if span <= WEEK_SPAN_MAX else "month"
    df = _q(con, f"""
        SELECT date_trunc('{unit}', date_created) AS bucket, COUNT(*) AS n
        FROM tenders WHERE date_created IS NOT NULL{f.where()} GROUP BY 1 ORDER BY 1""")
    if f.period_days and unit != "day" and len(df) > 1 and df["bucket"].iloc[0] < pd.Timestamp(first).floor("D"):
        df = df.iloc[1:].reset_index(drop=True)  # the window starts mid-bucket: a half-empty first column would mislead
    last_ts = pd.Timestamp(last)
    partial = {
        "day": False,
        "week": last_ts.weekday() < 6,
        "month": last_ts.day < last_ts.days_in_month,
    }[unit]
    return {"df": df, "unit": unit, "partial_last": bool(partial)}


BUDGET_BIN = 0.05
BUDGET_LOW, BUDGET_HIGH = 0.5, 1.5


def budget_vs_award(con, f: ChartFilters) -> pd.DataFrame:
    """Award / budget ratio in 5% bins, clipped to [50%, 150%] at the edges."""
    return _q(con, f"""
        SELECT floor(least(greatest(awarded_amount / budget_amount, {BUDGET_LOW}), {BUDGET_HIGH - 1e-9}) / {BUDGET_BIN}) * {BUDGET_BIN} AS bin,
               COUNT(*) AS n
        FROM tenders
        WHERE awarded_amount > 0 AND budget_amount > 0 AND procurement_method_type <> 'reporting'{f.where()}
        GROUP BY 1 ORDER BY 1""")


def buyer_kinds(con, f: ChartFilters) -> pd.DataFrame:
    # `defense_only` is meaningless here (the chart IS the defense-vs-rest split), so only the period applies.
    period_only = ChartFilters(f.period_days, False)
    return _q(con, f"""
        SELECT buyer_kind AS kind, COUNT(*) AS n, COALESCE(SUM(awarded_amount), 0) AS spend
        FROM tenders WHERE buyer_kind IS NOT NULL{period_only.where()}
        GROUP BY 1 ORDER BY n DESC""")
