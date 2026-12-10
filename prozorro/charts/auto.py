"""Attach a bar chart to an SQL answer when its result is a simple ranking.

Deliberately a fixed heuristic over the executed result, never model-written
plotting code: nothing the LLM produces is ever executed here.

A chart is drawn only for: 3-25 rows, exactly one numeric column, one label
column (identifier-like text such as EDRPOU codes and tender numbers is not a
label), no missing or negative values, and unique labels.
"""

import re

import pandas as pd

from prozorro.charts import style
from prozorro.charts.render import render_ranked_bars

MIN_ROWS, MAX_ROWS = 3, 25
_MONEY_COLUMN = re.compile(r"sum|amount|spend|total|budget|price|cost|value|сум|варт|бюджет", re.IGNORECASE)
_ID_LIKE = re.compile(r"^[\dA-Za-z\-_/ ]{6,}$")


def _is_label_column(series: pd.Series) -> bool:
    if series.dtype != object and not pd.api.types.is_string_dtype(series):
        return False
    values = series.dropna().astype(str)
    if values.empty:
        return False
    # identifier columns: EDRPOU codes, tender numbers (UA-2026-...), hashes
    return not values.map(lambda v: bool(_ID_LIKE.match(v)) and any(ch.isdigit() for ch in v)).all()


def pick_columns(df: pd.DataFrame) -> tuple[str, str] | None:
    """(label_column, value_column) if the result is chartable, else None."""
    if not (MIN_ROWS <= len(df) <= MAX_ROWS):
        return None
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    labels = [c for c in df.columns if c not in numeric and _is_label_column(df[c])]
    if len(numeric) != 1 or not labels:
        return None
    label, value = labels[0], numeric[0]
    if df[value].isna().any() or (df[value] < 0).any() or df[label].isna().any():
        return None
    if df[label].astype(str).nunique() != len(df):
        return None
    return label, value


def auto_chart(df: pd.DataFrame | None, title: str) -> bytes | None:
    if df is None:
        return None
    cols = pick_columns(df)
    if cols is None:
        return None
    label, value = cols
    ranked = df.sort_values(value, ascending=False)
    formatter = style.fmt_uah if _MONEY_COLUMN.search(str(value)) else style.fmt_count
    return render_ranked_bars(ranked[label].astype(str), ranked[value].astype(float), formatter, title)
