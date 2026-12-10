"""Pure renderers: DataFrame (+ filters) in, PNG bytes out. No database, no network,
no exceptions on empty input (an explanatory placeholder image instead)."""

import matplotlib.dates as mdates
import pandas as pd
from matplotlib.ticker import FuncFormatter

from prozorro.charts import style
from prozorro.charts.cpv import division_name
from prozorro.charts.data import BUDGET_BIN, ChartFilters
from prozorro.charts.style import BLUE, GRID, INK, INK_SECONDARY, MUTED, ORANGE

METHOD_LABELS = {
    "reporting": "Звіт про договір",
    "priceQuotation": "Запит цінових пропозицій",
    "aboveThreshold": "Відкриті торги (понад поріг)",
    "belowThreshold": "Допорогова закупівля",
    "requestForProposal": "Запит пропозицій",
    "competitiveOrdering": "Конкурентне замовлення",
    "aboveThresholdUA": "Відкриті торги (UA)",
    "aboveThresholdEU": "Відкриті торги (EU)",
    "negotiation": "Переговорна процедура",
    "negotiation.quick": "Переговорна (прискорена)",
    "simple.defense": "Спрощена (оборона)",
    "closeFrameworkAgreementUA": "Рамкова угода",
}
KIND_LABELS = {
    "general": "Загальні замовники", "defense": "Оборонні", "authority": "Органи влади",
    "special": "Спеціальні", "central": "Центральні органи закупівель", "social": "Соціальні", "other": "Інші",
}
BAR_HEIGHT = 0.55


def _method(m) -> str:
    return METHOD_LABELS.get(m, str(m))


def _hbar(ax, labels, values, fmt, color=BLUE, colors=None):
    """Horizontal bars, largest on top, one number at each tip, no x-axis (the tip labels carry it)."""
    n = len(values)
    ys = list(range(n))
    ax.barh(ys, values, height=BAR_HEIGHT, color=colors or color, edgecolor="none")
    ax.set_yticks(ys, [style.truncate(label) for label in labels])
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", labelsize=9, colors=INK)
    top = max(values) if n else 1
    for y, v in zip(ys, values, strict=True):
        ax.text(v + top * 0.015, y, fmt(v), va="center", ha="left", fontsize=9, color=INK)
    ax.set_xlim(0, top * 1.3)


def _finish(fig, rect=(0.02, 0.04, 0.98, 0.86)):
    fig.tight_layout(rect=rect)
    return style.to_png(fig)


def _empty(df) -> bool:
    return df is None or len(df) == 0


# ------------------------------------------------------------------ rankings
def render_top_buyers(df: pd.DataFrame, f: ChartFilters) -> bytes:
    title = "Топ-10 замовників за сумою контрактів"
    if _empty(df):
        return style.empty_chart(title)
    fig, (ax,) = style.new_figure(title, f.describe())
    _hbar(ax, df["name"], df["spend"], style.fmt_uah)
    return _finish(fig)


def render_top_suppliers(data: dict, f: ChartFilters) -> bytes:
    title = "Топ-10 постачальників"
    if _empty(data["by_count"]):
        return style.empty_chart(title)
    fig, axes = style.new_figure(title, f.describe() + " · без замаскованих «Оборонний постачальник»", panels=2, stacked=True)
    cnt, spend = data["by_count"], data["by_spend"]
    _hbar(axes[0], cnt["name"], cnt["n"], style.fmt_count)
    axes[0].set_title("за кількістю перемог", fontsize=10, color=INK_SECONDARY, loc="left")
    _hbar(axes[1], spend["name"], spend["spend"], style.fmt_uah)
    axes[1].set_title("за сумою контрактів", fontsize=10, color=INK_SECONDARY, loc="left")
    return _finish(fig)


def render_cpv_divisions(df: pd.DataFrame, f: ChartFilters) -> bytes:
    title = "Витрати за категоріями (розділи CPV)"
    if _empty(df):
        return style.empty_chart(title)
    fig, (ax,) = style.new_figure(title, f.describe() + " · сума контрактів")
    _hbar(ax, [division_name(d) for d in df["division"]], df["spend"], style.fmt_uah)
    return _finish(fig)


def render_procurement_types(df: pd.DataFrame, f: ChartFilters) -> bytes:
    title = "Види процедур закупівель"
    if _empty(df):
        return style.empty_chart(title)
    fig, (ax,) = style.new_figure(title, f.describe() + " · кількість тендерів")
    _hbar(ax, [_method(m) for m in df["method"]], df["n"], style.fmt_count)
    return _finish(fig)


def render_regions(df: pd.DataFrame, f: ChartFilters) -> bytes:
    title = "Тендери за регіонами замовників"
    if _empty(df):
        return style.empty_chart(title)
    fig, (ax,) = style.new_figure(title, f.describe() + " · кількість тендерів")
    _hbar(ax, df["region"], df["n"], style.fmt_count)
    return _finish(fig)


# --------------------------------------------------------------- composition
def render_competition(df: pd.DataFrame, f: ChartFilters) -> bytes:
    title = "Конкуренція: одна пропозиція чи кілька"
    if _empty(df):
        return style.empty_chart(title)
    fig, (ax,) = style.new_figure(
        title, f.describe() + " · частка тендерів із ≥1 пропозицією, без «звітів про договір»"
    )
    total = df["single"] + df["multi"]
    single_pct = df["single"] / total * 100
    multi_pct = df["multi"] / total * 100
    ys = list(range(len(df)))
    gap = 0.4  # surface gap between the two segments, in percent points
    ax.barh(ys, single_pct - gap, height=BAR_HEIGHT, color=BLUE, label="Одна пропозиція")
    ax.barh(ys, multi_pct - gap, left=single_pct + gap, height=BAR_HEIGHT, color=ORANGE, label="Дві і більше")
    ax.set_yticks(ys, [style.truncate(_method(m)) for m in df["method"]])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", labelsize=9, colors=INK)
    for y, s, n in zip(ys, single_pct, total, strict=True):
        ax.text(101, y, f"{style.fmt_pct(s)} з однією\nn = {style.fmt_count(n)}", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, 100)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    return _finish(fig)


def render_buyer_kinds(df: pd.DataFrame, f: ChartFilters) -> bytes:
    title = "Оборонні замовники проти решти"
    if _empty(df):
        return style.empty_chart(title)
    period = ChartFilters(f.period_days, False).describe()
    fig, axes = style.new_figure(title, period + " · оборонні виділено кольором", panels=2)
    by_n = df.sort_values("n", ascending=False)
    _hbar(axes[0], [KIND_LABELS.get(k, k) for k in by_n["kind"]], by_n["n"], style.fmt_count,
          colors=[BLUE if k == "defense" else MUTED for k in by_n["kind"]])
    axes[0].set_title("кількість тендерів", fontsize=10, color=INK_SECONDARY, loc="left")
    by_s = df.sort_values("spend", ascending=False)
    _hbar(axes[1], [KIND_LABELS.get(k, k) for k in by_s["kind"]], by_s["spend"], style.fmt_uah,
          colors=[BLUE if k == "defense" else MUTED for k in by_s["kind"]])
    axes[1].set_title("сума контрактів", fontsize=10, color=INK_SECONDARY, loc="left")
    return _finish(fig)


# ------------------------------------------------------------------ over time
ACTIVITY_UNITS = {  # title suffix, column width in days, tick format
    "day": ("за днями", 0.8, "%d.%m"),
    "week": ("за тижнями", 5.6, "%d.%m"),
    "month": ("за місяцями", 24.0, "%m.%Y"),
}
NEGLIGIBLE_SHARE = 0.01  # leading periods below 1% of the peak are noise, not a trend


def trim_negligible_leading(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop leading periods whose count is under 1% of the peak (a long, empty runway
    squeezes the real data into the right edge). Returns the frame and how many went."""
    keep = df.index[df["n"] >= df["n"].max() * NEGLIGIBLE_SHARE]
    trimmed = int(keep[0]) if len(keep) else 0
    return df.iloc[trimmed:].reset_index(drop=True), trimmed


def render_activity(data: dict, f: ChartFilters) -> bytes:
    df, unit = data["df"], data["unit"]
    word, width, tick_format = ACTIVITY_UNITS[unit]
    title = f"Активність: нові тендери {word}"
    if _empty(df):
        return style.empty_chart(title)

    # Columns, not a line: a line would draw straight across gaps in the data (the
    # database has a real hole between early 2024 and mid-2026) as if it were a trend.
    df, trimmed = trim_negligible_leading(df)

    notes = []
    if trimmed:
        notes.append(f"без {trimmed} початкових періодів із поодинокими тендерами")
    if data["partial_last"]:
        notes.append("останній період неповний (світліший)")
    fig, (ax,) = style.new_figure(title, " · ".join([f.describe(), *notes]))
    x, y = df["bucket"], df["n"]
    colors = [BLUE] * len(df)
    bars = ax.bar(x, y, width=width, color=colors)
    if data["partial_last"] and len(bars):
        bars[-1].set_alpha(0.45)
    peak = int(y.idxmax())
    ax.annotate(f"пік: {style.fmt_count(y[peak])}", (x[peak], y[peak]), textcoords="offset points",
                xytext=(0, 5), ha="center", fontsize=9, color=INK)
    if peak != len(y) - 1:
        ax.annotate(style.fmt_count(y.iloc[-1]), (x.iloc[-1], y.iloc[-1]), textcoords="offset points",
                    xytext=(0, 5), ha="center", fontsize=9, color=INK)
    ax.set_ylim(0, y.max() * 1.15)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: style.fmt_count(v)))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=8, minticks=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter(tick_format))
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    return _finish(fig)


def render_budget_vs_award(df: pd.DataFrame, f: ChartFilters) -> bytes:
    title = "Контракт відносно бюджету тендера"
    if _empty(df) or df["n"].sum() == 0:
        return style.empty_chart(title)
    total = df["n"].sum()
    over = df.loc[df["bin"] >= 1.0, "n"].sum() / total * 100
    fig, (ax,) = style.new_figure(
        title, f.describe() + f" · {style.fmt_pct(over)} тендерів дорожчі за бюджет · без «звітів про договір»"
    )
    inside = df[df["bin"] < 1.0]
    outside = df[df["bin"] >= 1.0]
    width = BUDGET_BIN * 100 * 0.86
    ax.bar(inside["bin"] * 100, inside["n"], width=width, align="edge", color=BLUE, label="В межах бюджету")
    ax.bar(outside["bin"] * 100, outside["n"], width=width, align="edge", color=ORANGE, label="Перевищує бюджет")
    ax.set_xticks(range(50, 151, 10))
    ax.set_xlim(48, 152)
    ax.set_xlabel("Сума контракту, % від бюджету (крайні значення згруповано: ≤50% і ≥150%)", fontsize=8.5, color=INK_SECONDARY)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: style.fmt_count(v)))
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
    return _finish(fig)


def render_ranked_bars(labels, values, formatter, title: str) -> bytes:
    """Generic ranking chart used for SQL answers (see prozorro.charts.auto)."""
    fig, (ax,) = style.new_figure(style.truncate(title, 70), "за результатом запиту")
    fig.set_size_inches(style.WIDTH_IN, max(style.HEIGHT_IN, 0.3 * len(values) + 2.0))
    _hbar(ax, list(labels), list(values), formatter)
    return _finish(fig)
