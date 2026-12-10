"""The chart menu: id, button label, how to fetch, how to render."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from prozorro.charts import data, render
from prozorro.charts.data import ChartFilters
from prozorro.db import connect_ro


@dataclass(frozen=True)
class ChartSpec:
    id: str
    label: str
    fetch: Callable
    render: Callable
    supports_defense_filter: bool = True


CHARTS: list[ChartSpec] = [
    ChartSpec("buyers", "🏢 Топ замовників", data.top_buyers, render.render_top_buyers),
    ChartSpec("suppliers", "🏆 Топ постачальників", data.top_suppliers, render.render_top_suppliers),
    ChartSpec("cpv", "📦 Категорії (CPV)", data.cpv_divisions, render.render_cpv_divisions),
    ChartSpec("methods", "📋 Види процедур", data.procurement_types, render.render_procurement_types),
    ChartSpec("competition", "⚔️ Конкуренція", data.competition, render.render_competition),
    ChartSpec("regions", "🗺 Регіони", data.regions, render.render_regions),
    ChartSpec("activity", "📈 Активність у часі", data.activity, render.render_activity),
    ChartSpec("budget", "💰 Бюджет і контракт", data.budget_vs_award, render.render_budget_vs_award),
    ChartSpec("kinds", "🛡 Оборонні vs решта", data.buyer_kinds, render.render_buyer_kinds,
              supports_defense_filter=False),
]
BY_ID = {c.id: c for c in CHARTS}


def build_chart(chart_id: str, db_path: Path, filters: ChartFilters) -> bytes:
    spec = BY_ID[chart_id]
    con = connect_ro(db_path)
    try:
        rows = spec.fetch(con, filters)
    finally:
        con.close()
    return spec.render(rows, filters)
