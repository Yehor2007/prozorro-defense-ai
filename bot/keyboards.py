"""Button labels and keyboards."""

from aiogram.types import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    ReplyKeyboardMarkup,
)

from prozorro.charts.catalog import CHARTS
from prozorro.charts.data import ChartFilters

BTN_SQL = "📊 Аналітика ринку (SQL)"
BTN_RAG = "🔎 Пошук тендерів (RAG)"
BTN_ANOMALY = "🚨 Перевірка аномалій"
BTN_SCHEMES = "🚨 Пошук схем (Аудит)"
BTN_CHARTS = "📈 Графіки"

MAIN_KEYBOARD = ReplyKeyboardMarkup(
    keyboard=[
        [KeyboardButton(text=BTN_SQL), KeyboardButton(text=BTN_RAG)],
        [KeyboardButton(text=BTN_ANOMALY), KeyboardButton(text=BTN_CHARTS)],
        [KeyboardButton(text=BTN_SCHEMES)],
    ],
    resize_keyboard=True,
)

# callback_data for each inline button — matched by handle_scheme_callback
# via a "scheme:" prefix filter.
SCHEMES_KEYBOARD = InlineKeyboardMarkup(inline_keyboard=[
    [InlineKeyboardButton(text="🔍 Перевірити дроблення тендерів", callback_data="scheme:splitting")],
    [InlineKeyboardButton(text="💰 Перевірити переплати", callback_data="scheme:overpricing")],
    [InlineKeyboardButton(text="🏢 Аналіз монополій", callback_data="scheme:monopoly")],
])


# ---- /charts menu. callback_data: "chart:show:<id>", "chart:period:<30|90|all>", "chart:defense"
PERIOD_BUTTONS = [(30, "30 днів"), (90, "90 днів"), (None, "Весь період")]


def parse_chart_callback(data: str) -> tuple[str, str | None]:
    """'chart:period:90' -> ('period', '90'); 'chart:defense' -> ('defense', None)."""
    parts = (data or "").split(":")
    if len(parts) < 2 or parts[0] != "chart":
        raise ValueError(f"not a chart callback: {data!r}")
    return parts[1], (parts[2] if len(parts) > 2 else None)


def charts_keyboard(filters: ChartFilters) -> InlineKeyboardMarkup:
    rows = []
    buttons = [InlineKeyboardButton(text=c.label, callback_data=f"chart:show:{c.id}") for c in CHARTS]
    rows += [buttons[i:i + 2] for i in range(0, len(buttons), 2)]
    rows.append([
        InlineKeyboardButton(
            text=("✅ " if filters.period_days == days else "") + label,
            callback_data=f"chart:period:{days if days else 'all'}",
        )
        for days, label in PERIOD_BUTTONS
    ])
    rows.append([InlineKeyboardButton(
        text=("✅ " if filters.defense_only else "☐ ") + "Лише оборонні замовники",
        callback_data="chart:defense",
    )])
    return InlineKeyboardMarkup(inline_keyboard=rows)
