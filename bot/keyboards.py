"""Button labels and keyboards."""

from aiogram.types import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    ReplyKeyboardMarkup,
)

BTN_SQL = "📊 Аналітика ринку (SQL)"
BTN_RAG = "🔎 Пошук тендерів (RAG)"
BTN_ANOMALY = "🚨 Перевірка аномалій"
BTN_SCHEMES = "🚨 Пошук схем (Аудит)"

MAIN_KEYBOARD = ReplyKeyboardMarkup(
    keyboard=[
        [KeyboardButton(text=BTN_SQL), KeyboardButton(text=BTN_RAG)],
        [KeyboardButton(text=BTN_ANOMALY)],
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
