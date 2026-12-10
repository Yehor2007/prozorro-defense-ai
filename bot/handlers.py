"""Telegram handlers. Registered in bot/app.py; aiogram injects `collection`,
`embedder`, `db_path` and `llm_model` by parameter name from the dispatcher's
workflow data."""

import asyncio
import logging
from pathlib import Path

from aiogram.filters import CommandObject
from aiogram.types import CallbackQuery, Message

from bot import state
from bot.dbqueries import fetch_stats, fetch_tender
from bot.formatting import format_stats, format_tender_analysis
from bot.keyboards import BTN_SQL, MAIN_KEYBOARD, SCHEMES_KEYBOARD
from bot.messaging import answer_with_placeholder
from bot.texts import (
    ANOMALY_SCAN_QUERY,
    SCHEME_PARAM_PROMPTS,
    SPLITTING_SCAN_QUERY,
    WELCOME_TEXT,
)
from prozorro.config import TOP_K
from prozorro.db import BUSY_MESSAGE, DatabaseBusyError
from prozorro.investigations.pipeline import run_investigation
from prozorro.routing.router import answer_query
from prozorro.sql.pipeline import answer_sql_query
from prozorro.vector.embedder import Embedder
from prozorro.vector.pipeline import answer_vector_query

logger = logging.getLogger(__name__)


async def cmd_start(message: Message) -> None:
    await message.answer(WELCOME_TEXT, reply_markup=MAIN_KEYBOARD)


async def cmd_stats(message: Message, db_path: Path) -> None:
    try:
        stats = await asyncio.to_thread(fetch_stats, db_path)
    except DatabaseBusyError:
        await message.answer(BUSY_MESSAGE)
        return
    await message.answer(format_stats(stats))


async def cmd_analyze(message: Message, command: CommandObject, db_path: Path) -> None:
    tender_id = (command.args or "").strip()
    if not tender_id:
        await message.answer(
            "Вкажіть номер тендера: /analyze UA-2024-01-01-000110-a"
        )
        return

    try:
        found = await asyncio.to_thread(fetch_tender, db_path, tender_id)
    except DatabaseBusyError:
        await message.answer(BUSY_MESSAGE)
        return
    if found is None:
        await message.answer(f"Тендер {tender_id!r} не знайдено в базі.")
        return

    tender, category_avg = found
    await message.answer(format_tender_analysis(tender, category_avg))


async def handle_mode_button(message: Message) -> None:
    text = (message.text or "").strip()
    mode = "sql" if text == BTN_SQL else "vector"
    state.pending_mode[message.chat.id] = mode
    prompt = (
        "Введіть аналітичне питання (напр. «скільки тендерів на генератори "
        "створено у 2024 році» або «хто найчастіше виграє тендери»):"
        if mode == "sql"
        else "Введіть тему для пошуку (напр. «дрони для розвідки»):"
    )
    await message.answer(prompt)


async def handle_anomaly_button(message: Message, db_path: Path, llm_model: str) -> None:
    await answer_with_placeholder(
        message, answer_sql_query, db_path, llm_model, ANOMALY_SCAN_QUERY,
        error_text="Сталася помилка під час перевірки аномалій. Спробуйте ще раз.",
        log_message="Anomaly scan failed",
    )


async def cmd_schemes(message: Message) -> None:
    await message.answer("Оберіть тип перевірки:", reply_markup=SCHEMES_KEYBOARD)


async def handle_scheme_callback(callback: CallbackQuery, db_path: Path, llm_model: str) -> None:
    # Acknowledge immediately so Telegram stops showing the loading spinner
    # on the tapped button, independent of how long the investigation takes.
    await callback.answer()
    kind = (callback.data or "").split(":", 1)[-1]

    if kind == "splitting":
        # No parameter needed — the splitting template scans the whole
        # market by default — so this can run immediately, same pattern
        # as the BTN_ANOMALY canned scan.
        await answer_with_placeholder(
            callback.message, run_investigation, "splitting", db_path, llm_model, SPLITTING_SCAN_QUERY,
            error_text="Сталася помилка під час перевірки. Спробуйте ще раз.",
            log_message="Splitting investigation failed",
        )
        return

    # monopoly/overpricing need a parameter (buyer or item) that a button
    # tap alone can't supply — ask for it and let handle_query pick up the
    # user's next free-text reply via state.pending_mode.
    state.pending_mode[callback.message.chat.id] = f"investigation:{kind}"
    await callback.message.answer(SCHEME_PARAM_PROMPTS[kind])


async def handle_query(message: Message, collection, embedder: Embedder, db_path: Path, llm_model: str) -> None:
    query = (message.text or "").strip()
    if not query:
        return

    forced_mode = state.pending_mode.pop(message.chat.id, None)

    # answer_query/answer_sql_query/answer_vector_query (and the LLM/DuckDB
    # calls under them) are synchronous and can take tens of seconds — the
    # shared helper runs them off the event loop.
    if forced_mode == "sql":
        work, args = answer_sql_query, (db_path, llm_model, query)
    elif forced_mode == "vector":
        work, args = answer_vector_query, (collection, embedder, llm_model, query, TOP_K)
    elif forced_mode and forced_mode.startswith("investigation:"):
        kind = forced_mode.split(":", 1)[1]
        work, args = run_investigation, (kind, db_path, llm_model, query)
    else:
        history = state.memory.history(message.chat.id)
        work, args = answer_query, (collection, embedder, db_path, llm_model, query, TOP_K, history)

    answer = await answer_with_placeholder(
        message, work, *args,
        error_text=(
            "Сталася помилка під час обробки запиту. Спробуйте ще раз або "
            "переформулюйте питання."
        ),
        log_message=f"Failed to answer query: {query!r}",
    )
    if answer is not None:
        state.memory.record(message.chat.id, query, answer)
