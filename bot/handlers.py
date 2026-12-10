"""Telegram handlers. Registered in bot/app.py; aiogram injects `collection`,
`embedder`, `db_path` and `llm_model` by parameter name from the dispatcher's
workflow data."""

import logging
from pathlib import Path

import duckdb
from aiogram.filters import CommandObject
from aiogram.types import CallbackQuery, Message

from bot import state
from bot.keyboards import BTN_SQL, MAIN_KEYBOARD, SCHEMES_KEYBOARD
from bot.messaging import answer_with_placeholder
from bot.texts import (
    ANOMALY_SCAN_QUERY,
    SCHEME_PARAM_PROMPTS,
    SPLITTING_SCAN_QUERY,
    WELCOME_TEXT,
)
from prozorro.config import PRICE_ANOMALY_RATIO, TOP_K
from prozorro.investigations.pipeline import run_investigation
from prozorro.routing.router import answer_query
from prozorro.sql.pipeline import answer_sql_query
from prozorro.vector.embedder import Embedder
from prozorro.vector.pipeline import answer_vector_query

logger = logging.getLogger(__name__)


async def cmd_start(message: Message) -> None:
    await message.answer(WELCOME_TEXT, reply_markup=MAIN_KEYBOARD)


async def cmd_stats(message: Message, db_path: Path) -> None:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        n_tenders, min_date, max_date = con.execute(
            "SELECT COUNT(*), MIN(date_created), MAX(date_created) FROM tenders"
        ).fetchone()
        n_items = con.execute("SELECT COUNT(*) FROM items").fetchone()[0]
        n_awarded = con.execute(
            "SELECT COUNT(*) FROM tenders WHERE awarded_amount IS NOT NULL"
        ).fetchone()[0]
    finally:
        con.close()

    date_range = (
        f"{min_date:%Y-%m-%d} — {max_date:%Y-%m-%d}" if min_date and max_date else "н/д"
    )
    await message.answer(
        "📊 Статистика бази:\n"
        f"— В базі: {n_tenders} тендерів, {n_items} позицій закупівель\n"
        f"— З відомою сумою контракту: {n_awarded}\n"
        f"— Період: {date_range}"
    )


async def cmd_analyze(message: Message, command: CommandObject, db_path: Path) -> None:
    tender_id = (command.args or "").strip()
    if not tender_id:
        await message.answer(
            "Вкажіть номер тендера: /analyze UA-2024-01-01-000110-a"
        )
        return

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        row = con.execute(
            "SELECT tender_number, title, status, buyer_name, buyer_region, "
            "supplier_name, cpv_main, cpv_description, budget_amount, "
            "budget_currency, awarded_amount, awarded_currency "
            "FROM tenders WHERE tender_number = ?",
            [tender_id],
        ).fetchone()

        if row is None:
            await message.answer(f"Тендер {tender_id!r} не знайдено в базі.")
            return

        (tender_number, title, status, buyer_name, buyer_region, supplier_name,
         cpv_main, cpv_description, budget_amount, budget_currency,
         awarded_amount, awarded_currency) = row

        avg_row = con.execute(
            "SELECT AVG(awarded_amount) FROM tenders "
            "WHERE cpv_main = ? AND awarded_amount IS NOT NULL AND tender_number != ?",
            [cpv_main, tender_number],
        ).fetchone()
        category_avg = avg_row[0] if avg_row else None
    finally:
        con.close()

    lines = [
        f"🔍 {tender_number}",
        f"Назва: {title or 'н/д'}",
        f"Статус: {status or 'н/д'}",
        f"Замовник: {buyer_name or 'н/д'} ({buyer_region or 'н/д'})",
        f"Категорія (CPV {cpv_main or 'н/д'}): {cpv_description or 'н/д'}",
    ]

    if supplier_name and ("оборонний постачальник" in supplier_name.lower() or "приховано" in supplier_name.lower()):
        lines.append(
            "Постачальник: дані замасковані Prozorro з міркувань нацбезпеки "
            "(це не назва конкретної компанії)"
        )
    else:
        lines.append(f"Постачальник: {supplier_name or 'н/д'}")

    if budget_amount is not None:
        lines.append(f"Орієнтовний бюджет: {budget_amount:,.2f} {budget_currency or ''}".replace(",", " "))
    if awarded_amount is not None:
        lines.append(f"Сума контракту: {awarded_amount:,.2f} {awarded_currency or ''}".replace(",", " "))

        if category_avg and category_avg > 0:
            ratio = awarded_amount / category_avg
            lines.append(f"Середня сума в категорії: {category_avg:,.2f}".replace(",", " "))
            if ratio >= PRICE_ANOMALY_RATIO:
                lines.append(
                    f"⚠️ Можлива аномалія / Ризик переплати: сума в {ratio:.1f} "
                    "раза вища за середню в цій категорії."
                )
    else:
        lines.append("Сума контракту: невідома (тендер ще не завершено або не розкрито)")

    await message.answer("\n".join(lines))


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
        work, args = answer_query, (collection, embedder, db_path, llm_model, query, TOP_K)

    await answer_with_placeholder(
        message, work, *args,
        error_text=(
            "Сталася помилка під час обробки запиту. Спробуйте ще раз або "
            "переформулюйте питання."
        ),
        log_message=f"Failed to answer query: {query!r}",
    )
