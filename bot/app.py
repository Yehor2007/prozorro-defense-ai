"""Process entry: wire the engine, the handlers and the scheduler, then poll.

Wraps the hybrid RAG engine in a Telegram bot built on aiogram v3. The
embedding model and ChromaDB collection are loaded once at startup and
reused across requests; every synchronous engine call runs in a worker
thread (asyncio.to_thread) so it doesn't block the bot's event loop.

UI: /start shows a persistent reply keyboard with four shortcuts. The two
mode buttons set a one-shot forced route for the user's next free-text
message; "Перевірка аномалій" runs a canned supplier-concentration scan;
"Пошук схем (Аудит)" (or /schemes) opens the three investigation templates.
"Графіки" (or /charts) opens a chart menu (PNG images); ranking-shaped SQL
answers also get a bar chart. /stats reports live row counts, /analyze <tender> compares one tender's
price to its category average deterministically, in Python.

An AsyncIOScheduler on this same event loop runs the nightly incremental
sync (see bot/scheduler.py); DEPLOY.md has the system-crontab alternative.

Usage:
    python -m bot
"""

import asyncio
import logging
import os

import chromadb
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import BotCommand

from bot import handlers
from bot.keyboards import BTN_ANOMALY, BTN_CHARTS, BTN_RAG, BTN_SCHEMES, BTN_SQL
from bot.scheduler import schedule_catch_up_if_stale, start_scheduler
from prozorro import config
from prozorro.db import DatabaseBusyError, connect_rw
from prozorro.etl import store
from prozorro.llm import client as llm_client
from prozorro.logging_setup import setup_logging
from prozorro.vector.embedder import Embedder

logger = logging.getLogger(__name__)


# The "/" menu Telegram shows in every chat. Unlike the button keyboard (which a
# client only replaces when the bot sends a new one, i.e. on /start), this updates
# for everyone at once, so new features are discoverable without re-/start.
# /health is deliberately absent: it is admin-only and not advertised.
COMMANDS = [
    BotCommand(command="start", description="Почати та показати кнопки"),
    BotCommand(command="charts", description="📈 Графіки"),
    BotCommand(command="schemes", description="🚨 Пошук схем (аудит)"),
    BotCommand(command="stats", description="Статистика бази даних"),
    BotCommand(command="analyze", description="Аналіз тендера за номером"),
    BotCommand(command="news", description="📰 Перевірити новину"),
    BotCommand(command="id", description="Показати мій Telegram ID"),
]


async def publish_commands(bot: Bot) -> None:
    """Never fatal: a Telegram hiccup here must not stop the bot from serving."""
    try:
        await bot.set_my_commands(COMMANDS)
    except Exception:
        logger.warning("Could not publish the command menu", exc_info=True)


def migrate_database(db_path) -> None:
    """Bring an older database up to the current schema (primary keys, bids/lots,
    new columns) before serving. Cheap and a no-op once migrated. If the file is
    busy (a sync from another process), the bot still starts: the SQL path copes
    with missing tables and the next merge migrates."""
    try:
        con = connect_rw(db_path)
    except DatabaseBusyError:
        logger.warning("Database busy at startup — schema migration deferred to the next sync")
        return
    try:
        store.ensure_schema(con)
    finally:
        con.close()


async def main() -> None:
    setup_logging()
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN not set. Copy .env.example to .env and fill in your bot token."
        )

    chroma_path = config.CHROMA_PATH
    db_path = config.DB_PATH
    llm_model = config.LLM_MODEL

    if not chroma_path.exists():
        raise RuntimeError(f"Chroma path {chroma_path} does not exist — run `python -m prozorro.etl.load` first")
    if not db_path.exists():
        raise RuntimeError(f"DuckDB file {db_path} does not exist — run `python -m prozorro.etl.transform` first")

    logger.info("Effective configuration: %s", config.describe())
    if config.LLM_PROVIDER == "openai" and not config.ADMIN_IDS:
        logger.warning("ADMIN_IDS is empty — /health is disabled and nobody is exempt from rate limits")

    migrate_database(db_path)

    logger.info("Loading embedding model and Chroma collection (once, at startup)...")
    client = chromadb.PersistentClient(path=str(chroma_path))
    collection = client.get_collection(config.COLLECTION_NAME)
    embedder = Embedder(config.EMBEDDING_MODEL)

    llm_client.health_check()

    bot = Bot(token=token)
    await publish_commands(bot)
    dp = Dispatcher()
    dp.message.register(handlers.cmd_start, CommandStart())
    dp.message.register(handlers.cmd_stats, Command("stats"))
    dp.message.register(handlers.cmd_analyze, Command("analyze"))
    dp.message.register(handlers.cmd_schemes, Command("schemes"))
    dp.message.register(handlers.cmd_charts, Command("charts"))
    dp.message.register(handlers.cmd_id, Command("id"))
    dp.message.register(handlers.cmd_health, Command("health"))
    dp.message.register(handlers.cmd_news, Command("news"))
    # Button handlers must be registered before the generic text handler —
    # aiogram dispatches to the first handler whose filters match, and
    # these exact-text filters would otherwise never be reached.
    dp.message.register(handlers.handle_mode_button, F.text.in_({BTN_SQL, BTN_RAG}))
    dp.message.register(handlers.handle_anomaly_button, F.text == BTN_ANOMALY)
    dp.message.register(handlers.cmd_schemes, F.text == BTN_SCHEMES)
    dp.message.register(handlers.cmd_charts, F.text == BTN_CHARTS)
    dp.message.register(handlers.handle_query, F.text)
    dp.message.register(handlers.handle_query, F.caption)  # forwarded posts with a photo
    dp.callback_query.register(handlers.handle_scheme_callback, F.data.startswith("scheme:"))
    dp.callback_query.register(handlers.handle_chart_callback, F.data.startswith("chart:"))

    start_scheduler(embedder)
    schedule_catch_up_if_stale(db_path)

    logger.info("Bot starting polling...")
    await dp.start_polling(bot, collection=collection, embedder=embedder, db_path=db_path, llm_model=llm_model)


def run() -> None:
    asyncio.run(main())
