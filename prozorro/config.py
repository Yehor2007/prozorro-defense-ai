"""Single place for paths, environment reads and tunable constants.

Everything that used to be scattered across the flat modules (paths in four
files, env reads in three, thresholds next to the code that used them) lives
here, so "what can I configure?" has one answer.

`load_dotenv()` runs at import: before this, only the Telegram entry point
loaded `.env`, so `llm_client` read LLM_PROVIDER *before* the .env file was
read — fine under Docker (compose injects real env vars) but silently the
wrong provider for a local run relying on .env alone.

Secrets (OPENAI_API_KEY, TELEGRAM_BOT_TOKEN) are deliberately NOT cached
here; they are read at the point of use so a missing key fails with a clear
message where it matters, not at import time for every importer.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# DEBUG shows the generated/executed SQL for every attempt (these used to be
# unconditional print() calls; see prozorro/sql/pipeline.py). Set in .env when
# you need to audit a flagged answer; keep INFO in normal operation.
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").strip().upper()

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
RAW_DIR = Path("data/raw")
DB_PATH = Path(os.getenv("DB_PATH", "data/prozorro.duckdb"))
CHROMA_PATH = Path(os.getenv("CHROMA_PATH", "chroma_db"))

# --------------------------------------------------------------------------
# LLM
# --------------------------------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
# Only meaningful for the ollama provider (a model tag); the openai provider
# always uses OPENAI_MODEL.
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:14b-instruct")

# --------------------------------------------------------------------------
# Embeddings / vector store
# --------------------------------------------------------------------------
# multilingual-e5-large: best quality for Ukrainian, ~1024-dim, needs a GPU
# or patience on CPU. Swap to paraphrase-multilingual-mpnet-base-v2 (768-dim,
# ~3x lighter/faster) if you want something snappier for local iteration —
# both are free, local, and handle Ukrainian well.
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
COLLECTION_NAME = "prozorro_tenders"
TOP_K = 5

# Results above this cosine distance are treated as "not actually relevant"
# rather than forced into the context.
#
# Re-calibrated against the 1047-tender dataset (multilingual-e5-large) by
# probing 10 known-present categories (drones, generators, medical
# materials, uniforms, fire/rescue equipment, etc.) against 8 known-absent
# ones (submarines, hosting services, wedding banquets, ...) and comparing
# top-k distance distributions. Unlike the 43-tender sample, there is NO
# longer a clean separating gap: genuine same-category hits range up to
# ~0.198 within the default top_k=8 (e.g. a real "DJI Mavic 3 Enterprise"
# drone tender at 0.1974 for the query "дрони для розвідки"), while a
# handful of absent-category queries land as low as ~0.177-0.182 purely by
# incidental text overlap (e.g. "закупівля космічного телескопа" nearest-
# matches an aircraft CPV description that happens to mention "космічні
# апарати"). A single scalar threshold cannot separate these two groups
# without sacrificing one of them.
#
# 0.20 is chosen to prioritize recall — do not silently drop genuine hits
# in populated categories, which was the actual failure being fixed here —
# accepting that a small number of semantically-adjacent misses will now
# clear this gate. The SYSTEM_PROMPT's "insufficient context, don't
# fabricate" instruction is the second-line defense against those residual
# false positives; verify it's still holding (e.g. with an absent-category
# query like "послуги хостингу веб-сайтів") whenever this constant changes.
#
# STALE ASSUMPTIONS (as of the top_k=8->5 latency change): this calibration
# was done at top_k=8 against a 1047-tender dataset; the dataset has since
# grown to 6047 (6x, unevenly distributed across time) and top_k dropped to
# 5. Both change what "within top_k" means for recall — re-run the same
# probe-known-categories method before trusting this number again.
RELEVANCE_THRESHOLD = 0.20

# --------------------------------------------------------------------------
# SQL path
# --------------------------------------------------------------------------
ALLOWED_TABLES = {"tenders", "items", "bids", "lots"}
MAX_SQL_ATTEMPTS = 3

# Minimum comparison-group size for an average to be treated as meaningful
# for anomaly detection — matches the wording taught in the SQL generation
# prompt's apples-to-apples rule ("sample_size менше 3"). Shared by the free-
# form SQL narrator and the investigation templates.
MIN_FAIR_SAMPLE_SIZE = 3

# --------------------------------------------------------------------------
# Incremental data sync
# --------------------------------------------------------------------------
# Safety cap for a single incremental run. Measured 2026-12: weekdays bring
# ~1,850-3,100 relevant changed tenders a day, so the old 2,000 cap with one
# run a day fell further behind every weekday. 5,000 per run x 2 runs a day
# leaves ~3x headroom; a long outage still needs a human, not an unbounded crawl.
MAX_TENDERS_PER_RUN = int(os.getenv("MAX_TENDERS_PER_RUN", "5000"))
# Tenders that are in DuckDB but missing from Chroma (an earlier re-embed was
# killed after the merge had committed) are embedded at the end of each sync,
# at most this many per run. 0 turns the repair off.
MAX_VECTOR_REPAIR_PER_RUN = int(os.getenv("MAX_VECTOR_REPAIR_PER_RUN", "1000"))


def _hours(raw: str, default: tuple[int, ...]) -> tuple[int, ...]:
    """'3,15' -> (3, 15): valid hours only, sorted, unique; default if none are valid."""
    hours = sorted({int(t) for t in raw.replace(",", " ").split() if t.isdigit() and int(t) < 24})
    return tuple(hours) or default


# Hours (container time, UTC on the server) at which the incremental sync runs.
UPDATE_SCHEDULE_HOURS = _hours(os.getenv("UPDATE_SCHEDULE_HOURS", "3,15"), (3, 15))
UPDATE_SCHEDULE_MINUTE = int(os.getenv("UPDATE_SCHEDULE_MINUTE", "0"))
UPDATE_STALE_THRESHOLD_HOURS = float(os.getenv("UPDATE_STALE_THRESHOLD_HOURS", "30"))

# --------------------------------------------------------------------------
# Public-bot safety (who may spend the OpenAI key, and how much)
# --------------------------------------------------------------------------
def _int_set(name: str) -> frozenset[int]:
    """Comma/space separated integers from the environment; junk entries are ignored."""
    raw = os.getenv(name, "")
    return frozenset(int(t) for t in raw.replace(",", " ").split() if t.lstrip("-").isdigit())


# Telegram chat ids allowed to use /health and exempt from the per-chat rate
# limit. In a private chat the chat id equals the user id; the bot's /id command
# tells you yours.
ADMIN_IDS = _int_set("ADMIN_IDS")

# Per-chat limits on LLM-backed requests (free text, anomaly scan, investigations).
# /stats, /analyze and charts do not call the LLM and are not limited.
RATE_LIMIT_MAX_REQUESTS = int(os.getenv("RATE_LIMIT_MAX_REQUESTS", "12"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "600"))
RATE_LIMIT_DAILY_MAX = int(os.getenv("RATE_LIMIT_DAILY_MAX", "60"))

# Hard cap on the day's estimated OpenAI spend (UTC day), counted from the token
# usage the API reports and surviving restarts. 0 disables the cap.
DAILY_LLM_BUDGET_USD = float(os.getenv("DAILY_LLM_BUDGET_USD", "2.0"))
USAGE_PATH = Path(os.getenv("USAGE_PATH", "data/llm_usage.json"))


def describe() -> dict[str, object]:
    """The effective, non-secret configuration — logged at startup so "what is this
    process actually running with?" has an answer in the logs."""
    return {
        "llm_provider": LLM_PROVIDER,
        "llm_model": OPENAI_MODEL if LLM_PROVIDER == "openai" else LLM_MODEL,
        "db_path": str(DB_PATH),
        "chroma_path": str(CHROMA_PATH),
        "sync_schedule": ", ".join(f"{h:02d}:{UPDATE_SCHEDULE_MINUTE:02d}" for h in UPDATE_SCHEDULE_HOURS),
        "sync_cap_per_run": MAX_TENDERS_PER_RUN,
        "rate_limit": f"{RATE_LIMIT_MAX_REQUESTS}/{RATE_LIMIT_WINDOW_SECONDS}s, {RATE_LIMIT_DAILY_MAX}/day per chat",
        "daily_llm_budget_usd": DAILY_LLM_BUDGET_USD or "off",
        "admins": len(ADMIN_IDS),
        "log_level": LOG_LEVEL,
    }


# --------------------------------------------------------------------------
# Telegram
# --------------------------------------------------------------------------
TELEGRAM_MSG_LIMIT = 4096
# Simple heuristic ratio for /analyze's price-anomaly check — same 1.3x
# margin the LLM prompts use elsewhere in this project, kept consistent
# rather than inventing a second threshold. Not a statistical test, just a
# quick "is this notably above the category average" signal.
PRICE_ANOMALY_RATIO = 1.3
