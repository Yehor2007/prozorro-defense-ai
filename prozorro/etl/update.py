"""
Incremental ETL for the Prozorro Defense AI Explorer — the nightly-safe
counterpart to prozorro.etl.extract's from-scratch historical backfill.
Invoked by the Telegram bot's APScheduler job (bot/scheduler.py) (3:00 AM daily) and by the
crontab example in DEPLOY.md; can also be run manually.

Design:
1. Resume point = MAX(date_modified) already in DuckDB, not a fixed date
   — every run picks up exactly where the last one left off. Verified
   live against the real API: passing that exact timestamp as the
   `offset` param returns only tenders modified strictly after it.
2. Unlike prozorro.etl.extract's default backfill mode (which skips a
   tender_id whose raw JSON already exists locally), every tender in this
   incremental window gets its raw JSON re-fetched and overwritten
   (extract.run_extraction(..., overwrite=True)) — being in the
   window at all means it's either brand new or was modified since our
   last sync, so any on-disk copy could be stale.
3. Merge into DuckDB with prozorro.etl.store.upsert: the touched tenders and all
   their child rows (items, bids, lots) are replaced together in one transaction,
   then the price deviation — which compares a tender with its peers, so one new
   tender can move the median of a whole group — is recomputed from four small
   columns. Nothing reads or rewrites the whole database any more (the previous
   read-everything / CREATE OR REPLACE merge needed the full dataset, and its
   copies, in memory). The API fetch stays the slow, rate-limited, incremental part.
4. Re-embed and upsert ONLY the touched tenders into ChromaDB —
   collection.upsert() is idempotent by ID (see prozorro.etl.load), so this
   never creates duplicates or needs a delete step.

If DuckDB doesn't exist yet or has no tenders, this refuses to run an
unbounded from-2015 crawl by accident — run prozorro.etl.extract's
historical backfill first.

Usage:
    python -m prozorro.etl.update
"""

import logging
import sys
from datetime import datetime
from pathlib import Path

import chromadb

from prozorro.config import (
    CHROMA_PATH,
    COLLECTION_NAME,
    DB_PATH,
    EMBEDDING_MODEL,
    MAX_TENDERS_PER_RUN,
    MAX_VECTOR_REPAIR_PER_RUN,
    RAW_DIR,
)
from prozorro.db import connect_ro, connect_rw
from prozorro.etl import extract, load, raw_store, store, transform
from prozorro.logging_setup import setup_logging
from prozorro.vector.embedder import Embedder

logger = logging.getLogger(__name__)


def get_resume_cursor(db_path: Path) -> str | None:
    """ISO timestamp to resume the incremental fetch from, or None if
    there's nothing to resume from (DB missing / no tenders yet)."""
    if not db_path.exists():
        return None
    con = connect_ro(db_path)
    try:
        row = con.execute("SELECT MAX(date_modified) FROM tenders").fetchone()
    finally:
        con.close()
    if not row or row[0] is None:
        return None
    return row[0].isoformat()


def hours_since_last_sync(db_path: Path) -> float | None:
    """None if there's no baseline yet (see get_resume_cursor) — used by
    the bot's startup catch-up check: cron-style schedulers
    (APScheduler included) silently skip a run if the process/VM was
    paused past their misfire grace window (confirmed live: a Docker
    Desktop host sleep on macOS caused exactly this, with zero log trace
    of the miss) — a data-freshness check at startup is what actually
    catches that, not a more generous grace period alone."""
    cursor = get_resume_cursor(db_path)
    if cursor is None:
        return None
    last = datetime.fromisoformat(cursor)
    now = datetime.now(last.tzinfo)
    return (now - last).total_seconds() / 3600


def flatten_tender_ids(tender_ids: list[str]) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Raw JSON for these tenders -> (tender rows, item rows, bid rows, lot rows)."""
    tender_rows, item_rows, bid_rows, lot_rows = [], [], [], []
    for tid in tender_ids:
        path = raw_store.raw_path(RAW_DIR, tid)
        if path is None:
            logger.warning("Expected raw JSON for %s but it's missing — skipping", tid)
            continue
        try:
            t_row, i_rows, b_rows, l_rows = transform.flatten_all(raw_store.read_raw(path), raw_store.source_name(path))
        except Exception as e:
            logger.error("Failed to flatten %s: %s", tid, e)
            continue
        tender_rows.append(t_row)
        item_rows.extend(i_rows)
        bid_rows.extend(b_rows)
        lot_rows.extend(l_rows)
    return tender_rows, item_rows, bid_rows, lot_rows


def merge_into_duckdb(db_path: Path, tender_ids: list[str]) -> int:
    """Upsert the given (new or updated) tenders and their items/bids/lots, then
    refresh the cross-tender price deviation. Returns the number of tenders merged
    (0 if nothing flattened)."""
    rows = flatten_tender_ids(tender_ids)
    if not rows[0]:
        return 0

    con = connect_rw(db_path)
    try:
        store.ensure_schema(con)  # first run after an upgrade migrates the old tables in place
        n_merged = store.upsert_rows(con, *rows)
        store.refresh_price_deviation(con)
        n_tenders = con.execute("SELECT COUNT(*) FROM tenders").fetchone()[0]
    finally:
        con.close()

    logger.info("Merged %d touched tenders — table now has %d tenders", n_merged, n_tenders)
    return n_merged


def reembed_touched(
    db_path: Path, chroma_path: Path, tender_ids: list[str], embedder: Embedder | None = None,
) -> None:
    """Re-embed the touched tenders. Pass the caller's already-loaded `embedder`
    when there is one: the bot process already holds the ~2 GB model, and loading
    a second copy here pushed the container to 97% of its memory limit (measured
    2026-12-12). Only a standalone run (CLI / cron) loads its own."""
    df = load.load_tenders_by_ids(db_path, tender_ids)
    if df.empty:
        logger.warning("Nothing to re-embed for the touched tender_ids — skipping Chroma step")
        return

    if embedder is None:
        embedder = Embedder(EMBEDDING_MODEL)
    client = chromadb.PersistentClient(path=str(chroma_path))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    load.embed_and_upsert(df, collection, embedder)
    logger.info("Re-embedded %d tenders; collection now has %d items", len(df), collection.count())


def missing_vector_ids(db_path: Path, collection, limit: int) -> list[str]:
    """Tender ids in DuckDB with no vector in Chroma, newest change first."""
    if limit <= 0:
        return []
    have = set(collection.get(include=[])["ids"])
    con = connect_ro(db_path)
    try:
        rows = con.execute("SELECT tender_id FROM tenders ORDER BY date_modified DESC NULLS LAST").fetchall()
    finally:
        con.close()
    return [tid for (tid,) in rows if tid not in have][:limit]


def repair_missing_vectors(
    db_path: Path, chroma_path: Path, embedder: Embedder | None = None, limit: int = MAX_VECTOR_REPAIR_PER_RUN,
) -> int:
    """Self-healing for the one gap the resume cursor can't see: if a re-embed dies
    after the merge committed (e.g. the container was killed), those tenders are in
    DuckDB but never in Chroma, and later syncs start past them. Found live
    2026-12-12: 2,719 such tenders. Embeds up to `limit` per run; loads no model
    when nothing is missing."""
    collection = chromadb.PersistentClient(path=str(chroma_path)).get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"},
    )
    ids = missing_vector_ids(db_path, collection, limit)
    if not ids:
        return 0
    logger.info("Repairing %d tenders that are in DuckDB but missing from Chroma", len(ids))
    reembed_touched(db_path, chroma_path, ids, embedder)
    return len(ids)


def _repair(embedder: Embedder | None) -> int:
    try:
        return repair_missing_vectors(DB_PATH, CHROMA_PATH, embedder)
    except Exception:
        # Never let the repair turn a good sync into a failed one; next run retries.
        logger.exception("Vector repair failed")
        return 0


def run_update(embedder: Embedder | None = None) -> dict:
    """Returns a small summary dict — used by both the CLI entry point and
    the bot's scheduled job (so a failed/empty run can be logged
    without needing to parse stdout)."""
    since = get_resume_cursor(DB_PATH)
    if since is None:
        msg = (
            f"{DB_PATH} does not exist or has no tenders yet — refusing to run an "
            "unbounded historical crawl. Run prozorro.etl.extract's backfill first."
        )
        logger.error(msg)
        return {"status": "no_baseline", "message": msg}

    logger.info("Resuming incremental fetch from date_modified > %s", since)
    tender_ids = extract.run_extraction(since=since, limit=MAX_TENDERS_PER_RUN, overwrite=True)

    if not tender_ids:
        logger.info("No new or updated defense-relevant tenders since last sync.")
        return {"status": "up_to_date", "since": since, "n_tenders": 0, "n_repaired": _repair(embedder)}

    n_merged = merge_into_duckdb(DB_PATH, tender_ids)
    if n_merged:
        reembed_touched(DB_PATH, CHROMA_PATH, tender_ids, embedder)

    logger.info("Incremental update complete: %d tenders touched.", n_merged)
    return {"status": "ok", "since": since, "n_tenders": n_merged, "n_repaired": _repair(embedder)}


if __name__ == "__main__":
    setup_logging()
    result = run_update()
    if result["status"] == "no_baseline":
        sys.exit(1)
