"""Writing to DuckDB: the schema, upserts, and the chunked rebuild from the raw archive.

Why this replaced "read both tables into pandas, concatenate, CREATE OR REPLACE":
  * memory — every nightly merge and every rebuild held the whole dataset (and its
    copies) in RAM; with bids that no longer fits a 4 GB server. Now a batch is
    written as it is flattened, and the only whole-table read is four small columns
    for the price deviation.
  * integrity — every table has a primary key, and a tender's child rows (items,
    bids, lots) are replaced together with it in ONE transaction: a tender whose lots
    shrank cannot keep stale rows, and a reader never sees half an update.

An existing database from before this module (no primary keys, fewer columns) is
migrated in place on first use by `ensure_schema`; new columns stay NULL until the
rows are rebuilt from raw (`python -m prozorro.etl.store`).
"""

import argparse
import logging
import sys
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from prozorro.config import DB_PATH, RAW_DIR
from prozorro.db import connect_rw
from prozorro.etl import raw_store, transform
from prozorro.logging_setup import setup_logging

logger = logging.getLogger(__name__)

CHUNK_SIZE = 5000

# (column, DuckDB type); order is the order of the CREATE TABLE.
TABLES: dict[str, dict] = {
    "tenders": {
        "key": ("tender_id",),
        "columns": [
            ("tender_id", "VARCHAR"), ("tender_number", "VARCHAR"), ("title", "VARCHAR"),
            ("status", "VARCHAR"), ("procurement_method", "VARCHAR"), ("procurement_method_type", "VARCHAR"),
            ("main_procurement_category", "VARCHAR"), ("date_created", "TIMESTAMPTZ"),
            ("date_modified", "TIMESTAMPTZ"), ("notice_publication_date", "TIMESTAMPTZ"),
            ("cpv_main", "VARCHAR"), ("cpv_description", "VARCHAR"), ("n_items", "INTEGER"),
            ("budget_amount", "DOUBLE"), ("budget_currency", "VARCHAR"), ("vat_included", "BOOLEAN"),
            ("awarded_amount", "DOUBLE"), ("awarded_currency", "VARCHAR"), ("n_bids", "INTEGER"),
            ("n_awards", "INTEGER"), ("n_contracts", "INTEGER"), ("supplier_name", "VARCHAR"),
            ("supplier_edrpou", "VARCHAR"), ("buyer_name", "VARCHAR"), ("buyer_edrpou", "VARCHAR"),
            ("buyer_kind", "VARCHAR"), ("buyer_region", "VARCHAR"), ("buyer_country", "VARCHAR"),
            ("tender_period_start", "TIMESTAMPTZ"), ("tender_period_end", "TIMESTAMPTZ"),
            ("award_date", "TIMESTAMPTZ"), ("contract_date", "TIMESTAMPTZ"),
            ("contract_signed_date", "TIMESTAMPTZ"), ("n_lots", "INTEGER"), ("supplier_scale", "VARCHAR"),
            ("bidding_days", "DOUBLE"), ("source_file", "VARCHAR"), ("price_deviation_pct", "DOUBLE"),
        ],
    },
    "items": {
        "key": ("tender_id", "item_id"),
        "columns": [
            ("tender_id", "VARCHAR"), ("item_id", "VARCHAR"), ("description", "VARCHAR"), ("cpv", "VARCHAR"),
            ("cpv_description", "VARCHAR"), ("quantity", "DOUBLE"), ("unit_name", "VARCHAR"),
            ("unit_code", "VARCHAR"), ("unit_amount", "DOUBLE"), ("unit_currency", "VARCHAR"),
            ("line_total", "DOUBLE"), ("delivery_region", "VARCHAR"), ("delivery_end_date", "TIMESTAMPTZ"),
            ("source_file", "VARCHAR"),
        ],
    },
    "bids": {
        "key": ("tender_id", "bid_id"),
        "columns": [
            ("tender_id", "VARCHAR"), ("bid_id", "VARCHAR"), ("bid_date", "TIMESTAMPTZ"),
            ("bid_status", "VARCHAR"), ("bidder_name", "VARCHAR"), ("bidder_edrpou", "VARCHAR"),
            ("bidder_scale", "VARCHAR"), ("amount", "DOUBLE"), ("currency", "VARCHAR"),
            ("is_winner", "BOOLEAN"), ("source_file", "VARCHAR"),
        ],
    },
    "lots": {
        "key": ("tender_id", "lot_id"),
        "columns": [
            ("tender_id", "VARCHAR"), ("lot_id", "VARCHAR"), ("title", "VARCHAR"), ("status", "VARCHAR"),
            ("amount", "DOUBLE"), ("currency", "VARCHAR"), ("source_file", "VARCHAR"),
        ],
    },
}
CHILD_TABLES = ("items", "bids", "lots")


def _create_sql(name: str, table: str | None = None) -> str:
    spec = TABLES[name]
    cols = ", ".join(f"{c} {t}" for c, t in spec["columns"])
    return f"CREATE TABLE {table or name} ({cols}, PRIMARY KEY ({', '.join(spec['key'])}))"


def _existing_columns(con, table: str) -> list[str]:
    return [r[0] for r in con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name = ? ORDER BY ordinal_position", [table]
    ).fetchall()]


def _has_primary_key(con, table: str) -> bool:
    return bool(con.execute(
        "SELECT COUNT(*) FROM duckdb_constraints() WHERE table_name = ? AND constraint_type = 'PRIMARY KEY'", [table]
    ).fetchone()[0])


def ensure_schema(con) -> list[str]:
    """Create missing tables; migrate an old table (no primary key / missing columns) in
    place, keeping its rows. Returns a description of what it did (empty if nothing)."""
    done = []
    for name, spec in TABLES.items():
        have = _existing_columns(con, name)
        if not have:
            con.execute(_create_sql(name))
            done.append(f"created {name}")
            continue
        wanted = [c for c, _ in spec["columns"]]
        if not _has_primary_key(con, name):
            legacy = f"{name}__legacy"
            shared = [c for c in wanted if c in have]
            con.execute("BEGIN")
            try:
                con.execute(f"ALTER TABLE {name} RENAME TO {legacy}")
                con.execute(_create_sql(name))
                cols = ", ".join(shared)
                con.execute(f"INSERT INTO {name} ({cols}) SELECT {cols} FROM {legacy}")
                con.execute(f"DROP TABLE {legacy}")
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise
            done.append(f"migrated {name} (+primary key, +{len(wanted) - len(shared)} columns)")
            continue
        for col, typ in spec["columns"]:
            if col not in have:
                con.execute(f"ALTER TABLE {name} ADD COLUMN {col} {typ}")
                done.append(f"{name}: added {col}")
    if done:
        logger.info("Schema: %s", "; ".join(done))
    return done


def _insert(con, table: str, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return
    cols = [c for c, _ in TABLES[table]["columns"]]
    present = [c for c in cols if c in df.columns]
    con.register("batch_df", df)
    try:
        con.execute(f"INSERT INTO {table} ({', '.join(present)}) SELECT {', '.join(present)} FROM batch_df")
    finally:
        con.unregister("batch_df")


def upsert(con, tenders: pd.DataFrame, items: pd.DataFrame, bids: pd.DataFrame, lots: pd.DataFrame) -> int:
    """Replace these tenders and all their child rows, atomically. Returns the tender count."""
    if tenders.empty:
        return 0
    ids = tenders["tender_id"].tolist()
    con.execute("BEGIN")
    try:
        for table in (*CHILD_TABLES, "tenders"):
            con.execute(f"DELETE FROM {table} WHERE tender_id IN (SELECT UNNEST(?))", [ids])
        _insert(con, "tenders", tenders)
        _insert(con, "items", items)
        _insert(con, "bids", bids)
        _insert(con, "lots", lots)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return len(ids)


def refresh_price_deviation(con) -> int:
    """Recompute `price_deviation_pct` for every tender. It compares a tender with its
    peers, so one new tender can move the median of a whole group; but only four
    columns are needed, so this stays cheap even for the whole table."""
    df = con.execute(
        "SELECT tender_id, cpv_main, procurement_method_type, n_items, awarded_amount FROM tenders"
    ).fetchdf()
    if df.empty:
        return 0
    df["dev"] = transform.compute_price_deviation(df)
    con.register("dev_df", df[["tender_id", "dev"]])
    try:
        con.execute(
            "UPDATE tenders SET price_deviation_pct = CASE WHEN isnan(d.dev) THEN NULL ELSE d.dev END "
            "FROM dev_df d WHERE tenders.tender_id = d.tender_id"
        )
    finally:
        con.unregister("dev_df")
    return len(df)


def upsert_rows(con, tender_rows: list[dict], item_rows: list[dict], bid_rows: list[dict], lot_rows: list[dict]) -> int:
    return upsert(con, *transform.frames_from_rows(tender_rows, item_rows, bid_rows, lot_rows))


def _chunks(items: list, size: int) -> Iterable[list]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


def build_from_raw(raw_dir: Path, db_path: Path, chunk_size: int = CHUNK_SIZE) -> dict:
    """(Re)build the tables from the raw archive, `chunk_size` tenders at a time.
    Idempotent: running it again just replaces the same rows. Memory is bounded by
    the chunk, not by the dataset."""
    files = raw_store.list_raw_files(raw_dir)
    if not files:
        logger.warning("No raw files in %s", raw_dir)
        return {"tenders": 0, "failed": 0}
    con = connect_rw(db_path)
    n_ok = n_failed = 0
    try:
        ensure_schema(con)
        for chunk in _chunks(files, chunk_size):
            tender_rows, item_rows, bid_rows, lot_rows = [], [], [], []
            for tender, fname in transform.load_raw_tenders_from(chunk):
                try:
                    t_row, i_rows, b_rows, l_rows = transform.flatten_all(tender, fname)
                except Exception as e:  # one malformed tender must not kill the rebuild
                    logger.error("Failed to flatten %s: %s", fname, e)
                    n_failed += 1
                    continue
                tender_rows.append(t_row)
                item_rows.extend(i_rows)
                bid_rows.extend(b_rows)
                lot_rows.extend(l_rows)
                n_ok += 1
            upsert_rows(con, tender_rows, item_rows, bid_rows, lot_rows)
            logger.info("Rebuilt %d tenders so far", n_ok)
        refresh_price_deviation(con)
        counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES}
    finally:
        con.close()
    logger.info("Rebuild done: %s (%d files failed to flatten)", counts, n_failed)
    return {**counts, "failed": n_failed}


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description="Rebuild the DuckDB tables from the raw JSON archive, in chunks.")
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--db-path", type=Path, default=DB_PATH)
    ap.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    args = ap.parse_args()
    if not args.raw_dir.exists():
        logger.error("Raw directory %s does not exist", args.raw_dir)
        sys.exit(1)
    args.db_path.parent.mkdir(parents=True, exist_ok=True)
    result = build_from_raw(args.raw_dir, args.db_path, args.chunk_size)
    if not result["tenders"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
