"""Synchronous database lookups for the /stats and /analyze commands.

Plain functions (no aiogram) so handlers can run them with asyncio.to_thread —
DuckDB calls block, and doing them on the event loop stalled every other chat.
"""

from pathlib import Path

from prozorro.db import connect_ro


def fetch_stats(db_path: Path) -> dict:
    con = connect_ro(db_path)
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
    return {
        "n_tenders": n_tenders, "n_items": n_items, "n_awarded": n_awarded,
        "min_date": min_date, "max_date": max_date,
    }


TENDER_COLUMNS = (
    "tender_number", "title", "status", "buyer_name", "buyer_region", "supplier_name",
    "cpv_main", "cpv_description", "budget_amount", "budget_currency",
    "awarded_amount", "awarded_currency",
)


def fetch_tender(db_path: Path, tender_id: str) -> tuple[dict, float | None] | None:
    """The tender row plus the average awarded amount of its CPV category
    (excluding itself), or None if the tender number is unknown."""
    con = connect_ro(db_path)
    try:
        row = con.execute(
            f"SELECT {', '.join(TENDER_COLUMNS)} FROM tenders WHERE tender_number = ?",
            [tender_id],
        ).fetchone()
        if row is None:
            return None
        tender = dict(zip(TENDER_COLUMNS, row, strict=True))
        avg_row = con.execute(
            "SELECT AVG(awarded_amount) FROM tenders "
            "WHERE cpv_main = ? AND awarded_amount IS NOT NULL AND tender_number != ?",
            [tender["cpv_main"], tender["tender_number"]],
        ).fetchone()
        category_avg = avg_row[0] if avg_row else None
    finally:
        con.close()
    return tender, category_avg
