"""Re-derive computed columns on the existing database, in place.

`finalize_dataframes` recomputes everything derived (price deviation, cleaned
identifiers) over the FULL table on every nightly merge, so new definitions
reach old rows by themselves at the next sync. This applies them immediately,
without waiting for a night with new tenders:

    python -m prozorro.etl.recompute            # inside the container: docker compose exec bot ...

Readers get a friendly "database is updating" message for the few seconds the
tables are rewritten (see prozorro.db).
"""

import logging

from prozorro.config import DB_PATH
from prozorro.db import connect_rw
from prozorro.etl.transform import finalize_dataframes
from prozorro.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def recompute(db_path=DB_PATH) -> tuple[int, int]:
    con = connect_rw(db_path)
    try:
        tenders = con.execute("SELECT * FROM tenders").fetchdf()
        items = con.execute("SELECT * FROM items").fetchdf()
        tenders, items = finalize_dataframes(tenders, items)
        con.execute("CREATE OR REPLACE TABLE tenders AS SELECT * FROM tenders")
        con.execute("CREATE OR REPLACE TABLE items AS SELECT * FROM items")
    finally:
        con.close()
    return len(tenders), len(items)


if __name__ == "__main__":
    setup_logging()
    n_t, n_i = recompute()
    logger.info("Recomputed derived columns: %d tenders, %d items", n_t, n_i)
