"""DuckDB access for a process that both serves queries and rewrites the file.

The bot answers questions (read-only connections) while the nightly sync, in the
SAME process, rewrites the tables with a read-write connection. DuckDB allows only
one configuration per file per process, and one writer per file across processes,
so the two collide. Measured, not assumed (see CONTEXT.md V16):

  * same process, merge open  -> a read_only connect raises ConnectionException
                                 "different configuration than existing connections"
  * other process, writer open -> IOException "Could not set lock on file"
  * same process, readers open -> the merge's read-write connect raises the same
                                 ConnectionException

All three are brief (a merge takes seconds), so both helpers retry with backoff and,
if the file is still busy after ~15s, raise DatabaseBusyError carrying a message
that is safe to show to a user. Any other error is re-raised untouched.
"""

import logging
import time
from pathlib import Path

import duckdb

logger = logging.getLogger(__name__)

BUSY_MESSAGE = "⏳ База даних зараз оновлюється. Спробуйте, будь ласка, ще раз за хвилину."
DEFAULT_DELAYS = (0.5, 1.0, 2.0, 4.0, 8.0)  # ~15s in total


class DatabaseBusyError(RuntimeError):
    """The database stayed locked for the whole retry window."""

    def __init__(self, db_path: Path | str):
        super().__init__(BUSY_MESSAGE)
        self.db_path = str(db_path)


def _is_contention(exc: Exception) -> bool:
    text = str(exc).lower()
    if isinstance(exc, duckdb.ConnectionException):
        return "different configuration" in text
    if isinstance(exc, duckdb.IOException):
        return "lock" in text
    return False


def _connect(db_path: Path | str, read_only: bool, delays: tuple[float, ...]):
    last: Exception | None = None
    for attempt, delay in enumerate((0.0, *delays)):
        if delay:
            time.sleep(delay)
        try:
            return duckdb.connect(str(db_path), read_only=read_only)
        except (duckdb.ConnectionException, duckdb.IOException) as e:
            if not _is_contention(e):
                raise
            last = e
            logger.info("DuckDB busy (attempt %d, read_only=%s): %s", attempt + 1, read_only, e)
    raise DatabaseBusyError(db_path) from last


def connect_ro(db_path: Path | str, delays: tuple[float, ...] = DEFAULT_DELAYS):
    """Read-only connection; waits out a concurrent merge."""
    return _connect(db_path, True, delays)


def connect_rw(db_path: Path | str, delays: tuple[float, ...] = DEFAULT_DELAYS):
    """Read-write connection (the nightly merge); waits out in-flight readers."""
    return _connect(db_path, False, delays)
