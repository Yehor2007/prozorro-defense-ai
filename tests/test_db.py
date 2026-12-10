"""connect_ro / connect_rw against DuckDB's real contention behaviour (no mocks):
the nightly merge runs in the same process as the bot's read-only queries."""

import threading
import time

import duckdb
import pytest

from prozorro.db import BUSY_MESSAGE, DatabaseBusyError, connect_ro, connect_rw

FAST = (0.0, 0.0)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE tenders AS SELECT 1 AS a")
    con.close()
    return path


def test_connect_ro_reads_and_is_read_only(db):
    con = connect_ro(db)
    try:
        assert con.execute("SELECT COUNT(*) FROM tenders").fetchone()[0] == 1
        with pytest.raises(duckdb.Error):
            con.execute("INSERT INTO tenders VALUES (2)")
    finally:
        con.close()


def test_reader_during_in_process_merge_gets_a_friendly_error_then_recovers(db):
    writer = duckdb.connect(str(db))  # what merge_into_duckdb holds open
    try:
        with pytest.raises(DatabaseBusyError) as exc:
            connect_ro(db, delays=FAST)
        assert str(exc.value) == BUSY_MESSAGE  # safe to show to a user
        assert "different configuration" not in str(exc.value)
    finally:
        writer.close()
    con = connect_ro(db, delays=FAST)
    con.close()


def test_reader_waits_out_a_short_merge(db):
    writer = duckdb.connect(str(db))
    threading.Timer(0.3, writer.close).start()
    t0 = time.time()
    con = connect_ro(db, delays=(0.2, 0.2, 0.2, 0.2, 0.2))
    con.close()
    assert time.time() - t0 < 2


def test_merge_waits_for_in_flight_readers_then_gets_busy_error_if_they_never_leave(db):
    reader = duckdb.connect(str(db), read_only=True)
    try:
        with pytest.raises(DatabaseBusyError):
            connect_rw(db, delays=FAST)
    finally:
        reader.close()
    con = connect_rw(db, delays=FAST)
    con.execute("CREATE OR REPLACE TABLE tenders AS SELECT 2 AS a")
    con.close()


def test_other_errors_are_not_swallowed_or_retried(tmp_path):
    t0 = time.time()
    with pytest.raises(duckdb.IOException):
        connect_ro(tmp_path / "does-not-exist.duckdb", delays=(5.0,))
    assert time.time() - t0 < 2  # no 5s retry sleep for a non-contention error


def test_busy_error_carries_the_path_for_logging(db):
    writer = duckdb.connect(str(db))
    try:
        with pytest.raises(DatabaseBusyError) as exc:
            connect_ro(db, delays=FAST)
        assert exc.value.db_path == str(db)
    finally:
        writer.close()
