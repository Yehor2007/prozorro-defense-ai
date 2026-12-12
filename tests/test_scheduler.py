import asyncio
import threading
from datetime import datetime

from bot import scheduler, state
from prozorro import config
from prozorro.etl import update


def test_hours_parsing_keeps_valid_unique_sorted_hours():
    assert config._hours("15,3", (9,)) == (3, 15)
    assert config._hours("3 3, 15", (9,)) == (3, 15)
    assert config._hours("3,24,-1,x,15", (9,)) == (3, 15)
    assert config._hours("", (9,)) == (9,)
    assert config._hours("junk", (9,)) == (9,)


def test_describe_reports_every_sync_time_and_the_cap():
    d = config.describe()
    for h in config.UPDATE_SCHEDULE_HOURS:
        assert f"{h:02d}:" in d["sync_schedule"]
    assert d["sync_cap_per_run"] == config.MAX_TENDERS_PER_RUN


def test_scheduler_fires_at_every_configured_hour(monkeypatch):
    monkeypatch.setattr(config, "UPDATE_SCHEDULE_HOURS", (3, 15))
    monkeypatch.setattr(config, "UPDATE_SCHEDULE_MINUTE", 0)

    async def main():
        s = scheduler.start_scheduler()
        try:
            (job,) = s.get_jobs()
            tz = job.trigger.timezone
            fires = []
            t = datetime(2026, 12, 11, 0, 0, tzinfo=tz)
            for _ in range(4):
                t = job.trigger.get_next_fire_time(None, t)
                fires.append((t.day, t.hour, t.minute))
                t = t.replace(second=1)
            return fires
        finally:
            s.shutdown(wait=False)

    assert asyncio.run(main()) == [(11, 3, 0), (11, 15, 0), (12, 3, 0), (12, 15, 0)]


def test_a_second_sync_is_skipped_while_one_is_running(monkeypatch):
    started, release = threading.Event(), threading.Event()
    calls = []

    def slow_update(embedder=None):
        calls.append(1)
        started.set()
        release.wait(5)
        return {"status": "ok", "n_tenders": 7}

    monkeypatch.setattr(update, "run_update", slow_update)
    monkeypatch.setattr(state, "last_sync", None)

    async def main():
        first = asyncio.create_task(scheduler.scheduled_update_job())
        await asyncio.to_thread(started.wait, 5)
        await scheduler.scheduled_update_job()      # overlaps: must not call run_update
        release.set()
        await first
        await scheduler.scheduled_update_job()      # the guard is released afterwards

    asyncio.run(main())
    assert len(calls) == 2
    assert state.last_sync["n_tenders"] == 7


def test_guard_is_released_after_a_failed_sync(monkeypatch):
    def boom(embedder=None):
        raise RuntimeError("api down")

    monkeypatch.setattr(update, "run_update", boom)
    asyncio.run(scheduler.scheduled_update_job())
    assert state.last_sync["status"] == "failed"
    assert scheduler._sync_running is False


def test_the_sync_reuses_the_bots_embedder(monkeypatch):
    seen = []
    monkeypatch.setattr(update, "run_update", lambda embedder=None: seen.append(embedder) or {"status": "ok"})
    bot_embedder = object()

    async def main():
        s = scheduler.start_scheduler(bot_embedder)
        try:
            await scheduler.scheduled_update_job()
        finally:
            s.shutdown(wait=False)

    asyncio.run(main())
    assert seen == [bot_embedder]


def test_reembed_uses_the_given_embedder_and_never_loads_a_second_model(monkeypatch, tmp_path):
    import pandas as pd

    def no_second_model(*a, **k):
        raise AssertionError("a second embedding model was loaded")

    calls = []
    monkeypatch.setattr(update, "Embedder", no_second_model)
    monkeypatch.setattr(update.load, "load_tenders_by_ids", lambda db, ids: pd.DataFrame({"tender_id": ids}))
    monkeypatch.setattr(update.load, "embed_and_upsert", lambda df, coll, emb: calls.append(emb))
    given = object()
    update.reembed_touched(tmp_path / "x.duckdb", tmp_path / "chroma", ["t1"], given)
    assert calls == [given]


def _db_with(tmp_path, ids_and_dates):
    import duckdb

    db = tmp_path / "t.duckdb"
    con = duckdb.connect(str(db))
    con.execute("CREATE TABLE tenders (tender_id VARCHAR, date_modified TIMESTAMP)")
    con.executemany("INSERT INTO tenders VALUES (?, ?)", ids_and_dates)
    con.close()
    return db


class _Collection:
    def __init__(self, ids):
        self.ids = ids

    def get(self, include):
        return {"ids": list(self.ids)}


def test_missing_vectors_are_found_newest_first_and_capped(tmp_path):
    db = _db_with(tmp_path, [("a", "2026-11-01"), ("b", "2026-12-01"), ("c", "2026-11-15"), ("d", None)])
    col = _Collection({"c"})
    assert update.missing_vector_ids(db, col, 10) == ["b", "a", "d"]
    assert update.missing_vector_ids(db, col, 2) == ["b", "a"]
    assert update.missing_vector_ids(db, col, 0) == []


def test_repair_embeds_only_the_missing_ids_and_loads_nothing_when_complete(monkeypatch, tmp_path):
    db = _db_with(tmp_path, [("a", "2026-11-01"), ("b", "2026-12-01")])
    embedded = []
    monkeypatch.setattr(update, "reembed_touched", lambda db_path, chroma, ids, emb: embedded.append(ids))

    class Client:
        def __init__(self, path):
            pass

        def get_or_create_collection(self, **kw):
            return _Collection(present)

    monkeypatch.setattr(update.chromadb, "PersistentClient", Client)
    present = {"a"}
    assert update.repair_missing_vectors(db, tmp_path, object(), limit=10) == 1
    assert embedded == [["b"]]
    present = {"a", "b"}
    assert update.repair_missing_vectors(db, tmp_path, object(), limit=10) == 0
    assert embedded == [["b"]]


def test_a_failing_repair_never_fails_the_sync(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("chroma locked")

    monkeypatch.setattr(update, "repair_missing_vectors", boom)
    assert update._repair(None) == 0
