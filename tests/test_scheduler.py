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

    def slow_update():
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
    def boom():
        raise RuntimeError("api down")

    monkeypatch.setattr(update, "run_update", boom)
    asyncio.run(scheduler.scheduled_update_job())
    assert state.last_sync["status"] == "failed"
    assert scheduler._sync_running is False
