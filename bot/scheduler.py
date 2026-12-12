"""Nightly incremental sync (APScheduler on the bot's own event loop) plus the
startup staleness catch-up."""

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path

from apscheduler.events import EVENT_JOB_MISSED
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from bot import state
from prozorro import config
from prozorro.etl import update

logger = logging.getLogger(__name__)

_sync_running = False
# The bot's own embedding model, shared with the sync so the process never holds
# two ~2 GB copies (set by start_scheduler; None = the sync loads its own).
_embedder = None


async def scheduled_update_job() -> None:
    """The nightly incremental sync (see prozorro/etl/update.py). Runs in a worker
    thread via asyncio.to_thread — same reasoning as every RAG call in
    this file — so a multi-minute update never blocks the bot from
    answering messages while it runs. Exceptions are caught and logged
    here rather than left to propagate: an uncaught exception in an
    APScheduler job is swallowed by the scheduler anyway (it just won't
    fire again until the next scheduled time), so logging it ourselves is
    the only way to actually notice a failed nightly run.

    This alone is NOT sufficient to trust the nightly sync, though — see
    _on_job_missed and the startup staleness check in main(): a real
    Docker Desktop host sleep silently swallowed a scheduled run with
    zero log trace (confirmed live, and reproduced deliberately: an
    AsyncIOScheduler cron job whose fire time is missed by more than its
    misfire_grace_time is dropped without even the default APScheduler
    misfire WARNING, if the event loop's own wakeup callback never gets
    re-armed across the pause). The generous misfire_grace_time below
    reduces how often this happens; the startup staleness check is what
    actually recovers from it when it does."""
    global _sync_running
    if _sync_running:
        # Two writers on one DuckDB file must never overlap (e.g. the startup
        # catch-up still running when a scheduled tick fires).
        logger.warning("Skipping incremental update: the previous one is still running.")
        return
    _sync_running = True
    logger.info("Starting scheduled incremental data update...")
    try:
        result = await asyncio.to_thread(update.run_update, embedder=_embedder)
        logger.info("Scheduled update finished: %s", result)
        result = result if isinstance(result, dict) else {}
        record_sync(result.get("status", "ok"), result.get("n_tenders"))
    except Exception:
        logger.exception("Scheduled incremental update failed")
        record_sync("failed")
    finally:
        _sync_running = False
# The bot's own embedding model, shared with the sync so the process never holds
# two ~2 GB copies (set by start_scheduler; None = the sync loads its own).
_embedder = None


def record_sync(status: str, n_tenders: int | None = None) -> None:
    state.last_sync = {"at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"), "status": status, "n_tenders": n_tenders}



def on_job_missed(event) -> None:
    logger.error(
        "Scheduled job %r MISSED its run time (%s) — likely the process/host "
        "was paused (e.g. sleep) past misfire_grace_time. It will attempt "
        "its next scheduled time; the startup staleness check in main() is "
        "the real backstop if this keeps happening.",
        event.job_id, event.scheduled_run_time,
    )


def start_scheduler(embedder=None) -> AsyncIOScheduler:
    global _embedder
    _embedder = embedder
    hours = ",".join(str(h) for h in config.UPDATE_SCHEDULE_HOURS)
    update_minute = config.UPDATE_SCHEDULE_MINUTE
    scheduler = AsyncIOScheduler()
    scheduler.add_listener(on_job_missed, EVENT_JOB_MISSED)
    scheduler.add_job(
        scheduled_update_job, "cron", hour=hours, minute=update_minute,
        coalesce=True,
        # Generous on purpose: a nightly sync running an hour late (e.g.
        # after a host sleep/pause) is fine; running it not at all,
        # silently, is not. 1s is APScheduler's default, which is what
        # let a real Docker Desktop host-sleep swallow a run with zero
        # log trace during testing.
        misfire_grace_time=3600,
    )
    scheduler.start()
    logger.info(
        "Incremental update scheduled daily at %s (minute %02d), cap %d tenders per run",
        hours, update_minute, config.MAX_TENDERS_PER_RUN,
    )
    return scheduler


def schedule_catch_up_if_stale(db_path: Path) -> None:
    """Startup catch-up: don't just trust the cron trigger to have fired
    reliably while nothing was watching (see scheduled_update_job's
    docstring) — if the data is already stale enough that a nightly run
    was clearly missed, run one now instead of waiting for the next
    scheduled tick. Fire-and-forget via create_task: run_update() can
    take tens of minutes, and shouldn't delay the bot from starting to
    poll and answer messages. Must be called from a running event loop."""
    stale_threshold_hours = config.UPDATE_STALE_THRESHOLD_HOURS
    hours_stale = update.hours_since_last_sync(db_path)
    if hours_stale is not None and hours_stale > stale_threshold_hours:
        logger.warning(
            "Data is %.1fh stale (> %.1fh threshold) — a scheduled sync was "
            "likely missed. Running a catch-up update now.",
            hours_stale, stale_threshold_hours,
        )
        asyncio.create_task(scheduled_update_job())
