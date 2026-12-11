"""Operator view of the running bot: `/health` (admins only).

Everything here is read-only and cheap. Each probe fails soft (a missing cgroup
file or a busy database becomes "n/a" rather than an exception), because a
health command that crashes when something is wrong is no use.
"""

import logging
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

from bot import state
from bot.limits import Admission
from prozorro import config
from prozorro.db import connect_ro
from prozorro.llm import usage

logger = logging.getLogger(__name__)

CGROUP_CURRENT = Path("/sys/fs/cgroup/memory.current")
CGROUP_MAX = Path("/sys/fs/cgroup/memory.max")
PROC_STATUS = Path("/proc/self/status")


def _read_int(path: Path) -> int | None:
    try:
        text = path.read_text().strip()
        return int(text) if text.isdigit() else None  # "max" = unlimited
    except (OSError, ValueError):
        return None


def read_memory(current=CGROUP_CURRENT, limit=CGROUP_MAX, proc_status=PROC_STATUS) -> dict:
    """Container memory (cgroup v2) with the process RSS as a fallback, in MiB."""
    used, cap = _read_int(current), _read_int(limit)
    if used is None:
        try:
            for line in proc_status.read_text().splitlines():
                if line.startswith("VmRSS:"):
                    used = int(line.split()[1]) * 1024
        except (OSError, ValueError):
            pass
    mib = lambda n: None if n is None else round(n / 1024 / 1024)  # noqa: E731
    return {"used_mib": mib(used), "limit_mib": mib(cap)}


def db_facts(db_path: Path) -> dict:
    con = connect_ro(db_path, delays=(0.5, 1))
    try:
        counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("tenders", "items", "bids", "lots")}
        newest = con.execute("SELECT MAX(date_modified) FROM tenders").fetchone()[0]
    finally:
        con.close()
    age_h = None
    if newest is not None:
        age_h = (datetime.now(UTC) - newest.astimezone(UTC)).total_seconds() / 3600
    return {"counts": counts, "newest": newest, "age_hours": age_h,
            "file_mib": round(db_path.stat().st_size / 1024 / 1024)}


def collect(db_path: Path, collection, admission: Admission, now=time.time) -> dict:
    info: dict = {"uptime_s": int(now() - state.started_at), "last_sync": state.last_sync}
    try:
        info["db"] = db_facts(db_path)
    except Exception as e:  # busy, missing, corrupt: report it, don't crash
        info["db_error"] = f"{type(e).__name__}: {e}"
    try:
        info["chroma"] = collection.count()
    except Exception as e:
        info["chroma_error"] = f"{type(e).__name__}: {e}"
    info["memory"] = read_memory()
    free = shutil.disk_usage(db_path.parent if db_path.parent.exists() else ".")
    info["disk"] = {"free_gib": round(free.free / 1024**3, 1), "used_pct": round(100 * free.used / free.total)}
    info["llm_today"] = admission.ledger.usage() if admission.ledger else usage.DayUsage()
    info["budget_usd"] = admission.budget_usd
    info["denied_today"] = admission.denied_today
    return info


def _fmt_uptime(seconds: int) -> str:
    d, rem = divmod(seconds, 86400)
    h, rem = divmod(rem, 3600)
    return f"{d} д {h} год {rem // 60} хв" if d else f"{h} год {rem // 60} хв"


def format_health(info: dict) -> str:
    lines = [f"🩺 Стан бота (працює {_fmt_uptime(info['uptime_s'])})", ""]

    if "db" in info:
        db = info["db"]
        c = db["counts"]
        age = db["age_hours"]
        flag = "" if age is None or age < config.UPDATE_STALE_THRESHOLD_HOURS else " ⚠️ застаріли"
        lines.append(
            f"📚 База: {c['tenders']:,} тендерів, {c['items']:,} позицій, {c['bids']:,} пропозицій, "
            f"{c['lots']:,} лотів ({db['file_mib']} МіБ)".replace(",", " ")
        )
        lines.append(f"🕒 Найновіша зміна даних: {age:.1f} год тому{flag}" if age is not None else "🕒 Дата даних: n/a")
    else:
        lines.append(f"📚 База недоступна: {info['db_error']}")
    lines.append(f"🔎 Векторів у Chroma: {info['chroma']:,}".replace(",", " ") if "chroma" in info
                 else f"🔎 Chroma недоступна: {info['chroma_error']}")

    sync = info["last_sync"]
    if sync:
        lines.append(f"🔄 Остання синхронізація: {sync['status']} о {sync['at']}"
                     + (f", тендерів: {sync['n_tenders']}" if sync.get("n_tenders") is not None else ""))
    else:
        lines.append("🔄 Синхронізація з останнього запуску ще не відбувалась")

    m = info["memory"]
    if m["used_mib"] is not None:
        cap = f" з {m['limit_mib']}" if m["limit_mib"] else ""
        lines.append(f"🧠 Пам'ять: {m['used_mib']}{cap} МіБ")
    d = info["disk"]
    lines.append(f"💾 Диск: вільно {d['free_gib']} ГіБ ({d['used_pct']}% зайнято)")

    u = info["llm_today"]
    budget = f" з ${info['budget_usd']:g}" if info["budget_usd"] else " (ліміт вимкнено)"
    lines.append(
        f"💸 AI сьогодні (UTC): {u.calls} викликів, {u.prompt_tokens + u.completion_tokens:,} токенів, "
        f"≈${u.cost_usd:.3f}{budget}".replace(",", " ")
    )
    lines.append(f"🚦 Відхилено лімітами сьогодні: {info['denied_today']}")
    return "\n".join(lines)
