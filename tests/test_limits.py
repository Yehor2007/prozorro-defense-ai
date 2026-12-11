import asyncio
import json
from types import SimpleNamespace

import pytest

from bot import health, state
from bot.limits import MSG_BUDGET, MSG_IN_FLIGHT, Admission
from prozorro import config
from prozorro.llm import client, usage
from prozorro.llm.usage import BudgetExceededError, UsageLedger


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def make(clock=None, **kw):
    clock = clock or Clock()
    args = dict(max_requests=3, window_seconds=60, daily_max=5, clock=clock)
    args.update(kw)
    return Admission(**args), clock


# ---------------------------------------------------------------- pricing / ledger
def test_cost_estimate_uses_the_model_price_and_longest_prefix():
    assert usage.estimate_cost("gpt-4o-mini", 1_000_000, 1_000_000) == pytest.approx(0.75)
    assert usage.price_for("gpt-4o-mini-2024-07-18") == usage.PRICES_USD_PER_MTOK["gpt-4o-mini"]  # not gpt-4o's
    assert usage.price_for("some-future-model") == usage.FALLBACK_PRICE  # unknown: priced high, stops early


def test_ledger_accumulates_per_day_and_survives_a_restart(tmp_path):
    path, day = tmp_path / "u.json", ["2026-12-11"]
    led = UsageLedger(path, today=lambda: day[0])
    led.record("gpt-4o-mini", 1000, 200)
    led.record("gpt-4o-mini", 3000, 300)
    u = led.usage()
    assert (u.calls, u.prompt_tokens, u.completion_tokens) == (2, 4000, 500)
    assert u.cost_usd == pytest.approx(4000 * 0.15 / 1e6 + 500 * 0.60 / 1e6)

    again = UsageLedger(path, today=lambda: day[0])  # new process
    assert again.usage().calls == 2
    day[0] = "2026-12-12"                            # new UTC day starts from zero
    assert again.usage().calls == 0 and again.usage("2026-12-11").calls == 2


def test_ledger_keeps_only_recent_days(tmp_path):
    day = ["d00"]
    led = UsageLedger(tmp_path / "u.json", today=lambda: day[0])
    for i in range(usage.KEEP_DAYS + 5):
        day[0] = f"d{i:02d}"
        led.record("gpt-4o-mini", 1, 1)
    assert len(json.loads((tmp_path / "u.json").read_text())) == usage.KEEP_DAYS


def test_corrupt_usage_file_does_not_stop_the_bot(tmp_path):
    (tmp_path / "u.json").write_text("{not json")
    assert UsageLedger(tmp_path / "u.json").usage().calls == 0


def test_exhausted_threshold_and_zero_means_off(tmp_path):
    led = UsageLedger(tmp_path / "u.json")
    led.record("gpt-4o", 400_000, 0)  # $1.00
    assert led.exhausted(1.0) and not led.exhausted(1.01) and not led.exhausted(0)


# ----------------------------------------------------- the budget stops real calls
@pytest.fixture
def openai_mode(monkeypatch, tmp_path):
    led = UsageLedger(tmp_path / "u.json")
    monkeypatch.setattr(usage, "ledger", led)
    monkeypatch.setattr(client, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(config, "DAILY_LLM_BUDGET_USD", 0.01)
    calls = []

    def fake_openai(messages):
        calls.append(messages)
        led.record("gpt-4o-mini", 40_000, 0)  # $0.006 per call
        return "ok"

    monkeypatch.setattr(client, "_chat_openai", fake_openai)
    return calls


def test_chat_stops_once_the_daily_budget_is_spent(openai_mode):
    assert client.chat([{"role": "user", "content": "1"}]) == "ok"
    assert client.chat([{"role": "user", "content": "2"}]) == "ok"   # $0.012 now >= $0.01
    with pytest.raises(BudgetExceededError):
        client.chat([{"role": "user", "content": "3"}])
    assert len(openai_mode) == 2  # the third call never reached the API


def test_budget_error_is_not_swallowed_by_the_soft_failure_wrappers(openai_mode, monkeypatch):
    from prozorro.routing.memory import Exchange, rewrite_standalone
    from prozorro.routing.router import llm_route

    monkeypatch.setattr(config, "DAILY_LLM_BUDGET_USD", 0.0001)
    usage.ledger.record("gpt-4o-mini", 1_000_000, 0)
    with pytest.raises(BudgetExceededError):
        llm_route("питання", None)
    with pytest.raises(BudgetExceededError):
        rewrite_standalone([Exchange("q", "a")], "а там?", None)


# ------------------------------------------------------------------- admission
def test_window_limit_then_recovery():
    adm, clock = make()
    for _ in range(3):
        assert adm.try_admit(1) is None
        adm.release(1)
    denial = adm.try_admit(1)
    assert denial and "хв" in denial
    clock.t += 61
    assert adm.try_admit(1) is None


def test_one_request_in_flight_per_chat():
    adm, _ = make()
    assert adm.try_admit(1) is None
    assert adm.try_admit(1) == MSG_IN_FLIGHT
    assert adm.try_admit(2) is None            # other chats unaffected
    adm.release(1)
    assert adm.try_admit(1) is None


def test_denied_requests_do_not_consume_allowance():
    adm, clock = make(max_requests=1)
    assert adm.try_admit(1) is None
    for _ in range(10):
        assert adm.try_admit(1)                 # in flight
    adm.release(1)
    for _ in range(10):
        assert adm.try_admit(1)                 # window
    clock.t += 61
    assert adm.try_admit(1) is None


def test_daily_cap_resets_on_a_new_day():
    day = ["a"]
    adm, clock = make(max_requests=100, daily_max=2, today=lambda: day[0])
    for _ in range(2):
        assert adm.try_admit(1) is None
        adm.release(1)
    assert "добового" in adm.try_admit(1)
    day[0] = "b"
    assert adm.try_admit(1) is None


def test_admins_skip_the_per_chat_limits_but_not_the_budget(tmp_path):
    led = UsageLedger(tmp_path / "u.json")
    adm, _ = make(max_requests=1, admins={7}, ledger=led, budget_usd=1.0)
    for _ in range(20):
        assert adm.try_admit(7) is None
    led.record("gpt-4o", 1_000_000, 0)
    assert adm.try_admit(7) == MSG_BUDGET and adm.try_admit(8) == MSG_BUDGET
    assert adm.denied_today == 2


def test_zero_limits_mean_unlimited():
    adm, _ = make(max_requests=0, daily_max=0)
    for _ in range(50):
        assert adm.try_admit(1) is None
        adm.release(1)


def test_tracking_table_is_pruned():
    from bot import limits
    adm, clock = make(max_requests=5)
    limits.MAX_TRACKED_CHATS, old = 10, limits.MAX_TRACKED_CHATS
    try:
        for cid in range(30):
            adm.try_admit(cid)
            adm.release(cid)
            clock.t += 100  # every earlier chat's window has expired
        assert len(adm._recent) <= 12
    finally:
        limits.MAX_TRACKED_CHATS = old


# ------------------------------------------------------------ the shared handler path
class FakeMessage:
    def __init__(self, chat_id=5):
        self.chat = SimpleNamespace(id=chat_id)
        self.bot = SimpleNamespace(send_chat_action=self._noop)
        self.sent = []

    async def _noop(self, *a, **k):
        pass

    async def answer(self, text, **k):
        self.sent.append(text)
        return FakePlaceholder(self)


class FakePlaceholder:
    def __init__(self, parent):
        self.parent = parent

    async def edit_text(self, text, **k):
        self.parent.sent.append(("edit", text))


@pytest.fixture
def isolated_admission(monkeypatch):
    from bot import limits, messaging
    adm, _ = make(max_requests=2, daily_max=100)
    monkeypatch.setattr(limits, "admission", adm)
    monkeypatch.setattr(messaging, "admission", adm)
    return adm


def test_answer_with_placeholder_enforces_and_releases(isolated_admission, monkeypatch):
    asyncio.run(_test_answer_with_placeholder_enforces_and_releases(isolated_admission, monkeypatch))


async def _test_answer_with_placeholder_enforces_and_releases(isolated_admission, monkeypatch):
    from bot import messaging
    monkeypatch.setattr(messaging, "deliver", lambda placeholder, message, answer: _done())
    msg = FakeMessage()
    outcomes = [await messaging.answer_with_placeholder(msg, lambda: "ans", error_text="E", log_message="L") for _ in range(3)]
    assert outcomes == ["ans", "ans", None]
    assert "Забагато" in msg.sent[-1]
    assert not isolated_admission._in_flight   # released even though the work ran


def test_a_crash_inside_the_work_still_releases_the_chat(isolated_admission):
    asyncio.run(_test_a_crash_inside_the_work_still_releases_the_chat(isolated_admission))


async def _test_a_crash_inside_the_work_still_releases_the_chat(isolated_admission):
    from bot import messaging

    def boom():
        raise RuntimeError("x")

    msg = FakeMessage()
    assert await messaging.answer_with_placeholder(msg, boom, error_text="E", log_message="L") is None
    assert ("edit", "E") in msg.sent and not isolated_admission._in_flight


def test_budget_error_inside_work_shows_the_budget_message(isolated_admission):
    asyncio.run(_test_budget_error_inside_work_shows_the_budget_message(isolated_admission))


async def _test_budget_error_inside_work_shows_the_budget_message(isolated_admission):
    from bot import messaging

    def broke():
        raise BudgetExceededError("cap")

    msg = FakeMessage()
    assert await messaging.answer_with_placeholder(msg, broke, error_text="E", log_message="L") is None
    assert ("edit", MSG_BUDGET) in msg.sent and not isolated_admission._in_flight


async def _done():
    return None


# ---------------------------------------------------------------------- /health
def test_int_set_parsing(monkeypatch):
    monkeypatch.setenv("X_IDS", "12, 34 oops -5,,")
    assert config._int_set("X_IDS") == {12, 34, -5}
    monkeypatch.delenv("X_IDS")
    assert config._int_set("X_IDS") == frozenset()


def test_describe_has_no_secrets(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:secret")
    assert "secret" not in str(config.describe())


def test_memory_reads_cgroup_then_falls_back_to_rss(tmp_path):
    cur, cap, proc = tmp_path / "cur", tmp_path / "max", tmp_path / "status"
    cur.write_text(str(1500 * 1024 * 1024))
    cap.write_text(str(3200 * 1024 * 1024))
    assert health.read_memory(cur, cap, proc) == {"used_mib": 1500, "limit_mib": 3200}
    cap.write_text("max")                                   # unlimited cgroup
    assert health.read_memory(cur, cap, proc)["limit_mib"] is None
    proc.write_text("Name: python\nVmRSS:\t  204800 kB\n")
    assert health.read_memory(tmp_path / "nope", cap, proc)["used_mib"] == 200
    assert health.read_memory(tmp_path / "nope", cap, tmp_path / "nope") == {"used_mib": None, "limit_mib": None}


def test_health_report_on_a_real_database(empty_real_schema_db, monkeypatch):
    import duckdb
    con = duckdb.connect(str(empty_real_schema_db))
    con.execute("INSERT INTO tenders (tender_id, date_modified) VALUES ('t', now() - INTERVAL 5 HOUR)")
    con.close()
    monkeypatch.setattr(state, "last_sync", {"at": "2026-12-11 03:00 UTC", "status": "ok", "n_tenders": 2000})
    adm, _ = make(budget_usd=2.0)
    adm.ledger = UsageLedger(None)
    adm.ledger.record("gpt-4o-mini", 10_000, 500)
    info = health.collect(empty_real_schema_db, SimpleNamespace(count=lambda: 42), adm)
    text = health.format_health(info)
    assert "1 тендерів" in text and "5.0 год тому" in text and "Chroma: 42" in text
    assert "ok о 2026-12-11" in text and "$0.002 з $2" in text and "застаріли" not in text


def test_health_survives_a_broken_database_and_chroma(tmp_path):
    adm, _ = make()

    def broken():
        raise RuntimeError("chroma down")

    info = health.collect(tmp_path / "missing.duckdb", SimpleNamespace(count=broken), adm)
    text = health.format_health(info)
    assert "База недоступна" in text and "Chroma недоступна" in text and "chroma down" in text


def test_health_is_silent_for_non_admins(monkeypatch, empty_real_schema_db):
    asyncio.run(_test_health_is_silent_for_non_admins(monkeypatch, empty_real_schema_db))


async def _test_health_is_silent_for_non_admins(monkeypatch, empty_real_schema_db):
    from bot import handlers
    monkeypatch.setattr(handlers, "ADMIN_IDS", frozenset({1}))
    stranger, admin = FakeMessage(chat_id=2), FakeMessage(chat_id=1)
    await handlers.cmd_health(stranger, SimpleNamespace(count=lambda: 1), empty_real_schema_db)
    await handlers.cmd_health(admin, SimpleNamespace(count=lambda: 1), empty_real_schema_db)
    assert stranger.sent == [] and len(admin.sent) == 1 and "Стан бота" in admin.sent[0]
    await handlers.cmd_id(stranger)
    assert "2" in stranger.sent[0]
