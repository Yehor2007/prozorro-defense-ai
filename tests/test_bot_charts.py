import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pandas as pd
import pytest

from bot import handlers, state
from bot.keyboards import charts_keyboard, parse_chart_callback
from prozorro.answer import Answer
from prozorro.charts.catalog import CHARTS
from prozorro.charts.data import ChartFilters
from prozorro.db import BUSY_MESSAGE, DatabaseBusyError
from prozorro.llm import client as llm_client
from prozorro.sql.pipeline import answer_sql_query
from tests.conftest import ScriptedLLM

CHAT = 4242


def buttons(kb):
    return [b for row in kb.inline_keyboard for b in row]


# ----------------------------------------------------------------- keyboard
def test_parse_chart_callback():
    assert parse_chart_callback("chart:show:buyers") == ("show", "buyers")
    assert parse_chart_callback("chart:period:90") == ("period", "90")
    assert parse_chart_callback("chart:period:all") == ("period", "all")
    assert parse_chart_callback("chart:defense") == ("defense", None)


@pytest.mark.parametrize("bad", ["", "scheme:splitting", "chart", None])
def test_parse_chart_callback_rejects_foreign_data(bad):
    with pytest.raises(ValueError):
        parse_chart_callback(bad)


def test_keyboard_has_every_chart_and_valid_callback_sizes():
    kb = charts_keyboard(ChartFilters())
    data_ = [b.callback_data for b in buttons(kb)]
    assert all(len(d.encode()) <= 64 for d in data_)
    for spec in CHARTS:
        assert f"chart:show:{spec.id}" in data_
    assert {"chart:period:30", "chart:period:90", "chart:period:all", "chart:defense"} <= set(data_)


def test_keyboard_marks_the_current_selection():
    def checked(f):
        return [b.callback_data for b in buttons(charts_keyboard(f)) if b.text.startswith("✅")]

    assert checked(ChartFilters()) == ["chart:period:all"]
    assert checked(ChartFilters(90)) == ["chart:period:90"]
    assert checked(ChartFilters(30, True)) == ["chart:period:30", "chart:defense"]


# ------------------------------------------------------------------ handlers
def make_callback(data):
    msg = SimpleNamespace(
        chat=SimpleNamespace(id=CHAT),
        edit_reply_markup=AsyncMock(), answer=AsyncMock(), answer_photo=AsyncMock(),
    )
    return SimpleNamespace(data=data, message=msg, answer=AsyncMock())


@pytest.fixture(autouse=True)
def clean_state():
    state.chart_filters.clear()
    state.memory.clear(CHAT)
    yield
    state.chart_filters.clear()


def run(coro):
    return asyncio.run(coro)


def test_period_and_defense_buttons_update_state_and_redraw_the_menu():
    cb = make_callback("chart:period:30")
    run(handlers.handle_chart_callback(cb, "db"))
    assert state.chart_filters[CHAT] == ChartFilters(30, False)
    cb.message.edit_reply_markup.assert_awaited_once()

    run(handlers.handle_chart_callback(make_callback("chart:defense"), "db"))
    assert state.chart_filters[CHAT] == ChartFilters(30, True)
    run(handlers.handle_chart_callback(make_callback("chart:period:all"), "db"))
    assert state.chart_filters[CHAT] == ChartFilters(None, True)  # period change keeps the toggle


def test_show_builds_with_the_chats_filters_and_sends_a_photo(monkeypatch):
    seen = {}

    def fake_build(chart_id, db_path, filters):
        seen.update(id=chart_id, filters=filters)
        return b"\x89PNG-fake"

    monkeypatch.setattr(handlers, "build_chart", fake_build)
    state.chart_filters[CHAT] = ChartFilters(90, True)
    cb = make_callback("chart:show:buyers")
    run(handlers.handle_chart_callback(cb, "db"))
    assert seen == {"id": "buyers", "filters": ChartFilters(90, True)}
    cb.message.answer_photo.assert_awaited_once()
    cb.answer.assert_awaited()  # spinner released


def test_unknown_chart_and_garbage_callbacks_are_ignored(monkeypatch):
    monkeypatch.setattr(handlers, "build_chart", lambda *a: pytest.fail("must not build"))
    for data_ in ("chart:show:nope", "chart:weird:1", "chart"):
        cb = make_callback(data_)
        run(handlers.handle_chart_callback(cb, "db"))
        cb.message.answer_photo.assert_not_awaited()


def test_busy_database_gets_the_friendly_message(monkeypatch):
    def busy(*a):
        raise DatabaseBusyError("x")

    monkeypatch.setattr(handlers, "build_chart", busy)
    cb = make_callback("chart:show:buyers")
    run(handlers.handle_chart_callback(cb, "db"))
    cb.message.answer.assert_awaited_once_with(BUSY_MESSAGE)


def test_chart_failure_is_reported_not_raised(monkeypatch):
    def boom(*a):
        raise RuntimeError("matplotlib exploded")

    monkeypatch.setattr(handlers, "build_chart", boom)
    cb = make_callback("chart:show:buyers")
    run(handlers.handle_chart_callback(cb, "db"))
    cb.message.answer.assert_awaited_once()
    assert "Не вдалося" in cb.message.answer.await_args.args[0]


def make_message():
    return SimpleNamespace(chat=SimpleNamespace(id=CHAT), answer=AsyncMock(), answer_photo=AsyncMock())


def test_ranking_sql_answer_gets_a_chart_attached():
    msg = make_message()
    table = pd.DataFrame({"buyer": ["a", "b", "c"], "total_amount": [3e9, 2e8, 1e6]})
    run(handlers._attach_chart(msg, Answer("текст", table=table), "топ замовників"))
    msg.answer_photo.assert_awaited_once()


@pytest.mark.parametrize("answer", [
    "plain text",                                                     # vector / investigation answers
    Answer("one row", table=pd.DataFrame({"n": [5]})),                # a count: nothing to plot
    Answer("two cols", table=pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})),
])
def test_other_answers_get_no_chart(answer):
    msg = make_message()
    run(handlers._attach_chart(msg, answer, "q"))
    msg.answer_photo.assert_not_awaited()


def test_a_chart_failure_never_breaks_the_already_sent_answer(monkeypatch):
    monkeypatch.setattr(handlers, "auto_chart", lambda *a: (_ for _ in ()).throw(RuntimeError("x")))
    msg = make_message()
    table = pd.DataFrame({"buyer": ["a", "b", "c"], "n": [3, 2, 1]})
    run(handlers._attach_chart(msg, Answer("t", table=table), "q"))  # must not raise
    msg.answer_photo.assert_not_awaited()


# -------------------------------------------------------- pipeline integration
def test_sql_pipeline_returns_text_with_the_result_table(tmp_db, monkeypatch):
    monkeypatch.setattr(llm_client, "chat", ScriptedLLM([
        "SELECT buyer_name, COUNT(*) AS n FROM tenders GROUP BY buyer_name", "Замовник А — 2 тендери.",
    ]))
    ans = answer_sql_query(tmp_db, "m", "рейтинг замовників")
    assert ans == "Замовник А — 2 тендери."
    assert isinstance(ans, Answer) and list(ans.table.columns) == ["buyer_name", "n"] and len(ans.table) == 2
