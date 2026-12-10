import pytest

from prozorro.llm import client as llm_client
from prozorro.routing.memory import (
    MAX_ANSWER_CHARS,
    ConversationMemory,
    Exchange,
    depends_on_context,
    rewrite_standalone,
)
from tests.conftest import ScriptedLLM


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_keeps_only_the_last_exchanges():
    mem = ConversationMemory(max_exchanges=3)
    for i in range(5):
        mem.record(1, f"q{i}", f"a{i}")
    assert [e.question for e in mem.history(1)] == ["q2", "q3", "q4"]


def test_chats_are_isolated_and_clearable():
    mem = ConversationMemory()
    mem.record(1, "q", "a")
    assert mem.history(2) == []
    mem.clear(1)
    assert mem.history(1) == []


def test_history_expires_after_ttl():
    clock = Clock()
    mem = ConversationMemory(ttl_seconds=60, clock=clock)
    mem.record(1, "q", "a")
    clock.now = 59
    assert mem.history(1)
    clock.now = 61
    assert mem.history(1) == []


def test_activity_refreshes_the_ttl():
    clock = Clock()
    mem = ConversationMemory(ttl_seconds=60, clock=clock)
    mem.record(1, "q1", "a")
    clock.now = 50
    mem.record(1, "q2", "a")
    clock.now = 100  # 100s after the first, 50s after the second
    assert [e.question for e in mem.history(1)] == ["q1", "q2"]


def test_least_recently_active_chat_is_evicted_at_the_cap():
    mem = ConversationMemory(max_chats=2)
    mem.record(1, "q", "a")
    mem.record(2, "q", "a")
    mem.record(1, "q2", "a")  # chat 1 is now more recent than chat 2
    mem.record(3, "q", "a")
    assert mem.history(2) == []
    assert mem.history(1) and mem.history(3)


def test_long_answers_are_truncated():
    mem = ConversationMemory()
    mem.record(1, "q", "x" * 5000)
    assert len(mem.history(1)[0].answer) == MAX_ANSWER_CHARS


def test_history_returns_a_copy():
    mem = ConversationMemory()
    mem.record(1, "q", "a")
    mem.history(1).clear()
    assert len(mem.history(1)) == 1


@pytest.mark.parametrize("query", [
    "а скільки з них було у 2026 році?", "чому так?", "а в Києві?", "покажи його тендери",
    "а що по генераторах і ще щось потрібне",
])
def test_context_dependent_messages(query):
    assert depends_on_context(query)


@pytest.mark.parametrize("query", [
    "скільки всього тендерів в базі", "яка середня ціна на квадрокоптери Mavic 3 у 2026 році",
    "хто з замовників провів найбільше тендерів", "", "   ",
])
def test_self_contained_messages(query):
    assert not depends_on_context(query)


H = [Exchange("скільки тендерів complete", "94 971")]


def patch_llm(monkeypatch, replies):
    llm = ScriptedLLM(replies)
    monkeypatch.setattr(llm_client, "chat", llm)
    return llm


def test_rewrite_uses_history_in_the_prompt(monkeypatch):
    llm = patch_llm(monkeypatch, ["Скільки тендерів зі статусом complete створено у 2026 році?"])
    out = rewrite_standalone(H, "а скільки з них у 2026?", "m")
    assert out.startswith("Скільки тендерів зі статусом complete")
    sent = llm.calls[0][1]["content"]
    assert "скільки тендерів complete" in sent and "94 971" in sent and "а скільки з них у 2026?" in sent


def test_rewrite_without_history_makes_no_llm_call(monkeypatch):
    llm = patch_llm(monkeypatch, [])
    assert rewrite_standalone([], "що?", "m") == "що?"
    assert llm.calls == []


def test_rewrite_strips_quotes(monkeypatch):
    patch_llm(monkeypatch, ['«Скільки тендерів у 2026?»'])
    assert rewrite_standalone(H, "а у 2026?", "m") == "Скільки тендерів у 2026?"


@pytest.mark.parametrize("bad", ["", "x" * 500, "Ось питання:\nСкільки?"])
def test_rewrite_falls_back_on_implausible_output(monkeypatch, bad):
    patch_llm(monkeypatch, [bad])
    assert rewrite_standalone(H, "а у 2026?", "m") == "а у 2026?"


def test_rewrite_falls_back_when_the_llm_fails(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("api down")

    monkeypatch.setattr(llm_client, "chat", boom)
    assert rewrite_standalone(H, "а у 2026?", "m") == "а у 2026?"
