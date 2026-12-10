import pytest

from prozorro.investigations.classify import classify_investigation
from prozorro.routing.router import classify_query, is_conversational_followup


@pytest.mark.parametrize(
    "query",
    [
        "скільки тендерів було створено у 2024 році",
        "Скільки всього тендерів в дата базі, та коли був завантажен останній",
        "скільки загалом закупівель на дрони",
        "яка середня ціна генераторів",
        "хто з постачальників найчастіше виграє",
        "total spent on generators",
        "how many tenders in 2024",
    ],
)
def test_aggregate_questions_route_to_sql(query):
    assert classify_query(query) == "sql"


@pytest.mark.parametrize(
    "query",
    [
        "дрони для розвідки",
        "скільки коштує генератор",
        "які технічні вимоги ставлять до FPV-дронів",
        "які тендери на бронежилети",
        "опис тендера на медичні набори",
    ],
)
def test_lookup_and_spec_questions_route_to_vector(query):
    assert classify_query(query) == "vector"


def test_qualitative_override_beats_quant_keyword():
    # "найчастіше" is a quant signal, "вимоги" is a qualitative override
    assert classify_query("які вимоги найчастіше ставлять до дронів") == "vector"


def test_relative_pronoun_mid_sentence_does_not_force_vector():
    assert classify_query("знайди замовника, який витратив найбільшу суму, топ 5") == "sql"


@pytest.mark.parametrize("query", ["чому це так дорого", "Why?", "а це за всі дрони", "та сама модель?"])
def test_followups_detected(query):
    assert is_conversational_followup(query)


@pytest.mark.parametrize(
    "query", ["Чому середня ціна генераторів вища в Києві", "скільки тендерів на дрони було у 2024"]
)
def test_self_contained_questions_are_not_followups(query):
    assert not is_conversational_followup(query)


@pytest.mark.parametrize(
    ("query", "kind"),
    [
        ("чи є ознаки дроблення тендерів", "splitting"),
        ("покажи монополію постачальників у замовника", "monopoly"),
        ("хто найбільше переплатив за Mavic", "overpricing"),
        ("скільки тендерів на дрони", None),
    ],
)
def test_investigation_classification(query, kind):
    assert classify_investigation(query) == kind


# ------------------------------------------------- keyword fast path + LLM intent
import pytest  # noqa: E402

from prozorro.llm import client as llm_client  # noqa: E402
from prozorro.routing import router  # noqa: E402
from prozorro.routing.memory import Exchange  # noqa: E402
from tests.conftest import ScriptedLLM  # noqa: E402


@pytest.mark.parametrize("query,expected", [
    ("скільки тендерів у базі", "sql"),
    ("які вимоги ставлять до дронів", "vector"),
    ("в якому регіоні найбільше тендерів", None),        # no keyword: ambiguous
    ("який замовник провів найбільше тендерів", None),   # weak leading «який»: ambiguous
    ("знайди тендер про дрони", None),
])
def test_keyword_route(query, expected):
    assert router.keyword_route(query) == expected


def test_keyword_decision_makes_no_llm_call(monkeypatch):
    llm = ScriptedLLM([])
    monkeypatch.setattr(llm_client, "chat", llm)
    assert router.route_query("скільки тендерів у базі", "m") == "sql"
    assert llm.calls == []


@pytest.mark.parametrize("reply,expected", [("SQL", "sql"), (" vector ", "vector"), ("SQL.", "sql")])
def test_ambiguous_query_uses_the_llm_verdict(monkeypatch, reply, expected):
    monkeypatch.setattr(llm_client, "chat", ScriptedLLM([reply]))
    assert router.route_query("в якому регіоні найбільше тендерів", "m") == expected


@pytest.mark.parametrize("reply", ["", "I think maybe", "42"])
def test_unparseable_verdict_falls_back_to_keyword_default(monkeypatch, reply):
    monkeypatch.setattr(llm_client, "chat", ScriptedLLM([reply]))
    assert router.route_query("в якому регіоні найбільше тендерів", "m") == "vector"


def test_llm_failure_falls_back_to_keyword_default(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("api down")

    monkeypatch.setattr(llm_client, "chat", boom)
    assert router.route_query("в якому регіоні найбільше тендерів", "m") == "vector"
    # the weak leading word keeps its old default when the LLM is unavailable
    assert router.route_query("який постачальник отримав найбільше", "m") == "vector"


@pytest.fixture
def paths(monkeypatch):
    calls = []
    monkeypatch.setattr(router, "answer_sql_query", lambda db, m, q: calls.append(("sql", q)) or "SQL-ANSWER")
    monkeypatch.setattr(router, "answer_vector_query", lambda c, e, m, q, k: calls.append(("vector", q)) or "VEC-ANSWER")
    monkeypatch.setattr(router, "run_investigation", lambda kind, db, m, q: calls.append((kind, q)) or "INV-ANSWER")
    return calls


H = [Exchange("скільки тендерів зі статусом complete", "94 971")]


def test_followup_with_history_is_rewritten_then_routed(monkeypatch, paths):
    llm = ScriptedLLM(["Скільки тендерів зі статусом complete створено у 2026 році?"])
    monkeypatch.setattr(llm_client, "chat", llm)
    out = router.answer_query(None, None, "db", "m", "а скільки з них було у 2026 році?", 5, history=H)
    assert out == "SQL-ANSWER"
    assert paths == [("sql", "Скільки тендерів зі статусом complete створено у 2026 році?")]  # 'скільки тендерів' keyword


def test_followup_without_history_gets_the_fallback(monkeypatch, paths):
    monkeypatch.setattr(llm_client, "chat", ScriptedLLM([]))
    assert router.answer_query(None, None, "db", "m", "чому це?", 5) == router.FOLLOWUP_FALLBACK_TEXT
    assert router.answer_query(None, None, "db", "m", "чому це?", 5, history=[]) == router.FOLLOWUP_FALLBACK_TEXT
    assert paths == []


def test_self_contained_question_skips_the_rewrite_even_with_history(monkeypatch, paths):
    llm = ScriptedLLM([])  # any LLM call would raise
    monkeypatch.setattr(llm_client, "chat", llm)
    out = router.answer_query(None, None, "db", "m", "скільки всього тендерів в базі", 5, history=H)
    assert out == "SQL-ANSWER" and llm.calls == []
    assert paths == [("sql", "скільки всього тендерів в базі")]


def test_rewritten_question_can_hit_an_investigation_template(monkeypatch, paths):
    monkeypatch.setattr(llm_client, "chat", ScriptedLLM(["Чи є ознаки дроблення закупівель?"]))
    out = router.answer_query(None, None, "db", "m", "а там підозріле?", 5, history=H)
    assert out == "INV-ANSWER"


@pytest.mark.parametrize("query", [
    "яка загальна сума всіх контрактів у базі",   # "сум·а всіх" contains the marker "а всі"
    "яка загальна сума всіх контрактів",
])
def test_followup_markers_match_whole_words_only(query):
    assert not router.is_conversational_followup(query)


def test_followup_marker_still_matches_at_word_start():
    assert router.is_conversational_followup("а всі інші?")
    assert router.is_conversational_followup("Чому це так")
