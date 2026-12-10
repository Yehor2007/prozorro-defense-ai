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
