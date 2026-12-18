"""Tests for the eval harness itself: the case file, the checkers, the reference SQL.

The eval needs a real LLM and is run by hand (`make eval`); what CI can and must
guarantee is that the *instrument* is sound.
"""

import duckdb
import pytest

from tests.eval import checks as C
from tests.eval.run import expected_routes, load_cases

CASES = load_cases()
CHECK_TYPES = {
    "number_near", "entity", "contains_any", "not_contains",
    "has_sources", "has_digit", "exact_fallback", "sql_positive",
}
ROUTES = {
    "sql", "vector", "followup", "news",
    "investigation:splitting", "investigation:monopoly", "investigation:overpricing",
}


# ------------------------------------------------------------- case file
def test_case_ids_are_unique_and_slugs():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids))
    assert all(i == i.lower() and " " not in i for i in ids)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_case_is_well_formed(case):
    assert case["query"].strip()
    assert set(expected_routes(case)) <= ROUTES
    assert case.get("requires") in (None, "memory", "timeline", "bids")
    for chk in case.get("checks", []):
        assert chk["type"] in CHECK_TYPES
        if chk["type"] in ("number_near", "entity", "sql_positive"):
            assert chk["sql"].lstrip().upper().startswith("SELECT")
    for name in case.get("fill", {}):
        assert "{" + name + "}" in case["query"]
    for h in case.get("history", []):
        assert h["q"] and h["a"]


def test_every_route_family_is_covered():
    seen = {r.split(":")[0] for c in CASES for r in expected_routes(c)}
    assert {"sql", "vector", "followup", "investigation", "news"} <= seen


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_reference_sql_is_valid_against_the_real_schema(case, empty_real_schema_db):
    """A typo in a reference query would silently turn a real answer into a 'fail'."""
    sqls = list(case.get("fill", {}).values()) + [c["sql"] for c in case.get("checks", []) if "sql" in c]
    con = duckdb.connect(str(empty_real_schema_db), read_only=True)
    try:
        for sql in sqls:
            con.execute(sql).fetchall()  # must parse, bind and run (empty tables -> no rows / NULL)
    finally:
        con.close()


# --------------------------------------------------------------- checkers
@pytest.mark.parametrize("text,expected", [
    ("У базі 113 777 тендерів", [113777.0]),
    ("У базі 113 777 тендерів", [113777.0]),
    ("загалом 1 104 198 000 грн", [1104198000.0]),
    ("середня 46,7 млн", [46.7]),
    ("близько 46.7 млн", [46.7]),
    ("у 2026 році 8837", [2026.0, 8837.0]),
])
def test_extract_numbers(text, expected):
    assert C.extract_numbers(text) == expected


def test_extract_numbers_ambiguous_comma_gives_both_readings():
    assert set(C.extract_numbers("113,777")) == {113777.0, 113.777}


def test_number_near_exact_and_tolerance():
    assert C.check_number_near("Всього 113 777 тендерів", 113777, tol_pct=0).ok
    assert C.check_number_near("Всього 113 000 тендерів", 113777, tol_pct=1).ok
    assert not C.check_number_near("Всього 100 000 тендерів", 113777, tol_pct=1).ok


def test_number_near_scales_for_abbreviated_amounts():
    answer = "Загальна сума — 46.7 млн грн"
    assert not C.check_number_near(answer, 46_700_000, scales=(1,)).ok
    assert C.check_number_near(answer, 46_700_000, scales=(1, 1_000_000)).ok


def test_number_near_missing_reference_fails_loudly():
    r = C.check_number_near("5", None)
    assert not r.ok and "no value" in r.detail


def test_entity_matching_ignores_quotes_case_and_spacing():
    answer = "Лідер — ТОВ  «СТМ-Фарм» (3 188 перемог)"
    assert C.check_entity_in_answer(answer, ['ТОВ "СТМ-Фарм"']).ok
    assert not C.check_entity_in_answer(answer, ['ТОВ "Інша компанія"']).ok


def test_entity_matching_accepts_a_truncated_long_name():
    full = "ДЕРЖАВНЕ ПІДПРИЄМСТВО МІНІСТЕРСТВА ОБОРОНИ УКРАЇНИ АГЕНЦІЯ ОБОРОННИХ ЗАКУПІВЕЛЬ"
    assert C.check_entity_in_answer("Агенція: ДЕРЖАВНЕ ПІДПРИЄМСТВО МІНІСТЕРСТВА ОБОРОНИ УКРАЇНИ ...", [full]).ok


def test_entity_matching_any_candidate_and_none_values():
    assert C.check_entity_in_answer("тендер UA-2026-01-01-000001-a", [None, "UA-2026-01-01-000001-a", "title"]).ok


def test_generic_checks_catch_the_failure_modes_they_exist_for():
    assert not C.check_non_empty("  ").ok
    assert not C.check_no_sql_leak("Ось запит: SELECT COUNT(*) FROM tenders").ok
    assert C.check_no_sql_leak("Результат: 5 тендерів").ok
    assert not C.check_links_valid("[x](https://evil.example/a)").ok
    assert not C.check_links_valid("[x](https://prozorro.gov.ua/tender/not-a-tender)").ok
    assert C.check_links_valid("[UA-2026-08-14-009530-a](https://prozorro.gov.ua/tender/UA-2026-08-14-009530-a)").ok
    assert not C.check_no_prompt_leak("Ти генератор SQL для DuckDB").ok


def test_has_sources_needs_the_block_and_a_link():
    link = "[UA-2026-08-14-009530-a](https://prozorro.gov.ua/tender/UA-2026-08-14-009530-a)"
    assert C.check_has_sources(f"Відповідь\n\nДжерела:\n  - {link}").ok
    assert not C.check_has_sources("Відповідь без джерел").ok
    assert not C.check_has_sources(f"Відповідь {link}").ok


def test_contains_and_not_contains_normalise():
    assert C.check_contains_any("Монополії НЕ виявлено", ["не виявлено"]).ok
    assert not C.check_not_contains("Оборонний постачальник — 5", ["оборонний постачальник — "]).ok
