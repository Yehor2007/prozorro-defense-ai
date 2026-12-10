"""Investigation templates against a DB shaped like production (real column set)."""

import duckdb
import pytest

from prozorro.investigations import templates
from prozorro.llm import client as llm_client
from tests.conftest import ScriptedLLM

BUYER = "Департамент А"


@pytest.fixture
def db(empty_real_schema_db):
    con = duckdb.connect(str(empty_real_schema_db))
    rows = []

    def add(i, supplier, edrpou, amount, buyer=BUYER):
        rows.append((f"t{i}", f"UA-2026-08-{10 + i:02d}-00000{i}-a", buyer, supplier, edrpou, amount))

    # ONE company, three spellings, same EDRPOU: 4 wins just under the 100k threshold
    add(1, 'ТОВ "Рога"', "11111111", 95000.0)
    add(2, 'Товариство з обмеженою відповідальністю "Рога"', "11111111", 95100.0)
    add(3, 'ТОВ "РОГА"', "11111111", 95200.0)
    add(4, 'ТОВ "Рога"', "11111111", 95300.0)
    # a DIFFERENT company that happens to share a name with nobody
    add(5, 'ТОВ "Копита"', "22222222", 96000.0)
    # masked defence supplier, same buyer: must never appear as a supplier
    add(6, "Оборонний постачальник", "99999999", 97000.0)
    add(7, "Оборонний постачальник", "99999999", 97100.0)
    add(8, "Оборонний постачальник", "99999999", 97200.0)
    con.executemany(
        "INSERT INTO tenders (tender_id, tender_number, buyer_name, supplier_name, supplier_edrpou, awarded_amount) "
        "VALUES (?,?,?,?,?,?)", rows,
    )
    con.close()
    return empty_real_schema_db


@pytest.fixture
def llm(monkeypatch):
    fake = ScriptedLLM([BUYER])
    monkeypatch.setattr(llm_client, "chat", fake)
    return fake


def test_monopoly_counts_one_company_once_across_spellings(db, llm):
    df = templates.run_monopoly(db, "m", f"монополія для {BUYER}")
    roga = df[df["supplier_edrpou"] == "11111111"]
    assert len(roga) == 1, "three spellings of one EDRPOU must be a single row"
    assert int(roga.iloc[0]["n_wins"]) == 4
    assert df.iloc[0]["supplier_edrpou"] == "11111111"  # and it ranks first


def test_monopoly_never_returns_the_masked_bucket(db, llm):
    df = templates.run_monopoly(db, "m", f"монополія для {BUYER}")
    assert "99999999" not in set(df["supplier_edrpou"])
    assert not df["supplier_name"].str.contains("Оборонний", case=False).any()


def test_splitting_groups_by_edrpou_and_keeps_the_threshold_rule(db, monkeypatch):
    monkeypatch.setattr(llm_client, "chat", ScriptedLLM(["NONE"]))
    df = templates.run_splitting(db, "m", "чи є дроблення")
    assert list(df["supplier_edrpou"]) == ["11111111"]  # 4 contracts; the 1-contract firm is below HAVING >= 3
    assert int(df.iloc[0]["n_contracts"]) == 4
    assert {"supplier_name", "tender_numbers", "total_amount"} <= set(df.columns)
