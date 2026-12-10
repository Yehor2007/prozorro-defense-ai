from datetime import datetime

import duckdb
import pytest

from bot.dbqueries import fetch_stats, fetch_tender
from bot.formatting import format_stats, format_tender_analysis
from prozorro.db import DatabaseBusyError


def tender(**over):
    base = {
        "tender_number": "UA-2026-08-14-009530-a", "title": "Дрон", "status": "complete",
        "buyer_name": "Військова частина", "buyer_region": "Київська область",
        "supplier_name": "ТОВ Рога", "cpv_main": "34711000-1", "cpv_description": "Безпілотні",
        "budget_amount": 1000.0, "budget_currency": "UAH", "awarded_amount": 900.0,
        "awarded_currency": "UAH",
    }
    return {**base, **over}


# ------------------------------------------------------------- formatting
def test_format_stats_exact_text():
    text = format_stats({
        "n_tenders": 113777, "n_items": 438986, "n_awarded": 100227,
        "min_date": datetime(2023, 12, 1), "max_date": datetime(2026, 12, 9),
    })
    assert text == (
        "📊 Статистика бази:\n"
        "— В базі: 113777 тендерів, 438986 позицій закупівель\n"
        "— З відомою сумою контракту: 100227\n"
        "— Період: 2023-12-01 — 2026-12-09"
    )


def test_format_stats_without_dates():
    assert format_stats({"n_tenders": 0, "n_items": 0, "n_awarded": 0,
                         "min_date": None, "max_date": None}).endswith("Період: н/д")


def test_analysis_lists_the_basics_with_spaced_thousands():
    text = format_tender_analysis(tender(budget_amount=1234567.5), None)
    assert "🔍 UA-2026-08-14-009530-a" in text
    assert "Замовник: Військова частина (Київська область)" in text
    assert "Орієнтовний бюджет: 1 234 567.50 UAH" in text
    assert "Сума контракту: 900.00 UAH" in text


def test_analysis_flags_price_well_above_category_average():
    text = format_tender_analysis(tender(awarded_amount=1300.0), 1000.0)
    assert "Середня сума в категорії: 1 000.00" in text
    assert "⚠️ Можлива аномалія / Ризик переплати: сума в 1.3 раза вища" in text


def test_analysis_does_not_flag_a_cheap_tender():
    assert "аномалія" not in format_tender_analysis(tender(awarded_amount=800.0), 1000.0)


def test_analysis_never_names_a_masked_supplier():
    text = format_tender_analysis(tender(supplier_name="Оборонний постачальник"), None)
    assert "дані замасковані Prozorro" in text
    assert "Оборонний постачальник" not in text


def test_analysis_unknown_award():
    text = format_tender_analysis(tender(awarded_amount=None, supplier_name=None), 1000.0)
    assert "Сума контракту: невідома" in text and "Постачальник: н/д" in text


# ---------------------------------------------------------------- queries
@pytest.fixture
def populated(empty_real_schema_db):
    con = duckdb.connect(str(empty_real_schema_db))
    con.execute(
        "INSERT INTO tenders (tender_id, tender_number, title, cpv_main, awarded_amount, date_created) VALUES "
        "('a','UA-A','x','34',100.0,'2026-01-01'),('b','UA-B','y','34',300.0,'2026-03-01'),"
        "('c','UA-C','z','35',NULL,'2026-02-01')"
    )
    con.execute("INSERT INTO items (tender_id, item_id) VALUES ('a','1'),('a','2')")
    con.close()
    return empty_real_schema_db


def test_fetch_stats(populated):
    s = fetch_stats(populated)
    assert (s["n_tenders"], s["n_items"], s["n_awarded"]) == (3, 2, 2)
    assert s["min_date"] < s["max_date"]


def test_fetch_tender_returns_row_and_category_average_excluding_itself(populated):
    row, avg = fetch_tender(populated, "UA-A")
    assert row["tender_number"] == "UA-A" and row["awarded_amount"] == 100.0
    assert avg == 300.0


def test_fetch_tender_unknown(populated):
    assert fetch_tender(populated, "UA-NOPE") is None


def test_stats_while_merge_holds_the_file_is_a_busy_error_not_a_crash(populated, monkeypatch):
    import prozorro.db as db

    monkeypatch.setattr(db, "DEFAULT_DELAYS", (0.0,))
    writer = duckdb.connect(str(populated))
    try:
        with pytest.raises(DatabaseBusyError):
            db.connect_ro(populated, delays=(0.0,))
    finally:
        writer.close()
