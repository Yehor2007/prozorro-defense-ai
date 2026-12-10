import duckdb
import pandas as pd
import pytest


@pytest.fixture
def tmp_db(tmp_path):
    """A small DuckDB with the two real table names the app expects."""
    path = tmp_path / "test.duckdb"
    tenders = pd.DataFrame(
        {
            "tender_id": ["t1", "t2", "t3"],
            "tender_number": ["UA-2026-08-01-000001-a", "UA-2026-08-02-000002-a", "UA-2026-08-03-000003-a"],
            "title": ["Дрони", "Генератори", "Бронежилети"],
            "buyer_name": ["Замовник А", "Замовник Б", "Замовник А"],
            "supplier_name": ["Постачальник 1", "Постачальник 2", "Постачальник 1"],
            "awarded_amount": [100.0, 200.0, 300.0],
            "date_modified": pd.to_datetime(
                ["2026-08-01", "2026-08-02", "2026-08-03"], utc=True
            ),
        }
    )
    items = pd.DataFrame(
        {"tender_id": ["t1", "t2"], "item_id": ["i1", "i2"], "description": ["a", "b"], "quantity": [1.0, 2.0]}
    )
    con = duckdb.connect(str(path))
    con.register("tenders_df", tenders)
    con.register("items_df", items)
    con.execute("CREATE TABLE tenders AS SELECT * FROM tenders_df")
    con.execute("CREATE TABLE items AS SELECT * FROM items_df")
    con.close()
    return path


class ScriptedLLM:
    """Stands in for prozorro.llm.client.chat: returns queued replies in order and
    records every call, so a test can assert on how many LLM calls a
    pipeline made and what it sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, messages, model=None):
        self.calls.append(messages)
        if not self.replies:
            raise AssertionError("LLM called more times than the test scripted")
        return self.replies.pop(0)


TENDERS_COLUMNS = """
    tender_id VARCHAR, tender_number VARCHAR, title VARCHAR, status VARCHAR,
    procurement_method VARCHAR, procurement_method_type VARCHAR,
    main_procurement_category VARCHAR, date_created TIMESTAMP, date_modified TIMESTAMP,
    notice_publication_date TIMESTAMP, cpv_main VARCHAR, cpv_description VARCHAR,
    n_items INTEGER, budget_amount DOUBLE, budget_currency VARCHAR, vat_included BOOLEAN,
    awarded_amount DOUBLE, awarded_currency VARCHAR, n_bids INTEGER, n_awards INTEGER,
    n_contracts INTEGER, supplier_name VARCHAR, supplier_edrpou VARCHAR, buyer_name VARCHAR,
    buyer_edrpou VARCHAR, buyer_kind VARCHAR, buyer_region VARCHAR, buyer_country VARCHAR,
    source_file VARCHAR, price_deviation_pct DOUBLE
"""
ITEMS_COLUMNS = """
    tender_id VARCHAR, item_id VARCHAR, description VARCHAR, cpv VARCHAR, cpv_description VARCHAR,
    quantity DOUBLE, unit_name VARCHAR, unit_code VARCHAR, unit_amount DOUBLE, unit_currency VARCHAR,
    line_total DOUBLE, delivery_region VARCHAR, delivery_end_date TIMESTAMP, source_file VARCHAR
"""


@pytest.fixture
def empty_real_schema_db(tmp_path):
    """Empty DuckDB with the production table/column names and types. Lets tests
    prove that SQL (reference queries, templates) is valid against the real schema
    without needing real data."""
    path = tmp_path / "real_schema.duckdb"
    con = duckdb.connect(str(path))
    con.execute(f"CREATE TABLE tenders ({TENDERS_COLUMNS})")
    con.execute(f"CREATE TABLE items ({ITEMS_COLUMNS})")
    con.close()
    return path
