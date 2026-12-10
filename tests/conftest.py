import duckdb
import pandas as pd
import pytest

from prozorro.etl import store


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


@pytest.fixture
def empty_real_schema_db(tmp_path):
    """Empty DuckDB with the production table/column names and types. Lets tests
    prove that SQL (reference queries, templates) is valid against the real schema
    without needing real data."""
    path = tmp_path / "real_schema.duckdb"
    con = duckdb.connect(str(path))
    store.ensure_schema(con)  # the single source of truth for the schema
    con.close()
    return path
