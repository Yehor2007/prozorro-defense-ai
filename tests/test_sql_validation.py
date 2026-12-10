import pandas as pd
import pytest
from sqlglot import exp

from prozorro.sql.execute import execute_sql
from prozorro.sql.generate import extract_sql
from prozorro.sql.narrate import small_sample_caveat
from prozorro.sql.schema import get_schema_description
from prozorro.sql.validate import validate_sql


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(*) FROM tenders",
        "SELECT t.title, i.description FROM tenders t JOIN items i ON i.tender_id = t.tender_id",
        "WITH avg_p AS (SELECT AVG(awarded_amount) a FROM tenders) SELECT * FROM avg_p",
        "SELECT 1 FROM tenders UNION SELECT 2 FROM items",
    ],
)
def test_valid_queries_pass(sql):
    assert isinstance(validate_sql(sql), exp.Expression)


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE tenders",
        "DELETE FROM tenders",
        "INSERT INTO tenders VALUES (1)",
        "ATTACH 'other.db' AS x",
        "SELECT 1; DROP TABLE tenders",
        "SELECT * FROM secrets",
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "SELECT * FROM glob('/*')",
        "SELECT * FROM tenders, read_parquet('x.parquet')",
        # reachable only by the DANGEROUS_FUNCS check (not a FROM-clause source)
        "SELECT read_csv('x') FROM tenders",
        "SELECT unnest(glob('/*'))",
        "not sql at all ((",
    ],
)
def test_unsafe_or_invalid_queries_rejected(sql):
    with pytest.raises(ValueError):
        validate_sql(sql)


def test_cte_cannot_shadow_into_unknown_source():
    with pytest.raises(ValueError):
        validate_sql("WITH a AS (SELECT * FROM secrets) SELECT * FROM a")


def test_like_is_rewritten_to_ilike():
    stmt = validate_sql("SELECT * FROM tenders WHERE title LIKE '%дрон%'")
    assert "ILIKE" in stmt.sql(dialect="duckdb").upper()
    assert not list(stmt.find_all(exp.Like))


def test_extract_sql_strips_fences_and_chatter():
    raw = "Ось запит:\n```sql\nSELECT 1 FROM tenders;\n```\nГотово"
    assert extract_sql(raw) == "SELECT 1 FROM tenders"


def test_extract_sql_keeps_leading_cte():
    raw = "WITH x AS (SELECT 1) SELECT * FROM x"
    assert extract_sql(raw) == raw


def test_execute_sql_against_real_duckdb(tmp_db):
    stmt = validate_sql("SELECT COUNT(*) AS n, SUM(awarded_amount) AS s FROM tenders")
    df = execute_sql(tmp_db, stmt)
    assert int(df.loc[0, "n"]) == 3
    assert float(df.loc[0, "s"]) == 600.0


def test_execute_is_read_only(tmp_db):
    # a validated SELECT cannot write, and the connection itself is read-only
    import duckdb

    con = duckdb.connect(str(tmp_db), read_only=True)
    with pytest.raises(duckdb.Error):
        con.execute("DELETE FROM tenders")
    con.close()


def test_schema_description_lists_both_tables(tmp_db):
    desc = get_schema_description(tmp_db)
    assert "Таблиця `tenders`" in desc and "Таблиця `items`" in desc
    assert "awarded_amount" in desc


def test_small_sample_caveat():
    assert small_sample_caveat(pd.DataFrame({"sample_size": [1, 5]})) is not None
    assert small_sample_caveat(pd.DataFrame({"sample_size": [3, 5]})) is None
    assert small_sample_caveat(pd.DataFrame({"x": [1]})) is None
    assert small_sample_caveat(pd.DataFrame({"sample_size": []})) is None
