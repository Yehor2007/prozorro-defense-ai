"""The read-only gate every generated query must pass before it touches DuckDB."""

import sqlglot
from sqlglot import exp

from prozorro.config import ALLOWED_TABLES

# Functions DuckDB could use to read arbitrary files or attach other
# databases. The exp.Select/exp.Union type check below already rejects
# ATTACH/COPY/PRAGMA/INSERT/etc. (they parse to different expression types),
# but table-valued functions can appear *inside* a FROM clause of an
# otherwise-valid SELECT, so they need an explicit second check.
DANGEROUS_FUNCS = {
    "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto",
    "glob", "sqlite_scan", "postgres_scan", "attach", "system", "install", "load",
}


def validate_sql(sql: str) -> exp.Expression:
    """Parse and gate the generated SQL: exactly one statement, must be a
    SELECT/UNION, and it may only touch the whitelisted tables via
    whitelisted (non-file-reading) constructs. Raises ValueError on any
    violation — callers must not execute unvalidated SQL."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except Exception as e:
        raise ValueError(f"Не вдалося розпарсити SQL: {e}") from e

    if len(statements) != 1:
        raise ValueError(f"Очікувався рівно один SQL-запит, отримано {len(statements)}")

    stmt = statements[0]
    if not isinstance(stmt, (exp.Select, exp.Union)):
        raise ValueError(f"Дозволені лише SELECT-запити, отримано {type(stmt).__name__}")

    # WITH-clause CTEs are local names the query defines for itself (e.g.
    # `WITH avg_price AS (...)`), not real tables — a bare table-name
    # whitelist would reject any legitimate `FROM avg_price` reference to
    # one. Collect them so the check below doesn't misfire on the CTE
    # comparison pattern this project's SQL generator now produces.
    cte_names = {cte.alias.lower() for cte in stmt.find_all(exp.CTE) if cte.alias}
    allowed_sources = ALLOWED_TABLES | cte_names

    for tbl in stmt.find_all(exp.Table):
        # A plain named table (`FROM tenders`) has tbl.name set. Anything
        # else here — notably a table-valued function like
        # `FROM read_csv_auto('/etc/passwd')`, which DuckDB parses as a
        # Table wrapping an Anonymous func with an empty .name — is an
        # unresolvable source and must be rejected outright, not skipped.
        if not tbl.name or tbl.name.lower() not in allowed_sources:
            raise ValueError(f"Запит звертається до недозволеного джерела даних '{tbl.name or tbl.sql()}'")

    for func in stmt.find_all(exp.Func):
        func_name = (func.name if isinstance(func, exp.Anonymous) else func.sql_name()) or ""
        func_name = func_name.lower()
        if func_name in DANGEROUS_FUNCS:
            raise ValueError(f"Запит використовує недозволену функцію '{func_name}'")

    # DuckDB's LIKE is case-sensitive, but the LLM has no reliable way to
    # reproduce a text column's exact capitalization (real data here is
    # "Медичні матеріали"; the model routinely generates lowercase
    # "медичні матеріали" or similar) — a case mismatch silently returns
    # zero rows and looks exactly like "no data exists" rather than a bug.
    # Force every LIKE to ILIKE post-validation rather than depending on
    # prompt compliance to get casing right.
    for like in list(stmt.find_all(exp.Like)):
        like.replace(exp.ILike(this=like.this.copy(), expression=like.expression.copy()))

    return stmt
