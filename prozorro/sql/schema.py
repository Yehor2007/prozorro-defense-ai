from pathlib import Path

import duckdb


def get_schema_description(db_path: Path) -> str:
    """Pull live column names/types from DuckDB so the prompt never drifts
    out of sync with the actual schema."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        lines = []
        for table in ("tenders", "items"):
            cols = con.execute(f"DESCRIBE {table}").fetchdf()
            col_list = ", ".join(f"{r.column_name} ({r.column_type})" for r in cols.itertuples())
            lines.append(f"Таблиця `{table}`: {col_list}")
        return "\n".join(lines)
    finally:
        con.close()
