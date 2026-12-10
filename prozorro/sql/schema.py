from pathlib import Path

from prozorro.db import connect_ro


def get_schema_description(db_path: Path) -> str:
    """Pull live column names/types from DuckDB so the prompt never drifts
    out of sync with the actual schema."""
    con = connect_ro(db_path)
    try:
        lines = []
        for table in ("tenders", "items"):
            cols = con.execute(f"DESCRIBE {table}").fetchdf()
            col_list = ", ".join(f"{r.column_name} ({r.column_type})" for r in cols.itertuples())
            lines.append(f"Таблиця `{table}`: {col_list}")
        return "\n".join(lines)
    finally:
        con.close()
