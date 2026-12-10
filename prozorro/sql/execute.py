from pathlib import Path

import duckdb
import pandas as pd
from sqlglot import exp


def execute_sql(db_path: Path, validated_stmt: exp.Expression) -> pd.DataFrame:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        return con.execute(validated_stmt.sql(dialect="duckdb")).fetchdf()
    finally:
        con.close()
