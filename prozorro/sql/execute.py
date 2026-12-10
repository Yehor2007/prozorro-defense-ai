from pathlib import Path

import pandas as pd
from sqlglot import exp

from prozorro.db import connect_ro


def execute_sql(db_path: Path, validated_stmt: exp.Expression) -> pd.DataFrame:
    con = connect_ro(db_path)
    try:
        return con.execute(validated_stmt.sql(dialect="duckdb")).fetchdf()
    finally:
        con.close()
