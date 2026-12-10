"""The text-to-SQL path end to end: generate -> validate -> execute -> narrate,
with the model's own failure fed back to it for up to MAX_SQL_ATTEMPTS tries."""

import logging
from pathlib import Path

from prozorro.answer import Answer
from prozorro.config import MAX_SQL_ATTEMPTS
from prozorro.db import DatabaseBusyError
from prozorro.sql.execute import execute_sql
from prozorro.sql.generate import generate_sql
from prozorro.sql.narrate import narrate_sql_result
from prozorro.sql.prompts import RETRY_FEEDBACK_TEMPLATE
from prozorro.sql.schema import get_schema_description
from prozorro.sql.validate import validate_sql

logger = logging.getLogger(__name__)


def answer_sql_query(db_path: Path, llm_model: str, query: str) -> str:
    schema_desc = get_schema_description(db_path)

    messages = None
    sql = ""
    last_error = None

    for attempt in range(1, MAX_SQL_ATTEMPTS + 1):
        if last_error is not None:
            # Feed the model its own failed SQL plus the actual error back
            # as the next conversational turn, so it can self-correct
            # instead of repeating the same mistake — rather than just
            # giving up on the first failure.
            messages = messages + [{
                "role": "user",
                "content": RETRY_FEEDBACK_TEMPLATE.format(error=last_error),
            }]
        sql, messages = generate_sql(llm_model, query, schema_desc, messages=messages)

        try:
            validated_stmt = validate_sql(sql)
        except ValueError as e:
            logger.debug("Attempt %d/%d rejected by validation gate (%s):\n%s", attempt, MAX_SQL_ATTEMPTS, e, sql)
            logger.warning("Attempt %d: generated SQL rejected by validation gate: %s", attempt, e)
            last_error = str(e)
            continue

        validated_sql = validated_stmt.sql(dialect="duckdb")
        logger.debug("Attempt %d/%d executing:\n%s", attempt, MAX_SQL_ATTEMPTS, validated_sql)

        try:
            df = execute_sql(db_path, validated_stmt)
        except DatabaseBusyError:
            raise  # not the model's fault: don't burn LLM retries on a locked file
        except Exception as e:
            logger.debug(
                "Attempt %d/%d execution failed (%s: %s):\n%s",
                attempt, MAX_SQL_ATTEMPTS, type(e).__name__, e, validated_sql,
            )
            logger.warning("Attempt %d: SQL execution failed: %s", attempt, e)
            last_error = f"{type(e).__name__}: {e}"
            continue

        if df.empty:
            return "Запит не повернув жодного результату — можливо, таких даних немає у завантаженому наборі."

        return Answer(narrate_sql_result(llm_model, query, df), table=df)

    # The raw SQL/error detail is developer-debugging output only (see the
    # debug lines above) — it never belongs in a message an end user sees.
    logger.warning("Gave up on SQL generation for %r after %d attempts", query, MAX_SQL_ATTEMPTS)
    return (
        f"Не вдалося сформувати робочий SQL-запит для цього питання навіть "
        f"після {MAX_SQL_ATTEMPTS} спроб. Спробуйте переформулювати його простіше."
    )
