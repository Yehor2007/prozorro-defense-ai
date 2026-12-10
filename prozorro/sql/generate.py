"""Text-to-SQL generation: turn a question into one candidate SELECT."""

import re

from prozorro.llm import client as llm_client
from prozorro.sql.prompts import build_generation_system_prompt


def extract_sql(text: str) -> str:
    """Pull the SQL statement out of raw LLM output, stripping markdown code
    fences and any leading chatter the model adds despite instructions not to."""
    text = text.strip()
    fence_match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    upper = text.upper()
    # A CTE query starts with WITH, not SELECT — truncating at the first
    # SELECT (as this used to do unconditionally) chops off a leading
    # `WITH x AS (...)` clause entirely, turning valid CTE SQL into a
    # syntax error. Cut at whichever legitimate start keyword appears first.
    starts = [i for i in (upper.find("WITH "), upper.find("SELECT")) if i != -1]
    if starts:
        start = min(starts)
        if start > 0:
            text = text[start:]
    return text.strip().rstrip(";").strip()


def generate_sql(llm_model: str, query: str, schema_desc: str, messages: list[dict] | None = None) -> tuple[str, list[dict]]:
    """Generate SQL for `query`. On the first call (messages=None), builds a
    fresh system+user prompt. On a retry, pass back the conversation list
    returned by the previous call with a trailing user turn describing what
    went wrong (see answer_sql_query) — the model then sees its own failed
    SQL and the actual error, and can self-correct instead of repeating the
    same mistake blind. Returns (extracted_sql, updated_messages) so the
    caller can keep chaining retries."""
    if messages is not None:
        raw = llm_client.chat(messages=messages, model=llm_model)
        messages = messages + [{"role": "assistant", "content": raw}]
        return extract_sql(raw), messages

    messages = [
        {"role": "system", "content": build_generation_system_prompt(schema_desc)},
        {"role": "user", "content": query},
    ]
    raw = llm_client.chat(messages=messages, model=llm_model)
    messages = messages + [{"role": "assistant", "content": raw}]
    return extract_sql(raw), messages
