"""Turn a SQL result table into a short, grounded Ukrainian answer."""

import pandas as pd

from prozorro.config import MIN_FAIR_SAMPLE_SIZE
from prozorro.formatting.links import strip_fabricated_links
from prozorro.llm import client as llm_client
from prozorro.sql.prompts import NARRATION_SYSTEM_PROMPT, NO_ENTITY_WARNING


def small_sample_caveat(df: pd.DataFrame) -> str | None:
    """Deterministic backstop for the apples-to-apples fix: generate_sql
    is taught to add a `sample_size` column when computing a comparison
    average, and the narrator prompt is taught to caveat a small one —
    but prompt compliance isn't guaranteed. If the column is there and
    the sample really is small, say so regardless of what the LLM does
    with it, rather than trusting it noticed."""
    if "sample_size" not in df.columns or df.empty:
        return None
    try:
        min_n = pd.to_numeric(df["sample_size"], errors="coerce").min()
    except Exception:
        return None
    if pd.isna(min_n) or min_n >= MIN_FAIR_SAMPLE_SIZE:
        return None
    return (
        f"ℹ️ Розмір вибірки для порівняння замалий (N={int(min_n)}) — "
        "висновок про цінову аномалію на основі такого середнього може "
        "бути ненадійним.\n\n"
    )


def narrate_sql_result(llm_model: str, query: str, df: pd.DataFrame) -> str:
    max_rows = 30
    truncated = len(df) > max_rows
    table_text = df.head(max_rows).to_string(index=False)

    # Targeted, per-query reinforcement rather than relying on the general
    # system prompt alone: observed live that when a table has no
    # supplier/buyer column at all, the model can still invent a
    # plausible-sounding company name to "complete" the anomaly sentence.
    # Stating the concrete condition close to the actual data is more
    # reliable than a general rule stated once, far away, in the system
    # prompt — same reasoning as putting the CTE examples' reminders
    # right next to the example itself rather than only at the top.
    no_entity_warning = ""
    if "supplier_name" not in df.columns and "buyer_name" not in df.columns:
        no_entity_warning = NO_ENTITY_WARNING
    prompt = (
        f"Питання: {query}\n\n"
        f"Результат SQL-запиту{' (показано перші ' + str(max_rows) + ' рядків)' if truncated else ''}:\n"
        f"{table_text}{no_entity_warning}\n\nВідповідь:"
    )
    raw = llm_client.chat(
        messages=[
            {"role": "system", "content": NARRATION_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        model=llm_model,
    )
    answer = strip_fabricated_links(raw)
    caveat = small_sample_caveat(df)
    return (caveat + answer) if caveat else answer
