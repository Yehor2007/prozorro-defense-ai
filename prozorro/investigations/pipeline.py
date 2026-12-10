"""Run an investigation template and narrate its result, citing real tenders."""

from pathlib import Path

import pandas as pd

from prozorro.config import MIN_FAIR_SAMPLE_SIZE
from prozorro.formatting.links import linkify_known_tenders, strip_fabricated_links, tender_url
from prozorro.investigations.prompts import (
    EMPTY_RESULT_TEXT,
    MISSING_PARAM_TEXT,
    build_narration_system_prompt,
)
from prozorro.investigations.templates import run_monopoly, run_overpricing, run_splitting
from prozorro.llm import client as llm_client


def collect_known_tender_numbers(df: pd.DataFrame) -> set[str]:
    """Templates 1/2 aggregate multiple tenders per row into a
    comma-joined `tender_numbers` string (string_agg); template 3 has one
    `tender_number` per row. Handle both shapes."""
    known: set[str] = set()
    if "tender_numbers" in df.columns:
        for val in df["tender_numbers"].dropna():
            known.update(t.strip() for t in str(val).split(",") if t.strip())
    if "tender_number" in df.columns:
        known.update(str(v).strip() for v in df["tender_number"].dropna())
    return known


def narrate_investigation(llm_model: str, kind: str, query: str, df: pd.DataFrame) -> str:
    if df.empty:
        return EMPTY_RESULT_TEXT[kind]

    table_text = df.to_string(index=False)
    system_prompt = build_narration_system_prompt(kind)
    prompt = f"Питання: {query}\n\nРезультат SQL-запиту:\n{table_text}\n\nВідповідь:"
    raw = llm_client.chat(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        model=llm_model,
    )
    answer = strip_fabricated_links(raw)
    known_ids = collect_known_tender_numbers(df)
    cited_ids = {tid for tid in known_ids if tid in answer}
    answer = linkify_known_tenders(answer, known_ids)

    # Deterministic backstop: an auditor asked for this feature specifically
    # because aggregate stats without tender links aren't proof — observed
    # live that the LLM sometimes omits citing them even when told to
    # (rule compliance, not a data problem: the SQL always has them). Rather
    # than let the actual evidence depend on whether the model felt like
    # mentioning it, guarantee it's always appended when the narration
    # didn't already cite at least one of the real tender numbers.
    if known_ids and not cited_ids:
        proof_links = ", ".join(
            f"[{tid}]({tender_url(tid)})"
            for tid in sorted(known_ids)
        )
        answer = f"{answer}\n\n📎 Тендери: {proof_links}"

    if "sample_size" in df.columns:
        try:
            min_n = pd.to_numeric(df["sample_size"], errors="coerce").min()
        except Exception:
            min_n = None
        if min_n is not None and pd.notna(min_n) and min_n < MIN_FAIR_SAMPLE_SIZE:
            answer = (
                f"ℹ️ Розмір вибірки замалий (N={int(min_n)}) — висновок "
                f"про аномалію може бути ненадійним.\n\n{answer}"
            )

    return answer


def run_investigation(kind: str, db_path: Path, llm_model: str, query: str) -> str:
    if kind == "splitting":
        df = run_splitting(db_path, llm_model, query)
    elif kind == "monopoly":
        df = run_monopoly(db_path, llm_model, query)
        if df is None:
            return MISSING_PARAM_TEXT["monopoly"]
    elif kind == "overpricing":
        df = run_overpricing(db_path, llm_model, query)
        if df is None:
            return MISSING_PARAM_TEXT["overpricing"]
    else:
        raise ValueError(f"Unknown investigation kind: {kind!r}")

    return narrate_investigation(llm_model, kind, query, df)
