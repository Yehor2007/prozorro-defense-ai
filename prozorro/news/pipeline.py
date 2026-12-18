"""Search by news: one LLM call to extract entities, then fixed SQL and a
deterministic report (see report.py for why no model writes the answer)."""

import logging
from pathlib import Path

from prozorro.answer import Answer
from prozorro.db import connect_ro
from prozorro.news.entities import extract_entities
from prozorro.news.report import NO_ENTITIES_TEXT, format_report
from prozorro.news.search import search

logger = logging.getLogger(__name__)


def answer_news(db_path: Path, llm_model: str | None, text: str) -> Answer:
    ents = extract_entities(text, llm_model)
    logger.info(
        "News entities: %d companies, %d buyers, %d products, period=%s, %d tender ids",
        len(ents.companies), len(ents.buyers), len(ents.products), ents.period, len(ents.tender_ids),
    )
    if ents.empty:
        return Answer(NO_ENTITIES_TEXT)
    con = connect_ro(db_path)
    try:
        results = search(con, ents)
    finally:
        con.close()
    return format_report(ents, results)
