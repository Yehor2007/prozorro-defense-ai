"""The qualitative path: embed the question, retrieve similar tenders, answer
strictly from what was retrieved."""

import logging

from prozorro.config import RELEVANCE_THRESHOLD
from prozorro.formatting.links import linkify_known_tenders, strip_fabricated_links, tender_url
from prozorro.formatting.markdown import escape_markdown_v1
from prozorro.llm import client as llm_client
from prozorro.vector.embedder import Embedder
from prozorro.vector.guards import flag_ungrounded_measurements
from prozorro.vector.prompts import SYSTEM_PROMPT
from prozorro.vector.retrieve import build_context, retrieve

logger = logging.getLogger(__name__)


def answer_vector_query(collection, embedder: Embedder, llm_model: str, query: str, top_k: int) -> str:
    hits = retrieve(collection, embedder, query, top_k)
    context_text, relevant = build_context(hits)

    if not relevant:
        # Don't even call the LLM with irrelevant context — that's how you
        # get confident-sounding answers built on medical tenders when the
        # user asked about drones. Be explicit about the miss instead.
        closest = hits[0]["distance"] if hits else None
        logger.warning(
            "No results under relevance threshold %.2f (closest: %s) — refusing to answer from context",
            RELEVANCE_THRESHOLD, f"{closest:.4f}" if closest is not None else "n/a",
        )
        return (
            "У завантажених даних не знайшлося тендерів, достатньо релевантних "
            "цьому запиту. Можливо, потрібної категорії немає у вашому наразі "
            "завантаженому наборі даних, або варто розширити пошук (Крок 1 — "
            "перевірте фільтри CPV/ключових слів чи діапазон дат екстракції)."
        )

    prompt = f"Контекст:\n{context_text}\n\nПитання: {query}\n\nВідповідь:"

    raw = llm_client.chat(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        model=llm_model,
    )
    answer = strip_fabricated_links(raw)
    answer = flag_ungrounded_measurements(answer, context_text)

    known_ids = {h["metadata"].get("tender_number") for h in relevant if h["metadata"].get("tender_number")}
    answer = linkify_known_tenders(answer, known_ids)

    def _source_line(h: dict) -> str:
        tid = h["metadata"].get("tender_number")
        label = f"[{tid}]({tender_url(tid)})" if tid else "?"
        title = escape_markdown_v1(str(h["metadata"].get("title", "?")))
        return f"  - {label} (dist={h['distance']:.4f}): {title}"

    sources = "\n".join(_source_line(h) for h in relevant)
    return f"{answer}\n\nДжерела:\n{sources}"
