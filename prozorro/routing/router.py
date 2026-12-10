"""Decide which path answers a question: follow-up fallback, an investigation
template, SQL, or vector search — then dispatch to it."""

import logging
from pathlib import Path

from prozorro.investigations.classify import classify_investigation
from prozorro.investigations.pipeline import run_investigation
from prozorro.sql.pipeline import answer_sql_query
from prozorro.vector.embedder import Embedder
from prozorro.vector.pipeline import answer_vector_query

logger = logging.getLogger(__name__)

# Deliberately narrow to aggregation/ranking/comparison signals rather than
# generic words like "скільки" alone, which shows up in both "скільки коштує
# X" (a lookup, answerable from a single retrieved chunk) and "скільки
# тендерів У 2024" (a count, needs SQL). This is a heuristic, not a
# classifier — tune the list as real queries surface false routes.
QUANT_KEYWORDS = [
    "скільки тендерів", "скільки закупівель", "скільки контрактів",
    # "скільки всього"/"скільки загалом" catch phrasing like "скільки всього
    # тендерів в базі" — a real production misroute: "скільки тендерів" is
    # not a substring here because "всього" sits between the two words, so
    # this fell through to vector search, which then reported its top_k
    # retrieval count (5) as if it were the database total. See CONTEXT.md.
    "скільки всього", "скільки загалом",
    "кількість", "сумарн", "загальна сума", "загальний бюджет",
    "середн", "медіан", "максимальн", "мінімальн",
    "найдорожч", "найдешевш", "найчастіше", "топ ", "топ-", "рейтинг",
    "порівня", "відсот", "розподіл", "згрупу", "статистик",
    "хто", "постачальник", "конкуренція",
    "count(", "sum(", "avg(", "average", "median", "total", "how many",
]


# These signal a request for descriptive/qualitative content (specs,
# requirements, free-text description) and should win over a QUANT_KEYWORDS
# match — e.g. "які ... найчастіше ставлять вимоги" contains "найчастіше"
# (a quant signal) but is asking for text content, not a number.
QUALITATIVE_OVERRIDE_KEYWORDS = ["характеристики", "вимоги", "опис", "технічні"]

# "який"/"які" are checked separately and ONLY as the query's leading word.
# Mid-sentence they're just as likely to be a relative pronoun inside an
# otherwise-quantitative question — e.g. "...замовника, який витратив
# найбільшу суму" is asking for MAX(), not a qualitative description.
# Treating them as an anywhere-substring override (like the words above)
# would silently misroute that kind of query back to vector search.
QUALITATIVE_LEADING_WORDS = ("який ", "які ")


def classify_query(query: str) -> str:
    """Return 'sql' for quantitative/aggregate questions, 'vector' otherwise."""
    q = query.strip().lower()
    if q.startswith(QUALITATIVE_LEADING_WORDS):
        return "vector"
    if any(kw in q for kw in QUALITATIVE_OVERRIDE_KEYWORDS):
        return "vector"
    if any(kw in q for kw in QUANT_KEYWORDS):
        return "sql"
    return "vector"


# The bot is stateless — no conversation history is kept between messages
# (see answer_query). A query that only makes sense as a reply to a prior
# answer (a bare pronoun/reference, "why?", "the same one?") would
# otherwise get routed into classify_query and generate a SQL/vector
# query with no idea what "this" or "the same" refers to — a guaranteed
# broken or nonsensical result. These markers catch phrasing that's
# reference-shaped rather than a self-contained question. Deliberately
# narrow (e.g. "чому це"/"чому так", not bare "чому") so a genuine new
# analytical question like "Чому середня ціна генераторів вища?" — which
# names its own subject — doesn't get misclassified as a follow-up.
FOLLOWUP_MARKERS = [
    "чому це", "чому так", "чому?", "а це", "а той", "а всі",
    "той самий", "та сама", "ті самі", "це те саме",
    "саме цей", "саме ця", "саме ці", "саме той",
    "справді?", "точно?", "серйозно?",
    "is that the same", "is this the same", "same one", "same item",
    "why is that", "why is this", "why?",
]

FOLLOWUP_FALLBACK_TEXT = (
    "⚠️ Я поки що не зберігаю історію діалогу. Будь ласка, сформулюйте "
    "ваше питання як новий, повний запит (наприклад: «Яка середня ціна "
    "саме на квадрокоптери Mavic 3?»)."
)


def is_conversational_followup(query: str) -> bool:
    q = query.strip().lower()
    return any(marker in q for marker in FOLLOWUP_MARKERS)


def answer_query(
    collection, embedder: Embedder, db_path: Path, llm_model: str, query: str, top_k: int
) -> str:
    if is_conversational_followup(query):
        logger.info("Detected a conversational follow-up — bot is stateless, returning fallback instead of guessing")
        return FOLLOWUP_FALLBACK_TEXT

    # Checked before the generic router: these are specific, high-value
    # corruption-investigation shapes (tender splitting, local monopoly,
    # apples-to-apples overpricing) that get a hardcoded SQL template
    # instead of free-form generation — see investigations.py for why.
    investigation_kind = classify_investigation(query)
    if investigation_kind:
        logger.info("Routed query to investigation template '%s'", investigation_kind)
        return run_investigation(investigation_kind, db_path, llm_model, query)

    route = classify_query(query)
    logger.info("Routed query to '%s' path", route)
    if route == "sql":
        return answer_sql_query(db_path, llm_model, query)
    return answer_vector_query(collection, embedder, llm_model, query, top_k)
