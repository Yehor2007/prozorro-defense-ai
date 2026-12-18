"""Decide which path answers a question: follow-up fallback, a pasted news article,
an investigation template, SQL, or vector search — then dispatch to it."""

import logging
import re
from pathlib import Path

from prozorro.investigations.classify import classify_investigation
from prozorro.investigations.pipeline import run_investigation
from prozorro.llm import client as llm_client
from prozorro.llm.usage import BudgetExceededError
from prozorro.news.pipeline import answer_news
from prozorro.routing.memory import Exchange, depends_on_context, rewrite_standalone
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


def keyword_route(query: str) -> str | None:
    """The keyword fast path. 'vector' / 'sql' when a keyword decides it, None when
    the query is ambiguous (no keyword, or only the weak leading «який/які»)."""
    q = query.strip().lower()
    if any(kw in q for kw in QUALITATIVE_OVERRIDE_KEYWORDS):
        return "vector"
    if q.startswith(QUALITATIVE_LEADING_WORDS):
        return None  # «який замовник провів найбільше тендерів» is a ranking, «які вимоги…» is not
    if any(kw in q for kw in QUANT_KEYWORDS):
        return "sql"
    return None


def classify_query(query: str) -> str:
    """Keyword-only routing, with 'vector' as the default for ambiguous queries.
    This is the fallback when the LLM intent check is unavailable."""
    q = query.strip().lower()
    if q.startswith(QUALITATIVE_LEADING_WORDS):
        return "vector"
    return keyword_route(query) or "vector"


INTENT_SYSTEM_PROMPT = (
    "Ти маршрутизатор запитів до бази українських тендерів (Prozorro). Визнач, "
    "який шлях відповість краще:\n"
    "SQL — питання вимагає підрахунку, суми, середнього, максимуму, рейтингу чи "
    "групування по ВСІЙ базі (скільки, який найбільший, хто лідер, у якому регіоні "
    "найбільше, динаміка по місяцях).\n"
    "VECTOR — питання про зміст конкретних тендерів: опис товару, вимоги, "
    "характеристики, приклади, «знайди тендер про …», чи є щось про …\n"
    "Відповідай ОДНИМ словом: SQL або VECTOR."
)


def llm_route(query: str, model: str | None) -> str | None:
    """Cheap LLM intent check for queries no keyword decides. None on any failure
    or unparseable reply, so the caller falls back to the keyword default."""
    try:
        raw = llm_client.chat(
            [{"role": "system", "content": INTENT_SYSTEM_PROMPT}, {"role": "user", "content": query}], model
        )
    except BudgetExceededError:
        raise
    except Exception:
        logger.warning("LLM intent check failed — falling back to keyword routing", exc_info=True)
        return None
    verdict = (raw or "").strip().upper()
    if verdict.startswith("SQL"):
        return "sql"
    if verdict.startswith("VECTOR"):
        return "vector"
    logger.info("Unparseable intent reply %r — falling back to keyword routing", verdict[:40])
    return None


def route_query(query: str, model: str | None) -> str:
    route = keyword_route(query)
    if route is not None:
        return route
    route = llm_route(query, model)
    if route is not None:
        logger.info("LLM intent check chose '%s'", route)
        return route
    return classify_query(query)


# A query that only makes sense as a reply to a prior answer (a bare
# pronoun/reference, "why?", "the same one?") can't be answered on its own:
# with conversation history it is rewritten into a standalone question
# (prozorro.routing.memory); without any, routing it would generate a SQL/vector
# query with no idea what "this" or "the same" refers to. These markers catch
# phrasing that's reference-shaped rather than a self-contained question. Deliberately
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
    "⚠️ Не бачу попереднього питання, до якого це стосується. Будь ласка, "
    "сформулюйте запит повністю (наприклад: «Яка середня ціна саме на "
    "квадрокоптери Mavic 3?»)."
)


def is_conversational_followup(query: str) -> bool:
    # Markers must start at a word boundary: "а всі" is a follow-up, but it is also
    # the tail of "сума всіх контрактів" ("сум·а всі·х") — a real eval failure.
    q = query.strip().lower()
    return any(re.search(r"(?<!\w)" + re.escape(marker), q) for marker in FOLLOWUP_MARKERS)


# A pasted article, not a question: long and made of several sentences. Questions
# stay short even when detailed (the longest non-news golden query is 63 characters),
# while short Telegram news posts start around 400; the sentence count keeps a long
# one-sentence question (a list of items) on its normal route.
NEWS_MIN_CHARS = 400
NEWS_MIN_SENTENCES = 3
_SENTENCE_END_RE = re.compile(r"[.!?…](?:\s|$)")


def looks_like_news(text: str) -> bool:
    text = text.strip()
    return len(text) >= NEWS_MIN_CHARS and len(_SENTENCE_END_RE.findall(text)) >= NEWS_MIN_SENTENCES


def answer_query(
    collection, embedder: Embedder, db_path: Path, llm_model: str, query: str, top_k: int,
    history: list[Exchange] | None = None,
) -> str:
    """Answer one message. `history` is the chat's recent exchanges (oldest first):
    a message that depends on them is first rewritten into a standalone question."""
    if looks_like_news(query):
        logger.info("Routed message to the news path (%d characters)", len(query))
        return answer_news(db_path, llm_model, query)

    if history and depends_on_context(query):
        query = rewrite_standalone(history, query, llm_model)
    elif is_conversational_followup(query):
        logger.info("Follow-up with no conversation to resolve it against — asking for a full question")
        return FOLLOWUP_FALLBACK_TEXT

    # Checked before the generic router: these are specific, high-value
    # corruption-investigation shapes (tender splitting, local monopoly,
    # apples-to-apples overpricing) that get a hardcoded SQL template
    # instead of free-form generation — see investigations.py for why.
    investigation_kind = classify_investigation(query)
    if investigation_kind:
        logger.info("Routed query to investigation template '%s'", investigation_kind)
        return run_investigation(investigation_kind, db_path, llm_model, query)

    route = route_query(query, llm_model)
    logger.info("Routed query to '%s' path", route)
    if route == "sql":
        return answer_sql_query(db_path, llm_model, query)
    return answer_vector_query(collection, embedder, llm_model, query, top_k)
