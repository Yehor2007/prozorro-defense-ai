"""Short-term conversation memory.

Telegram chats are conversational ("а скільки з них у 2026?"), but every pipeline
here answers one self-contained question. Instead of threading history through
SQL generation, retrieval and narration, the history is used in exactly ONE place:
a rewrite step turns a context-dependent message into a standalone question,
which then goes through the normal router untouched.

Memory is bounded on purpose — the last few exchanges, expiring after a while,
with a cap on tracked chats — and lives in process memory only (lost on restart),
so it can neither grow without limit nor retain user text indefinitely.
"""

import logging
import re
import time
from collections import OrderedDict
from dataclasses import dataclass

from prozorro.llm import client as llm_client
from prozorro.llm.usage import BudgetExceededError

logger = logging.getLogger(__name__)

MAX_EXCHANGES = 3
TTL_SECONDS = 30 * 60
MAX_CHATS = 500
MAX_ANSWER_CHARS = 700  # an answer is only context for the rewrite; keep prompts small
MAX_REWRITE_CHARS = 400


@dataclass(frozen=True)
class Exchange:
    question: str
    answer: str


class ConversationMemory:
    def __init__(self, max_exchanges=MAX_EXCHANGES, ttl_seconds=TTL_SECONDS, max_chats=MAX_CHATS, clock=time.monotonic):
        self.max_exchanges = max_exchanges
        self.ttl = ttl_seconds
        self.max_chats = max_chats
        self._clock = clock
        self._chats: OrderedDict[int, tuple[float, list[Exchange]]] = OrderedDict()

    def history(self, chat_id: int) -> list[Exchange]:
        entry = self._chats.get(chat_id)
        if entry is None:
            return []
        touched, exchanges = entry
        if self._clock() - touched > self.ttl:
            del self._chats[chat_id]
            return []
        return list(exchanges)

    def record(self, chat_id: int, question: str, answer: str) -> None:
        exchanges = self.history(chat_id)
        exchanges.append(Exchange(question, answer[:MAX_ANSWER_CHARS]))
        self._chats[chat_id] = (self._clock(), exchanges[-self.max_exchanges:])
        self._chats.move_to_end(chat_id)
        while len(self._chats) > self.max_chats:
            self._chats.popitem(last=False)  # least recently active chat

    def clear(self, chat_id: int) -> None:
        self._chats.pop(chat_id, None)


# ---------------------------------------------------------------- rewriting
# Words that make a message depend on what was said before. Cheap and
# deliberately broad: a false positive only costs one extra LLM call, and the
# rewrite prompt returns self-contained questions unchanged.
_REFERENCE_WORDS = {
    "він", "вона", "воно", "вони", "його", "її", "їх", "їм", "ним", "нею", "ними",
    "цей", "ця", "це", "ці", "цього", "цієї", "цих", "той", "та", "те", "ті", "того",
    "ще", "також", "теж", "інші", "інших", "решта",
}
_REFERENCE_PHRASES = ("з них", "серед них", "а що", "а як", "а скільки", "а хто", "а які", "а коли")
MAX_SHORT_WORDS = 4

REWRITE_SYSTEM_PROMPT = (
    "Ти переписуєш останнє повідомлення користувача у самодостатнє питання, "
    "використовуючи попередній діалог як контекст.\n"
    "Правила:\n"
    "1. Якщо повідомлення посилається на попереднє («з них», «а в 2026?», «а той "
    "замовник?», «чому так?») — підстав у питання конкретні сутності, періоди й "
    "умови з діалогу.\n"
    "2. Якщо повідомлення і так зрозуміле саме по собі — поверни його БЕЗ ЗМІН.\n"
    "3. Нічого не вигадуй: використовуй лише те, що є в діалозі.\n"
    "4. Відповідай ТІЛЬКИ текстом питання — без пояснень, лапок і префіксів."
)


def depends_on_context(query: str) -> bool:
    q = query.strip().lower()
    words = re.findall(r"[\w'’-]+", q)
    if not words:
        return False
    if len(words) <= MAX_SHORT_WORDS:
        return True
    if any(phrase in q for phrase in _REFERENCE_PHRASES):
        return True
    return bool(set(words) & _REFERENCE_WORDS)


def rewrite_standalone(history: list[Exchange], query: str, model: str | None) -> str:
    """Turn `query` into a self-contained question using `history`. Any failure or
    implausible output returns the original query — a rewrite must never make
    things worse than not rewriting."""
    if not history:
        return query
    dialogue = "\n".join(f"Користувач: {e.question}\nБот: {e.answer}" for e in history)
    messages = [
        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        {"role": "user", "content": f"Діалог:\n{dialogue}\n\nОстаннє повідомлення: {query}\n\nСамодостатнє питання:"},
    ]
    try:
        raw = llm_client.chat(messages, model)
    except BudgetExceededError:
        raise
    except Exception:
        logger.warning("Standalone-question rewrite failed — using the original text", exc_info=True)
        return query
    rewritten = " ".join((raw or "").strip().strip('"«»“”').split())
    if not rewritten or len(rewritten) > MAX_REWRITE_CHARS or "\n" in (raw or "").strip():
        logger.info("Discarding implausible rewrite: %r", (raw or "")[:80])
        return query
    if rewritten != query:
        logger.info("Rewrote follow-up %r -> %r", query, rewritten)
    return rewritten
