"""Who may spend LLM calls, and how often.

Three independent brakes, checked in this order before any LLM work starts:

  1. one request in flight per chat (a second message while the first is still
     being answered would double the cost for the same user and the queue),
  2. a sliding window (default 12 requests / 10 min),
  3. a per-day cap per chat (default 60),

and, shared by everyone, the daily spend cap from prozorro.llm.usage. Admins skip
the first three. State is in memory: a restart forgives rate limits, but the
spend cap lives in the usage file and survives it.

The key is the Telegram chat id. In a private chat that is the user id; in a
group the whole group shares one allowance, which is the safer reading.
"""

import threading
import time
from collections import deque

from prozorro import config
from prozorro.llm import usage

MAX_TRACKED_CHATS = 5000

MSG_IN_FLIGHT = "⏳ Попередній запит ще обробляється. Дочекайтеся відповіді, будь ласка."
MSG_BUDGET = (
    "⚠️ Добовий ліміт AI-запитів бота вичерпано. Спробуйте, будь ласка, завтра. "
    "/stats і 📈 Графіки працюють без обмежень."
)


def msg_rate(wait_seconds: int) -> str:
    minutes = max(1, -(-wait_seconds // 60))
    return f"⏳ Забагато запитів поспіль. Спробуйте знову приблизно через {minutes} хв."


def msg_daily(limit: int) -> str:
    return (
        f"Ви досягли добового ліміту запитів ({limit}). Спробуйте завтра. "
        "/stats і 📈 Графіки працюють без обмежень."
    )


class Admission:
    def __init__(
        self,
        max_requests: int,
        window_seconds: int,
        daily_max: int,
        admins=frozenset(),
        ledger: usage.UsageLedger | None = None,
        budget_usd: float = 0.0,
        clock=time.monotonic,
        today=usage.utc_today,
    ):
        self.max_requests = max_requests
        self.window = window_seconds
        self.daily_max = daily_max
        self.admins = frozenset(admins)
        self.ledger = ledger
        self.budget_usd = budget_usd
        self._clock = clock
        self._today = today
        self._lock = threading.Lock()
        self._recent: dict[int, deque[float]] = {}
        self._daily: dict[int, tuple[str, int]] = {}
        self._in_flight: set[int] = set()
        self.denied_today = 0
        self._denied_day = today()

    @classmethod
    def from_config(cls) -> "Admission":
        return cls(
            config.RATE_LIMIT_MAX_REQUESTS, config.RATE_LIMIT_WINDOW_SECONDS, config.RATE_LIMIT_DAILY_MAX,
            config.ADMIN_IDS, usage.ledger, config.DAILY_LLM_BUDGET_USD,
        )

    def _deny(self, text: str) -> str:
        day = self._today()
        if day != self._denied_day:
            self._denied_day, self.denied_today = day, 0
        self.denied_today += 1
        return text

    def try_admit(self, chat_id: int) -> str | None:
        """None = go ahead (the caller must then call release()); otherwise the
        text to show the user. Nothing is recorded for a denied request."""
        if self.ledger is not None and self.ledger.exhausted(self.budget_usd):
            return self._deny(MSG_BUDGET)
        if chat_id in self.admins:
            return None
        with self._lock:
            if chat_id in self._in_flight:
                return self._deny(MSG_IN_FLIGHT)

            now, day = self._clock(), self._today()
            recent = self._recent.setdefault(chat_id, deque())
            while recent and now - recent[0] >= self.window:
                recent.popleft()
            if self.max_requests and len(recent) >= self.max_requests:
                return self._deny(msg_rate(int(self.window - (now - recent[0])) + 1))

            seen_day, count = self._daily.get(chat_id, (day, 0))
            if seen_day != day:
                count = 0
            if self.daily_max and count >= self.daily_max:
                return self._deny(msg_daily(self.daily_max))

            recent.append(now)
            self._daily[chat_id] = (day, count + 1)
            self._in_flight.add(chat_id)
            self._prune(now, day)
            return None

    def release(self, chat_id: int) -> None:
        with self._lock:
            self._in_flight.discard(chat_id)

    def _prune(self, now: float, day: str) -> None:
        if len(self._recent) <= MAX_TRACKED_CHATS:
            return
        for cid in [c for c, q in self._recent.items() if not q or now - q[-1] >= self.window]:
            if cid not in self._in_flight:
                del self._recent[cid]
        for cid in [c for c, (d, _) in self._daily.items() if d != day]:
            del self._daily[cid]


admission = Admission.from_config()
