"""LLM usage ledger and the daily spend cap.

The bot is public and answers with the operator's OpenAI key, so cost needs a
hard ceiling that does not depend on every user behaving. The ledger counts the
token usage the API reports for each call, prices it, and keeps one record per
UTC day in a small JSON file (in the bind-mounted data/ directory) so a restart
cannot reset the day's spend.

Prices are USD per million tokens (input, output) and only need to be right to
within the margin you want on the cap; unknown models are priced like the most
expensive listed one, so the estimate errs on the side of stopping early.
"""

import json
import logging
import os
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from prozorro import config

logger = logging.getLogger(__name__)

PRICES_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o": (2.50, 10.00),
}
FALLBACK_PRICE = (2.50, 10.00)
KEEP_DAYS = 14


class BudgetExceededError(Exception):
    """The day's LLM budget is used up. Not a failure of the request itself, so
    callers must let it propagate instead of retrying or falling back."""


@dataclass(frozen=True)
class DayUsage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


def price_for(model: str) -> tuple[float, float]:
    # Longest matching prefix, so "gpt-4o-mini-2024-07-18" prices as gpt-4o-mini.
    matches = [k for k in PRICES_USD_PER_MTOK if model.startswith(k)]
    return PRICES_USD_PER_MTOK[max(matches, key=len)] if matches else FALLBACK_PRICE


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    price_in, price_out = price_for(model)
    return (prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000


def utc_today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


class UsageLedger:
    def __init__(self, path: Path | None, today=utc_today):
        self.path = path
        self._today = today
        self._lock = threading.Lock()
        self._days: dict[str, dict] = self._load()

    def _load(self) -> dict[str, dict]:
        if self.path is None or not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            logger.warning("Usage file %s is unreadable — starting the ledger empty", self.path)
            return {}

    def _save(self) -> None:
        if self.path is None:
            return
        for day in sorted(self._days)[:-KEEP_DAYS]:
            del self._days[day]
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._days, indent=1), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            logger.exception("Could not persist LLM usage to %s", self.path)

    def record(self, model: str, prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
        cost = estimate_cost(model, prompt_tokens, completion_tokens)
        with self._lock:
            day = self._days.setdefault(self._today(), {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0})
            day["calls"] += 1
            day["prompt_tokens"] += prompt_tokens
            day["completion_tokens"] += completion_tokens
            day["cost_usd"] = round(day["cost_usd"] + cost, 6)
            self._save()

    def usage(self, day: str | None = None) -> DayUsage:
        with self._lock:
            d = self._days.get(day or self._today())
            return DayUsage(**d) if d else DayUsage()

    def exhausted(self, limit_usd: float) -> bool:
        return limit_usd > 0 and self.usage().cost_usd >= limit_usd


ledger = UsageLedger(config.USAGE_PATH)


def check_budget() -> None:
    """Raise BudgetExceededError if today's spend has reached the cap."""
    if ledger.exhausted(config.DAILY_LLM_BUDGET_USD):
        raise BudgetExceededError(f"daily LLM budget of ${config.DAILY_LLM_BUDGET_USD:g} reached")
