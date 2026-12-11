"""Per-chat conversational state (in-memory; lost on restart by design), plus
process-level facts the /health command reports."""

import time

from prozorro.charts.data import ChartFilters
from prozorro.routing.memory import ConversationMemory

# One-shot forced route per chat: set by a mode button, consumed (and
# cleared) by the very next free-text message from that chat. Values are
# "sql", "vector", or "investigation:<kind>" for the /schemes flow.
pending_mode: dict[int, str] = {}

# Last few exchanges per chat (bounded, expiring) — lets a follow-up like
# "а скільки з них у 2026?" be rewritten into a standalone question.
memory = ConversationMemory()

# Per-chat /charts settings (period, defense-only). Defaults to all time, all buyers.
chart_filters: dict[int, ChartFilters] = {}

# When this process started, and what the last data sync did ({"at", "status",
# "n_tenders"}); both only for /health.
started_at: float = time.time()
last_sync: dict | None = None
