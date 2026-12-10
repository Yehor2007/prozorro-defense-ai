"""Per-chat conversational state (in-memory; lost on restart by design)."""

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
