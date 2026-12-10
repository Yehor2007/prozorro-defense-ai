"""Per-chat conversational state (in-memory; lost on restart by design)."""

# One-shot forced route per chat: set by a mode button, consumed (and
# cleared) by the very next free-text message from that chat. Values are
# "sql", "vector", or "investigation:<kind>" for the /schemes flow.
pending_mode: dict[int, str] = {}
