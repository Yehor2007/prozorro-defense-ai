"""Pure text helpers for Telegram delivery (no aiogram import)."""

import re

from prozorro.config import TELEGRAM_MSG_LIMIT


def split_message(text: str, limit: int = TELEGRAM_MSG_LIMIT) -> list[str]:
    """Telegram rejects messages over 4096 chars — split on line breaks
    where possible so a long answer + sources block still arrives readable
    rather than getting rejected outright."""
    chunks = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunks.append(text[:cut])
        text = text[cut:].lstrip("\n")
    chunks.append(text)
    return chunks


# rag_query.py's vector-path answers now contain legacy-Markdown links
# (clickable tender numbers). Free-form LLM/DB text can still contain a
# stray _/*/`/[  that breaks Telegram's parser — never let a formatting
# edge case silently swallow a response: fall back to plain text (turning
# a link into "text (url)") rather than raising.
_MD_LINK_TO_PLAIN_RE = re.compile(r"\[([^\]]*)\]\(([^)]*)\)")
_MD_ESCAPE_RE = re.compile(r"\\([_*`\[])")


def markdown_to_plain(text: str) -> str:
    text = _MD_LINK_TO_PLAIN_RE.sub(r"\1 (\2)", text)
    return _MD_ESCAPE_RE.sub(r"\1", text)
