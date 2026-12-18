"""Link handling for LLM answers: strip what the model invents, add what we can prove.

Neither the chunk text built at load time nor a DuckDB result table ever
contains a URL — Prozorro tender data has no such field. So any link the LLM
produces is fabricated by construction, no matter what the prompt says. Don't
rely on prompt compliance alone (same reasoning as the SQL validation gate):
strip it deterministically, then re-insert real links only for tender numbers
that were actually retrieved.

This module used to exist in three copies (vector path, investigations, and
the Telegram bot); this is the single one.
"""

import re

from prozorro.formatting.markdown import escape_markdown_v1

# Verified against the live site (not assumed, given this project's history
# with a fabricated Prozorro domain): https://prozorro.gov.ua/tender/<tender_number>
# returns the real tender page for a known-real tender_number.
PROZORRO_TENDER_URL_TEMPLATE = "https://prozorro.gov.ua/tender/{tender_number}"

_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\((?:https?://|www\.)[^)]*\)")
_BARE_URL_RE = re.compile(r"\b(?:https?://|www\.)\S+")
_TENDER_ID_RE = re.compile(r"\bUA-\d{4}-\d{2}-\d{2}-\d{6}-[A-Za-zА-Яа-яЇїІіЄєҐґ]\b")
TENDER_ID_RE = _TENDER_ID_RE  # public: also used to pull tender numbers out of news text


def strip_fabricated_links(text: str) -> str:
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _BARE_URL_RE.sub("", text)
    return text


def tender_url(tender_number: str) -> str:
    return PROZORRO_TENDER_URL_TEMPLATE.format(tender_number=tender_number)


def linkify_known_tenders(text: str, known_ids: set[str]) -> str:
    """Escape `text` for Telegram's legacy Markdown, turning any
    tender-number-shaped token into a clickable Prozorro link — but ONLY
    if that exact number is one we actually retrieved (`known_ids`).
    Never trust the LLM to reproduce a 20+ character ID correctly on its
    own: a single wrong digit would otherwise silently produce a dead or
    misleading link. An ID-shaped token that isn't in `known_ids` (model
    garbled it, or invented one) is left as escaped plain text instead —
    visible, but not clickable, rather than a broken link."""
    parts = []
    last = 0
    for m in _TENDER_ID_RE.finditer(text):
        parts.append(escape_markdown_v1(text[last:m.start()]))
        tid = m.group(0)
        if tid in known_ids:
            parts.append(f"[{tid}]({tender_url(tid)})")
        else:
            parts.append(escape_markdown_v1(tid))
        last = m.end()
    parts.append(escape_markdown_v1(text[last:]))
    return "".join(parts)
