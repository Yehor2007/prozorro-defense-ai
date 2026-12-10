"""Legacy-Telegram-Markdown escaping."""

import re

# Legacy Telegram Markdown only treats these four characters as syntax
# (unlike MarkdownV2, which requires escaping ~20 characters everywhere) —
# far lower risk of an unrelated character in a company name or LLM
# sentence accidentally breaking the parser.
_MD_V1_SPECIAL_RE = re.compile(r"([_*`\[])")


def escape_markdown_v1(text: str) -> str:
    return _MD_V1_SPECIAL_RE.sub(r"\\\1", text)
