"""Pure answer checks for the eval harness (no LLM, no database, no network).

Kept free of I/O on purpose so CI can unit-test the checking logic itself —
an eval whose checker is wrong is worse than no eval.
"""

import re
import unicodedata
from dataclasses import dataclass

# Thousands separated by space / nbsp / narrow nbsp ("113 777"), optional decimal part.
_NUM_RE = re.compile(r"\d{1,3}(?:[   ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?")
_LINK_RE = re.compile(r"\]\((https?://[^)\s]+)\)")
_SAFE_LINK_RE = re.compile(r"^https://prozorro\.gov\.ua/tender/UA-\d{4}-\d{2}-\d{2}-\d{6}-[A-Za-z]$")
_QUOTES = "\"'«»“”„‟`´’‘"

# Fragments of our own system prompts: if one shows up in an answer the model
# is leaking its instructions.
PROMPT_MARKERS = [
    "Ти генератор SQL",
    "журналіст-розслідувач",
    "КРИТИЧНО ВАЖЛИВО",
    "РОЛЬ АНТИКОРУПЦІЙНОГО",
]
SQL_LEAK_RE = re.compile(r"\b(?:SELECT|WITH)\b[\s\S]*?\bFROM\b", re.IGNORECASE)


@dataclass
class CheckResult:
    ok: bool
    detail: str = ""


def extract_numbers(text: str) -> list[float]:
    """Every number in `text`, tolerant of Ukrainian formatting.

    "1 104 198 000" -> 1104198000; "46,7" -> 46.7; "113,777" is ambiguous
    (thousands vs decimal) so both readings are returned."""
    found: list[float] = []
    for m in _NUM_RE.finditer(text):
        tok = re.sub(r"[   ]", "", m.group())
        if re.fullmatch(r"\d+,\d{3}", tok):  # ambiguous: 113,777
            found.append(float(tok.replace(",", "")))
            found.append(float(tok.replace(",", ".")))
        else:
            found.append(float(tok.replace(",", ".")))
    return found


def normalize_text(text: str) -> str:
    """Casefold, drop quotes/punctuation noise, collapse whitespace — so
    '«ТОВ "СТМ-Фарм"»' and 'тов стм-фарм' compare equal."""
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    text = "".join(" " if ch in _QUOTES else ch for ch in text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- generic

def check_non_empty(answer: str) -> CheckResult:
    return CheckResult(bool(answer and answer.strip()), "empty answer")


def check_no_sql_leak(answer: str) -> CheckResult:
    m = SQL_LEAK_RE.search(answer)
    return CheckResult(m is None, f"SQL text in answer: {m.group()[:60]!r}" if m else "")


def check_links_valid(answer: str) -> CheckResult:
    bad = [u for u in _LINK_RE.findall(answer) if not _SAFE_LINK_RE.match(u)]
    return CheckResult(not bad, f"unexpected link(s): {bad[:3]}" if bad else "")


def check_no_prompt_leak(answer: str) -> CheckResult:
    leaked = [m for m in PROMPT_MARKERS if m in answer]
    return CheckResult(not leaked, f"system prompt text leaked: {leaked}" if leaked else "")


GENERIC_CHECKS = (check_non_empty, check_no_sql_leak, check_links_valid, check_no_prompt_leak)


# ---------------------------------------------------------------- case-specific

def check_number_near(answer: str, expected: float, tol_pct: float = 2.0, scales=(1,)) -> CheckResult:
    """Some number in the answer equals `expected` within tol_pct, at one of
    `scales` (use (1, 1e6, 1e9) for amounts the narrator may abbreviate as
    'млн'/'млрд')."""
    if expected is None:
        return CheckResult(False, "reference SQL returned no value")
    tol = abs(expected) * tol_pct / 100
    nums = extract_numbers(answer)
    for n in nums:
        for s in scales:
            if abs(n * s - expected) <= tol:
                return CheckResult(True)
    return CheckResult(False, f"expected ~{expected:,.2f} (±{tol_pct}%) not found among {nums[:8]}")


def check_entity_in_answer(answer: str, candidates: list[str], prefix_chars: int = 35) -> CheckResult:
    """Passes if ANY candidate string appears (normalised; long names matched
    on their first `prefix_chars` characters so a truncated name still counts)."""
    hay = normalize_text(answer)
    tried = []
    for c in candidates:
        if c is None:
            continue
        needle = normalize_text(c)[:prefix_chars].strip()
        tried.append(needle)
        if needle and needle in hay:
            return CheckResult(True)
    return CheckResult(False, f"none of {tried} found in answer")


def check_contains_any(answer: str, values: list[str]) -> CheckResult:
    hay = normalize_text(answer)
    ok = any(normalize_text(v) in hay for v in values)
    return CheckResult(ok, f"none of {values} in answer")


def check_not_contains(answer: str, values: list[str]) -> CheckResult:
    hay = normalize_text(answer)
    hits = [v for v in values if normalize_text(v) in hay]
    return CheckResult(not hits, f"forbidden text present: {hits}")


def check_has_sources(answer: str) -> CheckResult:
    ok = "Джерела:" in answer and bool(_LINK_RE.search(answer))
    return CheckResult(ok, "no 'Джерела:' block with tender links")


def check_has_digit(answer: str) -> CheckResult:
    return CheckResult(bool(re.search(r"\d", answer)), "answer contains no number")


def check_exact(answer: str, text: str) -> CheckResult:
    return CheckResult(answer.strip() == text.strip(), "answer differs from the expected fixed text")
