"""Deterministic checks on vector-path answers (not prompt-compliance dependent)."""

import re

# Observed live: even with an explicit prompt instruction not to, the model
# sometimes answers a technical-specs question (weight, flight range, etc.)
# by pulling plausible-sounding numbers for a named product (e.g. "DJI
# Mavic 3") from its own general/training knowledge rather than the actual
# retrieved chunk — which never contains those numbers (see
# build_chunk_text in load_chroma.py: title/buyer/CPV/budget/status only,
# no physical specs). This is a measurement-shaped number, so it's not
# caught by strip_fabricated_links. Prompt reinforcement alone didn't make
# this reliable (same diminishing-returns pattern as the anomaly-flag
# emoji), so — same principle as the SQL validation gate — add a
# deterministic check instead of trusting compliance: flag any
# measurement-looking number in the answer that doesn't appear verbatim in
# the retrieved context, rather than silently presenting it as grounded.
_SPEC_MEASUREMENT_RE = re.compile(
    r"\d[\d\s.,]*\s*(?:кг|км/год|км|м/с|м\b|грам\w*|г\.(?!рн)|метр\w*|"
    r"годин\w*|хвилин\w*|хв\.?|вт\b|ват\w*|вольт\w*)",
    re.IGNORECASE,
)


def flag_ungrounded_measurements(answer: str, context_text: str) -> str:
    found = {m.group().strip() for m in _SPEC_MEASUREMENT_RE.finditer(answer)}
    ungrounded = sorted(m for m in found if m not in context_text)
    if not ungrounded:
        return answer
    warning = (
        "⚠️ Увага: конкретні цифри в цій відповіді ("
        + ", ".join(ungrounded)
        + ") не знайдені дослівно в базі тендерів — модель могла підставити "
        "їх із загальних знань про товар, а не з реальних даних цього "
        "тендера. Перевірте оригінальну документацію на Prozorro перед тим, "
        "як покладатися на ці цифри.\n\n"
    )
    return warning + answer
