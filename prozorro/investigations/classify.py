"""Trigger-word detection for the three hardcoded investigation shapes."""

# Stemmed to survive Ukrainian declension (дроблення/дробленню/дробленням,
# монополія/монополії, улюблений/улюблена/улюблені), matching the style
# already used for QUANT_KEYWORDS in rag_query.py.
INVESTIGATION_TRIGGERS: dict[str, list[str]] = {
    "splitting": ["дроблен", "схем"],
    "monopoly": ["улюблен", "монопол"],
    "overpricing": ["найбільше переплатив", "переплатив за", "переплатила за", "переплата за"],
}


def classify_investigation(query: str) -> str | None:
    """Return one of {"splitting", "monopoly", "overpricing"} if the query
    matches an investigation trigger, else None. Checked before the normal
    SQL/vector router in answer_query() — these are specific, high-value
    investigation types worth a hardcoded, reliable path rather than
    free-form generation, so they should win over the generic router."""
    q = query.lower()
    for kind, markers in INVESTIGATION_TRIGGERS.items():
        if any(m in q for m in markers):
            return kind
    return None
