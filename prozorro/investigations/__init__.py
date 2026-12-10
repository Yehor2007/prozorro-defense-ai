"""Pre-defined, hardcoded SQL "investigation templates" for common corruption
patterns — tender splitting, local-monopoly favoritism, and apples-to-apples
overpricing — instead of generating full SQL from scratch for these questions.

Why templates instead of free-form text-to-SQL: the generic path needed a
validation gate, a retry loop, an OR-hedge for category filtering, and several
rounds of prompt fixes to become reasonably reliable — and these specific
multi-condition analytical queries are exactly the shape a local 8B/14B model
gets wrong most often. Templates take that risk off the table for these three
query types: the SQL is fixed Python code (reviewed once), and the LLM's only
job is extracting a parameter value (buyer name, item model) — a much smaller,
much more reliable task — which is then bound as a real SQL parameter (`?`,
never string-interpolated). That means these query types have zero injection
surface regardless of what the LLM extracts, independent of the sqlglot-based
validation gate in prozorro.sql.validate (verified live: a
`'; DROP TABLE tenders; --` value bound as a parameter is completely inert).

Also bakes in, unconditionally, two fixes that are only prompt-compliance-
dependent in the free-form path: the "Оборонний постачальник" / "Приховано"
masking exclusion is a literal WHERE clause here, not something an LLM has to
remember every time, and the overpricing template can only ever compare an
exact item to its own exact-item statistics.

Usage:
    from prozorro.investigations.classify import classify_investigation
    from prozorro.investigations.pipeline import run_investigation

    kind = classify_investigation(query)  # "splitting" | "monopoly" | "overpricing" | None
    if kind:
        answer = run_investigation(kind, db_path, llm_model, query)
"""
