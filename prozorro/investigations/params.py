"""Parameter extraction — a much smaller, more reliable task than SQL generation."""

from prozorro.llm import client as llm_client


def extract_param(
    llm_model: str, query: str, param_label: str, param_hint: str,
    example_query: str, example_answer: str,
) -> str | None:
    """Ask the LLM to extract a single parameter value from the query.
    The result is bound as a real SQL parameter by the caller — never
    string-interpolated — so even a garbled or adversarial extraction has
    no injection surface, unlike free-form generated SQL.

    A one-shot worked example is not optional here: an earlier version of
    this prompt described the parameter abstractly ("buyer_name — замовник,
    чиїх постачальників перевіряємо") and the model answered NONE even for
    a query that named the buyer in plain text. A concrete example fixed it
    immediately — same pattern seen everywhere else in this project where
    abstract instructions alone underperform a worked example."""
    system_prompt = (
        f"Ти витягуєш параметр «{param_label}» ({param_hint}) із запитань "
        "про державні закупівлі. Виведи ЛИШЕ значення параметра — без "
        "лапок, без пояснень, одним рядком.\n\n"
        f"Приклад:\nПитання: {example_query}\nВідповідь: {example_answer}\n\n"
        "Якщо цей параметр не згаданий у питанні користувача нижче — "
        "виведи рівно слово NONE."
    )
    raw = llm_client.chat(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ],
        model=llm_model,
    )
    value = raw.strip().strip("\"'.")
    if not value or value.upper() == "NONE":
        return None
    return value
