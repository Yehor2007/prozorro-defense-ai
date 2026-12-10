"""Pure text helpers for Telegram delivery (no aiogram import)."""

import re

from prozorro.config import PRICE_ANOMALY_RATIO, TELEGRAM_MSG_LIMIT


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


def format_stats(stats: dict) -> str:
    min_date, max_date = stats["min_date"], stats["max_date"]
    date_range = (
        f"{min_date:%Y-%m-%d} — {max_date:%Y-%m-%d}" if min_date and max_date else "н/д"
    )
    return (
        "📊 Статистика бази:\n"
        f"— В базі: {stats['n_tenders']} тендерів, {stats['n_items']} позицій закупівель\n"
        f"— З відомою сумою контракту: {stats['n_awarded']}\n"
        f"— Період: {date_range}"
    )


TENDER_FIELDS = (
    "tender_number", "title", "status", "buyer_name", "buyer_region", "supplier_name",
    "cpv_main", "cpv_description", "budget_amount", "budget_currency",
    "awarded_amount", "awarded_currency",
)


def format_tender_analysis(tender: dict, category_avg: float | None) -> str:
    (tender_number, title, status, buyer_name, buyer_region, supplier_name,
     cpv_main, cpv_description, budget_amount, budget_currency,
     awarded_amount, awarded_currency) = (tender[k] for k in TENDER_FIELDS)

    lines = [
        f"🔍 {tender_number}",
        f"Назва: {title or 'н/д'}",
        f"Статус: {status or 'н/д'}",
        f"Замовник: {buyer_name or 'н/д'} ({buyer_region or 'н/д'})",
        f"Категорія (CPV {cpv_main or 'н/д'}): {cpv_description or 'н/д'}",
    ]

    if supplier_name and ("оборонний постачальник" in supplier_name.lower() or "приховано" in supplier_name.lower()):
        lines.append(
            "Постачальник: дані замасковані Prozorro з міркувань нацбезпеки "
            "(це не назва конкретної компанії)"
        )
    else:
        lines.append(f"Постачальник: {supplier_name or 'н/д'}")

    if budget_amount is not None:
        lines.append(f"Орієнтовний бюджет: {budget_amount:,.2f} {budget_currency or ''}".replace(",", " "))
    if awarded_amount is not None:
        lines.append(f"Сума контракту: {awarded_amount:,.2f} {awarded_currency or ''}".replace(",", " "))

        if category_avg and category_avg > 0:
            ratio = awarded_amount / category_avg
            lines.append(f"Середня сума в категорії: {category_avg:,.2f}".replace(",", " "))
            if ratio >= PRICE_ANOMALY_RATIO:
                lines.append(
                    f"⚠️ Можлива аномалія / Ризик переплати: сума в {ratio:.1f} "
                    "раза вища за середню в цій категорії."
                )
    else:
        lines.append("Сума контракту: невідома (тендер ще не завершено або не розкрито)")

    return "\n".join(lines)
