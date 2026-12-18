"""Turn search results into the user-facing report. Deterministic on purpose: the
report names real companies in the context of a corruption story, so every word
of it comes from the database or from fixed text — never from a language model.

Telegram legacy Markdown: section headers are bold; every content line goes
through linkify_known_tenders, which escapes it and links only tender numbers
that were actually returned by a query."""

from datetime import date

import pandas as pd

from prozorro.answer import Answer
from prozorro.formatting.links import linkify_known_tenders
from prozorro.news.entities import NewsEntities
from prozorro.news.search import BUYER_ABOUT_PRODUCTS, BUYER_OUTSIDE_PERIOD, CompanyProfile, NewsResults

NO_ENTITIES_TEXT = (
    "📰 У цьому тексті я не знайшов компаній, замовників чи товарів, які можна перевірити "
    "в Prozorro. Надішліть новину про конкретну закупівлю, тендер чи постачальника."
)
FOOTER = "ℹ️ Збіг у даних — привід перевірити, а не доказ порушення."
DEFENSE_NOTE = (
    "Прямі контракти Агенції оборонних закупівель і засекречені оборонні закупівлі "
    "здебільшого не публікуються в Prozorro."
)
# A product matching more tenders than this is a category, not a lead ("генератор"
# matches 11,620 live, car alternators included): show the count, not a sample.
GENERIC_PRODUCT_TOTAL = 50
TITLE_CHARS = 70
NAME_CHARS = 60


def money(value) -> str:
    if value is None or pd.isna(value):
        return "сума невідома"
    v = float(value)
    for scale, unit in ((1e9, "млрд"), (1e6, "млн"), (1e3, "тис.")):
        if v >= scale:
            n = v / scale
            return (f"{n:.0f}" if n >= 100 else f"{n:.1f}".rstrip("0").rstrip(".")) + f" {unit} грн"
    return f"{v:,.0f}".replace(",", " ") + " грн"


def short(text, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def month(d: date) -> str:
    return f"{d.month:02d}.{d.year}"


def period_text(period: tuple[date, date]) -> str:
    a, b = month(period[0]), month(period[1])
    return a if a == b else f"{a}–{b}"


def tender_line(row) -> str:
    amount = row.awarded_amount if pd.notna(row.awarded_amount) else row.budget_amount
    how = (
        "пряма закупівля без торгів" if row.procurement_method_type == "reporting"
        else f"учасників: {int(row.n_bids)}" if pd.notna(row.n_bids) else ""
    )
    parts = [f"{short(row.title, TITLE_CHARS)}", short(row.buyer_name, NAME_CHARS), money(amount)]
    if how:
        parts.append(how)
    return f"   • {row.tender_number} — " + "; ".join(parts)


def tender_numbers(*frames: pd.DataFrame) -> set[str]:
    known: set[str] = set()
    for df in frames:
        if df is not None and not df.empty and "tender_number" in df.columns:
            known.update(str(v) for v in df["tender_number"].dropna())
    return known


def profile_lines(p: CompanyProfile) -> list[str]:
    lines = [f"🏢 {short(p.name, NAME_CHARS)} (ЄДРПОУ {p.edrpou})"]
    if p.n_wins:
        span = f", {month(p.first)}–{month(p.last)}" if p.first and p.last else ""
        line = f"   • перемог: {p.n_wins} на {money(p.total_won)}{span}"
        if p.n_direct:
            line += f"; з них прямих закупівель без торгів: {p.n_direct}"
        lines.append(line)
    if p.n_competitive:
        lines.append(f"   • конкурентних торгів з одним учасником: {p.n_single_bid} з {p.n_competitive}")
    if p.top_buyers:
        lines.append("   • основні замовники: " + ", ".join(f"{short(b, 45)} ({n})" for b, n in p.top_buyers))
    lines += [tender_line(row) for row in p.top_tenders.itertuples()]
    if p.n_bid_tenders:
        lines.append(f"   • участь у торгах: {p.n_bid_tenders}, з них виграно: {p.n_bid_won}")
    if p.co_bidders:
        lines.append(
            "   • найчастіше змагається з: "
            + ", ".join(f"{short(n, 40)} (ЄДРПОУ {e}, спільних торгів: {k})" for n, e, k in p.co_bidders)
        )
    if len(lines) == 1:
        lines.append("   • у базі є лише згадка без деталей закупівель")
    return lines


def found_lines(ents: NewsEntities, r: NewsResults) -> list[str]:
    lines: list[str] = []
    if not r.tenders_by_id.empty:
        lines.append("🔢 Тендери, згадані в новині:")
        lines += [tender_line(row) for row in r.tenders_by_id.itertuples()]
    for h in r.resolved:
        also = f" (у базі також як: {', '.join(short(n, 40) for n in h.names[1:])})" if len(h.names) > 1 else ""
        lines.append(f"🏢 Компанію з новини знайдено: {short(h.names[0] if h.names else h.edrpou, NAME_CHARS)}, ЄДРПОУ {h.edrpou}{also}")
    for buyer, total, rows, mode in r.buyer_hits:
        when = f" за {period_text(ents.period)} (±3 міс.)" if ents.period else ""
        if mode == BUYER_OUTSIDE_PERIOD:
            head = f"у період новини ({period_text(ents.period)} ±3 міс.) закупівель немає, але всього в базі: {total}"
        elif mode == BUYER_ABOUT_PRODUCTS:
            head = f"закупівель про товари з новини{when}: {total}"
        else:
            head = f"усього закупівель{when}: {total}"
        lines.append(f"🏛 {short(buyer, NAME_CHARS)}: {head}. Найбільші:")
        lines += [tender_line(row) for row in rows.itertuples()]
    for product, total, n_masked, rows in r.product_hits:
        masked = f", з них із прихованим постачальником: {n_masked}" if n_masked else ""
        if total > GENERIC_PRODUCT_TOTAL:
            lines.append(f"📦 «{short(product.name, 40)}»: закупівель {total}{masked}. "
                         "Назва надто загальна, щоб показувати окремі тендери.")
            continue
        lines.append(f"📦 «{short(product.name, 40)}»: закупівель {total}{masked}. Останні:")
        lines += [tender_line(row) for row in rows.itertuples()]
    return lines


def gap_lines(ents: NewsEntities, r: NewsResults) -> list[str]:
    lines: list[str] = []
    for t in r.missing_tender_ids:
        lines.append(f"• Тендера {t} немає в нашій базі.")
    named = [c for c in r.unresolved if c.looks_like_legal_entity]
    unnamed_codes = [c.edrpou for c in r.unresolved if not c.name and c.edrpou]
    for c in named:
        lines.append(f"• Компанію {short(c.name, NAME_CHARS)} не знайдено серед переможців і учасників торгів у нашій базі.")
    for code in unnamed_codes:
        lines.append(f"• Код ЄДРПОУ {code} у нашій базі не трапляється.")
    hidden = len(r.unresolved) - len(named) - len(unnamed_codes)
    if hidden > 0:
        lines.append(f"• Ще назв із новини, яких немає в базі: {hidden}.")
    for b in r.unresolved_buyers:
        lines.append(f"• Замовника «{short(b, NAME_CHARS)}» у нашій базі не знайдено.")
    cov = r.coverage
    if cov and cov.thin:
        typical = f"{cov.typical_per_month:,.0f}".replace(",", " ")
        lines.append(
            f"• За {period_text(cov.period)} тендерів у нашій базі: {cov.n_in_period} "
            f"(зазвичай близько {typical} на місяць). Цей період ще не завантажено, "
            "тож закупівлі з новини можуть бути відсутні."
        )
    if sum(h[2] for h in r.product_hits):
        lines.append(
            "• Частина закупівель має прихованого постачальника («Оборонний постачальник»): під час "
            "воєнного стану це дозволено, тож пов'язати їх із компаніями з новини неможливо."
        )
    lines.append(f"• {DEFENSE_NOTE}")
    return lines


def format_report(ents: NewsEntities, r: NewsResults) -> Answer:
    if ents.empty:
        return Answer(NO_ENTITIES_TEXT)
    known = tender_numbers(
        r.tenders_by_id, *(p.top_tenders for p in r.profiles),
        *(rows for _, _, rows, _ in r.buyer_hits),
        *(rows for _, total, _, rows in r.product_hits if total <= GENERIC_PRODUCT_TOTAL),
    )

    def body(lines: list[str]) -> list[str]:
        return [linkify_known_tenders(line, known) for line in lines]

    out = ["📰 *Що є в Prozorro про цю новину*", ""]
    found = found_lines(ents, r)
    out.append("*✅ Збіги з новиною*")
    out += body(found) if found else body(["Нічого з цієї новини в нашій базі не знайдено."])
    if r.profiles:
        out += ["", "*🔎 Що ще робили ці компанії*"]
        for p in r.profiles:
            out += body(profile_lines(p))
    out += ["", "*⚠️ Чого немає в наших даних*"] + body(gap_lines(ents, r))
    out += ["", linkify_known_tenders(FOOTER, set())]
    return Answer("\n".join(out))
