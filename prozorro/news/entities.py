"""Pull procurement entities out of a news text: companies, buyers, products, period.

Two sources, merged:
  * regex: things with a fixed shape (tender numbers, EDRPOU codes next to the word
    «ЄДРПОУ»/«код», years) — deterministic, free, never wrong about the shape;
  * one LLM call: names, which only a language model can find in free text.

The LLM output is JSON that is parsed defensively: anything malformed degrades to
the regex-only result instead of failing the request. People are never extracted —
Prozorro holds companies and buyers, and the report must not appear to tie a named
person to procurement records.
"""

import calendar
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date

from prozorro.formatting.links import TENDER_ID_RE
from prozorro.llm import client as llm_client
from prozorro.llm.usage import BudgetExceededError

logger = logging.getLogger(__name__)

MAX_COMPANIES = 5
MAX_BUYERS = 3
MAX_PRODUCTS = 5
MAX_TERMS = 4
MIN_CORE_CHARS = 4  # a shorter core ("АБВ") would match half the database

_EDRPOU_RE = re.compile(r"(?:ЄДРПОУ|ЕДРПОУ|код)\D{0,15}?(\d{8})(?!\d)", re.IGNORECASE)
_YEAR_RE = re.compile(r"(?<!\d)(20[12]\d)(?!\d)")
_QUOTES = "«»\"“”„'’ʼ`"

# Longest first, so «приватне акціонерне товариство» goes before «акціонерне товариство».
_LEGAL_FORMS = sorted([
    "товариство з обмеженою відповідальністю", "товариство з додатковою відповідальністю",
    "приватне акціонерне товариство", "публічне акціонерне товариство", "акціонерне товариство",
    "приватне підприємство", "державне підприємство", "комунальне підприємство",
    "фізична особа-підприємець", "фізична особа підприємець",
    "общество с ограниченной ответственностью", "частное предприятие",
    "тов", "тзов", "пп", "прат", "пат", "ат", "дп", "кп", "фоп", "ооо", "чп", "llc", "ltd",
], key=len, reverse=True)
_LEGAL_RE = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(f) for f in _LEGAL_FORMS) + r")(?!\w)")
_HAS_LEGAL_FORM_RE = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(f) for f in _LEGAL_FORMS) + r")(?!\w)", re.IGNORECASE)


@dataclass
class Company:
    name: str | None
    edrpou: str | None = None

    @property
    def looks_like_legal_entity(self) -> bool:
        """True when the text itself marks this as an organisation (legal form or
        quotes). Unresolved names are only ever printed when this holds, so an LLM
        that mistakes a person for a company can't put a person's name in a report."""
        if not self.name:
            return False
        return bool(_HAS_LEGAL_FORM_RE.search(self.name)) or any(q in self.name for q in "«»\"“”„")


@dataclass
class Product:
    name: str
    category_terms: list[str] = field(default_factory=list)


@dataclass
class NewsEntities:
    companies: list[Company] = field(default_factory=list)
    buyers: list[str] = field(default_factory=list)
    products: list[Product] = field(default_factory=list)
    period: tuple[date, date] | None = None
    tender_ids: list[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not (self.companies or self.buyers or self.products or self.tender_ids)


def norm_text(text: str) -> str:
    """Lowercase, quotes to spaces, collapsed whitespace. Mirrors NORM_SQL in search.py."""
    text = (text or "").lower()
    for q in _QUOTES:
        text = text.replace(q, " ")
    return re.sub(r"\s+", " ", text).strip()


def core_name(name: str | None) -> str | None:
    """«ТОВ "ТЕХАВТОФАРТ ПІВДЕНЬ"» -> 'техавтофарт південь'. None when too short to search."""
    if not name:
        return None
    core = norm_text(_LEGAL_RE.sub(" ", norm_text(name)))
    core = core.strip(" .,-")
    return core if len(core.replace(" ", "")) >= MIN_CORE_CHARS else None


# ------------------------------------------------------------------ regex part
def regex_entities(text: str) -> NewsEntities:
    tender_ids = list(dict.fromkeys(TENDER_ID_RE.findall(text)))
    codes = list(dict.fromkeys(_EDRPOU_RE.findall(text)))
    # Years only from prose: a tender number (UA-2026-...) says when the tender was
    # created, not what period the article is about.
    years = sorted({int(y) for y in _YEAR_RE.findall(TENDER_ID_RE.sub(" ", text))})
    period = None
    if years and years[-1] - years[0] <= 2:
        period = (date(years[0], 1, 1), date(years[-1], 12, 31))
    return NewsEntities(
        companies=[Company(None, c) for c in codes][:MAX_COMPANIES],
        tender_ids=tender_ids[:10],
        period=period,
    )


# ------------------------------------------------------------------ LLM part
SYSTEM_PROMPT = """Ти витягуєш із тексту новини сутності, потрібні для пошуку в базі державних закупівель Prozorro.
Поверни ЛИШЕ JSON такого вигляду, без пояснень:
{"companies": [{"name": "...", "edrpou": null}],
 "buyers": ["..."],
 "products": [{"name": "...", "category_terms": ["...", "..."]}],
 "period": {"from": "YYYY-MM", "to": "YYYY-MM"}}

Правила:
- companies: лише юридичні особи — постачальники чи учасники торгів (ТОВ, ПП, АТ тощо). Назву пиши українською, як у Prozorro, навіть якщо новина російською. edrpou — 8 цифр, якщо є в тексті, інакше null.
- buyers: державні замовники — міністерства, служби, військові частини, університети, лікарні, міські ради. Повна назва українською.
- products: конкретні товари чи моделі, про які йдеться (назва моделі без кількості). category_terms — 2-4 короткі українські основи слів, що описують категорію товару (напр. для дрона: "БПЛА", "безпілот", "дрон").
- period: коли відбулася сама закупівля чи тендер (не суд і не розслідування). null, якщо незрозуміло.
- НІКОЛИ не включай імена людей (посадовців, бізнесменів, родичів) — ні як компанії, ні як замовників.
- Якщо чогось немає — порожній список або null.

Приклад.
Текст: У березні 2024 року ТОВ «Альфа-Буд» (ЄДРПОУ 12345678) виграло тендер Харківської міської ради на ремонт школи. Директор фірми Іван Петренко раніше постачав генератори Honda EU22i для лікарні №3 за завищеними цінами.
JSON: {"companies": [{"name": "ТОВ «Альфа-Буд»", "edrpou": "12345678"}], "buyers": ["Харківська міська рада", "Лікарня №3"], "products": [{"name": "Honda EU22i", "category_terms": ["генератор", "електростанц"]}], "period": {"from": "2024-03", "to": "2024-03"}}"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _month(value, end: bool) -> date | None:
    m = re.fullmatch(r"\s*(20\d\d)(?:-(\d{1,2}))?\s*", str(value or ""))
    if not m:
        return None
    year = int(m.group(1))
    month = int(m.group(2)) if m.group(2) else (12 if end else 1)
    if not 1 <= month <= 12:
        return None
    return date(year, month, calendar.monthrange(year, month)[1] if end else 1)


def _str_list(value, cap: int) -> list[str]:
    if not isinstance(value, list):
        return []
    out = [v.strip() for v in value if isinstance(v, str) and v.strip()]
    return list(dict.fromkeys(out))[:cap]


def parse_llm_json(raw: str) -> NewsEntities:
    """Defensive parse of the extractor's reply; never raises."""
    m = _JSON_RE.search(raw or "")
    if not m:
        return NewsEntities()
    try:
        data = json.loads(m.group(0))
    except (ValueError, TypeError):
        return NewsEntities()
    if not isinstance(data, dict):
        return NewsEntities()

    companies: list[Company] = []
    for c in data.get("companies") or []:
        if not isinstance(c, dict):
            continue
        name = c.get("name") if isinstance(c.get("name"), str) else None
        code = str(c.get("edrpou") or "").strip()
        code = code if re.fullmatch(r"\d{8}", code) else None
        if code or core_name(name):
            companies.append(Company(name.strip() if name else None, code))

    products: list[Product] = []
    for p in data.get("products") or []:
        if isinstance(p, dict) and isinstance(p.get("name"), str) and len(p["name"].strip()) >= 3:
            products.append(Product(p["name"].strip(), _str_list(p.get("category_terms"), MAX_TERMS)))

    period = None
    per = data.get("period")
    if isinstance(per, dict):
        start, end = _month(per.get("from"), end=False), _month(per.get("to") or per.get("from"), end=True)
        if start and end and start <= end:
            period = (start, end)

    return NewsEntities(
        companies=companies[:MAX_COMPANIES],
        buyers=[b for b in _str_list(data.get("buyers"), MAX_BUYERS) if core_name(b)],
        products=products[:MAX_PRODUCTS],
        period=period,
    )


def llm_entities(text: str, model: str | None) -> NewsEntities:
    try:
        raw = llm_client.chat(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": f"Текст: {text}\nJSON:"}],
            model,
        )
    except BudgetExceededError:
        raise
    except Exception:
        logger.warning("News entity extraction failed — continuing with regex-only entities", exc_info=True)
        return NewsEntities()
    return parse_llm_json(raw)


def merge(rx: NewsEntities, llm: NewsEntities) -> NewsEntities:
    companies = list(llm.companies)
    known_codes = {c.edrpou for c in companies if c.edrpou}
    companies += [c for c in rx.companies if c.edrpou not in known_codes]
    return NewsEntities(
        companies=companies[:MAX_COMPANIES],
        buyers=llm.buyers,
        products=llm.products,
        period=llm.period or rx.period,
        tender_ids=rx.tender_ids,
    )


def extract_entities(text: str, model: str | None) -> NewsEntities:
    return merge(regex_entities(text), llm_entities(text, model))
