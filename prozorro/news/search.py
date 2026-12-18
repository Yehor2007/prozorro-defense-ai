"""Fixed, parametrised queries behind "search by news". No LLM-written SQL: every
value from the article is bound as a parameter, and name matching happens on a
normalised form (lowercase, quotes stripped) on both sides."""

from dataclasses import dataclass, field
from datetime import date, timedelta

import pandas as pd

from prozorro.news.entities import Company, NewsEntities, Product, core_name, norm_text


def _norm_sql(col: str) -> str:
    """SQL twin of entities.norm_text: lowercase, quotes -> spaces, whitespace collapsed."""
    return (
        "trim(regexp_replace(regexp_replace(lower(" + col + "), "
        "'[«»\"“”„''’ʼ`]', ' ', 'g'), '\\s+', ' ', 'g'))"
    )


_NOT_MASKED = (
    "{name} NOT ILIKE '%оборонний постачальник%' AND {name} NOT ILIKE '%приховано%' "
    "AND coalesce({code}, '') NOT IN ('88888888')"
)
MAX_EDRPOUS_PER_COMPANY = 3
PERIOD_PAD = timedelta(days=92)  # ±3 months: news dates are approximate, tenders run for weeks


@dataclass
class ResolvedCompany:
    query: Company
    edrpou: str
    names: list[str]
    n_hits: int


@dataclass
class CompanyProfile:
    edrpou: str
    name: str
    n_wins: int = 0
    total_won: float = 0.0
    n_direct: int = 0
    n_competitive: int = 0
    n_single_bid: int = 0
    first: date | None = None
    last: date | None = None
    top_buyers: list[tuple[str, int]] = field(default_factory=list)
    top_tenders: pd.DataFrame = field(default_factory=pd.DataFrame)
    n_bid_tenders: int = 0
    n_bid_won: int = 0
    co_bidders: list[tuple[str, str, int]] = field(default_factory=list)


@dataclass
class Coverage:
    period: tuple[date, date]
    n_in_period: int
    per_month_in_period: float
    typical_per_month: float

    @property
    def thin(self) -> bool:
        return self.typical_per_month > 0 and self.per_month_in_period < 0.1 * self.typical_per_month


@dataclass
class NewsResults:
    tenders_by_id: pd.DataFrame = field(default_factory=pd.DataFrame)
    missing_tender_ids: list[str] = field(default_factory=list)
    resolved: list[ResolvedCompany] = field(default_factory=list)
    unresolved: list[Company] = field(default_factory=list)
    profiles: list[CompanyProfile] = field(default_factory=list)
    buyer_hits: list[tuple[str, int, pd.DataFrame, str]] = field(default_factory=list)  # (buyer, total, top, mode)
    unresolved_buyers: list[str] = field(default_factory=list)
    product_hits: list[tuple[Product, int, int, pd.DataFrame]] = field(default_factory=list)  # (p, total, masked, rows)
    coverage: Coverage | None = None


_TENDER_COLS = (
    "t.tender_number, t.title, t.buyer_name, t.supplier_name, t.awarded_amount, t.budget_amount, "
    "t.n_bids, t.procurement_method_type, CAST(t.date_created AS DATE) AS created"
)


def _period_clause(period: tuple[date, date] | None, col: str = "t.date_created") -> tuple[str, list]:
    if not period:
        return "", []
    return f" AND {col} BETWEEN ? AND ?", [period[0] - PERIOD_PAD, period[1] + PERIOD_PAD]


# ---------------------------------------------------------------- lookups
def tenders_by_number(con, numbers: list[str]) -> pd.DataFrame:
    if not numbers:
        return pd.DataFrame()
    marks = ",".join("?" * len(numbers))
    return con.execute(f"SELECT {_TENDER_COLS} FROM tenders t WHERE t.tender_number IN ({marks})", numbers).fetchdf()


def resolve_company(con, company: Company) -> list[ResolvedCompany]:
    core = core_name(company.name)
    if not core and not company.edrpou:
        return []
    code, pattern = company.edrpou or "", f"%{core}%" if core else "\x00"
    sql = f"""
    WITH hits AS (
        SELECT supplier_edrpou AS edrpou, supplier_name AS name FROM tenders
        WHERE supplier_edrpou IS NOT NULL AND (supplier_edrpou = ? OR {_norm_sql('supplier_name')} LIKE ?)
          AND {_NOT_MASKED.format(name='supplier_name', code='supplier_edrpou')}
        UNION ALL
        SELECT bidder_edrpou, bidder_name FROM bids
        WHERE bidder_edrpou IS NOT NULL AND (bidder_edrpou = ? OR {_norm_sql('bidder_name')} LIKE ?)
          AND {_NOT_MASKED.format(name='bidder_name', code='bidder_edrpou')}
    )
    SELECT edrpou, list(DISTINCT name) AS names, COUNT(*) AS n
    FROM hits GROUP BY edrpou ORDER BY n DESC LIMIT {MAX_EDRPOUS_PER_COMPANY}
    """
    rows = con.execute(sql, [code, pattern, code, pattern]).fetchall()
    return [ResolvedCompany(company, e, sorted(n for n in names if n)[:3], int(k)) for e, names, k in rows]


def company_profile(con, edrpou: str, name: str) -> CompanyProfile:
    p = CompanyProfile(edrpou=edrpou, name=name)
    row = con.execute(
        """SELECT COUNT(*), coalesce(SUM(awarded_amount), 0),
                  COUNT(*) FILTER (WHERE procurement_method_type = 'reporting'),
                  COUNT(*) FILTER (WHERE procurement_method_type <> 'reporting'),
                  COUNT(*) FILTER (WHERE procurement_method_type <> 'reporting' AND n_bids <= 1),
                  MIN(CAST(date_created AS DATE)), MAX(CAST(date_created AS DATE))
           FROM tenders WHERE supplier_edrpou = ?""",
        [edrpou],
    ).fetchone()
    (p.n_wins, p.total_won, p.n_direct, p.n_competitive, p.n_single_bid, p.first, p.last) = row
    p.total_won = float(p.total_won or 0)
    p.top_buyers = [
        (b, int(n)) for b, n in con.execute(
            """SELECT any_value(buyer_name), COUNT(*) AS n FROM tenders WHERE supplier_edrpou = ?
               GROUP BY coalesce(buyer_edrpou, buyer_name) ORDER BY n DESC, SUM(awarded_amount) DESC NULLS LAST LIMIT 3""",
            [edrpou],
        ).fetchall()
    ]
    p.top_tenders = con.execute(
        f"""SELECT {_TENDER_COLS} FROM tenders t WHERE t.supplier_edrpou = ?
            ORDER BY t.awarded_amount DESC NULLS LAST LIMIT 3""",
        [edrpou],
    ).fetchdf()
    p.n_bid_tenders, p.n_bid_won = con.execute(
        """SELECT COUNT(DISTINCT tender_id), COUNT(DISTINCT tender_id) FILTER (WHERE is_winner)
           FROM bids WHERE bidder_edrpou = ?""",
        [edrpou],
    ).fetchone()
    p.co_bidders = [
        (n, e, int(k)) for e, n, k in con.execute(
            f"""SELECT b2.bidder_edrpou, any_value(b2.bidder_name), COUNT(DISTINCT b2.tender_id) AS k
                FROM bids b1 JOIN bids b2 ON b1.tender_id = b2.tender_id
                WHERE b1.bidder_edrpou = ? AND b2.bidder_edrpou IS NOT NULL AND b2.bidder_edrpou <> ?
                  AND {_NOT_MASKED.format(name='b2.bidder_name', code='b2.bidder_edrpou')}
                GROUP BY b2.bidder_edrpou HAVING COUNT(DISTINCT b2.tender_id) >= 2
                ORDER BY k DESC LIMIT 3""",
            [edrpou, edrpou],
        ).fetchall()
    ]
    return p


def _text_match(col_title: str, terms_param_count: int) -> str:
    """title LIKE ? OR any item description LIKE ? — repeated per term."""
    one = f"(lower({col_title}) LIKE ? OR EXISTS (SELECT 1 FROM items i WHERE i.tender_id = t.tender_id AND lower(i.description) LIKE ?))"
    return " OR ".join([one] * terms_param_count)


BUYER_ABOUT_PRODUCTS, BUYER_IN_PERIOD, BUYER_OUTSIDE_PERIOD = "products", "period", "outside_period"


def buyer_matches(con, buyer: str, products: list[Product], period) -> tuple[int, pd.DataFrame, str]:
    """Tenders of this buyer, most specific first: about the article's products within
    its period; else all the buyer's tenders in the period; else (when the article has a
    period) all the buyer's tenders at all, flagged as outside the period. The flag lets
    the report say honestly which one it is, so a buyer that exists but has nothing in
    the article's months is never reported as missing."""
    core = core_name(buyer)
    base = f"{_norm_sql('t.buyer_name')} LIKE ?"
    base_params: list = [f"%{core}%"]
    pc, pp = _period_clause(period)
    terms = [norm_text(p.name) for p in products] + [norm_text(t) for p in products for t in p.category_terms]
    terms = [t for t in dict.fromkeys(terms) if len(t) >= 3]
    attempts = []
    if terms:
        tparams = [x for t in terms for x in (f"%{t}%", f"%{t}%")]
        attempts.append((base + " AND (" + _text_match("t.title", len(terms)) + ")" + pc,
                         base_params + tparams + pp, BUYER_ABOUT_PRODUCTS))
    attempts.append((base + pc, base_params + pp, BUYER_IN_PERIOD))
    if period:
        attempts.append((base, base_params, BUYER_OUTSIDE_PERIOD))
    for where, params, mode in attempts:
        total = con.execute(f"SELECT COUNT(*) FROM tenders t WHERE {where}", params).fetchone()[0]
        if total:
            rows = con.execute(
                f"SELECT {_TENDER_COLS} FROM tenders t WHERE {where} "
                "ORDER BY t.awarded_amount DESC NULLS LAST LIMIT 3",
                params,
            ).fetchdf()
            return int(total), rows, mode
    return 0, pd.DataFrame(), BUYER_IN_PERIOD


def product_matches(con, product: Product, buyers: list[str], edrpous: list[str]) -> tuple[int, int, pd.DataFrame] | None:
    """Tenders naming the product, but only with context from the same article:
    one of its category terms, a buyer from the article, or a company from it. Without
    any context the product name alone is too ambiguous ("Колібрі" is also a hair dye),
    so None is returned and nothing is shown.

    Not limited to the article's period, unlike buyer_matches: a buyer can have
    thousands of tenders, but a named product within its category is already narrow,
    and its later purchases are exactly the follow-up a reader wants to see."""
    name = norm_text(product.name)
    context, cparams = [], []
    terms = [norm_text(t) for t in product.category_terms if len(norm_text(t)) >= 3]
    if terms:
        context.append(_text_match("t.title", len(terms)))
        for t in terms:
            cparams += [f"%{t}%", f"%{t}%"]
    for b in buyers:
        if core_name(b):
            context.append(f"{_norm_sql('t.buyer_name')} LIKE ?")
            cparams.append(f"%{core_name(b)}%")
    if edrpous:
        context.append("t.supplier_edrpou IN (" + ",".join("?" * len(edrpous)) + ")")
        cparams += edrpous
    if not context:
        return None
    where = _text_match("t.title", 1) + " AND (" + " OR ".join(context) + ")"
    params = [f"%{name}%", f"%{name}%"] + cparams
    masked = "(t.supplier_name ILIKE '%оборонний постачальник%' OR t.supplier_name ILIKE '%приховано%' OR t.supplier_edrpou = '88888888')"
    total, n_masked = con.execute(
        f"SELECT COUNT(*), COUNT(*) FILTER (WHERE {masked}) FROM tenders t WHERE {where}", params
    ).fetchone()
    rows = con.execute(
        f"SELECT {_TENDER_COLS} FROM tenders t WHERE {where} ORDER BY t.date_created DESC LIMIT 4",
        params,
    ).fetchdf()
    return int(total), int(n_masked), rows


def coverage(con, period: tuple[date, date]) -> Coverage:
    n = con.execute(
        "SELECT COUNT(*) FROM tenders WHERE CAST(date_created AS DATE) BETWEEN ? AND ?", list(period)
    ).fetchone()[0]
    typical = con.execute(
        """SELECT coalesce(median(n), 0) FROM (
               SELECT COUNT(*) AS n FROM tenders WHERE date_created IS NOT NULL
               GROUP BY date_trunc('month', date_created)) WHERE n >= 100"""
    ).fetchone()[0]
    months = max(1, (period[1].year - period[0].year) * 12 + period[1].month - period[0].month + 1)
    return Coverage(period, int(n), n / months, float(typical or 0))


# ---------------------------------------------------------------- orchestration
def search(con, ents: NewsEntities) -> NewsResults:
    r = NewsResults()
    if ents.tender_ids:
        r.tenders_by_id = tenders_by_number(con, ents.tender_ids)
        found = set(r.tenders_by_id["tender_number"]) if not r.tenders_by_id.empty else set()
        r.missing_tender_ids = [t for t in ents.tender_ids if t not in found]

    seen: set[str] = set()
    for company in ents.companies:
        hits = [h for h in resolve_company(con, company) if h.edrpou not in seen]
        if not hits:
            r.unresolved.append(company)
        for h in hits:
            seen.add(h.edrpou)
            r.resolved.append(h)
            r.profiles.append(company_profile(con, h.edrpou, h.names[0] if h.names else h.edrpou))

    for buyer in ents.buyers:
        total, rows, mode = buyer_matches(con, buyer, ents.products, ents.period)
        if total:
            r.buyer_hits.append((buyer, total, rows, mode))
        else:
            r.unresolved_buyers.append(buyer)

    for product in ents.products:
        hit = product_matches(con, product, ents.buyers, sorted(seen))
        if hit and hit[0]:
            r.product_hits.append((product, *hit))

    if ents.period:
        r.coverage = coverage(con, ents.period)
    return r
