import asyncio
import json
from datetime import date
from types import SimpleNamespace

import duckdb
import pandas as pd
import pytest

from prozorro.etl import store
from prozorro.llm import client as llm_client
from prozorro.llm.usage import BudgetExceededError
from prozorro.news import entities as E
from prozorro.news import pipeline, report, search
from prozorro.news.entities import Company, NewsEntities, Product
from prozorro.routing import router
from tests.conftest import ScriptedLLM

TAF = "44287456"
TAF_TENDER_OLD = "UA-2023-12-13-014703-a"
TAF_TENDER_KOLIBRI = "UA-2026-08-31-011705-a"
SHAMPOO_TENDER = "UA-2026-09-16-000523-a"
MASKED_KOLIBRI = "UA-2026-10-05-013177-a"
DPSU = "Адміністрація Державної прикордонної служби України"


def _tender(n, number, title, buyer, supplier, code, amount, bids, method, created):
    return dict(tender_id=f"t{n}", tender_number=number, title=title, buyer_name=buyer, buyer_edrpou=f"b{n}",
                supplier_name=supplier, supplier_edrpou=code, awarded_amount=amount, budget_amount=amount,
                n_bids=bids, procurement_method_type=method, date_created=pd.Timestamp(created, tz="UTC"))


@pytest.fixture
def news_db(tmp_path):
    tenders = [
        _tender(1, TAF_TENDER_OLD, "Літальні апарати", "Департамент муніципальної безпеки ОМР",
                'ТОВ "ТЕХАВТОФАРТ ПІВДЕНЬ"', TAF, 46.8e6, 2, "aboveThreshold", "2023-12-13"),
        _tender(2, TAF_TENDER_KOLIBRI, "БПЛА КОЛІБРІ 15 - 42 шт.", "Військова частина А4723",
                "ТОВ «ТЕХАВТОФАРТ ПІВДЕНЬ»", TAF, 5.2e6, 0, "reporting", "2026-08-31"),
        _tender(3, SHAMPOO_TENDER, "Шампунь та фарба", "Театр опери та балету",
                'ТОВ "РУШ"', "32007740", 2_000.0, 0, "reporting", "2026-09-16"),
        _tender(4, MASKED_KOLIBRI, "Безпілотний літальний апарат КОЛІБРІ 13", "Військова частина А7049",
                "Оборонний постачальник", "88888888", 3.4e6, 0, "reporting", "2026-10-05"),
        _tender(5, "UA-2026-07-01-000005-a", "Ремонт приміщень", DPSU,
                "ТОВ «Інша Фірма»", "11111111", 1.0e6, 3, "aboveThreshold", "2026-07-01"),
    ]
    # filler so that Aug 2026 looks like a normally loaded month (coverage needs >= 100)
    tenders += [_tender(100 + i, f"UA-2026-08-02-{100000 + i}-a", "Папір", "Школа", "ТОВ «Папір»", "33333333",
                        100.0, 1, "belowThreshold", "2026-08-02") for i in range(120)]
    items = pd.DataFrame([
        dict(tender_id="t2", item_id="i2", description="БПЛА КОЛІБРІ 15-О-01"),
        dict(tender_id="t3", item_id="i3", description="Колібрі Фарба для волосся 1.0 Чорний"),
        dict(tender_id="t4", item_id="i4", description="Безпілотний літальний апарат КОЛІБРІ 13 ADV"),
    ])
    bids = pd.DataFrame([
        dict(tender_id="t1", bid_id="b1", bidder_name='ТОВ "ТЕХАВТОФАРТ ПІВДЕНЬ"', bidder_edrpou=TAF, is_winner=True),
        dict(tender_id="t1", bid_id="b2", bidder_name="ТОВ «Конкурент»", bidder_edrpou="22222222", is_winner=False),
        dict(tender_id="t5", bid_id="b3", bidder_name='ТОВ "ТЕХАВТОФАРТ ПІВДЕНЬ"', bidder_edrpou=TAF, is_winner=False),
        dict(tender_id="t5", bid_id="b4", bidder_name="ТОВ «Конкурент»", bidder_edrpou="22222222", is_winner=False),
    ])
    path = tmp_path / "news.duckdb"
    con = duckdb.connect(str(path))
    store.ensure_schema(con)
    for name, df in (("tenders", pd.DataFrame(tenders)), ("items", items), ("bids", bids)):
        con.register("df", df)
        con.execute(f"INSERT INTO {name} BY NAME SELECT * FROM df")
        con.unregister("df")
    con.close()
    return path


@pytest.fixture
def con(news_db):
    c = duckdb.connect(str(news_db), read_only=True)
    yield c
    c.close()


KOLIBRI = Product("Колібрі", ["БПЛА", "безпілот", "дрон"])


# ------------------------------------------------------------------ entities
@pytest.mark.parametrize("name, core", [
    ('ТОВ "ТЕХАВТОФАРТ ПІВДЕНЬ"', "техавтофарт південь"),
    ("ТОВ «Техавтофарт Південь»", "техавтофарт південь"),
    ("Товариство з обмеженою відповідальністю «Ювітек»", "ювітек"),
    ("ПрАТ «Завод ім. Малишева»", "завод ім. малишева"),
    ("ТОВ «АБВ»", None),   # too short to search safely
    ("", None),
])
def test_core_name(name, core):
    assert E.core_name(name) == core


def test_regex_entities_take_only_well_shaped_values():
    text = (f"Тендер {TAF_TENDER_KOLIBRI} виграла фірма (ЄДРПОУ {TAF}) у серпні 2025 року за 760 млн грн. "
            "Штраф 111076000 грн, телефон 12345678.")
    ents = E.regex_entities(text)
    assert ents.tender_ids == [TAF_TENDER_KOLIBRI]
    assert [c.edrpou for c in ents.companies] == [TAF]          # bare 8 digits without «ЄДРПОУ» are ignored
    assert ents.period == (date(2025, 1, 1), date(2025, 12, 31))


def test_llm_json_parsing_is_defensive():
    good = {"companies": [{"name": "ТОВ «Ювітек»", "edrpou": "123"}], "buyers": [DPSU],
            "products": [{"name": "Колібрі", "category_terms": ["БПЛА", "дрон", "a", "b", "c"]}],
            "period": {"from": "2025-08", "to": "2025-08"}}
    ents = E.parse_llm_json("Ось JSON:\n```json\n" + json.dumps(good, ensure_ascii=False) + "\n```")
    assert ents.companies == [Company("ТОВ «Ювітек»", None)]        # bad EDRPOU dropped, company kept
    assert ents.buyers == [DPSU]
    assert len(ents.products[0].category_terms) == E.MAX_TERMS
    assert ents.period == (date(2025, 8, 1), date(2025, 8, 31))

    assert E.parse_llm_json("не JSON взагалі").empty
    assert E.parse_llm_json('{"companies": "oops", "period": {"from": "вчора"}}').empty
    many = {"companies": [{"name": f"ТОВ «Компанія номер {i}»"} for i in range(20)]}
    assert len(E.parse_llm_json(json.dumps(many)).companies) == E.MAX_COMPANIES


def test_extract_merges_regex_and_llm_and_survives_a_broken_llm(monkeypatch):
    text = f"Компанія з кодом ЄДРПОУ {TAF} отримала контракт у 2026 році."
    reply = json.dumps({"companies": [{"name": "ТОВ «Ювітек»"}], "period": None}, ensure_ascii=False)
    monkeypatch.setattr(llm_client, "chat", ScriptedLLM([reply]))
    ents = E.extract_entities(text, None)
    assert [(c.name, c.edrpou) for c in ents.companies] == [("ТОВ «Ювітек»", None), (None, TAF)]
    assert ents.period == (date(2026, 1, 1), date(2026, 12, 31))   # LLM had none -> regex years

    def boom(*a, **k):
        raise RuntimeError("API down")
    monkeypatch.setattr(llm_client, "chat", boom)
    assert [c.edrpou for c in E.extract_entities(text, None).companies] == [TAF]


def test_budget_errors_are_not_swallowed(monkeypatch):
    def over_budget(*a, **k):
        raise BudgetExceededError("cap")
    monkeypatch.setattr(llm_client, "chat", over_budget)
    with pytest.raises(BudgetExceededError):
        E.extract_entities("текст", None)


# ------------------------------------------------------------------ search
def test_company_resolves_by_any_spelling_or_code_and_never_to_a_masked_supplier(con):
    by_name = search.resolve_company(con, Company("ТОВ «Техавтофарт Південь»"))
    assert [h.edrpou for h in by_name] == [TAF]
    assert search.resolve_company(con, Company(None, TAF))[0].edrpou == TAF
    assert search.resolve_company(con, Company("Оборонний постачальник")) == []
    assert search.resolve_company(con, Company("ТОВ «Ювітек»")) == []


def test_company_profile(con):
    p = search.company_profile(con, TAF, "ТЕХАВТОФАРТ")
    assert (p.n_wins, p.n_direct, p.n_competitive, p.n_single_bid) == (2, 1, 1, 0)
    assert p.total_won == pytest.approx(52.0e6)
    assert (p.n_bid_tenders, p.n_bid_won) == (2, 1)
    assert p.co_bidders == [("ТОВ «Конкурент»", "22222222", 2)]
    assert list(p.top_tenders["tender_number"])[0] == TAF_TENDER_OLD


def test_product_needs_context_and_the_hair_dye_never_matches(con):
    total, masked, rows = search.product_matches(con, KOLIBRI, [], [])
    assert set(rows["tender_number"]) == {TAF_TENDER_KOLIBRI, MASKED_KOLIBRI}
    assert (total, masked) == (2, 1)
    assert search.product_matches(con, Product("Колібрі", []), [], []) is None   # no context at all
    total, _, rows = search.product_matches(con, Product("Колібрі", []), [], [TAF])
    assert list(rows["tender_number"]) == [TAF_TENDER_KOLIBRI]                          # context = the company


def test_buyer_falls_back_to_all_its_tenders_in_the_period(con):
    total, rows, mode = search.buyer_matches(con, DPSU, [KOLIBRI], (date(2026, 7, 1), date(2026, 7, 31)))
    assert (total, mode) == (1, search.BUYER_IN_PERIOD)
    total, rows, mode = search.buyer_matches(con, "Військова частина А4723", [KOLIBRI], (date(2026, 8, 1), date(2026, 8, 31)))
    assert (total, mode) == (1, search.BUYER_ABOUT_PRODUCTS)
    # exists, but nothing in the article's months: reported as such, never as "not found"
    total, rows, mode = search.buyer_matches(con, DPSU, [], (date(2024, 1, 1), date(2024, 1, 31)))
    assert (total, mode) == (1, search.BUYER_OUTSIDE_PERIOD)
    assert search.buyer_matches(con, "Міністерство чогось неіснуючого", [], None)[0] == 0


def test_coverage_flags_a_period_the_database_does_not_hold(con):
    assert search.coverage(con, (date(2025, 8, 1), date(2025, 8, 31))).thin
    assert not search.coverage(con, (date(2026, 8, 1), date(2026, 8, 31))).thin


# ------------------------------------------------------------------ report via the pipeline
KOLIBRI_JSON = json.dumps({
    "companies": [{"name": "ТОВ «Техавтофарт Південь»"}, {"name": "ТОВ «Ювітек»"}, {"name": "Роберт Степанян"}],
    "buyers": [DPSU],
    "products": [{"name": "Колібрі", "category_terms": ["БПЛА", "безпілот", "дрон"]}],
    "period": {"from": "2025-08", "to": "2025-08"},
}, ensure_ascii=False)


def test_kolibri_report_end_to_end(news_db, monkeypatch):
    monkeypatch.setattr(llm_client, "chat", ScriptedLLM([KOLIBRI_JSON]))
    text = pipeline.answer_news(news_db, None, "текст новини про дрони " + "UA-2099-01-01-999999-a")
    assert "ТЕХАВТОФАРТ" in text
    assert f"[{TAF_TENDER_KOLIBRI}](https://prozorro.gov.ua/tender/{TAF_TENDER_KOLIBRI})" in text
    assert SHAMPOO_TENDER not in text                                   # the hair dye
    assert "Ювітек" in text and "не знайдено" in text                  # an organisation is named when missing
    assert "Степанян" not in text                                       # a person never is
    assert "Цей період ще не завантажено, тож" in text.replace("\\", "")  # Aug 2025 is not in the DB
    assert "UA-2099-01-01-999999-a немає" in text.replace("\\", "")     # a cited tender we don't hold
    assert "https://prozorro.gov.ua/tender/UA-2099" not in text         # ...and it is not linked
    assert text.rstrip().endswith(report.FOOTER)


def test_nothing_to_search_gives_the_polite_fallback(news_db, monkeypatch):
    monkeypatch.setattr(llm_client, "chat", ScriptedLLM(['{"companies": [], "buyers": [], "products": []}']))
    assert pipeline.answer_news(news_db, None, "Сьогодні сонячно, завтра дощ.") == report.NO_ENTITIES_TEXT


def test_report_lists_only_known_links():
    ents = NewsEntities(buyers=[DPSU])
    rows = pd.DataFrame([dict(tender_number="UA-2026-07-01-000005-a", title="Ремонт", buyer_name=DPSU,
                              supplier_name="x", awarded_amount=1e6, budget_amount=1e6, n_bids=3,
                              procurement_method_type="aboveThreshold", created=date(2026, 7, 1))])
    r = search.NewsResults(buyer_hits=[(DPSU, 1, rows, search.BUYER_IN_PERIOD)])
    text = report.format_report(ents, r)
    assert text.count("https://prozorro.gov.ua/tender/") == 1
    assert report.FOOTER in text


# ------------------------------------------------------------------ routing
ARTICLE = ("ВАКС затвердив угоду у справі про відкат на закупівлі дронів. " * 12
           + "Компанія-переможець звернулася до НАБУ. Справа триває.")


def test_looks_like_news():
    assert router.looks_like_news(ARTICLE)
    assert not router.looks_like_news("скільки всього тендерів у базі?")
    long_question = "скільки тендерів на " + ", ".join(["генератори", "дрони", "бронежилети"] * 40) + "?"
    assert len(long_question) > router.NEWS_MIN_CHARS and not router.looks_like_news(long_question)


def test_router_sends_an_article_to_the_news_path(monkeypatch):
    seen = []
    monkeypatch.setattr(router, "answer_news", lambda db, model, text: seen.append(text) or "звіт")
    assert router.answer_query(None, None, "db", None, ARTICLE, 5) == "звіт"
    assert seen == [ARTICLE]


# ------------------------------------------------------------------ bot wiring
class _Msg:
    def __init__(self, text=None, caption=None, forwarded=False):
        self.text, self.caption = text, caption
        self.chat = SimpleNamespace(id=77)
        self.forward_origin = object() if forwarded else None
        self.sent = []

    async def answer(self, text, **k):
        self.sent.append(text)


@pytest.fixture
def captured(monkeypatch):
    from bot import handlers, state
    calls = []

    async def fake_placeholder(message, work, *args, **kw):
        calls.append((work, args))
        return "відповідь"

    monkeypatch.setattr(handlers, "answer_with_placeholder", fake_placeholder)
    monkeypatch.setattr(handlers, "_attach_chart", lambda *a, **k: asyncio.sleep(0))
    state.pending_mode.pop(77, None)
    return handlers, state, calls


def test_bare_news_command_waits_for_the_text(captured):
    handlers, state, calls = captured
    msg = _Msg("/news")
    asyncio.run(handlers.cmd_news(msg, SimpleNamespace(args=None), "db", "m"))
    assert state.pending_mode[77] == "news" and calls == []
    asyncio.run(handlers.handle_query(_Msg("короткий текст"), None, None, "db", "m"))
    assert calls[-1][0] is handlers.answer_news


def test_news_command_with_text_runs_at_once(captured):
    handlers, _, calls = captured
    asyncio.run(handlers.cmd_news(_Msg(), SimpleNamespace(args="текст новини"), "db", "m"))
    assert calls == [(handlers.answer_news, ("db", "m", "текст новини"))]


def test_forwarded_posts_and_captions_take_the_news_path(captured):
    handlers, _, calls = captured
    asyncio.run(handlers.handle_query(_Msg("коротко", forwarded=True), None, None, "db", "m"))
    asyncio.run(handlers.handle_query(_Msg(caption="підпис до фото", forwarded=True), None, None, "db", "m"))
    assert [c[0] for c in calls] == [handlers.answer_news, handlers.answer_news]
    assert calls[1][1][2] == "підпис до фото"
    asyncio.run(handlers.handle_query(_Msg("скільки тендерів?"), None, None, "db", "m"))
    assert calls[-1][0] is handlers.answer_query


def test_a_generic_product_shows_a_count_not_a_sample():
    rows = pd.DataFrame([dict(tender_number="UA-2026-12-18-000037-a", title="Запчастини Peugeot", buyer_name="ВЧ",
                              supplier_name="x", awarded_amount=1.0, budget_amount=1.0, n_bids=0,
                              procurement_method_type="reporting", created=date(2026, 12, 18))])
    ents = NewsEntities(products=[Product("генератор", ["генератор"])])
    r = search.NewsResults(product_hits=[(ents.products[0], report.GENERIC_PRODUCT_TOTAL + 1, 0, rows)])
    text = report.format_report(ents, r)
    assert "надто загальна" in text and "UA-2026-12-18-000037-a" not in text
