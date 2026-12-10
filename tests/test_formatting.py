import pandas as pd

from bot.formatting import split_message
from prozorro import config
from prozorro.formatting.links import linkify_known_tenders, strip_fabricated_links
from prozorro.formatting.markdown import escape_markdown_v1
from prozorro.investigations.pipeline import collect_known_tender_numbers
from prozorro.vector.guards import flag_ungrounded_measurements
from prozorro.vector.retrieve import build_context

TID = "UA-2026-08-14-009530-a"


def test_strip_markdown_and_bare_links():
    text = "Дивись [тут](https://evil.example/x) і https://fake.ua/t/1 та www.fake.ua/2 ок"
    out = strip_fabricated_links(text)
    assert "http" not in out and "www." not in out
    assert "тут" in out


def test_linkify_only_known_ids():
    other = "UA-2026-08-15-000001-a"
    out = linkify_known_tenders(f"{TID} та {other}", {TID})
    assert f"[{TID}](https://prozorro.gov.ua/tender/{TID})" in out
    assert f"[{other}]" not in out and other in out


def test_linkify_escapes_markdown_specials():
    out = linkify_known_tenders("a_b *c* `d` [e]", set())
    assert out == r"a\_b \*c\* \`d\` \[e]"


def test_escape_markdown_v1_leaves_plain_text():
    assert escape_markdown_v1("plain text 123") == "plain text 123"


def test_ungrounded_measurement_is_flagged():
    out = flag_ungrounded_measurements("Вага 895 г. і дальність 15 км", "контекст без чисел")
    assert out.startswith("⚠️")
    assert "15 км" in out


def test_grounded_measurement_not_flagged():
    answer = "Дальність 15 км"
    assert flag_ungrounded_measurements(answer, "у контексті: 15 км") == answer


def test_currency_g_rn_is_not_a_measurement():
    answer = "Сума 5000 грн"
    assert flag_ungrounded_measurements(answer, "") == answer


def test_build_context_applies_relevance_threshold():
    near = {"text": "близько", "metadata": {}, "distance": config.RELEVANCE_THRESHOLD - 0.01}
    far = {"text": "далеко", "metadata": {}, "distance": config.RELEVANCE_THRESHOLD + 0.2}
    text, relevant = build_context([near, far])
    assert relevant == [near]
    assert "близько" in text and "далеко" not in text


def test_split_message_respects_limit_and_loses_nothing():
    text = "\n".join(f"рядок {i}" for i in range(2000))
    chunks = split_message(text, limit=500)
    assert all(len(c) <= 500 for c in chunks)
    assert "".join(chunks).replace("\n", "") == text.replace("\n", "")


def test_split_message_short_text_untouched():
    assert split_message("hi", limit=100) == ["hi"]


def testcollect_known_tender_numbers_handles_both_shapes():
    agg = pd.DataFrame({"tender_numbers": ["A-1, A-2", None]})
    single = pd.DataFrame({"tender_number": ["B-1", "B-2"]})
    assert collect_known_tender_numbers(agg) == {"A-1", "A-2"}
    assert collect_known_tender_numbers(single) == {"B-1", "B-2"}
    assert collect_known_tender_numbers(pd.DataFrame({"x": [1]})) == set()
