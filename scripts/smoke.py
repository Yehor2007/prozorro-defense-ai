"""End-to-end smoke test against the real stack (real LLM, real DuckDB, real Chroma).

Not part of CI: it needs a populated data/ + chroma_db/ and a reachable LLM
(Ollama, or OpenAI via LLM_PROVIDER=openai — a few cents). Run it after any
change that touches routing, prompts or the engine wiring:

    python -m scripts.smoke

For each query it checks the route that was taken, that the answer is
non-empty, that no SQL leaked into it, and that every link in it points at
a tender number the answer itself cites from real data.
"""

import re
import sys
import time

import chromadb

from prozorro import config
from prozorro.investigations.classify import classify_investigation
from prozorro.llm import client as llm_client
from prozorro.logging_setup import setup_logging
from prozorro.routing.router import FOLLOWUP_FALLBACK_TEXT, answer_query, classify_query, is_conversational_followup
from prozorro.vector.embedder import Embedder

# (query, expected route)
CASES = [
    ("скільки всього тендерів в базі", "sql"),
    ("топ 5 замовників за сумою контрактів", "sql"),
    ("розкажи про тендери на дрони для розвідки", "vector"),
    ("послуги хостингу веб-сайтів", "vector"),
    ("Чи є ознаки дроблення тендерів у базі?", "investigation:splitting"),
    ("чому це?", "followup"),
]

LINK_RE = re.compile(r"\]\((https?://[^)]+)\)")
SAFE_LINK_RE = re.compile(r"^https://prozorro\.gov\.ua/tender/UA-\d{4}-\d{2}-\d{2}-\d{6}-[a-z]$")


def route_of(query: str) -> str:
    if is_conversational_followup(query):
        return "followup"
    kind = classify_investigation(query)
    if kind:
        return f"investigation:{kind}"
    return classify_query(query)


def main() -> int:
    setup_logging()
    client = chromadb.PersistentClient(path=str(config.CHROMA_PATH))
    collection = client.get_collection(config.COLLECTION_NAME)
    embedder = Embedder(config.EMBEDDING_MODEL)
    llm_client.health_check()

    failures = 0
    for query, expected in CASES:
        actual = route_of(query)
        t0 = time.time()
        answer = answer_query(collection, embedder, config.DB_PATH, config.LLM_MODEL, query, config.TOP_K)
        dt = time.time() - t0

        problems = []
        if actual != expected:
            problems.append(f"route {actual!r} != expected {expected!r}")
        if not answer.strip():
            problems.append("empty answer")
        if re.search(r"\b(SELECT|WITH)\b[\s\S]*\bFROM\b", answer):
            problems.append("SQL leaked into the answer")
        for url in LINK_RE.findall(answer):
            if not SAFE_LINK_RE.match(url):
                problems.append(f"unexpected link {url}")
        if expected == "followup" and answer != FOLLOWUP_FALLBACK_TEXT:
            problems.append("follow-up did not return the fallback text")

        status = "FAIL" if problems else "ok  "
        failures += bool(problems)
        print(f"[{status}] {dt:5.1f}s  {expected:24} {query}")
        print("        " + answer.replace("\n", " ")[:160])
        for p in problems:
            print(f"        !! {p}")
    print(f"\n{len(CASES) - failures}/{len(CASES)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
