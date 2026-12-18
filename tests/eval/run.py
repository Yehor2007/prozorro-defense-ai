"""Golden-query evaluation: run real questions through the real engine and check the answers.

    python -m tests.eval.run                       # everything (needs chroma + embedder + LLM)
    python -m tests.eval.run --skip-vector         # SQL / investigation / follow-up cases only
    python -m tests.eval.run --only count-total rank-region
    python -m tests.eval.run --out after.json --compare before.json

Calls a real LLM (OpenAI via LLM_PROVIDER=openai costs a few cents per full run;
Ollama is free but slow). It is the regression guard for prompt, routing and data
changes — never run from CI. See tests/eval/golden.yaml for the case format.

Expected numbers and entities come from reference SQL run against the same
database at eval time, so the set does not go stale as the data grows.
"""

import argparse
import inspect
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import duckdb
import yaml

from prozorro import config
from prozorro.llm import client as llm_client
from prozorro.logging_setup import setup_logging
from prozorro.routing import router
from tests.eval import checks as C

GOLDEN = Path(__file__).with_name("golden.yaml")
VECTOR_ROUTES = {"vector"}


# ----------------------------------------------------------------- loading
def load_cases() -> list[dict]:
    cases = yaml.safe_load(GOLDEN.read_text(encoding="utf-8"))
    ids = [c["id"] for c in cases]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate case ids: {sorted(dupes)}")
    return cases


def expected_routes(case: dict) -> list[str]:
    r = case["route"]
    return list(r) if isinstance(r, list) else [r]


# ------------------------------------------------------------ reference SQL
def ref_rows(db_path: Path, sql: str):
    """Run reference SQL read-only; retry briefly while the nightly merge holds the file lock."""
    last = None
    for delay in (0, 1, 2, 4, 8):
        time.sleep(delay)
        try:
            con = duckdb.connect(str(db_path), read_only=True)
            try:
                return con.execute(sql).fetchall()
            finally:
                con.close()
        except duckdb.IOException as e:
            last = e
    raise RuntimeError(f"reference SQL could not run: {last}")


def ref_scalar(db_path: Path, sql: str):
    rows = ref_rows(db_path, sql)
    return rows[0][0] if rows else None


# ------------------------------------------------------- route / call recording
class Recorder:
    """Wraps the router's three downstream entry points and the LLM client so we
    know which path actually answered and how many LLM calls it cost."""

    def __init__(self):
        self.route = None
        self.llm_calls = 0

    def install(self):
        rec = self

        def wrap(name, label):
            orig = getattr(router, name)

            def inner(*a, **kw):
                rec.route = label(a) if callable(label) else label
                return orig(*a, **kw)

            setattr(router, name, inner)

        wrap("answer_sql_query", "sql")
        wrap("answer_vector_query", "vector")
        wrap("run_investigation", lambda a: f"investigation:{a[0]}")
        wrap("answer_news", "news")

        orig_chat = llm_client.chat

        def counting_chat(*a, **kw):
            rec.llm_calls += 1
            return orig_chat(*a, **kw)

        llm_client.chat = counting_chat

    def reset(self):
        self.route, self.llm_calls = None, 0


# ------------------------------------------------------------------ running
def memory_supported() -> bool:
    try:
        return "history" in inspect.signature(router.answer_query).parameters
    except (TypeError, ValueError):
        return False


def build_history(case: dict):
    """Convert the YAML history into whatever type the engine expects."""
    if not case.get("history"):
        return None
    from prozorro.routing.memory import Exchange  # only reached when memory_supported()

    return [Exchange(question=h["q"], answer=h["a"]) for h in case["history"]]


def run_checks(case: dict, answer: str, route: str | None, db_path: Path) -> list[str]:
    failures: list[str] = []
    for fn in C.GENERIC_CHECKS:
        r = fn(answer)
        if not r.ok:
            failures.append(f"{fn.__name__}: {r.detail}")
    if route not in expected_routes(case):
        failures.append(f"route: took {route!r}, expected {expected_routes(case)}")

    for chk in case.get("checks", []):
        t = chk["type"]
        if t == "number_near":
            expected = ref_scalar(db_path, chk["sql"])
            r = C.check_number_near(answer, float(expected) if expected is not None else None,
                                    chk.get("tol_pct", 2.0), tuple(chk.get("scales", [1])))
        elif t == "entity":
            row = (ref_rows(db_path, chk["sql"]) or [()])[0]
            r = C.check_entity_in_answer(answer, [v for v in row if isinstance(v, str)], chk.get("prefix_chars", 35))
        elif t == "contains_any":
            r = C.check_contains_any(answer, chk["values"])
        elif t == "not_contains":
            r = C.check_not_contains(answer, chk["values"])
        elif t == "has_sources":
            r = C.check_has_sources(answer)
        elif t == "has_digit":
            r = C.check_has_digit(answer)
        elif t == "exact_fallback":
            r = C.check_exact(answer, router.FOLLOWUP_FALLBACK_TEXT)
        elif t == "sql_positive":
            v = ref_scalar(db_path, chk["sql"])
            r = C.CheckResult(bool(v and v > 0), f"reference SQL returned {v!r}")
        else:
            r = C.CheckResult(False, f"unknown check type {t!r}")
        if not r.ok:
            failures.append(f"{t}: {r.detail}")
    return failures


def unmet_requirement(requires: str | None, db_path: Path, can_memory: bool) -> str | None:
    """None when the case can run; otherwise why not (reported as 'unsupported', not a failure)."""
    if requires is None:
        return None
    if requires == "memory":
        return None if can_memory else "conversation memory not implemented in this code"
    probe = {
        "timeline": "SELECT COUNT(bidding_days) FROM tenders",   # tender-period columns filled by a rebuild
        "bids": "SELECT COUNT(*) FROM bids",
    }.get(requires)
    if probe is None:
        return f"unknown requirement {requires!r}"
    try:
        have = ref_scalar(db_path, probe)
    except Exception:
        have = 0  # table/column does not exist yet
    return None if have else f"database has no {requires} data yet (rebuild from raw: python -m prozorro.etl.store)"


def run_case(case, rec, collection, embedder, db_path, can_memory):
    query = case["query"]
    if case.get("fill"):
        query = query.format(**{k: ref_scalar(db_path, sql) for k, sql in case["fill"].items()})

    missing = unmet_requirement(case.get("requires"), db_path, can_memory)
    if missing:
        return {"status": "unsupported", "detail": missing}

    kwargs = {}
    if can_memory and case.get("history"):
        kwargs["history"] = build_history(case)

    rec.reset()
    t0 = time.time()
    try:
        answer = router.answer_query(collection, embedder, db_path, config.LLM_MODEL, query, config.TOP_K, **kwargs)
    except Exception as e:  # a crash is a failed case, not a crashed eval
        return {"status": "fail", "query": query, "route": rec.route, "seconds": round(time.time() - t0, 1),
                "llm_calls": rec.llm_calls, "failures": [f"exception: {type(e).__name__}: {e}"], "answer": ""}
    seconds = round(time.time() - t0, 1)

    route = rec.route
    if route is None and answer == router.FOLLOWUP_FALLBACK_TEXT:
        route = "followup"
    failures = run_checks(case, answer, route, db_path)
    return {"status": "pass" if not failures else "fail", "query": query, "route": route, "seconds": seconds,
            "llm_calls": rec.llm_calls, "failures": failures, "answer": answer}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", help="case ids to run")
    ap.add_argument("--skip-vector", action="store_true", help="skip cases that need the embedding model")
    ap.add_argument("--out", type=Path, help="write full results JSON here")
    ap.add_argument("--compare", type=Path, help="previous results JSON to diff against")
    args = ap.parse_args()

    setup_logging()
    cases = load_cases()
    if args.only:
        cases = [c for c in cases if c["id"] in set(args.only)]
    needs_vector = [c for c in cases if set(expected_routes(c)) & VECTOR_ROUTES]
    if args.skip_vector:
        cases = [c for c in cases if c not in needs_vector]

    collection = embedder = None
    if not args.skip_vector and needs_vector:
        import chromadb

        from prozorro.vector.embedder import Embedder

        collection = chromadb.PersistentClient(path=str(config.CHROMA_PATH)).get_collection(config.COLLECTION_NAME)
        embedder = Embedder(config.EMBEDDING_MODEL)
    llm_client.health_check()

    rec = Recorder()
    rec.install()
    can_memory = memory_supported()
    db_path = config.DB_PATH

    results: dict[str, dict] = {}
    for i, case in enumerate(cases, 1):
        res = run_case(case, rec, collection, embedder, db_path, can_memory)
        res["stretch"] = bool(case.get("stretch"))
        results[case["id"]] = res
        mark = {"pass": "ok  ", "fail": "FAIL", "unsupported": "n/a "}[res["status"]]
        extra = f"{res.get('seconds', 0):5.1f}s {res.get('llm_calls', 0)}llm" if res["status"] != "unsupported" else ""
        print(f"[{i:2}/{len(cases)}] {mark} {case['id']:34} {extra}{'  (stretch)' if res['stretch'] else ''}", flush=True)
        for f in res.get("failures", []):
            print(f"          !! {f}", flush=True)

    counted = [r for r in results.values() if r["status"] != "unsupported" and not r["stretch"]]
    passed = sum(r["status"] == "pass" for r in counted)
    total_calls = sum(r.get("llm_calls", 0) for r in results.values())
    print(f"\n{passed}/{len(counted)} gating cases passed  |  stretch: "
          f"{sum(r['status'] == 'pass' for r in results.values() if r['stretch'])}/"
          f"{sum(r['stretch'] for r in results.values())}  |  unsupported: "
          f"{sum(r['status'] == 'unsupported' for r in results.values())}  |  LLM calls: {total_calls}")

    payload = {"meta": {"when": datetime.now().isoformat(timespec="seconds"), "provider": config.LLM_PROVIDER,
                        "model": config.OPENAI_MODEL if config.LLM_PROVIDER == "openai" else config.LLM_MODEL,
                        "db_rows": ref_scalar(db_path, "SELECT COUNT(*) FROM tenders")},
               "cases": results}
    if args.out:
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.compare:
        print_diff(json.loads(args.compare.read_text(encoding="utf-8")), payload)
    return 0 if passed == len(counted) else 1


def print_diff(before: dict, after: dict) -> None:
    print("\n=== changes vs", before["meta"]["when"], "===")
    changed = 0
    for cid, new in after["cases"].items():
        old = before["cases"].get(cid)
        if old is None or old["status"] == new["status"]:
            continue
        changed += 1
        print(f"  {cid:34} {old['status']:>11} -> {new['status']}")
    if not changed:
        print("  (no status changes)")


if __name__ == "__main__":
    sys.exit(main())
