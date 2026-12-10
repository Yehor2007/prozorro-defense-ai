"""Size the history gap without downloading it.

The Prozorro list endpoint returns only (id, dateModified) stubs; whether a tender
is defense-relevant is decided AFTER fetching its detail (prozorro.etl.extract.
is_defense_relevant). So the size of a backfill has two unknowns, estimated here:

  1. how many tenders the API lists per month — sampled, not walked: each request
     returns 1,000 consecutive stubs, whose time span gives the local rate. Windows
     start at random instants (stratified by month), and the monthly total is the
     MEAN of the per-window rates times the month's seconds. (An earlier version used
     sum(items)/sum(seconds); windows that start in quiet hours span longer and
     dominate that ratio, which underestimated the volume ~8x — caught by walking one
     real day: 17,453 listed on 2026-11-12 vs ~2,000 estimated.)
  2. what share of them passes the defense filter — a random sample of stubs from
     those same windows, fetched in full and run through is_defense_relevant.

    python -m scripts.probe_gap --start 2024-02-01 --end 2026-07-01 --out probe.json

Months listed by --calibrate are ones the database already covers in full; the
estimate for them can be compared with the real row counts to judge the method.
About 250 light list requests and a few hundred detail requests, 4 threads.
"""

import argparse
import json
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import requests

from prozorro.etl.extract import BASE_URL, fetch_tender_detail, is_defense_relevant

WINDOW = 1000


def month_starts(start: str, end: str) -> list[datetime]:
    cur = datetime.fromisoformat(start).replace(tzinfo=UTC)
    stop = datetime.fromisoformat(end).replace(tzinfo=UTC)
    out = []
    while cur < stop:
        out.append(cur)
        cur = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)
    return out


def next_month(d: datetime) -> datetime:
    return (d.replace(day=28) + timedelta(days=4)).replace(day=1)


def fetch_window(at: datetime) -> list[dict]:
    for attempt in range(3):
        try:
            r = requests.get(
                f"{BASE_URL}/tenders",
                params={"offset": at.strftime("%Y-%m-%dT%H:%M:%SZ"), "limit": WINDOW, "opt_fields": "dateModified"},
                timeout=30,
            )
            r.raise_for_status()
            return r.json()["data"]
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
    return []


def span_seconds(stubs: list[dict]) -> float:
    a = datetime.fromisoformat(stubs[0]["dateModified"])
    b = datetime.fromisoformat(stubs[-1]["dateModified"])
    return max((b - a).total_seconds(), 1.0)


def probe_month(start: datetime, samples: int, rng: random.Random) -> dict:
    end = next_month(start)
    total_secs = (end - start).total_seconds()
    rates: list[float] = []
    stubs_pool: list[str] = []
    for _ in range(samples):
        # leave room so the window (a few hours to a day) stays inside the month
        at = start + timedelta(seconds=rng.uniform(0, total_secs * 0.97))
        stubs = fetch_window(at)
        if len(stubs) < 10:
            continue
        rates.append(len(stubs) / span_seconds(stubs))
        stubs_pool.extend(s["id"] for s in stubs)
        time.sleep(0.15)
    est_listed = round(statistics.fmean(rates) * total_secs) if rates else 0
    return {"month": start.strftime("%Y-%m"), "est_listed": est_listed, "windows": len(rates),
            "ids": rng.sample(stubs_pool, min(len(stubs_pool), 150))}


def relevant(tender_id: str) -> bool | None:
    try:
        return is_defense_relevant(fetch_tender_detail(tender_id))
    except requests.RequestException:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-02-01")
    ap.add_argument("--end", default="2026-07-01")
    ap.add_argument("--calibrate", default="2026-08,2026-09,2026-10,2026-11", help="covered months, comma-separated")
    ap.add_argument("--windows", type=int, default=12, help="list samples per month")
    ap.add_argument("--details", type=int, default=100, help="detail fetches per month")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="probe.json")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    months = month_starts(args.start, args.end)
    months += [datetime.fromisoformat(m + "-01").replace(tzinfo=UTC) for m in args.calibrate.split(",") if m]
    results = []
    for m in months:
        res = probe_month(m, args.windows, rng)
        ids = res.pop("ids")[: args.details]
        with ThreadPoolExecutor(max_workers=4) as pool:
            flags = [f for f in pool.map(relevant, ids) if f is not None]
        res["sampled"] = len(flags)
        res["share"] = round(sum(flags) / len(flags), 4) if flags else None
        res["est_relevant"] = round(res["est_listed"] * res["share"]) if flags else None
        results.append(res)
        print(f"{res['month']}  listed≈{res['est_listed']:>8,}  relevant share {res['share']}  relevant≈{res['est_relevant']}", flush=True)

    gap = [r for r in results if r["month"] < args.end[:7] and r["est_relevant"] is not None]
    shares = [r["share"] for r in gap]
    print("\nGAP", args.start[:7], "→", args.end[:7])
    print(f"  listed tenders ≈ {sum(r['est_listed'] for r in gap):,}")
    print(f"  defense-relevant ≈ {sum(r['est_relevant'] for r in gap):,}  (monthly share median {statistics.median(shares):.1%})")
    json.dump(results, open(args.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
