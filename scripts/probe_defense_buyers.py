"""How much of the listing is a defense buyer's? Answered from LIST pages alone.

The list endpoint can return `procuringEntity` (which carries `kind`, e.g.
'defense') for 1,000 tenders per request, so a defense-buyer share needs no detail
fetches at all — unlike the CPV/keyword filter, which needs the full tender.
Windows start at random instants per month; the monthly share is the mean of the
per-window shares (same sampling logic as scripts.probe_gap).

    python -m scripts.probe_defense_buyers --start 2024-02 --end 2026-07 --windows 4
"""

import argparse
import json
import random
import statistics
import time
from datetime import datetime, timedelta

import requests

from prozorro.etl.extract import BASE_URL
from scripts.probe_gap import month_starts, next_month, span_seconds


def fetch(at: datetime) -> list[dict]:
    for attempt in range(3):
        try:
            r = requests.get(
                f"{BASE_URL}/tenders",
                params={"offset": at.strftime("%Y-%m-%dT%H:%M:%SZ"), "limit": 1000, "opt_fields": "procuringEntity,status"},
                timeout=60,
            )
            r.raise_for_status()
            return r.json()["data"]
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
    return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-02-01")
    ap.add_argument("--end", default="2026-07-01")
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="defense_buyers.json")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows = []
    for start in month_starts(args.start, args.end):
        secs = (next_month(start) - start).total_seconds()
        shares, rates, kinds = [], [], {}
        for _ in range(args.windows):
            stubs = fetch(start + timedelta(seconds=rng.uniform(0, secs * 0.97)))
            if len(stubs) < 10:
                continue
            is_def = [(s.get("procuringEntity") or {}).get("kind") == "defense" for s in stubs]
            shares.append(sum(is_def) / len(stubs))
            rates.append(len(stubs) / span_seconds(stubs))
            for s in stubs:
                k = (s.get("procuringEntity") or {}).get("kind", "?")
                kinds[k] = kinds.get(k, 0) + 1
            time.sleep(0.15)
        listed = round(statistics.fmean(rates) * secs) if rates else 0
        share = statistics.fmean(shares) if shares else None
        rows.append({"month": start.strftime("%Y-%m"), "est_listed": listed, "defense_share": share,
                     "est_defense": round(listed * share) if share is not None else None, "kinds": kinds})
        print(f"{rows[-1]['month']}  listed≈{listed:>8,}  defense-buyer share {share:.2%}  ≈{rows[-1]['est_defense']:,}", flush=True)
    print(f"\nTOTAL listed ≈ {sum(r['est_listed'] for r in rows):,}   defense-buyer tenders ≈ {sum(r['est_defense'] or 0 for r in rows):,}")
    json.dump(rows, open(args.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
