"""
Step 2 of the Prozorro Defense AI Explorer ETL pipeline.

Flattens a raw tender (as saved by the extraction step) into a `tenders` row
plus `items`, `bids` and `lots` rows, and cleans them. Writing to DuckDB —
schema, upsert, the chunked rebuild from raw files — lives in prozorro.etl.store.

Rebuild everything from the raw archive (bounded memory, any size):
    python -m prozorro.etl.store --raw-dir data/raw --db-path data/prozorro.duckdb
"""

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from prozorro.etl import raw_store

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Safe accessors — real Prozorro JSON is inconsistent: fields can be absent,
# null, empty dicts, or empty lists depending on tender status/type/stage.
# (e.g. a tender still in "active.tendering" has no awards/bids/contracts
# at all — see the sample DJI drone tender used to build this script.)
# --------------------------------------------------------------------------

def safe_get(d: dict | None, *keys, default=None):
    """Chain .get() calls safely through nested dicts that might be None."""
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
    return cur if cur is not None else default


def to_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------
# Flattening logic
# --------------------------------------------------------------------------

def pick_active_award(tender: dict) -> dict | None:
    """
    Return the most relevant award: prefer status == 'active', otherwise
    fall back to the most recent award, otherwise None — many tenders
    (e.g. anything still in 'active.tendering') have no awards yet.
    """
    awards = tender.get("awards") or []
    if not awards:
        return None
    active = [a for a in awards if a.get("status") == "active"]
    return active[-1] if active else awards[-1]


def pick_active_contract(tender: dict) -> dict | None:
    contracts = tender.get("contracts") or []
    if not contracts:
        return None
    active = [c for c in contracts if c.get("status") == "active"]
    return active[-1] if active else contracts[-1]


def flatten_tender(tender: dict, source_file: str) -> dict:
    value = tender.get("value") or {}
    buyer = tender.get("procuringEntity") or {}
    buyer_identifier = buyer.get("identifier") or {}
    buyer_address = buyer.get("address") or {}

    award = pick_active_award(tender)
    contract = pick_active_contract(tender)

    # "How real is this number" ordering: a signed contract value beats a
    # proposed award value beats the tender's own estimated budget. Any of
    # these can be missing depending on tender stage.
    awarded_amount = None
    awarded_currency = value.get("currency")
    if contract is not None:
        c_value = contract.get("value") or {}
        awarded_amount = to_float(c_value.get("amount"))
        awarded_currency = c_value.get("currency") or awarded_currency
    if awarded_amount is None and award is not None:
        a_value = award.get("value") or {}
        awarded_amount = to_float(a_value.get("amount"))
        awarded_currency = a_value.get("currency") or awarded_currency

    supplier_name, supplier_edrpou, supplier_scale = None, None, None
    if award is not None:
        suppliers = award.get("suppliers") or []
        if suppliers:
            supplier_name = suppliers[0].get("name")
            supplier_edrpou = safe_get(suppliers[0], "identifier", "id")
            supplier_scale = suppliers[0].get("scale")  # micro / small / mid / large — the SME signal

    items = tender.get("items") or []
    first_classification = safe_get(items[0] if items else {}, "classification", default={}) or {}

    return {
        "tender_id": tender.get("id"),
        "tender_number": tender.get("tenderID"),
        "title": tender.get("title"),
        "status": tender.get("status"),
        "procurement_method": tender.get("procurementMethod"),
        "procurement_method_type": tender.get("procurementMethodType"),
        "main_procurement_category": tender.get("mainProcurementCategory"),
        "date_created": tender.get("dateCreated"),
        "date_modified": tender.get("dateModified"),
        "notice_publication_date": tender.get("noticePublicationDate"),
        "cpv_main": first_classification.get("id"),
        "cpv_description": first_classification.get("description"),
        "n_items": len(items),
        "budget_amount": to_float(value.get("amount")),
        "budget_currency": value.get("currency"),
        "vat_included": value.get("valueAddedTaxIncluded"),
        "awarded_amount": awarded_amount,
        "awarded_currency": awarded_currency,
        "n_bids": len(tender.get("bids") or []),
        "n_awards": len(tender.get("awards") or []),
        "n_contracts": len(tender.get("contracts") or []),
        "supplier_name": supplier_name,
        "supplier_edrpou": supplier_edrpou,
        "buyer_name": buyer.get("name"),
        "buyer_edrpou": buyer_identifier.get("id"),
        "buyer_kind": buyer.get("kind"),  # e.g. "defense" — cleaner relevance signal than CPV/keyword guessing
        "buyer_region": buyer_address.get("region"),
        "buyer_country": buyer_address.get("countryName"),
        # --- timeline and competition detail (V19) ---
        "tender_period_start": safe_get(tender, "tenderPeriod", "startDate"),
        "tender_period_end": safe_get(tender, "tenderPeriod", "endDate"),
        "award_date": (award or {}).get("date"),
        "contract_date": (contract or {}).get("date"),
        # dateSigned is filled on only ~16% of contracts (45 of 286 in a 400-tender sample) — never assume it.
        "contract_signed_date": (contract or {}).get("dateSigned"),
        "n_lots": len(tender.get("lots") or []),
        "supplier_scale": supplier_scale,
        "source_file": source_file,
    }


def flatten_items(tender: dict, source_file: str) -> list[dict]:
    tender_id = tender.get("id")
    rows = []
    for position, item in enumerate(tender.get("items") or []):
        classification = item.get("classification") or {}
        unit = item.get("unit") or {}
        unit_value = unit.get("value") or {}  # frequently absent — Prozorro doesn't require per-unit price at tender stage
        delivery_address = item.get("deliveryAddress") or {}
        delivery_date = item.get("deliveryDate") or {}

        quantity = to_float(item.get("quantity"))
        unit_amount = to_float(unit_value.get("amount"))

        rows.append({
            "tender_id": tender_id,
            "item_id": item.get("id") or f"pos{position}",  # a primary-key part: never NULL
            "description": item.get("description"),
            "cpv": classification.get("id"),
            "cpv_description": classification.get("description"),
            "quantity": quantity,
            "unit_name": unit.get("name"),
            "unit_code": unit.get("code"),
            "unit_amount": unit_amount,        # per-unit price, only when Prozorro discloses it
            "unit_currency": unit_value.get("currency"),
            # Never silently default missing values to 0 — that would quietly
            # corrupt downstream SUM/AVG queries. Leave as None instead.
            "line_total": (unit_amount * quantity) if (unit_amount is not None and quantity is not None) else None,
            "delivery_region": delivery_address.get("region"),
            "delivery_end_date": delivery_date.get("endDate"),
            "source_file": source_file,
        })
    return rows


def _bid_amount(bid: dict) -> float | None:
    """The offered price: the bid's own value, or — for a bid expressed per lot — the
    sum of its lot values. Prozorro hides the value on some procedures until the
    auction, so None is a normal, common answer (86 of 156 bids had one)."""
    direct = to_float(safe_get(bid, "value", "amount"))
    if direct is not None:
        return direct
    lot_amounts = [to_float(safe_get(lv, "value", "amount")) for lv in bid.get("lotValues") or []]
    lot_amounts = [a for a in lot_amounts if a is not None]
    return sum(lot_amounts) if lot_amounts else None


def _bid_currency(bid: dict) -> str | None:
    direct = safe_get(bid, "value", "currency")
    if direct:
        return direct
    for lot_value in bid.get("lotValues") or []:
        currency = safe_get(lot_value, "value", "currency")
        if currency:
            return currency
    return None


def flatten_bids(tender: dict, source_file: str) -> list[dict]:
    tender_id = tender.get("id")
    winning_bids = {
        a.get("bid_id") for a in (tender.get("awards") or []) if a.get("status") == "active" and a.get("bid_id")
    }
    rows = []
    for position, bid in enumerate(tender.get("bids") or []):
        tenderers = bid.get("tenderers") or []
        first = tenderers[0] if tenderers else {}
        bid_id = bid.get("id") or f"pos{position}"
        rows.append({
            "tender_id": tender_id,
            "bid_id": bid_id,
            "bid_date": bid.get("date") or bid.get("submissionDate"),
            "bid_status": bid.get("status"),
            "bidder_name": first.get("name"),
            "bidder_edrpou": safe_get(first, "identifier", "id"),
            "bidder_scale": first.get("scale"),
            "amount": _bid_amount(bid),
            "currency": _bid_currency(bid),
            "is_winner": bid_id in winning_bids,
            "source_file": source_file,
        })
    return rows


def flatten_lots(tender: dict, source_file: str) -> list[dict]:
    tender_id = tender.get("id")
    rows = []
    for position, lot in enumerate(tender.get("lots") or []):
        rows.append({
            "tender_id": tender_id,
            "lot_id": lot.get("id") or f"pos{position}",
            "title": lot.get("title"),
            "status": lot.get("status"),
            "amount": to_float(safe_get(lot, "value", "amount")),
            "currency": safe_get(lot, "value", "currency"),
            "source_file": source_file,
        })
    return rows


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------

def load_raw_tenders(raw_dir: Path):
    """Yield (tender_dict, filename) pairs for a whole archive, skipping unparseable files."""
    files = raw_store.list_raw_files(raw_dir)
    if not files:
        logger.warning("No JSON files found in %s", raw_dir)
    yield from load_raw_tenders_from(files)


def load_raw_tenders_from(files):
    """Same, for an explicit list of raw files (a chunk)."""
    for path in files:
        try:
            raw = raw_store.read_raw(path)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError, EOFError) as e:
            logger.error("Failed to parse %s: %s — skipping", path.name, e)
            continue

        # Some dumps wrap the tender body in {"data": {...}} (raw API
        # response shape), others store the tender dict directly (as saved
        # by the extraction step). Handle both.
        tender = raw.get("data") if isinstance(raw, dict) and "data" in raw and "id" not in raw else raw

        if not isinstance(tender, dict) or "id" not in tender:
            logger.warning("Unexpected structure in %s — skipping", path.name)
            continue

        yield tender, raw_store.source_name(path)


def _clean_identifier(value):
    """Strip surrounding whitespace; an empty identifier is missing, not ''."""
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return value


# Price deviation compares a tender with its genuine peers, not with a whole CPV
# code: the old definition (vs the median of all tenders sharing the 8-digit CPV)
# put a single drone next to a multi-drone kit, which produced 718 rows below -90%
# and 806 above +1000% on the live data — noise, not signal.
MIN_PEER_GROUP = 5
MAX_DEVIATION_PCT = 500.0  # display cap: "5x the peer median or more"; use awarded_amount for exact ratios


def _scope_band(n_items) -> str:
    """Coarse tender size, the only scope signal available at tender level."""
    if pd.isna(n_items):
        return "?"
    n = int(n_items)
    return "1" if n <= 1 else "2-3" if n <= 3 else "4-10" if n <= 10 else "11+"


def compute_price_deviation(df: pd.DataFrame) -> pd.Series:
    """Percent difference between a tender's award and the median award of its
    peers: same `cpv_main`, same `procurement_method_type`, same scope band
    (`n_items`), at least MIN_PEER_GROUP awarded peers (itself included).
    NaN where there is no fair comparison — never a misleading 0%. Capped to
    [-100, MAX_DEVIATION_PCT]. Recomputed over the FULL table on every merge,
    since one new tender can move the median for every tender in its group.

    Still a coarse, tender-level proxy: it cannot tell a cheap model from an
    expensive one inside the same CPV code. The exact-item comparison lives in the
    overpricing investigation template (unit prices of the same item description)."""
    awarded = df["awarded_amount"].where(df["awarded_amount"] > 0)
    keys = [
        df["cpv_main"],
        df["procurement_method_type"].fillna("?"),
        df["n_items"].map(_scope_band).rename("scope_band"),
    ]
    grouped = awarded.groupby(keys, dropna=False)
    median = grouped.transform("median")
    size = grouped.transform("count")
    deviation = (awarded - median) / median * 100
    return deviation.where(size >= MIN_PEER_GROUP).clip(lower=-100.0, upper=MAX_DEVIATION_PCT)


DATE_COLUMNS = (
    "date_created", "date_modified", "notice_publication_date",
    "tender_period_start", "tender_period_end", "award_date", "contract_date", "contract_signed_date",
)


def clean_tenders(df: pd.DataFrame) -> pd.DataFrame:
    """dtype cleanup, identifier hygiene, dedup and the row-local derived columns.
    Everything here depends only on a tender's own row, so it is safe to run on one
    chunk at a time. (The price deviation compares a tender with its peers across
    the WHOLE table, so it is computed separately — store.refresh_price_deviation.)

    Safe to call with a mix of already-typed and raw string date columns —
    pd.to_datetime handles both in the same column."""
    if df.empty:
        return df

    for col in DATE_COLUMNS:
        if col not in df.columns:
            df[col] = None
        df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)

    for col in ("budget_amount", "awarded_amount"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ("n_items", "n_bids", "n_awards", "n_contracts", "n_lots"):
        if col not in df.columns:
            df[col] = None
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    # Drop exact duplicate tender_ids (the same tender re-fetched across separate
    # sync runs). Keep the most recently modified version.
    before = len(df)
    df = df.sort_values("date_modified").drop_duplicates(subset="tender_id", keep="last")
    if len(df) < before:
        logger.info("Dropped %d duplicate tender rows", before - len(df))

    # Identifier hygiene: the EDRPOU field is free text on the Prozorro side — 247 live
    # rows had spaces/tabs around the code, splitting ~150 suppliers into two groups.
    for col in ("supplier_edrpou", "buyer_edrpou"):
        df[col] = df[col].map(_clean_identifier)

    # How long bidders had to respond. Very short windows are a classic red flag
    # (see the planned "short bidding window" investigation); NaN when either end is missing.
    df["bidding_days"] = (df["tender_period_end"] - df["tender_period_start"]).dt.total_seconds() / 86400
    return df.reset_index(drop=True)


def clean_items(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    for col in ("quantity", "unit_amount", "line_total"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["delivery_end_date"] = pd.to_datetime(df["delivery_end_date"], errors="coerce", utc=True)
    return df.drop_duplicates(subset=["tender_id", "item_id"], keep="last").reset_index(drop=True)


def clean_bids(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df["bid_date"] = pd.to_datetime(df["bid_date"], errors="coerce", utc=True)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    for col in ("bidder_edrpou",):
        df[col] = df[col].map(_clean_identifier)
    return df.drop_duplicates(subset=["tender_id", "bid_id"], keep="last").reset_index(drop=True)


def clean_lots(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    return df.drop_duplicates(subset=["tender_id", "lot_id"], keep="last").reset_index(drop=True)


def flatten_all(tender: dict, source_file: str) -> tuple[dict, list[dict], list[dict], list[dict]]:
    """One raw tender -> (tender row, item rows, bid rows, lot rows)."""
    return (
        flatten_tender(tender, source_file),
        flatten_items(tender, source_file),
        flatten_bids(tender, source_file),
        flatten_lots(tender, source_file),
    )


def frames_from_rows(tender_rows, item_rows, bid_rows, lot_rows):
    """Flattened rows -> cleaned DataFrames, ready for store.upsert."""
    return (
        clean_tenders(pd.DataFrame(tender_rows)),
        clean_items(pd.DataFrame(item_rows)),
        clean_bids(pd.DataFrame(bid_rows)),
        clean_lots(pd.DataFrame(lot_rows)),
    )
