import gzip
import json
from datetime import UTC, datetime, timedelta

import duckdb
import pandas as pd

from prozorro.etl import raw_store, update
from prozorro.etl.transform import finalize_dataframes


def _tenders(rows):
    base = {
        "tender_id": "t", "cpv_main": "33100000-1", "awarded_amount": 100.0,
        "budget_amount": 100.0, "date_created": "2026-08-01", "date_modified": "2026-08-01",
        "notice_publication_date": None, "n_items": 1, "n_bids": 1, "n_awards": 1, "n_contracts": 1,
        "procurement_method_type": "belowThreshold", "supplier_edrpou": "11111111", "buyer_edrpou": "22222222",
    }
    return pd.DataFrame([{**base, **r} for r in rows])


def test_finalize_keeps_latest_version_of_duplicate_tender():
    df = _tenders([
        {"tender_id": "a", "awarded_amount": 100.0, "date_modified": "2026-08-01"},
        {"tender_id": "a", "awarded_amount": 150.0, "date_modified": "2026-08-05"},
    ])
    out, _ = finalize_dataframes(df, pd.DataFrame())
    assert len(out) == 1
    assert out.iloc[0]["awarded_amount"] == 150.0


def _group(amounts, **common):
    return [{"tender_id": f"t{i}", "awarded_amount": a, **common} for i, a in enumerate(amounts)]


def _deviation(rows):
    out, _ = finalize_dataframes(_tenders(rows), pd.DataFrame())
    return out.set_index("tender_id")["price_deviation_pct"]


def test_price_deviation_is_relative_to_the_peer_median():
    dev = _deviation(_group([100, 100, 100, 100, 300], cpv_main="AAA"))
    assert dev["t0"] == 0.0
    assert dev["t4"] == 200.0  # 300 vs median 100


def test_price_deviation_needs_at_least_five_peers():
    assert _deviation(_group([100, 100, 100, 300], cpv_main="AAA")).isna().all()


def test_price_deviation_peers_must_share_procurement_type():
    rows = _group([100, 100, 100], cpv_main="AAA", procurement_method_type="belowThreshold")
    rows += [{**r, "tender_id": f"u{i}", "procurement_method_type": "negotiation"}
             for i, r in enumerate(_group([100, 100, 5000], cpv_main="AAA"))]
    # 3 + 3 peers split over two types -> neither group reaches 5
    assert _deviation(rows).isna().all()


def test_price_deviation_peers_must_share_scope_band():
    rows = _group([100] * 5, cpv_main="AAA", n_items=1)
    rows += [{**r, "tender_id": f"k{i}"} for i, r in enumerate(_group([900], cpv_main="AAA", n_items=40))]
    dev = _deviation(rows)
    assert dev["t0"] == 0.0
    assert pd.isna(dev["k0"])  # a 40-item kit is not compared with single items


def test_price_deviation_is_capped_and_ignores_missing_awards():
    rows = _group([100, 100, 100, 100, 100, 100000], cpv_main="AAA")
    rows += [{"tender_id": "none", "awarded_amount": None, "cpv_main": "AAA"}]
    dev = _deviation(rows)
    assert dev["t5"] == 500.0  # capped, not +99,900%
    assert pd.isna(dev["none"])


def test_finalize_strips_edrpou_whitespace_so_one_company_is_one_group():
    df = _tenders([
        {"tender_id": "a", "supplier_edrpou": " 12345678"},
        {"tender_id": "b", "supplier_edrpou": "12345678\t"},
        {"tender_id": "c", "supplier_edrpou": "   "},
    ])
    out, _ = finalize_dataframes(df, pd.DataFrame())
    out = out.set_index("tender_id")
    assert out.loc["a", "supplier_edrpou"] == out.loc["b", "supplier_edrpou"] == "12345678"
    assert pd.isna(out.loc["c", "supplier_edrpou"])


def test_finalize_empty_frames_pass_through():
    t, i = finalize_dataframes(pd.DataFrame(), pd.DataFrame())
    assert t.empty and i.empty


def _db_with_last_modified(path, ts):
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE tenders (tender_id VARCHAR, date_modified TIMESTAMPTZ)")
    if ts is not None:
        con.execute("INSERT INTO tenders VALUES ('t', ?)", [ts])
    con.close()


def test_hours_since_last_sync(tmp_path):
    db = tmp_path / "x.duckdb"
    _db_with_last_modified(db, datetime.now(UTC) - timedelta(hours=10))
    assert 9.9 < update.hours_since_last_sync(db) < 10.2


def test_hours_since_last_sync_without_baseline(tmp_path):
    assert update.hours_since_last_sync(tmp_path / "missing.duckdb") is None
    empty = tmp_path / "empty.duckdb"
    _db_with_last_modified(empty, None)
    assert update.hours_since_last_sync(empty) is None


PAYLOAD = {"id": "abc", "title": "Дрони", "items": [{"description": "ж"}]}


def test_raw_store_roundtrip_and_source_name(tmp_path):
    out = raw_store.write_raw(tmp_path, "abc", PAYLOAD)
    assert out.name == "abc.json.gz"
    assert raw_store.read_raw(out) == PAYLOAD
    assert raw_store.source_name(out) == "abc.json"
    assert raw_store.raw_path(tmp_path, "abc") == out
    assert raw_store.raw_path(tmp_path, "nope") is None


def test_gz_wins_over_plain_and_listing_is_one_per_tender(tmp_path):
    (tmp_path / "abc.json").write_text(json.dumps({"id": "abc", "old": True}))
    (tmp_path / "xyz.json").write_text(json.dumps({"id": "xyz"}))
    with gzip.open(tmp_path / "abc.json.gz", "wt", encoding="utf-8") as f:
        json.dump(PAYLOAD, f)
    files = raw_store.list_raw_files(tmp_path)
    assert [p.name for p in files] == ["abc.json.gz", "xyz.json"]
    assert raw_store.raw_path(tmp_path, "abc").name == "abc.json.gz"


def test_write_raw_removes_stale_plain_copy(tmp_path):
    (tmp_path / "abc.json").write_text("{}")
    raw_store.write_raw(tmp_path, "abc", PAYLOAD)
    assert not (tmp_path / "abc.json").exists()


def test_compress_existing_is_lossless_and_removes_originals(tmp_path):
    for i in range(3):
        (tmp_path / f"t{i}.json").write_text(json.dumps({"id": f"t{i}", "pad": "x" * 2000}, indent=2))
    n, saved = raw_store.compress_existing(tmp_path)
    assert n == 3 and saved > 0
    assert list(tmp_path.glob("*.json")) == []
    assert raw_store.read_raw(tmp_path / "t1.json.gz")["id"] == "t1"


def test_compress_existing_leaves_corrupt_file_alone(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    n, _ = raw_store.compress_existing(tmp_path)
    assert n == 0 and bad.exists()


def test_helpers_accept_plain_string_directories(tmp_path):
    out = raw_store.write_raw(str(tmp_path), "abc", PAYLOAD)
    assert raw_store.raw_path(str(tmp_path), "abc") == out
    assert [p.name for p in raw_store.list_raw_files(str(tmp_path))] == ["abc.json.gz"]
