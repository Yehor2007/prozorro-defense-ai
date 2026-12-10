import gzip
import json
from datetime import UTC, datetime, timedelta

import duckdb
import pandas as pd

import raw_store
import update_data
from transform_prozorro import finalize_dataframes


def _tenders(rows):
    base = {
        "tender_id": "t", "cpv_main": "33100000-1", "awarded_amount": 100.0,
        "budget_amount": 100.0, "date_created": "2026-08-01", "date_modified": "2026-08-01",
        "notice_publication_date": None, "n_items": 1, "n_bids": 1, "n_awards": 1, "n_contracts": 1,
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


def test_price_deviation_needs_a_comparable_group():
    df = _tenders([
        {"tender_id": "a", "cpv_main": "AAA", "awarded_amount": 100.0},
        {"tender_id": "b", "cpv_main": "BBB", "awarded_amount": 100.0},
        {"tender_id": "c", "cpv_main": "BBB", "awarded_amount": 300.0},
    ])
    out, _ = finalize_dataframes(df, pd.DataFrame())
    out = out.set_index("tender_id")
    assert pd.isna(out.loc["a", "price_deviation_pct"])
    assert out.loc["b", "price_deviation_pct"] == -50.0
    assert out.loc["c", "price_deviation_pct"] == 50.0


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
    assert 9.9 < update_data.hours_since_last_sync(db) < 10.2


def test_hours_since_last_sync_without_baseline(tmp_path):
    assert update_data.hours_since_last_sync(tmp_path / "missing.duckdb") is None
    empty = tmp_path / "empty.duckdb"
    _db_with_last_modified(empty, None)
    assert update_data.hours_since_last_sync(empty) is None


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
