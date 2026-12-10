import json

import duckdb
import pandas as pd
import pytest

from prozorro.db import DatabaseBusyError
from prozorro.etl import raw_store, store, transform, update


def raw_tender(tid="t1", *, bids=None, lots=None, awards=None, contracts=None, items=None, **over):
    """A realistic-enough raw Prozorro tender."""
    base = {
        "id": tid, "tenderID": f"UA-2026-08-01-{tid}-a", "title": "Дрони", "status": "complete",
        "procurementMethod": "open", "procurementMethodType": "aboveThreshold",
        "mainProcurementCategory": "goods", "dateCreated": "2026-08-01T10:00:00+03:00",
        "dateModified": "2026-08-20T10:00:00+03:00",
        "tenderPeriod": {"startDate": "2026-08-01T10:00:00+03:00", "endDate": "2026-08-05T10:00:00+03:00"},
        "value": {"amount": 1000.0, "currency": "UAH", "valueAddedTaxIncluded": True},
        "procuringEntity": {"name": "Замовник", "kind": "defense", "identifier": {"id": "11111111"},
                            "address": {"region": "Київська область", "countryName": "Україна"}},
        "items": [{"id": "i1", "description": "Дрон", "classification": {"id": "34711000-1", "description": "Дрони"},
                   "quantity": 2}] if items is None else items,
        "bids": [] if bids is None else bids,
        "lots": [] if lots is None else lots,
        "awards": [] if awards is None else awards,
        "contracts": [] if contracts is None else contracts,
    }
    return {**base, **over}


def award(bid_id="b1", status="active", amount=900.0, scale="micro"):
    return {"id": "a1", "status": status, "date": "2026-08-10T12:00:00+03:00", "bid_id": bid_id,
            "value": {"amount": amount, "currency": "UAH"},
            "suppliers": [{"name": "ТОВ Рога", "identifier": {"id": "22222222"}, "scale": scale}]}


# ------------------------------------------------------------------ flattening
def test_tender_row_gets_timeline_and_competition_fields():
    t = raw_tender(
        awards=[award()],
        contracts=[{"id": "c1", "status": "active", "date": "2026-08-12T09:00:00+03:00",
                    "dateSigned": "2026-08-13T09:00:00+03:00", "value": {"amount": 950.0, "currency": "UAH"}}],
        lots=[{"id": "l1", "title": "Лот", "value": {"amount": 1000.0, "currency": "UAH"}}],
    )
    row = transform.flatten_tender(t, "t1.json")
    assert row["tender_period_start"] == "2026-08-01T10:00:00+03:00"
    assert row["tender_period_end"] == "2026-08-05T10:00:00+03:00"
    assert row["award_date"] == "2026-08-10T12:00:00+03:00"
    assert row["contract_date"] == "2026-08-12T09:00:00+03:00"
    assert row["contract_signed_date"] == "2026-08-13T09:00:00+03:00"
    assert row["n_lots"] == 1 and row["supplier_scale"] == "micro"


def test_missing_timeline_fields_are_none_not_errors():
    row = transform.flatten_tender(raw_tender(tenderPeriod=None), "x.json")
    assert row["tender_period_start"] is None and row["award_date"] is None
    assert row["contract_signed_date"] is None and row["n_lots"] == 0 and row["supplier_scale"] is None


def test_bids_flatten_with_winner_flag_and_hidden_values():
    t = raw_tender(
        bids=[
            {"id": "b1", "date": "2026-08-02T10:00:00+03:00", "status": "active",
             "tenderers": [{"name": "ТОВ Рога", "identifier": {"id": " 22222222"}, "scale": "micro"}],
             "value": {"amount": 900.0, "currency": "UAH"}},
            {"id": "b2", "status": "active", "submissionDate": "2026-08-03T10:00:00+03:00",
             "tenderers": [{"name": "ТОВ Копита", "identifier": {"id": "33333333"}, "scale": "large"}]},  # value hidden
        ],
        awards=[award("b1")],
    )
    rows = {r["bid_id"]: r for r in transform.flatten_bids(t, "t.json")}
    assert rows["b1"]["is_winner"] is True and rows["b1"]["amount"] == 900.0 and rows["b1"]["bidder_scale"] == "micro"
    assert rows["b2"]["is_winner"] is False and rows["b2"]["amount"] is None
    assert rows["b2"]["bid_date"] == "2026-08-03T10:00:00+03:00"  # falls back to submissionDate
    assert rows["b2"]["bidder_edrpou"] == "33333333"


def test_only_an_active_award_makes_a_winner():
    t = raw_tender(bids=[{"id": "b1", "tenderers": [{"name": "x"}]}], awards=[award("b1", status="unsuccessful")])
    assert transform.flatten_bids(t, "t.json")[0]["is_winner"] is False


def test_bid_on_several_lots_sums_the_lot_values():
    t = raw_tender(bids=[{"id": "b1", "tenderers": [{"name": "x"}], "lotValues": [
        {"value": {"amount": 100.0, "currency": "UAH"}}, {"value": {"amount": 250.0, "currency": "UAH"}}]}])
    row = transform.flatten_bids(t, "t.json")[0]
    assert row["amount"] == 350.0 and row["currency"] == "UAH"


def test_rows_without_ids_get_positional_keys_so_primary_keys_never_see_null():
    t = raw_tender(items=[{"description": "a"}, {"description": "b"}],
                   bids=[{"tenderers": []}], lots=[{"title": "L"}])
    assert [r["item_id"] for r in transform.flatten_items(t, "x")] == ["pos0", "pos1"]
    assert transform.flatten_bids(t, "x")[0]["bid_id"] == "pos0"
    assert transform.flatten_lots(t, "x")[0]["lot_id"] == "pos0"


def test_bidding_days():
    df = transform.clean_tenders(pd.DataFrame([
        {**transform.flatten_tender(raw_tender("a"), "a"), },
        {**transform.flatten_tender(raw_tender("b", tenderPeriod={"startDate": "2026-08-01T00:00:00+03:00"}), "b")},
    ]))
    days = df.set_index("tender_id")["bidding_days"]
    assert days["a"] == 4.0 and pd.isna(days["b"])


# ---------------------------------------------------------------------- schema
def fresh(tmp_path):
    con = duckdb.connect(str(tmp_path / "s.duckdb"))
    store.ensure_schema(con)
    return con


def test_ensure_schema_creates_everything_and_is_idempotent(tmp_path):
    con = duckdb.connect(str(tmp_path / "s.duckdb"))
    first = store.ensure_schema(con)
    assert len(first) == 4 and store.ensure_schema(con) == []
    for table in store.TABLES:
        assert store._has_primary_key(con, table)
    con.close()


def test_legacy_database_is_migrated_in_place_keeping_its_rows(tmp_path):
    con = duckdb.connect(str(tmp_path / "old.duckdb"))
    con.execute("CREATE TABLE tenders AS SELECT 't1' AS tender_id, 'Дрони' AS title, 5.0 AS price_deviation_pct")
    con.execute("CREATE TABLE items AS SELECT 't1' AS tender_id, 'i1' AS item_id, 'x' AS description")
    done = store.ensure_schema(con)
    assert any("migrated tenders" in d for d in done) and any("created bids" in d for d in done)
    assert con.execute("SELECT tender_id, title, price_deviation_pct, bidding_days FROM tenders").fetchall() == [
        ("t1", "Дрони", 5.0, None)]
    assert con.execute("SELECT COUNT(*) FROM items").fetchone()[0] == 1
    assert store._has_primary_key(con, "tenders") and store._has_primary_key(con, "items")
    with pytest.raises(duckdb.ConstraintException):
        con.execute("INSERT INTO tenders (tender_id) VALUES ('t1')")  # the primary key is real
    assert not [t for t in con.execute("SHOW TABLES").fetchall() if "legacy" in t[0]]
    con.close()


def test_a_missing_column_is_added_to_a_keyed_table(tmp_path):
    con = duckdb.connect(str(tmp_path / "s.duckdb"))
    store.ensure_schema(con)
    con.execute("ALTER TABLE lots DROP COLUMN currency")
    assert store.ensure_schema(con) == ["lots: added currency"]
    con.close()


# ---------------------------------------------------------------------- upsert
def rows_for(*tenders):
    t_rows, i_rows, b_rows, l_rows = [], [], [], []
    for t in tenders:
        a, b, c, d = transform.flatten_all(t, f"{t['id']}.json")
        t_rows.append(a)
        i_rows += b
        b_rows += c
        l_rows += d
    return t_rows, i_rows, b_rows, l_rows


def count(con, table, where="1=1"):
    return con.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}").fetchone()[0]


def test_upsert_inserts_then_replaces_children_together(tmp_path):
    con = fresh(tmp_path)
    v1 = raw_tender("t1", lots=[{"id": "l1"}, {"id": "l2"}], bids=[{"id": "b1", "tenderers": [{"name": "x"}]}])
    store.upsert_rows(con, *rows_for(v1))
    assert (count(con, "tenders"), count(con, "lots"), count(con, "bids"), count(con, "items")) == (1, 2, 1, 1)

    v2 = raw_tender("t1", lots=[{"id": "l1"}], bids=[], title="Дрони (змінено)")  # a lot and the bid disappeared
    store.upsert_rows(con, *rows_for(v2))
    assert (count(con, "tenders"), count(con, "lots"), count(con, "bids")) == (1, 1, 0)
    assert con.execute("SELECT title FROM tenders").fetchone()[0] == "Дрони (змінено)"
    con.close()


def test_upsert_leaves_other_tenders_alone(tmp_path):
    con = fresh(tmp_path)
    store.upsert_rows(con, *rows_for(raw_tender("t1"), raw_tender("t2", lots=[{"id": "l"}])))
    store.upsert_rows(con, *rows_for(raw_tender("t1", title="нове")))
    assert count(con, "tenders") == 2 and count(con, "lots", "tender_id = 't2'") == 1
    con.close()


def test_a_failed_upsert_changes_nothing(tmp_path):
    con = fresh(tmp_path)
    store.upsert_rows(con, *rows_for(raw_tender("t1", lots=[{"id": "l1"}])))
    bad_tenders, items, bids, lots = rows_for(raw_tender("t1", title="ПОГАНИЙ", lots=[{"id": "l9"}]))
    lots = lots + lots  # duplicate (tender_id, lot_id): violates the lots primary key, bypassing clean_lots
    t_df, i_df, b_df, _ = transform.frames_from_rows(bad_tenders, items, bids, [])
    with pytest.raises(duckdb.ConstraintException):
        store.upsert(con, t_df, i_df, b_df, pd.DataFrame(lots))
    assert con.execute("SELECT title FROM tenders").fetchone()[0] == "Дрони"          # old version intact
    assert con.execute("SELECT lot_id FROM lots").fetchall() == [("l1",)]
    con.close()


def test_upsert_of_nothing_is_a_noop(tmp_path):
    con = fresh(tmp_path)
    assert store.upsert(con, *(pd.DataFrame(),) * 4) == 0
    con.close()


def test_refresh_price_deviation_writes_values_and_nulls(tmp_path):
    con = fresh(tmp_path)
    group = [raw_tender(f"g{i}", value={"amount": 100.0}) for i in range(5)]
    group.append(raw_tender("odd", value={"amount": 100.0}, procurementMethodType="negotiation"))  # no peers
    for t in group:
        t["contracts"] = [{"id": "c", "status": "active", "value": {"amount": 300.0 if t["id"] == "g4" else 100.0}}]
    store.upsert_rows(con, *rows_for(*group))
    assert store.refresh_price_deviation(con) == 6
    dev = dict(con.execute("SELECT tender_id, price_deviation_pct FROM tenders").fetchall())
    assert dev["g0"] == 0.0 and dev["g4"] == 200.0
    assert dev["odd"] is None  # SQL NULL, not NaN
    con.close()


# ------------------------------------------------------------- rebuild from raw
@pytest.fixture
def raw_dir(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    for i in range(7):
        raw_store.write_raw(d, f"t{i}", raw_tender(f"t{i}", lots=[{"id": "l"}] * (i % 2)))
    (d / "broken.json").write_text("{not json")
    return d


def snapshot(db):
    con = duckdb.connect(str(db), read_only=True)
    try:
        return {t: con.execute(f"SELECT * FROM {t} ORDER BY ALL").fetchall() for t in store.TABLES}
    finally:
        con.close()


def test_rebuild_counts_and_survives_a_broken_file(raw_dir, tmp_path):
    out = store.build_from_raw(raw_dir, tmp_path / "db.duckdb", chunk_size=3)
    assert (out["tenders"], out["items"], out["lots"]) == (7, 7, 3)


def test_chunk_size_does_not_change_the_result(raw_dir, tmp_path):
    store.build_from_raw(raw_dir, tmp_path / "a.duckdb", chunk_size=1)
    store.build_from_raw(raw_dir, tmp_path / "b.duckdb", chunk_size=1000)
    assert snapshot(tmp_path / "a.duckdb") == snapshot(tmp_path / "b.duckdb")


def test_rebuild_is_idempotent(raw_dir, tmp_path):
    db = tmp_path / "db.duckdb"
    store.build_from_raw(raw_dir, db, chunk_size=2)
    first = snapshot(db)
    store.build_from_raw(raw_dir, db, chunk_size=2)
    assert snapshot(db) == first


def test_rebuild_of_an_empty_archive(tmp_path):
    (tmp_path / "raw").mkdir()
    assert store.build_from_raw(tmp_path / "raw", tmp_path / "db.duckdb")["tenders"] == 0


def test_rebuild_reports_a_database_that_stays_busy(raw_dir, tmp_path, monkeypatch):
    db = tmp_path / "db.duckdb"
    duckdb.connect(str(db)).close()
    holder = duckdb.connect(str(db), read_only=True)  # an in-flight reader (e.g. a user's query)
    import prozorro.db as dbmod
    monkeypatch.setattr(dbmod, "DEFAULT_DELAYS", (0.0,))
    monkeypatch.setattr(store, "connect_rw", lambda p: dbmod.connect_rw(p, delays=(0.0,)))
    try:
        with pytest.raises(DatabaseBusyError):
            store.build_from_raw(raw_dir, db)
    finally:
        holder.close()


# ------------------------------------------------------- the nightly merge path
def test_merge_into_duckdb_migrates_a_legacy_database_and_upserts(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    for tid in ("t1", "t2"):
        raw_store.write_raw(raw, tid, raw_tender(tid, bids=[{"id": "b", "tenderers": [{"name": "x"}]}]))
    monkeypatch.setattr(update, "RAW_DIR", raw)

    db = tmp_path / "legacy.duckdb"
    con = duckdb.connect(str(db))
    con.execute("CREATE TABLE tenders AS SELECT 'old' AS tender_id, 'Старий' AS title, "
                "TIMESTAMPTZ '2026-08-01 00:00:00+00' AS date_modified")
    con.execute("CREATE TABLE items AS SELECT 'old' AS tender_id, 'i' AS item_id")
    con.close()

    assert update.merge_into_duckdb(db, ["t1", "t2"]) == 2
    con = duckdb.connect(str(db), read_only=True)
    assert con.execute("SELECT COUNT(*) FROM tenders").fetchone()[0] == 3        # old row kept, two new
    assert con.execute("SELECT COUNT(*) FROM bids").fetchone()[0] == 2
    con.close()
    assert update.merge_into_duckdb(db, ["missing-from-raw"]) == 0


def test_the_sql_gate_and_schema_prompt_know_the_new_tables(tmp_path):
    from prozorro.config import ALLOWED_TABLES
    from prozorro.sql.schema import get_schema_description
    from prozorro.sql.validate import validate_sql

    assert {"bids", "lots"} <= ALLOWED_TABLES
    validate_sql("SELECT bidder_scale, COUNT(*) FROM bids GROUP BY 1")
    con = fresh(tmp_path)
    con.close()
    desc = get_schema_description(tmp_path / "s.duckdb")
    assert "`bids`" in desc and "bidder_scale" in desc and "`lots`" in desc and "bidding_days" in desc


def test_flatten_output_is_json_serialisable_for_logging():
    json.dumps(transform.flatten_tender(raw_tender(), "x"), default=str)
