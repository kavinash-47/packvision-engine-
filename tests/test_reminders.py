"""Tests for expiry reminders: 7-day rule, expired, sold auto-close, snooze, done+audit, held, auth, supervisor setting, DB upgrade, PDF."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from helpers import full_ocr, make_evidence, make_spec
from packvision.api import create_app
from packvision.db import Inspection, Product, StockItem, make_session_factory
from packvision.inventory import add_item, read_details
from packvision.spec import SkuSpec

SECRET = "rem-test-secret-rem-test-secret-rem"
ADMIN_PW = "admin-pass-123"


class _StubAnalyzer:
    def __init__(self, expiry_text: str | None = "12/2099", outcome_review: bool = False, damaged: bool = False):
        self.expiry_text = expiry_text
        self.outcome_review = outcome_review
        self.damaged = damaged

    def analyze(self, image_id: str, bgr):
        ocr = full_ocr(expiry_date=(self.expiry_text, self.expiry_text)) if self.expiry_text else []
        return make_evidence(
            image_id=image_id,
            ocr=ocr,
            barcode={"decoded": False} if self.outcome_review else {"decoded": True, "value": "8901234567890", "symbology": "EAN13"},
            damage_score=0.90 if self.damaged else 0.01,
        )


def _setup_app(tmp_path, clock_date: list[date], analyzer=None):
    db_url = f"sqlite:///{tmp_path / 'rem.db'}"
    now_dt = lambda: datetime(clock_date[0].year, clock_date[0].month, clock_date[0].day, 9, 0, tzinfo=timezone.utc)
    app = create_app(
        database_url=db_url,
        data_dir=tmp_path / "data",
        analyzer=analyzer or _StubAnalyzer(),
        secret=SECRET,
        admin_password=ADMIN_PW,
        today=lambda: clock_date[0],
        now=now_dt,
    )
    client = TestClient(app)
    tok = client.post("/api/auth/login", data={"username": "admin", "password": ADMIN_PW}).json()["access_token"]
    sup_h = {"Authorization": f"Bearer {tok}"}
    assert (
        client.post(
            "/api/users",
            json={"username": "op1", "password": "operator-pw-1", "role": "operator"},
            headers=sup_h,
        ).status_code
        == 201
    )
    op_tok = client.post("/api/auth/login", data={"username": "op1", "password": "operator-pw-1"}).json()["access_token"]
    op_h = {"Authorization": f"Bearer {op_tok}"}
    spec = make_spec(sku="MED-1")
    assert client.put("/api/products/MED-1", json=spec.model_dump(), headers=sup_h).status_code == 200
    return app, client, db_url, sup_h, op_h


def _png():
    import cv2
    import numpy as np

    img = np.random.default_rng(7).integers(0, 255, (160, 160, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _seed_stock(
    db_url: str,
    sku: str,
    *,
    status: str,
    expiry_date: date | None,
    batch: str = "B1",
    outcome: str = "PASS",
) -> int:
    sessions = make_session_factory(db_url)
    with sessions() as s:
        insp = Inspection(
            sku=sku,
            outcome=outcome,
            summary="seeded",
            decision_json='{"reasons": [], "checks": []}',
            evidence_json="{}",
            thresholds_version="own-photos-v1-2026-12",
            created_by="admin",
            review_status="open" if outcome == "REVIEW" else "not_needed",
        )
        s.add(insp)
        s.flush()
        item = StockItem(
            sku=sku,
            inspection_id=insp.id,
            batch=batch,
            expiry_date=expiry_date,
            status=status,
            created_by="admin",
        )
        s.add(item)
        s.commit()
        return item.id


def test_reminders_require_login_and_setting_is_supervisor_only(tmp_path):
    today_box = [date(2026, 12, 10)]
    _, client, _, sup_h, op_h = _setup_app(tmp_path, today_box)

    assert client.get("/api/reminders").status_code == 401
    assert client.post("/api/reminders/1/snooze", json={"days": 1}).status_code == 401
    assert client.post("/api/reminders/1/done", json={"action": "removed_from_shelf"}).status_code == 401
    assert client.patch("/api/products/MED-1/reminder-days", json={"reminder_days": 14}).status_code == 401

    assert client.patch("/api/products/MED-1/reminder-days", json={"reminder_days": 14}, headers=op_h).status_code == 403
    r = client.patch("/api/products/MED-1/reminder-days", json={"reminder_days": 14}, headers=sup_h)
    assert r.status_code == 200 and r.json()["reminder_days"] == 14


def test_reminder_window_boundaries_expired_and_held_damaged_exclusion(tmp_path):
    today_box = [date(2026, 12, 10)]
    _, client, db_url, _, op_h = _setup_app(tmp_path, today_box)

    # 7 days left -> reminder created
    id_7 = _seed_stock(db_url, "MED-1", status="sellable", expiry_date=date(2026, 12, 17), batch="D7")
    # 8 days left -> NO reminder
    id_8 = _seed_stock(db_url, "MED-1", status="sellable", expiry_date=date(2026, 12, 18), batch="D8")
    # already expired -> reminder created
    id_exp = _seed_stock(db_url, "MED-1", status="sellable", expiry_date=date(2026, 12, 8), batch="EXP")
    # held (unconfirmed/unknown expiry) and damaged -> NO sellable reminder, held counted separately
    _seed_stock(db_url, "MED-1", status="held", expiry_date=None, batch="HELD1")
    _seed_stock(db_url, "MED-1", status="held", expiry_date=date(2026, 12, 12), batch="HELD2", outcome="REVIEW")
    _seed_stock(db_url, "MED-1", status="damaged", expiry_date=date(2026, 12, 11), batch="DMG1", outcome="FAIL")

    res = client.get("/api/reminders", headers=op_h).json()
    assert res["open_count"] == 2
    assert res["held_unconfirmed_expiry_count"] == 2
    by_stock = {r["stock_item_id"]: r for r in res["items"]}
    assert id_7 in by_stock and by_stock[id_7]["days_left"] == 7 and by_stock[id_7]["expired"] is False
    assert id_exp in by_stock and by_stock[id_exp]["days_left"] == -2 and by_stock[id_exp]["expired"] is True
    assert id_8 not in by_stock


def test_selling_pack_auto_closes_reminder_and_stock_in_triggers_immediately(tmp_path):
    today_box = [date(2026, 12, 10)]
    # Stock-in scan yielding expiry within 7 days creates reminder immediately
    _, client, db_url, sup_h, op_h = _setup_app(tmp_path, today_box, analyzer=_StubAnalyzer(expiry_text="15/12/2026"))

    scan_r = client.post(
        "/api/stock/scan",
        data={"sku": "MED-1"},
        files={"file": ("pack.png", _png(), "image/png")},
        headers=op_h,
    )
    assert scan_r.status_code == 201
    stock_id = scan_r.json()["stock_item"]["id"]

    rems = client.get("/api/reminders", headers=op_h).json()
    assert rems["open_count"] == 1 and rems["items"][0]["stock_item_id"] == stock_id

    # Selling that pack closes the reminder automatically
    sell_r = client.post("/api/stock/sell", json={"sku": "MED-1", "quantity": 1}, headers=op_h)
    assert sell_r.status_code == 200
    rems_after = client.get("/api/reminders", headers=op_h).json()
    assert rems_after["open_count"] == 0 and rems_after["done_count"] == 1
    assert rems_after["items"][0]["action"] == "auto_closed"

    # Supervisor changing window picks up an 8-days-left pack immediately
    id_8 = _seed_stock(db_url, "MED-1", status="sellable", expiry_date=date(2026, 12, 18), batch="D8")
    assert client.patch("/api/products/MED-1/reminder-days", json={"reminder_days": 10}, headers=sup_h).status_code == 200
    rems_widened = client.get("/api/reminders", headers=op_h).json()
    assert any(r["stock_item_id"] == id_8 and r["status"] == "open" for r in rems_widened["items"])


def test_snooze_reopens_on_date_and_done_records_audit_trail(tmp_path):
    today_box = [date(2026, 12, 10)]
    _, client, db_url, _, op_h = _setup_app(tmp_path, today_box)
    _seed_stock(db_url, "MED-1", status="sellable", expiry_date=date(2026, 12, 15), batch="SNZ")

    r1 = client.get("/api/reminders", headers=op_h).json()["items"][0]
    rid = r1["id"]

    # Snooze for 2 days (until 2026-12-12)
    s_res = client.post(f"/api/reminders/{rid}/snooze", json={"days": 2, "note": "check tomorrow"}, headers=op_h)
    assert s_res.status_code == 200 and s_res.json()["snoozed_count"] == 1

    # Advance 1 day -> still snoozed
    today_box[0] = date(2026, 12, 11)
    assert client.get("/api/reminders", headers=op_h).json()["snoozed_count"] == 1

    # Reach snooze date -> automatically reopened
    today_box[0] = date(2026, 12, 12)
    reopened = client.get("/api/reminders", headers=op_h).json()
    assert reopened["open_count"] == 1 and reopened["items"][0]["status"] == "open"

    # "other" without note is rejected
    bad_done = client.post(f"/api/reminders/{rid}/done", json={"action": "other", "note": ""}, headers=op_h)
    assert bad_done.status_code == 422

    # Done with valid action + note records user and timestamp in audit trail
    done_res = client.post(
        f"/api/reminders/{rid}/done",
        json={"action": "sold_at_discount", "note": "20% clearance shelf"},
        headers=op_h,
    )
    assert done_res.status_code == 200
    item = done_res.json()["items"][0]
    assert item["status"] == "done" and item["action"] == "sold_at_discount"
    assert item["audit"][-1]["user"] == "op1"
    assert item["audit"][-1]["action"] == "sold_at_discount"
    assert "2026-12-12" in item["audit"][-1]["created_at"]

    # Also test already-expired pack still in stock shows EXPIRED clearly in PDF
    _seed_stock(db_url, "MED-1", status="sellable", expiry_date=date(2026, 12, 10), batch="EXP-NOW")
    # Summary PDF includes the Reminders section, held count, and EXPIRED label
    pdf = client.get("/api/reports/summary.pdf", headers=op_h)
    assert pdf.status_code == 200 and b"Reminders" in pdf.content
    assert b"Held packs with an unknown or unconfirmed expiry" in pdf.content
    assert b"EXPIRED" in pdf.content and b"ago" in pdf.content


def test_old_sqlite_database_backs_up_once_upgrades_and_opens_old_rows(tmp_path):
    db_file = tmp_path / "legacy.db"
    db_url = f"sqlite:///{db_file}"
    eng = create_engine(db_url)
    spec = SkuSpec(sku="OLD-1", name="Legacy Pack")
    with eng.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE products ("
                "sku VARCHAR(64) PRIMARY KEY, name VARCHAR(200), gtin VARCHAR(14), "
                "spec_json TEXT, updated_at DATETIME)"
            )
        )
        conn.execute(
            text("INSERT INTO products (sku, name, gtin, spec_json) VALUES (:s, :n, :g, :j)"),
            {"s": "OLD-1", "n": "Legacy Pack", "g": None, "j": spec.model_dump_json()},
        )
    eng.dispose()

    fixed_now = lambda: datetime(2026, 12, 10, 9, 0, tzinfo=timezone.utc)
    app = create_app(
        database_url=db_url,
        data_dir=tmp_path / "data",
        secret=SECRET,
        admin_password=ADMIN_PW,
        today=lambda: date(2026, 12, 10),
        now=fixed_now,
    )
    backup_file = tmp_path / "legacy.db.bak"
    assert backup_file.is_file()
    bak_mtime = backup_file.stat().st_mtime_ns
    # Verify backup kept the pre-upgrade schema without reminder_days
    bak_eng = create_engine(f"sqlite:///{backup_file}")
    with bak_eng.connect() as conn:
        bak_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(products)"))}
    bak_eng.dispose()
    assert "reminder_days" not in bak_cols

    client = TestClient(app)
    tok = client.post("/api/auth/login", data={"username": "admin", "password": ADMIN_PW}).json()["access_token"]
    h = {"Authorization": f"Bearer {tok}"}

    prods = client.get("/api/products", headers=h).json()
    assert len(prods) == 1 and prods[0]["sku"] == "OLD-1" and prods[0]["reminder_days"] == 7
    detail = client.get("/api/products/OLD-1", headers=h).json()
    assert detail["reminder_days"] == 7
    assert client.get("/api/reminders", headers=h).status_code == 200

    # Re-opening an already-upgraded database does NOT create or overwrite backups
    backup_file.unlink()
    make_session_factory(db_url)
    assert not backup_file.exists()

    # And opening a brand-new DB does not create a backup either
    fresh_db = tmp_path / "fresh.db"
    make_session_factory(f"sqlite:///{fresh_db}")
    assert not (tmp_path / "fresh.db.bak").exists()
    assert bak_mtime > 0


def test_reminder_timer_stays_off_during_tests_and_does_not_block_when_enabled(tmp_path):
    import threading

    today_box = [date(2026, 12, 10)]
    app, client, _, _, op_h = _setup_app(tmp_path, today_box)
    assert app.state.reminder_timer_enabled is False
    assert not any(t.name == "packvision-reminders" for t in threading.enumerate())

    # Even if explicitly enabled with a short interval, requests remain non-blocking and shutdown stops the timer.
    now_dt = lambda: datetime(2026, 12, 10, 9, 0, tzinfo=timezone.utc)
    timed_app = create_app(
        database_url=f"sqlite:///{tmp_path / 'timed.db'}",
        data_dir=tmp_path / "data2",
        secret=SECRET,
        admin_password=ADMIN_PW,
        today=lambda: today_box[0],
        now=now_dt,
        reminder_sync_interval_seconds=0.05,
    )
    assert timed_app.state.reminder_timer_enabled is True
    with TestClient(timed_app) as tc:
        assert tc.get("/api/health").status_code == 200
        assert client.get("/api/reminders", headers=op_h).status_code == 200
