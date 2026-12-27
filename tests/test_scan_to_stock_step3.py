"""Step 3 tests: DB upgrade keeps pre-existing products/stock approved and unchanged; Scan to Stock UI checks."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select, text

from helpers import GTIN, TODAY, make_spec
from packvision.api import WEB_PAGE, create_app
from packvision.db import Inspection, Product, StockItem, make_session_factory


def test_existing_products_and_stock_stay_approved_and_unchanged_after_upgrade(tmp_path):
    db_file = tmp_path / "pre_s2s.db"
    db_url = f"sqlite:///{db_file}"
    eng = create_engine(db_url)
    spec = make_spec(sku="OLD-MED", name="Existing Medicine", gtin=GTIN)
    with eng.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE products ("
                "sku VARCHAR(64) PRIMARY KEY, name VARCHAR(200), gtin VARCHAR(14), "
                "reminder_days INTEGER NOT NULL DEFAULT 7, spec_json TEXT, updated_at DATETIME)"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE inspections ("
                "id INTEGER PRIMARY KEY, sku VARCHAR(64), outcome VARCHAR(16), summary TEXT, "
                "decision_json TEXT, evidence_json TEXT, thresholds_version VARCHAR(128), "
                "image_path VARCHAR(500), created_by VARCHAR(64), created_at DATETIME, "
                "review_status VARCHAR(16), final_outcome VARCHAR(16))"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE stock_items ("
                "id INTEGER PRIMARY KEY, sku VARCHAR(64), inspection_id INTEGER, "
                "barcode VARCHAR(32), batch VARCHAR(64), mfg_date DATE, expiry_date DATE, "
                "mrp VARCHAR(16), status VARCHAR(12), note TEXT, created_by VARCHAR(64), "
                "created_at DATETIME, sold_by VARCHAR(64), sold_at DATETIME)"
            )
        )
        conn.execute(
            text("INSERT INTO products (sku, name, gtin, reminder_days, spec_json) VALUES (:s, :n, :g, 14, :j)"),
            {"s": "OLD-MED", "n": "Existing Medicine", "g": GTIN, "j": spec.model_dump_json()},
        )
        conn.execute(
            text(
                "INSERT INTO inspections (id, sku, outcome, summary, decision_json, evidence_json, "
                "thresholds_version, created_by, review_status) VALUES "
                "(1, 'OLD-MED', 'PASS', 'PASS', '{}', '{}', 'own-photos-v1-2026-12', 'admin', 'not_needed')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO stock_items (id, sku, inspection_id, barcode, batch, mfg_date, expiry_date, "
                "mrp, status, note, created_by) VALUES "
                "(1, 'OLD-MED', 1, :g, 'OLD01', '2026-01-01', '2027-08-31', '55.00', 'sellable', '', 'admin')"
            ),
            {"g": GTIN},
        )
    eng.dispose()

    sessions = make_session_factory(db_url)
    assert db_file.with_name("pre_s2s.db.bak").is_file()

    with sessions() as s:
        prod = s.get(Product, "OLD-MED")
        assert prod is not None
        assert prod.approved is True
        assert prod.name == "Existing Medicine"
        assert prod.gtin == GTIN
        assert prod.reminder_days == 14

        item = s.get(StockItem, 1)
        assert item is not None
        assert item.status == "sellable"
        assert item.needs_approval is False
        assert item.approval_reason == ""
        assert item.approved_by is None
        assert item.approved_at is None
        assert item.batch == "OLD01"
        assert item.expiry_date == date(2027, 8, 31)
        assert item.mrp == "55.00"


def test_scan_to_stock_web_screen_elements_and_security():
    page = Path(WEB_PAGE).read_text(encoding="utf-8")

    # Security: never turn text into markup or call external sites
    for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
        assert risky not in page, risky

    # New screen & old screens present
    for route in ("#/scantostock", "#/stockin", "#/batch", "#/inventory", "#/reminders", "#/inspect", "#/products"):
        assert route in page, route

    # Required Scan-to-Stock UI features
    assert "Reading... please wait" in page
    assert "AbortController" in page
    assert "Request timed out" in page
    assert "timeoutMs: 600000" in page
    assert "timeoutMs: 180000" not in page
    assert "stopWaitTimer" in page
    assert "validateScanFiles" in page
    assert "showScanError" in page
    assert "Skip to next pack" in page
    assert "Scan with camera" in page
    assert "Upload 1 pack photo(s)" in page
    assert "Upload many packs (1 by 1)" in page
    assert "Add another side (photo)" in page
    assert "Add another side (camera)" in page
    assert "Is everything correct?" in page
    assert "OK - Save to stock" in page
    assert "Needs approval" in page
    assert "Confirm Approve" in page
    assert "/api/scan-to-stock/preview" in page
    assert "/api/scan-to-stock/confirm" in page
    assert "/api/scan-to-stock/draft/" in page
    assert "/approve" in page


def test_preview_rejects_empty_corrupt_and_non_image_files_without_saving(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'badfiles.db'}"
    data_dir = tmp_path / "data"
    app = create_app(
        database_url=db_url,
        data_dir=data_dir,
        secret="badfile-secret-badfile-secret-badfile",
        admin_password="admin-pass-123",
        today=lambda: TODAY,
        reminder_sync_interval_seconds=0,
    )
    bad_uploads = [
        ("empty.jpg", b"", "image/jpeg", "empty"),
        ("notes.txt", b"hello world", "text/plain", "not a readable"),
        ("corrupt.jpg", b"\xff\xd8\xff\xe0broken-jpeg-data", "image/jpeg", "not a readable"),
    ]
    with TestClient(app) as client:
        tok = client.post("/api/auth/login", data={"username": "admin", "password": "admin-pass-123"}).json()["access_token"]
        headers = {"Authorization": f"Bearer {tok}"}
        for fname, payload, ctype, expected_word in bad_uploads:
            res = client.post("/api/scan-to-stock/preview", headers=headers, files={"files": (fname, payload, ctype)})
            assert res.status_code == 400
            assert expected_word in res.json()["detail"].lower()

    drafts_dir = data_dir / "scan_drafts"
    assert not drafts_dir.exists() or list(drafts_dir.iterdir()) == []
    sessions = make_session_factory(db_url)
    with sessions() as s:
        assert s.scalar(select(func.count(Product.sku))) == 0
        assert s.scalar(select(func.count(Inspection.id))) == 0
        assert s.scalar(select(func.count(StockItem.id))) == 0
