"""Step 2 tests for Scan to Stock: preview, cancel, confirm, rotation disagreement, and supervisor Approve."""

from __future__ import annotations

from datetime import date, datetime, timezone

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from helpers import GTIN, full_ocr, make_evidence, make_spec
from packvision.api import create_app
from packvision.models import BarcodeReading, OcrReading
from packvision.service import DefaultAnalyzer
from packvision.vision import load_ocr_reader

SECRET = "s2s-step2-secret-s2s-step2-secret-s2s"
ADMIN_PW = "admin-pass-123"
TODAY = date(2026, 12, 11)


def _png(seed: int = 1, w: int = 240, h: int = 180) -> bytes:
    img = np.random.default_rng(seed).integers(40, 210, (h, w, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


class _FakeS2SAnalyzer:
    """Stub analyzer that returns per-call Evidence via analyze() and exposes last_suggested_name."""

    def __init__(self):
        self.queue: list[tuple[object, str | None]] = []
        self.last_suggested_name: str | None = None
        self.default_ev = make_evidence(
            ocr=[
                OcrReading(
                    field=r["field"],
                    engine=r["engine"],
                    text=r["text"],
                    confidence=r["confidence"],
                    box=[10.0, 10.0, 90.0, 40.0],
                )
                for r in full_ocr()
            ],
            barcode=BarcodeReading(decoded=True, value=GTIN, symbology="EAN13", box=[20.0, 50.0, 120.0, 90.0]),
            damage_score=0.01,
        )
        self.default_name = "Dolo 650 Tablets"

    def push(self, ev, suggested_name=None):
        self.queue.append((ev, suggested_name))

    def analyze(self, image_id, bgr):
        ev, name = self.queue.pop(0) if self.queue else (self.default_ev, self.default_name)
        self.last_suggested_name = name
        return ev.model_copy(update={"image_id": image_id})


def _make_client(tmp_path, analyzer=None):
    now_dt = lambda: datetime(TODAY.year, TODAY.month, TODAY.day, 10, 0, tzinfo=timezone.utc)
    app = create_app(
        database_url=f"sqlite:///{tmp_path / 's2s.db'}",
        data_dir=tmp_path / "data",
        analyzer=analyzer or _FakeS2SAnalyzer(),
        secret=SECRET,
        admin_password=ADMIN_PW,
        today=lambda: TODAY,
        now=now_dt,
    )
    return TestClient(app)


def _auth_headers(client):
    tok = client.post("/api/auth/login", data={"username": "admin", "password": ADMIN_PW}).json()["access_token"]
    sup = {"Authorization": f"Bearer {tok}"}
    client.post("/api/users", json={"username": "op1", "password": "operator-pw-1", "role": "operator"}, headers=sup)
    op_tok = client.post("/api/auth/login", data={"username": "op1", "password": "operator-pw-1"}).json()["access_token"]
    op = {"Authorization": f"Bearer {op_tok}"}
    return sup, op


def test_preview_rotation_disagreement_marks_please_check_and_saves_nothing(tmp_path, monkeypatch):
    # One photo: upright reads batch AB1234 (missing mrp so rotation runs), rotated 90 deg reads batch CD9999 + mrp.
    def rot_engine(img):
        h, w = img.shape[:2]
        if (h, w) == (180, 240):
            return [
                ("EXP 12/2027", 0.92),
                ("MFG 06/2026", 0.90),
                ("B.No AB1234", 0.91),
            ]
        if (h, w) == (240, 180):
            return [
                ("B.No CD9999", 0.90),
                ("MRP Rs. 45.00", 0.93),
            ]
        return []

    builders = __import__("packvision.vision", fromlist=["_ENGINE_BUILDERS"])._ENGINE_BUILDERS
    monkeypatch.setitem(builders, "rapidocr", lambda: rot_engine)
    monkeypatch.setitem(builders, "easyocr", lambda: rot_engine)

    ocr_reader = load_ocr_reader(("rapidocr", "easyocr"))
    analyzer = DefaultAnalyzer(ocr_reader=ocr_reader, read_barcode=False, damage_scorer=lambda _b: 0.01)

    with _make_client(tmp_path, analyzer=analyzer) as client:
        sup, op = _auth_headers(client)
        r = client.post(
            "/api/scan-to-stock/preview",
            files=[("files", ("pack.png", _png(1, w=240, h=180), "image/png"))],
            headers=op,
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["fields"]["batch"]["status"] == "please_check"
        assert body["fields"]["batch"]["value"] is None
        assert body["decision"]["outcome"] == "REVIEW"

        # Preview must save NO product, inspection, or stock.
        assert client.get("/api/products", headers=sup).json() == []
        assert client.get("/api/inspections", headers=sup).json()["total"] == 0
        assert client.get("/api/stock", headers=sup).json()["total"] == 0


def test_preview_multi_photo_and_cancel_saves_nothing(tmp_path):
    az = _FakeS2SAnalyzer()
    with _make_client(tmp_path, analyzer=az) as client:
        sup, op = _auth_headers(client)

        # Photo 1: front only (suggested name + expiry + mfg, no barcode)
        p1 = make_evidence(
            ocr=[OcrReading.model_validate(r) for r in full_ocr(skip=("batch", "mrp"))],
            barcode=BarcodeReading(decoded=False),
            damage_score=0.01,
        )
        # Photo 2: back (barcode + batch + mrp)
        p2 = make_evidence(
            ocr=[
                OcrReading(
                    field=r["field"],
                    engine=r["engine"],
                    text=r["text"],
                    confidence=r["confidence"],
                    box=[12.0, 12.0, 110.0, 44.0],
                )
                for r in full_ocr(skip=("expiry_date", "mfg_date"))
            ],
            barcode=BarcodeReading(decoded=True, value=GTIN, symbology="EAN13", box=[20.0, 50.0, 120.0, 90.0]),
            damage_score=0.02,
        )
        az.push(p1, "Crocin Advance")
        az.push(p2, None)

        r1 = client.post("/api/scan-to-stock/preview", files=[("files", ("front.png", _png(1), "image/png"))], headers=op)
        assert r1.status_code == 200
        d_id = r1.json()["draft_id"]
        assert r1.json()["fields"]["barcode"]["status"] == "not_found"

        r2 = client.post(
            "/api/scan-to-stock/preview",
            data={"draft_id": d_id},
            files=[("files", ("back.png", _png(2), "image/png"))],
            headers=op,
        )
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["photo_count"] == 2
        assert b2["suggested_name"] == "Crocin Advance"
        assert b2["decision"]["outcome"] == "PASS"
        for fname in ("barcode", "batch", "mfg_date", "expiry_date", "mrp"):
            assert b2["fields"][fname]["status"] == "confirmed"
        assert b2["fields"]["barcode"]["crop_url"]
        assert client.get(b2["fields"]["barcode"]["crop_url"], headers=op).status_code == 200

        # Cancel removes draft and saves nothing
        c = client.delete(f"/api/scan-to-stock/draft/{d_id}", headers=op)
        assert c.status_code == 200
        assert client.get(b2["fields"]["barcode"]["crop_url"], headers=op).status_code == 404
        assert client.get("/api/products", headers=sup).json() == []
        assert client.get("/api/inspections", headers=sup).json()["total"] == 0
        assert client.get("/api/stock", headers=sup).json()["total"] == 0


def test_clean_pass_confirm_goes_sellable_and_draft_cannot_save_twice_and_duplicate_warns(tmp_path):
    az = _FakeS2SAnalyzer()
    near_ev = make_evidence(
        ocr=[OcrReading.model_validate(r) for r in full_ocr(expiry_date=("06/2027", "06/2027"))],
        barcode=BarcodeReading(decoded=True, value=GTIN, symbology="EAN13", box=[20.0, 50.0, 120.0, 90.0]),
        damage_score=0.01,
    )
    with _make_client(tmp_path, analyzer=az) as client:
        sup, op = _auth_headers(client)
        assert client.put(
            "/api/products/PARA-500",
            json=make_spec(sku="PARA-500", name="Paracetamol 500", reminder_days=365).model_dump(),
            headers=sup,
        ).status_code == 200

        az.push(near_ev, "Paracetamol 500")
        prev = client.post("/api/scan-to-stock/preview", files=[("files", ("p.png", _png(1), "image/png"))], headers=op)
        assert prev.status_code == 200
        pb = prev.json()
        assert pb["matched_product"]["sku"] == "PARA-500"
        d_id = pb["draft_id"]

        conf = client.post(
            "/api/scan-to-stock/confirm",
            json={
                "draft_id": d_id,
                "sku": "PARA-500",
                "barcode": GTIN,
                "batch": "AB1234",
                "mfg_date": "2026-06-01",
                "expiry_date": "2027-06-30",
                "mrp": "45.00",
            },
            headers=op,
        )
        assert conf.status_code == 201, conf.text
        cb = conf.json()
        assert cb["inspection"]["outcome"] == "PASS"
        assert cb["stock_item"]["status"] == "sellable"
        assert cb["needs_approval"] is False

        # Shows up in Inventory and Reminders immediately
        assert client.get("/api/stock/summary", headers=op).json()["products"][0]["sellable"] == 1
        assert client.get("/api/reminders", headers=op).json()["open_count"] == 1

        # Second confirm on the same draft is blocked
        again = client.post(
            "/api/scan-to-stock/confirm",
            json={"draft_id": d_id, "sku": "PARA-500", "expiry_date": "2027-06-30"},
            headers=op,
        )
        assert again.status_code == 409 and again.json()["code"] == "already_confirmed"

        # New draft with same barcode + batch within 5 minutes triggers duplicate warning
        az.push(near_ev, "Paracetamol 500")
        prev2 = client.post("/api/scan-to-stock/preview", files=[("files", ("p2.png", _png(2), "image/png"))], headers=op).json()
        dup = client.post(
            "/api/scan-to-stock/confirm",
            json={
                "draft_id": prev2["draft_id"],
                "sku": "PARA-500",
                "barcode": GTIN,
                "batch": "AB1234",
                "mfg_date": "2026-06-01",
                "expiry_date": "2027-06-30",
                "mrp": "45.00",
            },
            headers=op,
        )
        assert dup.status_code == 409 and dup.json()["code"] == "duplicate_scan"

        # Same draft can still be confirmed after user accepts duplicate warning
        dup_ok = client.post(
            "/api/scan-to-stock/confirm",
            json={
                "draft_id": prev2["draft_id"],
                "sku": "PARA-500",
                "barcode": GTIN,
                "batch": "AB1234",
                "mfg_date": "2026-06-01",
                "expiry_date": "2027-06-30",
                "mrp": "45.00",
                "confirm_duplicate": True,
            },
            headers=op,
        )
        assert dup_ok.status_code == 201 and dup_ok.json()["stock_item"]["status"] == "sellable"


def test_new_product_and_typed_correction_stay_held_until_supervisor_approves(tmp_path):
    az = _FakeS2SAnalyzer()
    with _make_client(tmp_path, analyzer=az) as client:
        sup, op = _auth_headers(client)

        prev = client.post("/api/scan-to-stock/preview", files=[("files", ("new.png", _png(3), "image/png"))], headers=op).json()
        d_id = prev["draft_id"]
        assert prev["matched_product"] is None

        # Operator creates new product and edits batch by hand
        conf = client.post(
            "/api/scan-to-stock/confirm",
            json={
                "draft_id": d_id,
                "create_product": {"sku": "DOLO-650", "name": "Dolo 650 Tablets", "gtin": GTIN},
                "barcode": GTIN,
                "batch": "EDITED99",
                "mfg_date": "2026-06-01",
                "expiry_date": "2027-12-31",
                "mrp": "45.00",
            },
            headers=op,
        )
        assert conf.status_code == 201, conf.text
        cb = conf.json()
        assert cb["inspection"]["outcome"] == "PASS"
        assert cb["stock_item"]["status"] == "held"
        assert cb["stock_item"]["needs_approval"] is True
        assert cb["product"]["approved"] is False

        # New product requires all 4 fields, and read MRP is NOT an exact expected value yet
        prod_spec = client.get("/api/products/DOLO-650", headers=sup).json()
        fields_by_name = {f["name"]: f for f in prod_spec["text_fields"]}
        assert set(fields_by_name) == {"expiry_date", "mfg_date", "batch", "mrp"}
        assert all(f["required"] is True for f in fields_by_name.values())
        assert fields_by_name["mrp"]["expected"] is None

        item_id = cb["stock_item"]["id"]
        # Operator cannot approve
        assert client.post(f"/api/stock/{item_id}/approve", json={}, headers=op).status_code == 403

        # Supervisor approves (and optionally sets exact expected MRP)
        app_res = client.post(
            f"/api/stock/{item_id}/approve",
            json={"note": "checked physical pack", "expected_mrp": "45.00"},
            headers=sup,
        )
        assert app_res.status_code == 200, app_res.text
        ab = app_res.json()
        assert ab["status"] == "sellable"
        assert ab["needs_approval"] is False
        assert ab["approved_by"] == "admin"
        assert ab["approved_at"] is not None

        # Product approved & expected MRP updated; inspection outcome unchanged; audit logged
        prod_after = client.get("/api/products/DOLO-650", headers=sup).json()
        mrp_after = next(f for f in prod_after["text_fields"] if f["name"] == "mrp")
        assert mrp_after["expected"] == "45.00"
        insp_after = client.get(f"/api/inspections/{cb['inspection']['id']}", headers=sup).json()
        assert insp_after["outcome"] == "PASS"
        assert any(f["user"] == "admin" and "approved" in f["note"].lower() for f in insp_after["feedback"])


def test_approve_never_releases_fail_review_or_expired_and_typed_values_never_confirm_decide(tmp_path):
    az = _FakeS2SAnalyzer()
    with _make_client(tmp_path, analyzer=az) as client:
        sup, op = _auth_headers(client)
        assert client.put(
            "/api/products/MED-A",
            json=make_spec(sku="MED-A", name="Med A").model_dump(),
            headers=sup,
        ).status_code == 200
        assert client.put(
            "/api/products/MED-NOTEXT",
            json=make_spec(sku="MED-NOTEXT", name="Med NoText", text_fields=[], gtin=None).model_dump(),
            headers=sup,
        ).status_code == 200

        # 1. Missing expiry on server -> typed expiry by user does NOT make decide() PASS; stays REVIEW -> Approve blocked
        rev_ev = make_evidence(
            ocr=[OcrReading.model_validate(r) for r in full_ocr(skip=("expiry_date",))],
            barcode=BarcodeReading(decoded=True, value=GTIN),
            damage_score=0.01,
        )
        az.push(rev_ev, "Med A")
        d1 = client.post("/api/scan-to-stock/preview", files=[("files", ("r.png", _png(4), "image/png"))], headers=op).json()["draft_id"]
        c1 = client.post(
            "/api/scan-to-stock/confirm",
            json={"draft_id": d1, "sku": "MED-A", "barcode": GTIN, "batch": "AB1234", "expiry_date": "2028-01-31"},
            headers=op,
        ).json()
        assert c1["inspection"]["outcome"] == "REVIEW"
        assert c1["stock_item"]["status"] == "held"
        assert client.post(f"/api/stock/{c1['stock_item']['id']}/approve", json={}, headers=sup).status_code == 409

        # 2. Damaged pack (FAIL) -> damaged, Approve blocked
        fail_ev = make_evidence(
            ocr=[OcrReading.model_validate(r) for r in full_ocr()],
            barcode=BarcodeReading(decoded=True, value=GTIN),
            damage_score=0.90,
        )
        az.push(fail_ev, "Med A")
        d2 = client.post("/api/scan-to-stock/preview", files=[("files", ("f.png", _png(5), "image/png"))], headers=op).json()["draft_id"]
        c2 = client.post(
            "/api/scan-to-stock/confirm",
            json={"draft_id": d2, "sku": "MED-A", "barcode": GTIN, "batch": "AB9999", "expiry_date": "2028-01-31"},
            headers=op,
        ).json()
        assert c2["inspection"]["outcome"] == "FAIL"
        assert c2["stock_item"]["status"] == "damaged"
        assert client.post(f"/api/stock/{c2['stock_item']['id']}/approve", json={}, headers=sup).status_code == 409

        # 3. Typed past expiry date on a PASS pack -> never sellable and Approve blocked
        pass_ev = make_evidence(ocr=[], barcode=None, damage_score=0.01)
        az.push(pass_ev, None)
        d3 = client.post(
            "/api/scan-to-stock/preview",
            data={"sku": "MED-NOTEXT"},
            files=[("files", ("past.png", _png(6), "image/png"))],
            headers=op,
        ).json()["draft_id"]
        c3 = client.post(
            "/api/scan-to-stock/confirm",
            json={"draft_id": d3, "sku": "MED-NOTEXT", "expiry_date": "2024-01-31"},
            headers=op,
        ).json()
        assert c3["inspection"]["outcome"] == "PASS"
        assert c3["stock_item"]["status"] == "held"
        assert client.post(f"/api/stock/{c3['stock_item']['id']}/approve", json={}, headers=sup).status_code == 409
        assert client.post("/api/stock/sell", json={"sku": "MED-NOTEXT", "quantity": 1}, headers=sup).status_code == 409
        no_text_sum = next(
            r for r in client.get("/api/stock/summary", headers=sup).json()["products"] if r["sku"] == "MED-NOTEXT"
        )
        assert no_text_sum["sellable"] == 0

        # 4. RECAPTURE photo -> no stock created, cannot create a new product
        recap_ev = make_evidence(quality={"blur_score": 10, "brightness": 130, "framing_ok": True}, damage_score=0.01)
        az.push(recap_ev, None)
        d4 = client.post(
            "/api/scan-to-stock/preview",
            data={"sku": "MED-A"},
            files=[("files", ("blur.png", _png(7), "image/png"))],
            headers=op,
        ).json()["draft_id"]
        c4 = client.post("/api/scan-to-stock/confirm", json={"draft_id": d4, "sku": "MED-A"}, headers=op)
        assert c4.status_code == 201 and c4.json()["stock_item"] is None
