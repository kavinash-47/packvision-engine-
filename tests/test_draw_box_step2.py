"""Step 2 tests for Draw a Box to Read: coordinates after zoom/rotate, bounds rejection, auth, read-box API, and audit log."""

from __future__ import annotations

from datetime import datetime, timezone

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from helpers import GTIN, TODAY, full_ocr, make_evidence, make_spec
from packvision.api import create_app
from packvision.models import BarcodeReading, OcrReading
from packvision.service import DefaultAnalyzer
from packvision.vision import cut_and_enlarge_box, load_ocr_reader, viewer_box_to_image_box

SECRET = "draw-box-step2-secret-draw-box-step2"
ADMIN_PW = "admin-pass-123"


def _png_with_box(w: int = 640, h: int = 480, box=(120, 300, 260, 350)) -> bytes:
    # Medium-bright sharp texture background (brightness ~98) + bright textured target box (mean ~230)
    rng = np.random.default_rng(42)
    img = rng.integers(75, 115, (h, w, 3), dtype=np.uint8)
    x1, y1, x2, y2 = box
    img[y1:y2, x1:x2] = rng.integers(210, 250, (y2 - y1, x2 - x1, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


# ------------------------------------------------------------------ coordinate mapping & bounds checks


@pytest.mark.parametrize("rot", [0, 90, 180, 270])
def test_viewer_box_coordinates_after_zoom_and_rotate(rot):
    # Asymmetric image (W=800, H=600) with a bright target rectangle at [120, 40, 220, 90]
    orig_w, orig_h = 800, 600
    full = np.full((orig_h, orig_w, 3), 20, dtype=np.uint8)
    full[40:90, 120:220] = 240

    # Simulate the rotated image shown on screen at zoom = 2.5x
    zoom = 2.5
    if rot == 0:
        disp = full
    elif rot == 90:
        disp = cv2.rotate(full, cv2.ROTATE_90_CLOCKWISE)
    elif rot == 180:
        disp = cv2.rotate(full, cv2.ROTATE_180)
    else:
        disp = cv2.rotate(full, cv2.ROTATE_90_COUNTERCLOCKWISE)
    disp_h, disp_w = disp.shape[:2]

    # Locate the bright target inside the rotated viewer image
    ys, xs = np.where(disp[:, :, 0] > 200)
    vx1, vx2 = float(xs.min()) * zoom, float(xs.max() + 1) * zoom
    vy1, vy2 = float(ys.min()) * zoom, float(ys.max() + 1) * zoom

    img_box = viewer_box_to_image_box(
        vx1, vy1, vx2, vy2, disp_w * zoom, disp_h * zoom, orig_w, orig_h, rotation_deg=rot
    )
    raw_crop, enlarged, pixel_box = cut_and_enlarge_box(full, img_box, rotation_deg=rot)

    assert pixel_box == (120, 40, 220, 90)
    assert raw_crop.mean() > 235.0
    assert enlarged.mean() > 235.0


def test_cut_and_enlarge_box_rejects_empty_and_outside_boxes():
    img = np.zeros((200, 300, 3), dtype=np.uint8)

    # Empty / too small
    for bad in ([10, 10, 10, 50], [10, 10, 50, 10], [10, 10, 12, 50], [50, 10, 20, 50]):
        with pytest.raises(ValueError, match="empty|invalid|small"):
            cut_and_enlarge_box(img, bad)

    # Outside photo (pixels)
    for out in ([-10, 10, 50, 50], [10, -5, 50, 50], [250, 10, 310, 50], [10, 150, 50, 220]):
        with pytest.raises(ValueError, match="outside"):
            cut_and_enlarge_box(img, out)

    # Outside photo (normalized)
    with pytest.raises(ValueError, match="outside"):
        cut_and_enlarge_box(img, [0.8, 0.1, 1.1, 0.5], normalized=True)


# ------------------------------------------------------------------ read-box API tests


def _setup_client(tmp_path, analyzer):
    now_dt = lambda: datetime(TODAY.year, TODAY.month, TODAY.day, 11, 30, tzinfo=timezone.utc)
    app = create_app(
        database_url=f"sqlite:///{tmp_path / 'box.db'}",
        data_dir=tmp_path / "data",
        analyzer=analyzer,
        secret=SECRET,
        admin_password=ADMIN_PW,
        today=lambda: TODAY,
        now=now_dt,
    )
    return TestClient(app)


def _login_users(client):
    sup_tok = client.post("/api/auth/login", data={"username": "admin", "password": ADMIN_PW}).json()["access_token"]
    sup = {"Authorization": f"Bearer {sup_tok}"}
    for uname in ("op1", "op2"):
        client.post("/api/users", json={"username": uname, "password": "operator-pw-1", "role": "operator"}, headers=sup)
    op1 = {"Authorization": f"Bearer {client.post('/api/auth/login', data={'username': 'op1', 'password': 'operator-pw-1'}).json()['access_token']}"}
    op2 = {"Authorization": f"Bearer {client.post('/api/auth/login', data={'username': 'op2', 'password': 'operator-pw-1'}).json()['access_token']}"}
    return sup, op1, op2


def test_read_box_endpoint_saves_nothing_checks_owner_rejects_bad_boxes_and_logs_audit(tmp_path, monkeypatch):
    # Full photo OCR misses expiry_date; box OCR on bright [120, 300, 260, 350] reads 12/2027 cleanly.
    def box_aware_engine(img):
        if float(img.mean()) > 150:
            return [("12/2027", 0.94)]
        return [("MFG 06/2026", 0.92), ("B.No AB1234", 0.91), ("MRP Rs. 45.00", 0.93)]

    builders = __import__("packvision.vision", fromlist=["_ENGINE_BUILDERS"])._ENGINE_BUILDERS
    monkeypatch.setitem(builders, "rapidocr", lambda: box_aware_engine)
    monkeypatch.setitem(builders, "easyocr", lambda: box_aware_engine)

    ocr_reader = load_ocr_reader(("rapidocr", "easyocr"))
    analyzer = DefaultAnalyzer(ocr_reader=ocr_reader, read_barcode=False, damage_scorer=lambda _b: 0.01)

    with _setup_client(tmp_path, analyzer) as client:
        sup, op1, op2 = _login_users(client)
        assert client.put(
            "/api/products/BOX-MED",
            json=make_spec(sku="BOX-MED", name="Box Med", gtin=None).model_dump(),
            headers=sup,
        ).status_code == 200

        prev = client.post(
            "/api/scan-to-stock/preview",
            data={"sku": "BOX-MED"},
            files=[("files", ("pack.png", _png_with_box(), "image/png"))],
            headers=op1,
        )
        assert prev.status_code == 200, prev.text
        pb = prev.json()
        d_id = pb["draft_id"]
        assert pb["fields"]["expiry_date"]["status"] == "not_found"
        assert pb["decision"]["outcome"] == "REVIEW"

        # Unauthorized & cross-operator blocked
        box_payload = {"draft_id": d_id, "photo_index": 0, "field": "expiry_date", "box": [120, 300, 260, 350], "sku": "BOX-MED"}
        assert client.post("/api/scan-to-stock/read-box", json=box_payload).status_code == 401
        assert client.post("/api/scan-to-stock/read-box", json=box_payload, headers=op2).status_code == 403

        # Empty or outside-the-photo boxes rejected
        assert client.post("/api/scan-to-stock/read-box", json={**box_payload, "box": [-5, 10, 50, 50]}, headers=op1).status_code == 422
        assert client.post("/api/scan-to-stock/read-box", json={**box_payload, "box": [600, 10, 680, 50]}, headers=op1).status_code == 422
        assert client.post("/api/scan-to-stock/read-box", json={**box_payload, "box": [10, 10, 10, 50]}, headers=op1).status_code == 422

        # Owner reads the box -> updates ONLY expiry_date, reports elapsed_seconds, serves crop
        rb = client.post("/api/scan-to-stock/read-box", json=box_payload, headers=op1)
        assert rb.status_code == 200, rb.text
        rbb = rb.json()
        assert rbb["elapsed_seconds"] >= 0.0
        assert rbb["conflict"] is False
        assert rbb["field_state"]["status"] == "confirmed"
        assert rbb["field_state"]["value"] == "2027-12-31"
        assert rbb["field_state"]["crop_url"]
        assert client.get(rbb["field_state"]["crop_url"], headers=op1).status_code == 200
        assert rbb["decision"]["outcome"] == "PASS"

        # Supervisor can also read a box on op1's draft (e.g. product_name suggestion)
        rb_sup = client.post(
            "/api/scan-to-stock/read-box",
            json={**box_payload, "field": "product_name"},
            headers=sup,
        )
        assert rb_sup.status_code == 200

        # Still ZERO saved inspections or stock before OK/confirm!
        assert client.get("/api/inspections", headers=sup).json()["total"] == 0
        assert client.get("/api/stock", headers=sup).json()["total"] == 0

        # Confirm with a typed batch edit -> stays held awaiting approval, and logs both box draws + typed value
        conf = client.post(
            "/api/scan-to-stock/confirm",
            json={
                "draft_id": d_id,
                "sku": "BOX-MED",
                "batch": "MANUAL99",
                "mfg_date": "2026-06-01",
                "expiry_date": "2027-12-31",
                "mrp": "45.00",
            },
            headers=op1,
        )
        assert conf.status_code == 201, conf.text
        cb = conf.json()
        assert cb["stock_item"]["status"] == "held" and cb["needs_approval"] is True

        detail = client.get(f"/api/inspections/{cb['inspection']['id']}", headers=sup).json()
        notes = [(f["user"], f["note"], f["created_at"]) for f in detail["feedback"]]
        assert any(u == "op1" and "Box drawn for expiry_date" in n and t for u, n, t in notes)
        assert any(u == "admin" and "Box drawn for product_name" in n and t for u, n, t in notes)
        assert any(u == "op1" and "Typed/chosen value for batch" in n and "MANUAL99" in n and t for u, n, t in notes)

        # Already committed draft cannot be read-boxed again
        assert client.post("/api/scan-to-stock/read-box", json=box_payload, headers=op1).status_code == 409


def test_read_box_conflict_and_chosen_value_stays_held(tmp_path, monkeypatch):
    def conflict_engine(img):
        if float(img.mean()) > 150:
            return [("50.00", 0.95)]  # differs from earlier 45.00
        return [("EXP 12/2027", 0.94), ("MFG 06/2026", 0.92), ("B.No AB1234", 0.91), ("MRP Rs. 45.00", 0.93)]

    builders = __import__("packvision.vision", fromlist=["_ENGINE_BUILDERS"])._ENGINE_BUILDERS
    monkeypatch.setitem(builders, "rapidocr", lambda: conflict_engine)
    monkeypatch.setitem(builders, "easyocr", lambda: conflict_engine)

    ocr_reader = load_ocr_reader(("rapidocr", "easyocr"))
    analyzer = DefaultAnalyzer(ocr_reader=ocr_reader, read_barcode=False, damage_scorer=lambda _b: 0.01)

    with _setup_client(tmp_path, analyzer) as client:
        sup, op1, _ = _login_users(client)
        assert client.put(
            "/api/products/CONF-MED",
            json=make_spec(sku="CONF-MED", name="Conf Med", gtin=None).model_dump(),
            headers=sup,
        ).status_code == 200

        d_id = client.post(
            "/api/scan-to-stock/preview",
            data={"sku": "CONF-MED"},
            files=[("files", ("pack.png", _png_with_box(), "image/png"))],
            headers=op1,
        ).json()["draft_id"]

        rb = client.post(
            "/api/scan-to-stock/read-box",
            json={"draft_id": d_id, "photo_index": 0, "field": "mrp", "box": [120, 300, 260, 350], "sku": "CONF-MED"},
            headers=op1,
        ).json()
        assert rb["conflict"] is True
        assert rb["previous_value"] == "45.00"
        assert rb["box_value"] == "50.00"
        assert rb["choices"] == ["45.00", "50.00"]
        assert rb["field_state"]["status"] == "please_check"
        assert rb["decision"]["outcome"] == "REVIEW"

        # Another box read on the same conflicted field never clears REVIEW or hides the conflict
        rb2 = client.post(
            "/api/scan-to-stock/read-box",
            json={"draft_id": d_id, "photo_index": 0, "field": "mrp", "box": [10, 10, 80, 50], "sku": "CONF-MED"},
            headers=op1,
        ).json()
        assert rb2["conflict"] is True
        assert rb2["field_state"]["status"] == "please_check"
        assert rb2["decision"]["outcome"] == "REVIEW"

        # User picks one of the conflicting choices -> NOT confirmed, stays held
        conf = client.post(
            "/api/scan-to-stock/confirm",
            json={
                "draft_id": d_id,
                "sku": "CONF-MED",
                "batch": "AB1234",
                "mfg_date": "2026-06-01",
                "expiry_date": "2027-12-31",
                "mrp": "50.00",
            },
            headers=op1,
        ).json()
        assert conf["inspection"]["outcome"] == "REVIEW"
        assert conf["stock_item"]["status"] == "held"
