"""FR10 evidence record: annotated image, detection/OCR crops, model versions, login guard, old records."""

import json
from datetime import date

import cv2
import numpy as np
from fastapi.testclient import TestClient

from helpers import TODAY, full_ocr, make_evidence, make_spec
from packvision import vision
from packvision.api import create_app
from packvision.db import Inspection, make_session_factory
from packvision.engine import decide
from packvision.models import OcrReading
from packvision.ocr import readings_from_fields
from packvision.service import DefaultAnalyzer

SECRET = "test-secret-test-secret-test-secret"
ADMIN_PW = "admin-pass-123"


def _png_bytes(w=320, h=240):
    img = np.full((h, w, 3), 180, dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (140, 80), (40, 40, 40), 2)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


class _BoxAnalyzer:
    def analyze(self, image_id, bgr):
        ocr = [
            OcrReading(field="expiry_date", engine="rapidocr", text="12/2027", confidence=0.95, box=[20.0, 20.0, 140.0, 55.0]),
            OcrReading(field="expiry_date", engine="easyocr", text="12/2027", confidence=0.90, box=[22.0, 21.0, 138.0, 54.0]),
            OcrReading(field="batch", engine="rapidocr", text="AB1234", confidence=0.92, box=[20.0, 65.0, 120.0, 95.0]),
            OcrReading(field="batch", engine="easyocr", text="AB1234", confidence=0.88, box=[21.0, 66.0, 118.0, 94.0]),
        ]
        return make_evidence(
            image_id=image_id,
            detections=[{"label": "box_damage", "confidence": 0.40, "box": [160.0, 40.0, 280.0, 180.0]}],
            regions=[{"kind": "label", "confidence": 0.91, "box": [15.0, 15.0, 150.0, 110.0]}],
            ocr=ocr,
            model_versions={"detector": "detector_v1.pt", "damage_model": "damage_classifier_v1.npz", "ocr": "easyocr, rapidocr"},
        )


def _setup_app(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'ev.db'}"
    data_dir = tmp_path / "data"
    app = create_app(
        database_url=db_url,
        data_dir=data_dir,
        analyzer=_BoxAnalyzer(),
        secret=SECRET,
        admin_password=ADMIN_PW,
    )
    return app, db_url, data_dir


def _auth(client):
    tok = client.post("/api/auth/login", data={"username": "admin", "password": ADMIN_PW}).json()["access_token"]
    return {"Authorization": f"Bearer {tok}"}


def test_photo_inspection_saves_annotated_image_crops_and_model_versions(tmp_path):
    app, _, data_dir = _setup_app(tmp_path)
    with TestClient(app) as client:
        h = _auth(client)
        assert client.put("/api/products/TEST-SKU", json=make_spec().model_dump(mode="json"), headers=h).status_code == 200
        r = client.post(
            "/api/inspections",
            data={"sku": "TEST-SKU"},
            files={"file": ("pack.png", _png_bytes(), "image/png")},
            headers=h,
        )
        assert r.status_code == 201, r.text
        detail = r.json()
        iid = detail["id"]

        assert detail["model_versions"] == {
            "detector": "detector_v1.pt",
            "damage_model": "damage_classifier_v1.npz",
            "ocr": "easyocr, rapidocr",
        }
        assert detail["annotated_image_url"] == f"/api/inspections/{iid}/annotated"
        assert len(detail["crops"]) == 6  # 1 detection + 1 region + 4 OCR readings
        assert {c["field"] for c in detail["crops"] if c["kind"] == "ocr"} == {"expiry_date", "batch"}

        # Authenticated access succeeds and returns valid JPEGs
        ann = client.get(detail["annotated_image_url"], headers=h)
        assert ann.status_code == 200 and ann.content.startswith(b"\xff\xd8")
        for c in detail["crops"]:
            cr = client.get(c["url"], headers=h)
            assert cr.status_code == 200 and cr.content.startswith(b"\xff\xd8")

        # Files exist in data/evidence/
        assert (data_dir / f"evidence/{iid}_annotated.jpg").is_file()

        # PDF report includes model versions, crops section, and embedded images
        pdf = client.get(f"/api/inspections/{iid}/report.pdf", headers=h)
        assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
        assert b"detector_v1.pt" in pdf.content
        assert b"Evidence crops" in pdf.content
        assert b"/Subtype /Image" in pdf.content


def test_annotated_and_crop_routes_require_login(tmp_path):
    app, _, _ = _setup_app(tmp_path)
    with TestClient(app) as client:
        h = _auth(client)
        assert client.put("/api/products/TEST-SKU", json=make_spec().model_dump(mode="json"), headers=h).status_code == 200
        made = client.post(
            "/api/inspections",
            data={"sku": "TEST-SKU"},
            files={"file": ("pack.png", _png_bytes(), "image/png")},
            headers=h,
        ).json()
        iid = made["id"]

        # Unauthenticated requests must be rejected with 401
        assert client.get(f"/api/inspections/{iid}/image").status_code == 401
        assert client.get(f"/api/inspections/{iid}/annotated").status_code == 401
        assert client.get(f"/api/inspections/{iid}/crops/0").status_code == 401

        # Tampered token must also be rejected
        bad = {"Authorization": "Bearer not-a-valid-token"}
        assert client.get(f"/api/inspections/{iid}/annotated", headers=bad).status_code == 401
        assert client.get(f"/api/inspections/{iid}/crops/0", headers=bad).status_code == 401


def test_old_database_records_without_evidence_files_still_open(tmp_path):
    app, db_url, _ = _setup_app(tmp_path)
    with TestClient(app) as client:
        h = _auth(client)
        spec = make_spec()
        assert client.put("/api/products/TEST-SKU", json=spec.model_dump(mode="json"), headers=h).status_code == 200

        # Insert an old-style inspection row directly (no model_versions, no annotated_image_path, no crops, no OCR boxes)
        old_ev = make_evidence(ocr=full_ocr())
        old_ev_dict = json.loads(old_ev.model_dump_json())
        for k in ("model_versions", "annotated_image_path", "crops"):
            old_ev_dict.pop(k, None)
        for o in old_ev_dict["ocr"]:
            o.pop("box", None)
        dec = decide(spec, old_ev, today=TODAY)

        sessions = make_session_factory(db_url)
        with sessions() as s:
            row = Inspection(
                sku="TEST-SKU",
                outcome=dec.outcome.value,
                summary=dec.summary,
                decision_json=dec.model_dump_json(),
                evidence_json=json.dumps(old_ev_dict),
                thresholds_version=dec.thresholds_version,
                image_path=None,
                created_by="admin",
                review_status="not_needed",
            )
            s.add(row)
            s.commit()
            old_id = row.id

        # Detail opens cleanly with empty defaults
        got = client.get(f"/api/inspections/{old_id}", headers=h)
        assert got.status_code == 200
        body = got.json()
        assert body["annotated_image_url"] is None
        assert body["crops"] == []
        assert body["model_versions"] == {}

        # Missing evidence files return 404 with login, 401 without login
        assert client.get(f"/api/inspections/{old_id}/annotated").status_code == 401
        assert client.get(f"/api/inspections/{old_id}/crops/0").status_code == 401
        assert client.get(f"/api/inspections/{old_id}/annotated", headers=h).status_code == 404
        assert client.get(f"/api/inspections/{old_id}/crops/0", headers=h).status_code == 404

        # PDF report still renders cleanly
        pdf = client.get(f"/api/inspections/{old_id}/report.pdf", headers=h)
        assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
        assert b"not recorded" in pdf.content


def test_sideways_ocr_boxes_map_back_to_original_image_coordinates():
    # Original image is 300 wide x 100 tall; text only reads when rotated 90 deg clockwise (100 wide x 300 tall)
    wide = np.zeros((100, 300, 3), dtype=np.uint8)

    def read_boxes(bgr):
        if bgr.shape[0] > bgr.shape[1]:
            # Box in rotated image: x in [70, 90], y in [20, 80] -> original x in [20, 80], y in [10, 30]
            return [("EXP 12/2027", 0.95, [70.0, 20.0, 90.0, 80.0])]
        return []

    def engine(bgr):
        return [(t, c) for t, c, _ in read_boxes(bgr)]

    engine.read_boxes = read_boxes
    fields = vision._read_fields_with_boxes(engine, wide, orig_hw=(200, 600))
    text, conf, box = fields["expiry_date"]
    assert text == "12/2027" and conf == 0.95
    assert box == [40.0, 20.0, 160.0, 60.0]  # scaled 2x from (300x100) to (600x200)
    readings = readings_from_fields("rapidocr", fields)
    assert readings[0].box == [40.0, 20.0, 160.0, 60.0]


def test_default_analyzer_records_model_versions():
    def fake_det(bgr):
        class _R:
            names = {}
            boxes = None

        return _R()

    fake_det.model_version = "custom_det.pt"
    img = np.zeros((60, 60, 3), dtype=np.uint8)
    ev = DefaultAnalyzer(detector=fake_det, read_barcode=False).analyze("id1", img)
    assert ev.model_versions == {"detector": "custom_det.pt"}


def test_stock_scan_also_saves_annotated_image_and_crops(tmp_path):
    app, _, _ = _setup_app(tmp_path)
    with TestClient(app) as client:
        h = _auth(client)
        assert client.put("/api/products/TEST-SKU", json=make_spec().model_dump(mode="json"), headers=h).status_code == 200
        r = client.post(
            "/api/stock/scan",
            data={"sku": "TEST-SKU"},
            files={"file": ("pack.png", _png_bytes(), "image/png")},
            headers=h,
        )
        assert r.status_code == 201, r.text
        insp = r.json()["inspection"]
        assert insp["annotated_image_url"] == f"/api/inspections/{insp['id']}/annotated"
        assert len(insp["crops"]) == 6
        assert insp["model_versions"]["detector"] == "detector_v1.pt"


def test_review_ui_shows_label_crops_not_found_and_annotated_toggle():
    from packvision.api import WEB_PAGE

    html = WEB_PAGE.read_text(encoding="utf-8")
    assert "annotated_image_url" in html
    assert "Label fields read" in html
    assert '"not found"' in html
    assert "Models used" in html
