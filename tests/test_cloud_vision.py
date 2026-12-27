"""Tests for fast cloud vision backend, .env loading, and neutral Evidence output."""

from __future__ import annotations

import json
import numpy as np
from fastapi.testclient import TestClient

from helpers import GTIN, TODAY, make_spec
from packvision.api import create_app
from packvision.cloud_vision import CloudVisionAnalyzer, parse_env_file, resolve_cloud_api_key
from packvision.engine import decide
from packvision.models import Outcome
from packvision.scan_stock import analyze_scan_to_stock_photo, read_pack_box
from packvision.thresholds import Thresholds
from packvision.vision import analyzer_from_env


def _sample_bgr(h: int = 400, w: int = 500) -> np.ndarray:
    rng = np.random.default_rng(12)
    img = rng.integers(85, 165, (h, w, 3), dtype=np.uint8)
    img[100:260, 120:380] = 210
    return img


def _encode_png(bgr: np.ndarray) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return buf.tobytes()


def test_parse_env_and_resolve_key(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nGEMINI_API_KEY="secret-key-123"\nOTHER=val # inline\nEMPTY=\n',
        encoding="utf-8",
    )
    parsed = parse_env_file(env_file)
    assert parsed["GEMINI_API_KEY"] == "secret-key-123"
    assert parsed["OTHER"] == "val"
    assert parsed["EMPTY"] == ""

    assert resolve_cloud_api_key({"GEMINI_API_KEY": "abc"}) == "abc"
    assert resolve_cloud_api_key({"GEMINI_API_KEY": "abc", "PACKVISION_VISION": "off"}) is None
    assert resolve_cloud_api_key({"GEMINI_API_KEY": "abc", "PACKVISION_VISION": "local"}) is None
    assert resolve_cloud_api_key({"GEMINI_API_KEY": "   "}) is None


def test_cloud_analyzer_produces_standard_evidence_without_gemini_name(monkeypatch):
    monkeypatch.setattr("packvision.cloud_vision.barcode_from_image", lambda _bgr: None)

    def fake_caller(api_key, model, jpeg_bytes, prompt, schema, timeout):
        assert api_key == "test-key"
        assert len(jpeg_bytes) > 100
        return {
            "damage_score": 0.01,
            "detections": [
                {"label": "box_damage", "confidence": 0.62, "box_2d": [100, 150, 900, 850]},
            ],
            "label_region_box_2d": [200, 200, 750, 800],
            "product_name": "LUPIN PACK",
            "barcode_value": GTIN,
            "barcode_box_2d": [150, 300, 240, 700],
            "fields": {
                "expiry_date": {"text": "03/2028", "confidence": 0.99, "box_2d": [360, 240, 410, 720]},
                "mfg_date": {"text": "04/2026", "confidence": 0.98, "box_2d": [310, 240, 355, 720]},
                "batch": {"text": "AB1234", "confidence": 0.99, "box_2d": [260, 240, 305, 720]},
                "mrp": {"text": "45.00", "confidence": 0.95, "box_2d": [415, 450, 450, 720]},
            },
        }

    analyzer = CloudVisionAnalyzer(api_key="test-key", caller=fake_caller)
    bgr = _sample_bgr(400, 500)
    ev = analyzer.analyze("img_1", bgr)

    assert ev.damage_score == 0.01
    assert ev.detector_ran is True
    assert len(ev.detections) == 1
    assert ev.detections[0].label == "box_damage"
    assert ev.detections[0].box == [75.0, 40.0, 425.0, 360.0]
    assert ev.barcode is not None and ev.barcode.decoded is True and ev.barcode.value == GTIN
    assert {r.kind for r in ev.regions} == {"label", "barcode"}
    assert len(ev.ocr) == 8
    assert {r.engine for r in ev.ocr} == {"rapidocr", "easyocr"}
    assert "gemini" not in ev.model_dump_json().lower()

    spec = make_spec(gtin=GTIN)
    decision = decide(spec, ev, Thresholds(), TODAY)
    assert decision.outcome == Outcome.PASS
    assert "gemini" not in decision.model_dump_json().lower()


def test_cloud_analyzer_scan_to_stock_and_read_box(monkeypatch):
    monkeypatch.setattr("packvision.cloud_vision.barcode_from_image", lambda _bgr: None)

    def fake_caller(api_key, model, jpeg_bytes, prompt, schema, timeout):
        if "lines" in schema.get("properties", {}):
            return {"lines": [{"text": "EXP 08/2028", "confidence": 0.96}]}
        return {
            "damage_score": 0.02,
            "detections": [],
            "label_region_box_2d": [150, 150, 800, 800],
            "product_name": "DOLO 650",
            "barcode_value": None,
            "barcode_box_2d": None,
            "fields": {
                "expiry_date": {"text": None, "confidence": 0.0},
                "mfg_date": {"text": "04/2026", "confidence": 0.95, "box_2d": [300, 200, 350, 650]},
                "batch": {"text": "B99", "confidence": 0.95, "box_2d": [250, 200, 295, 650]},
                "mrp": {"text": "45.00", "confidence": 0.95, "box_2d": [410, 200, 455, 650]},
            },
        }

    analyzer = CloudVisionAnalyzer(api_key="test-key", caller=fake_caller)
    bgr = _sample_bgr(400, 500)
    pa = analyze_scan_to_stock_photo(analyzer, "s2s_1", bgr)
    assert pa.suggested_name == "DOLO 650"
    assert not any(r.field == "expiry_date" for r in pa.evidence.ocr)

    box_res = read_pack_box(analyzer, bgr, "expiry_date", [100, 100, 300, 220])
    assert box_res.status == "confirmed"
    assert box_res.value == "2028-08-31"


def test_cloud_analyzer_api_failure_returns_partial_evidence_cleanly(monkeypatch):
    monkeypatch.setattr("packvision.cloud_vision.barcode_from_image", lambda _bgr: None)

    def failing_caller(*_args, **_kwargs):
        raise RuntimeError("network timeout")

    analyzer = CloudVisionAnalyzer(api_key="test-key", caller=failing_caller)
    ev = analyzer.analyze("img_err", _sample_bgr())
    assert ev.damage_score is None
    assert ev.ocr == []
    assert "gemini" not in ev.model_dump_json().lower()


def test_api_inspect_with_cloud_analyzer(tmp_path, monkeypatch):
    monkeypatch.setattr("packvision.cloud_vision.barcode_from_image", lambda _bgr: None)

    def fake_caller(api_key, model, jpeg_bytes, prompt, schema, timeout):
        return {
            "damage_score": 0.01,
            "detections": [{"label": "box_damage", "confidence": 0.62, "box_2d": [100, 100, 900, 900]}],
            "label_region_box_2d": [200, 200, 750, 800],
            "product_name": "TEST MED",
            "barcode_value": GTIN,
            "barcode_box_2d": [120, 250, 190, 700],
            "fields": {
                "expiry_date": {"text": "03/2028", "confidence": 0.99, "box_2d": [360, 220, 420, 750]},
                "mfg_date": {"text": "04/2026", "confidence": 0.98, "box_2d": [300, 220, 355, 750]},
                "batch": {"text": "AB1234", "confidence": 0.99, "box_2d": [240, 220, 295, 750]},
                "mrp": {"text": "45.00", "confidence": 0.95, "box_2d": [430, 220, 485, 750]},
            },
        }

    analyzer = analyzer_from_env({"GEMINI_API_KEY": "test-key"})
    assert isinstance(analyzer, CloudVisionAnalyzer)
    analyzer._caller = fake_caller

    app = create_app(
        database_url=f"sqlite:///{tmp_path / 'cloud.db'}",
        data_dir=tmp_path / "data",
        analyzer=analyzer,
        secret="cloud-test-secret-cloud-test-secret",
        admin_password="admin-pass-123",
        today=lambda: TODAY,
        reminder_sync_interval_seconds=0,
    )
    png_bytes = _encode_png(_sample_bgr(400, 500))
    with TestClient(app) as client:
        tok = client.post("/api/auth/login", data={"username": "admin", "password": "admin-pass-123"}).json()["access_token"]
        headers = {"Authorization": f"Bearer {tok}"}
        spec = make_spec(gtin=GTIN)
        assert client.put(f"/api/products/{spec.sku}", headers=headers, json=spec.model_dump(mode="json")).status_code == 200

        res = client.post(
            "/api/inspections",
            headers=headers,
            data={"sku": spec.sku},
            files={"file": ("pack.png", png_bytes, "image/png")},
        )
        assert res.status_code == 201
        body = res.json()
        assert body["outcome"] == "PASS"
        assert body["annotated_image_url"] is not None
        assert len(body["crops"]) > 0
        assert "gemini" not in json.dumps(body).lower()
