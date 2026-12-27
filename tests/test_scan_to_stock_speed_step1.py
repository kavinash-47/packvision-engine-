"""Step 1 tests: model loading and thread-wait timing logs (cold vs warm preview)."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from fastapi.testclient import TestClient

from helpers import TODAY
from packvision import vision
from packvision.api import create_app
from packvision.service import DefaultAnalyzer

SECRET = "speed-step1-secret-speed-step1-secret"
ADMIN_PW = "admin-pass-123"


def _sample_png_bytes() -> bytes:
    rng = np.random.default_rng(7)
    img = rng.integers(80, 140, (240, 320, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_default_analyzer_load_timings_optional_and_copied():
    plain = DefaultAnalyzer()
    assert plain.load_timings == {}

    src = {"detector": 0.42, "ocr_rapidocr": 0.55}
    with_times = DefaultAnalyzer(load_timings=src)
    src["detector"] = 99.0
    assert with_times.load_timings == {"detector": 0.42, "ocr_rapidocr": 0.55}


def test_load_ocr_reader_and_analyzer_from_env_log_model_load_timings(monkeypatch, tmp_path, caplog):
    det_file = tmp_path / "det.onnx"
    det_file.write_bytes(b"x")
    dmg_file = tmp_path / "dmg.onnx"
    dmg_file.write_bytes(b"y")

    def fake_det(path, conf=0.1):
        time.sleep(0.02)
        fn = lambda bgr: None
        fn.model_version = "fake-det.onnx"
        return fn

    def fake_dmg(path):
        time.sleep(0.02)
        return lambda bgr: 0.01

    def fake_rapid():
        time.sleep(0.02)
        return lambda bgr: [("EXP 12/2027", 0.9)]

    def fake_easy():
        time.sleep(0.02)
        return lambda bgr: [("EXP 12/2027", 0.9)]

    monkeypatch.setattr(vision, "load_detector", fake_det)
    monkeypatch.setattr("packvision.damage_model.load_damage_scorer", fake_dmg)
    monkeypatch.setattr(vision, "_ENGINE_BUILDERS", {"rapidocr": fake_rapid, "easyocr": fake_easy})

    caplog.set_level(logging.INFO, logger="packvision.vision")
    analyzer = vision.analyzer_from_env(
        {
            "PACKVISION_DETECTOR": str(det_file),
            "PACKVISION_DAMAGE_MODEL": str(dmg_file),
            "PACKVISION_OCR": "rapidocr,easyocr",
        }
    )

    load_keys = ("detector", "damage_model", "ocr_rapidocr", "ocr_easyocr", "ocr_total", "total")
    assert set(analyzer.load_timings) >= set(load_keys)
    assert all(analyzer.load_timings[k] >= 0.01 for k in load_keys)
    assert analyzer.load_timings["warmup_ocr_rapidocr"] >= 0.0
    assert analyzer.load_timings["warmup_ocr_easyocr"] >= 0.0
    assert getattr(analyzer.ocr_reader, "load_timings", {})["ocr_rapidocr"] >= 0.01
    assert any("[model-load]" in rec.message and "total=" in rec.message for rec in caplog.records)


def test_scan_to_stock_and_box_log_thread_wait_time():
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    logs_s2s: list[str] = []
    logs_box: list[str] = []

    def engine_fn(_bgr):
        return []

    loaded = {"rapidocr": engine_fn}
    with ThreadPoolExecutor(max_workers=1) as busy_pool:
        blocker = busy_pool.submit(time.sleep, 0.06)
        vision._scan_to_stock_with_engines(loaded, img, pool=busy_pool, log_fn=logs_s2s.append)
        blocker.result()

    wait_lines = [ln for ln in logs_s2s if "thread_wait=" in ln]
    assert wait_lines, f"Expected thread_wait log line in {logs_s2s}"
    wait_val = float(wait_lines[0].split("thread_wait=")[1].split("s")[0])
    assert wait_val >= 0.03

    with ThreadPoolExecutor(max_workers=1) as busy_pool:
        blocker = busy_pool.submit(time.sleep, 0.06)
        vision._read_box_with_engines(loaded, img, "batch", pool=busy_pool, log_fn=logs_box.append)
        blocker.result()

    box_wait_lines = [ln for ln in logs_box if "thread_wait=" in ln]
    assert box_wait_lines, f"Expected box thread_wait log line in {logs_box}"
    box_wait_val = float(box_wait_lines[0].split("thread_wait=")[1].split("s")[0])
    assert box_wait_val >= 0.03


def test_preview_endpoint_logs_cold_then_warm_and_model_load(tmp_path, caplog):
    class StubOcr:
        engines = ("rapidocr", "easyocr")
        mode = "full"

        def __call__(self, bgr):
            return []

        def read_scan_to_stock(self, bgr, *, log_fn=None):
            if log_fn:
                log_fn("  ocr engine=rapidocr thread_wait=0.001s")
                log_fn("  ocr engine=rapidocr rot=upright time=0.01s rows=0 fields=[]")
                log_fn("  ocr engine=rapidocr total=0.01s")
            return [], [], None

    caplog.set_level(logging.INFO, logger="packvision.api")
    analyzer = DefaultAnalyzer(
        ocr_reader=StubOcr(),
        read_barcode=False,
        load_timings={"detector": 0.12, "ocr_rapidocr": 0.34, "total": 0.46},
    )
    app = create_app(
        database_url=f"sqlite:///{tmp_path / 'step1.db'}",
        data_dir=tmp_path / "data",
        analyzer=analyzer,
        secret=SECRET,
        admin_password=ADMIN_PW,
        today=lambda: TODAY,
        reminder_sync_interval_seconds=0,
    )
    png = _sample_png_bytes()

    with TestClient(app) as client:
        tok = client.post("/api/auth/login", data={"username": "admin", "password": ADMIN_PW}).json()["access_token"]
        headers = {"Authorization": f"Bearer {tok}"}

        r1 = client.post("/api/scan-to-stock/preview", headers=headers, files={"files": ("p.png", png, "image/png")})
        assert r1.status_code == 200
        r2 = client.post("/api/scan-to-stock/preview", headers=headers, files={"files": ("p.png", png, "image/png")})
        assert r2.status_code == 200

    msgs = [rec.message for rec in caplog.records]
    assert any("startup model_load:" in m and "detector=0.12s" in m for m in msgs)
    assert any("scan_seq=1 state=cold" in m for m in msgs)
    assert any("scan_seq=2 state=warm" in m for m in msgs)
    assert any("draft_lock_wait=" in m for m in msgs)
    assert any("thread_wait=0.001s" in m for m in msgs)
