"""Step 2 tests: startup warm-up, sequential Scan-to-Stock engines, and safe both-confirmed rotation stop."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from packvision import vision


def _blank_bgr(w: int = 160, h: int = 120) -> np.ndarray:
    return np.full((h, w, 3), 240, dtype=np.uint8)


def test_load_ocr_reader_warmup_runs_one_dummy_read_per_engine(monkeypatch):
    calls: dict[str, int] = {"rapidocr": 0, "easyocr": 0}

    def make_eng(name: str):
        def _eng(_bgr):
            calls[name] += 1
            return []

        return _eng

    monkeypatch.setattr(
        vision,
        "_ENGINE_BUILDERS",
        {"rapidocr": lambda: make_eng("rapidocr"), "easyocr": lambda: make_eng("easyocr")},
    )

    reader_no_warm = vision.load_ocr_reader(("rapidocr", "easyocr"), warmup=False)
    assert reader_no_warm is not None
    assert calls == {"rapidocr": 0, "easyocr": 0}
    assert "warmup_ocr_rapidocr" not in reader_no_warm.load_timings

    reader_warm = vision.load_ocr_reader(("rapidocr", "easyocr"), warmup=True)
    assert reader_warm is not None
    assert calls == {"rapidocr": 1, "easyocr": 1}
    assert "warmup_ocr_rapidocr" in reader_warm.load_timings
    assert "warmup_ocr_easyocr" in reader_warm.load_timings


def test_scan_to_stock_runs_engines_sequentially_never_concurrently():
    img = _blank_bgr()
    lock = threading.Lock()
    active = 0
    max_active = 0

    def slow_eng(_bgr):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.03)
        with lock:
            active -= 1
        return []

    loaded = {"rapidocr": slow_eng, "easyocr": slow_eng}
    with ThreadPoolExecutor(max_workers=2) as pool:
        vision._scan_to_stock_with_engines(loaded, img, pool=pool)

    assert max_active == 1


def _all_four_lines():
    return [
        ("EXP 03/2027", 0.95),
        ("MFG 10/2025", 0.95),
        ("B.No C102506", 0.95),
        ("MRP Rs. 100.00", 0.95),
    ]


def test_early_stop_skips_remaining_rotations_only_when_all_four_confirmed_by_both():
    # Use asymmetric dimensions (200x100) so 90_cw has shape (200, 100) vs upright (100, 200)
    img = _blank_bgr(w=200, h=100)
    seen_shapes: dict[str, list[tuple[int, int]]] = {"rapidocr": [], "easyocr": []}

    def eng_a(bgr):
        seen_shapes["rapidocr"].append(bgr.shape[:2])
        # Reads all 4 fields on 90_cw (portrait 200x100)
        return _all_four_lines() if bgr.shape[0] == 200 else []

    def eng_b(bgr):
        seen_shapes["easyocr"].append(bgr.shape[:2])
        return _all_four_lines() if bgr.shape[0] == 200 else []

    logs: list[str] = []
    readings, _, _ = vision._scan_to_stock_with_engines(
        {"rapidocr": eng_a, "easyocr": eng_b}, img, log_fn=logs.append
    )
    assert len(seen_shapes["rapidocr"]) == 2  # upright + 90_cw only
    assert len(seen_shapes["easyocr"]) == 2
    assert any("early_stop after rot=90_cw" in m for m in logs)
    assert len({(r.engine, r.field) for r in readings}) == 8


def test_does_not_skip_remaining_rotations_if_only_one_engine_found_all_four_or_conflict():
    img = _blank_bgr(w=200, h=100)
    seen_only_one: dict[str, int] = {"rapidocr": 0, "easyocr": 0}

    def eng_rapid(bgr):
        seen_only_one["rapidocr"] += 1
        return _all_four_lines() if bgr.shape[0] == 200 else []

    def eng_easy(bgr):
        seen_only_one["easyocr"] += 1
        # EasyOCR only reads on the 3rd rotation (90_ccw, call #3)
        if seen_only_one["easyocr"] == 3:
            return _all_four_lines()
        return []

    vision._scan_to_stock_with_engines({"rapidocr": eng_rapid, "easyocr": eng_easy}, img)
    # Must NOT stop at 90_cw when only RapidOCR had all 4 fields; reaches 90_ccw (3) and confirms!
    assert seen_only_one["rapidocr"] == 3
    assert seen_only_one["easyocr"] == 3

    # Now test conflict: engines disagree on expiry_date at 90_cw -> must NOT skip 90_ccw or 180
    seen_conflict = {"rapidocr": 0, "easyocr": 0}

    def eng_c1(bgr):
        seen_conflict["rapidocr"] += 1
        return _all_four_lines() if bgr.shape[0] == 200 else []

    def eng_c2(bgr):
        seen_conflict["easyocr"] += 1
        if bgr.shape[0] == 200:
            return [
                ("EXP 05/2027", 0.95),  # disagrees with 03/2027
                ("MFG 10/2025", 0.95),
                ("B.No C102506", 0.95),
                ("MRP Rs. 100.00", 0.95),
            ]
        return []

    readings, _, _ = vision._scan_to_stock_with_engines({"rapidocr": eng_c1, "easyocr": eng_c2}, img)
    assert seen_conflict["rapidocr"] == 4
    assert seen_conflict["easyocr"] == 4
    exp_vals = {r.text for r in readings if r.field == "expiry_date"}
    assert len(exp_vals) == 2


def test_read_with_regions_for_inspect_stock_in_batch_is_unchanged(monkeypatch):
    # Verify read_with_regions still detects label via rapidocr and runs others in label_first mode
    called_with_rot = []

    def rapid(bgr):
        return [("EXP 03/2027", 0.9)]

    def easy(bgr):
        called_with_rot.append(bgr.shape[:2])
        return [("EXP 03/2027", 0.9)]

    monkeypatch.setattr(vision, "_ENGINE_BUILDERS", {"rapidocr": lambda: rapid, "easyocr": lambda: easy})
    reader = vision.load_ocr_reader(("rapidocr", "easyocr"), warmup=False)
    assert reader is not None
    readings, _ = reader.read_with_regions(_blank_bgr(w=200, h=100))
    assert any(r.engine == "rapidocr" and r.field == "expiry_date" for r in readings)
    assert any(r.engine == "easyocr" and r.field == "expiry_date" for r in readings)
