"""Unit tests for the standalone Phase A Windows OCR trial benchmark (never imported by the app)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from tools.benchmarks import compare_windows_ocr as cwo

REPO = Path(__file__).resolve().parents[1]


def test_app_never_imports_benchmark_script():
    for py_file in (REPO / "packvision").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "compare_windows_ocr" not in text, f"{py_file} must never import compare_windows_ocr"
        assert "tools.benchmarks" not in text, f"{py_file} must never import tools.benchmarks"


def test_windows_ocr_fails_safely_when_unavailable():
    with pytest.raises(cwo.WindowsOcrUnavailableError):
        cwo.WindowsOcrSession(platform_system="Linux")

    with patch.object(cwo.shutil, "which", return_value=None):
        with pytest.raises(cwo.WindowsOcrUnavailableError):
            cwo.WindowsOcrSession(platform_system="Windows")

    fb = cwo.check_windows_ocr_safe_fallback()
    assert fb["windows_failed_safely"] is True
    assert fb["fallback_engines_loaded"] == ("rapidocr",)


def test_windows_ocr_session_parses_lines_and_closes_cleanly():
    class FakePipe:
        def __init__(self, responses):
            self._responses = list(responses)
            self.written = []

        def write(self, data):
            self.written.append(data)

        def flush(self):
            pass

        def readline(self):
            return self._responses.pop(0) if self._responses else ""

    class FakeProc:
        def __init__(self, responses):
            self.stdin = FakePipe([])
            self.stdout = FakePipe(responses)
            self.stderr = FakePipe([])
            self._rc = None

        def poll(self):
            return self._rc

        def wait(self, timeout=None):
            self._rc = 0
            return 0

        def kill(self):
            self._rc = -9

    fake = FakeProc(
        [
            '{"ready":"en-US"}\n',
            json.dumps([{"text": "EXP 03/2027", "box": [10, 20, 110, 45]}]) + "\n",
        ]
    )
    with patch.object(cwo.shutil, "which", return_value="powershell.exe"), patch.object(
        cwo.subprocess, "Popen", return_value=fake
    ):
        with cwo.WindowsOcrSession(platform_system="Windows") as sess:
            assert sess.language_tag == "en-US"
            rows = sess.read_boxes(np.zeros((40, 80, 3), dtype=np.uint8))
            assert rows == [("EXP 03/2027", 0.90, [10.0, 20.0, 110.0, 45.0])]
    assert "QUIT\n" in fake.stdin.written


def test_evaluate_engine_runs_four_rotations_flags_conflict_and_scores_csv():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    calls = 0

    def fake_reader(bgr):
        nonlocal calls
        calls += 1
        if calls == 1:
            return [("EXP 03/2027", 0.9, None), ("MFG 10/2025", 0.9, None)]
        if calls == 2:
            return [("B.No C102506", 0.9, None), ("MRP Rs. 100.00", 0.9, None)]
        return []

    res = cwo.evaluate_engine_on_full_photo("windows", fake_reader, img)
    assert calls == 4
    assert res.fields["expiry_date"] == "03/2027"
    assert res.fields["batch"] == "C102506"

    gt = {"expiry_date": "2027-03-31", "mfg_date": "2025-10-01", "batch": "C102506", "mrp": "120.00"}
    right, wrong, missed, statuses = cwo.score_against_csv(res.fields, gt)
    assert right == 3
    assert wrong == 1
    assert missed == 0
    assert statuses["mrp"] == "wrong"

    # Cross-rotation conflict must never be collapsed to one value
    conflict_calls = 0

    def conflict_reader(_bgr):
        nonlocal conflict_calls
        conflict_calls += 1
        if conflict_calls == 1:
            return [("EXP 03/2027", 0.9, None)]
        if conflict_calls == 2:
            return [("EXP 05/2027", 0.9, None)]
        return []

    res_conf = cwo.evaluate_engine_on_full_photo("windows", conflict_reader, img)
    assert "expiry_date" in res_conf.conflicts
    assert res_conf.fields["expiry_date"].startswith("CONFLICT(")
    r2, w2, m2, _ = cwo.score_against_csv(res_conf.fields, gt)
    assert (r2, w2, m2) == (0, 1, 3)


def test_default_practice_photos_exclude_final_test_and_disclaimer_is_clear():
    gt = cwo.load_strip_ground_truth(REPO / "tools" / "strip_ground_truth.csv")
    photos = cwo.default_practice_photos(REPO, gt)
    assert len(photos) == 13
    assert all("final_test" not in str(p).lower() for p in photos)
    low = cwo.AI_GT_DISCLAIMER.lower()
    assert "read by ai" in low and "not checked by a person" in low and "not an accuracy" in low


def test_windows_ocr_session_handles_registered_symbol_and_bad_bytes():
    assert "UTF8Encoding" in cwo._PS_WORKER
    assert "[Console]::OutputEncoding" in cwo._PS_WORKER
    assert "[Console]::InputEncoding" in cwo._PS_WORKER

    raw_bytes = (
        b'{"ready":"en-US"}\n'
        + json.dumps([{"text": "Etoshine\u00ae 60", "box": [1, 2, 3, 4]}], ensure_ascii=False).encode("utf-8")
        + b"\n"
        + b'[{"text":"Brand\xae","box":[5,6,7,8]}]\n'
    )
    popen_kwargs = {}

    class BytesProc:
        def __init__(self, **_kw):
            self.stdin = io.StringIO()
            self.stdout = io.TextIOWrapper(io.BytesIO(raw_bytes), encoding="utf-8", errors=_kw.get("errors", "strict"))
            self.stderr = io.StringIO()
            self._rc = None

        def poll(self):
            return self._rc

        def wait(self, timeout=None):
            self._rc = 0
            return 0

        def kill(self):
            self._rc = -9

    def fake_popen(_cmd, **kw):
        popen_kwargs.update(kw)
        return BytesProc(**kw)

    with patch.object(cwo.shutil, "which", return_value="powershell.exe"), patch.object(
        cwo.subprocess, "Popen", side_effect=fake_popen
    ):
        with cwo.WindowsOcrSession(platform_system="Windows") as sess:
            assert popen_kwargs["encoding"] == "utf-8"
            assert popen_kwargs["errors"] == "replace"
            r1 = sess.read_boxes(np.zeros((40, 80, 3), dtype=np.uint8))
            assert r1[0][0] == "Etoshine\u00ae 60"
            r2 = sess.read_boxes(np.zeros((40, 80, 3), dtype=np.uint8))
            assert r2[0][0].startswith("Brand")


def test_pick_scout_rotations_keeps_all_label_rotations_and_falls_back_to_all_four():
    from datetime import date
    from packvision.models import OcrReading
    from packvision.thresholds import Thresholds

    # Asymmetric image (200x100): upright & 90_cw have label words; 90_ccw & 180 do not
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    call_idx = 0

    def scout_reader(_bgr):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return [("MFG 10/2025", 0.9, [10.0, 10.0, 80.0, 30.0])]
        if call_idx == 2:
            return [("EXP 03/2027", 0.9, [10.0, 10.0, 80.0, 30.0])]
        return [("Paracetamol IP", 0.9, [10.0, 10.0, 80.0, 30.0])]

    picked, fb, _dt, _rows, anchors, all_boxes = cwo.pick_scout_rotations(scout_reader, img, (100, 200))
    assert fb is False
    assert picked == ["upright", "90_cw"]
    assert anchors and all_boxes

    # Words like Capsules / Excipients / Plot must not falsely match Rs / Exp / Lot
    assert cwo.detect_label_words_in_rows([("Capsules Excipients Plot No 7", 0.9, None)]) is False
    assert cwo.detect_label_words_in_rows([("Rs. 125.00", 0.9, None)]) is True

    # When scout finds no label keywords/fields anywhere, fall back to all 4 rotations
    picked_fb, fb2, _, _, _, _ = cwo.pick_scout_rotations(lambda _bgr: [("Random text", 0.9, None)], img, (100, 200))
    assert fb2 is True
    assert picked_fb == ["upright", "90_cw", "90_ccw", "180"]


def test_two_engine_agreement_counts_confirmed_wrong_confirmed_conflicts_and_not_found():
    from datetime import date
    from packvision.models import OcrReading
    from packvision.thresholds import Thresholds

    img = np.full((120, 160, 3), 120, dtype=np.uint8)
    readings = [
        OcrReading(field="expiry_date", engine="rapidocr", text="03/2027", confidence=0.95),
        OcrReading(field="expiry_date", engine="easyocr", text="03/2027", confidence=0.90),
        OcrReading(field="mfg_date", engine="rapidocr", text="10/2025", confidence=0.95),
        OcrReading(field="mfg_date", engine="easyocr", text="11/2025", confidence=0.90),  # conflict
        OcrReading(field="mrp", engine="rapidocr", text="120.00", confidence=0.95),
        OcrReading(field="mrp", engine="easyocr", text="120.00", confidence=0.90),  # wrong vs GT 100.00
    ]
    gt = {"expiry_date": "2027-03-31", "mfg_date": "2025-10-01", "batch": "C102506", "mrp": "100.00"}
    res = cwo.evaluate_two_engine_agreement(readings, img, gt, Thresholds(), date(2026, 12, 11))
    assert res["confirmed"] == {"expiry_date": "2027-03-31", "mrp": "120.00"}
    assert res["wrong_confirmed"] == ["mrp"]
    assert res["conflicts"] == ["mfg_date"]
    assert res["not_found"] == ["batch"]


def test_run_windows_on_label_crops_enlarges_and_handles_missing_region():
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    assert cwo.run_windows_on_label_crops(lambda _b: [], img, [], []) == {}

    seen_shapes = []

    def win_reader(bgr):
        seen_shapes.append(bgr.shape[:2])
        return [("EXP 03/2027", 0.9, None)]

    anchors = [([50.0, 40.0, 150.0, 90.0], 0.9)]
    res = cwo.run_windows_on_label_crops(win_reader, img, anchors, anchors, scales=(2, 3, 4))
    assert set(res) == {2, 3, 4}
    assert res[2].fields["expiry_date"] == "03/2027"
    assert len(seen_shapes) == 12  # 3 scales x 4 rotations
