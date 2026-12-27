"""Step 1 tests for Scan to Stock: name suggestion, sideways OCR, and multi-photo combining."""

from __future__ import annotations

import numpy as np

from helpers import GTIN, TODAY, full_ocr, make_evidence, make_spec
from packvision.models import BarcodeReading, Detection, OcrReading, Outcome, QualityReport
from packvision.ocr import suggest_product_name
from packvision.scan_stock import (
    PhotoAnalysis,
    analyze_scan_to_stock_photo,
    combine_pack_analyses,
    evaluate_pack_decision,
)
from packvision.service import DefaultAnalyzer
from packvision.thresholds import Thresholds
from packvision.vision import _scan_to_stock_with_engines, load_ocr_reader


# ------------------------------------------------------------------ product name suggestion


def test_suggest_product_name_picks_brand_line_and_ignores_label_boilerplate():
    lines = [
        ("Paracetamol Tablets IP 500 mg", 0.92, [10, 10, 400, 65]),
        ("B.No AB1234", 0.95, [10, 80, 200, 100]),
        ("MFG 06/2026 EXP 12/2027", 0.94, [10, 110, 280, 130]),
        ("MRP Rs. 45.00 Incl. of all taxes", 0.96, [10, 140, 320, 160]),
        ("Store in a cool dry place", 0.90, [10, 170, 260, 190]),
    ]
    assert suggest_product_name(lines) == "Paracetamol Tablets IP 500 mg"


def test_suggest_product_name_returns_none_when_only_keywords_or_numbers():
    lines = [
        ("12/2027", 0.95),
        ("45.00", 0.95),
        ("BATCH NO. XY99", 0.95),
        ("EXP 05/2028", 0.95),
    ]
    assert suggest_product_name(lines) is None


# ------------------------------------------------------------------ sideways OCR (Scan to Stock only)


def test_scan_to_stock_sideways_ocr_reads_all_missing_fields_and_keeps_two_engine_rule():
    # Non-square photo (height=200, width=400) so upright vs 90-deg rotations are easy to tell apart;
    # 180-deg is distinguished by a marker pixel in the top-left corner.
    bgr = np.zeros((200, 400, 3), dtype=np.uint8)
    bgr[0, 0] = [255, 255, 255]  # white top-left upright; moves to bottom-right when rotated 180

    def make_engine():
        def read_boxes(img):
            h, w = img.shape[:2]
            if (h, w) == (200, 400):
                if int(img[0, 0, 0]) == 255:  # upright: 3 fields + product title (1 missing -> must still rotate!)
                    return [
                        ("Dolo 650 Tablets", 0.95, [20, 10, 300, 50]),
                        ("EXP 12/2027", 0.91, [20, 60, 180, 80]),
                        ("MFG 06/2026", 0.90, [20, 90, 180, 110]),
                        ("MRP Rs. 45.00", 0.92, [20, 120, 180, 140]),
                    ]
                # rotated 180: batch printed upside down
                return [("B.No AB1234", 0.89, [10, 20, 150, 40])]
            return []

        def read(img):
            return [(t, c) for t, c, _ in read_boxes(img)]

        read.read_boxes = read_boxes
        return read

    loaded = {"rapidocr": make_engine(), "easyocr": make_engine()}
    readings, regions, suggested = _scan_to_stock_with_engines(loaded, bgr)

    assert suggested == "Dolo 650 Tablets"
    by_field_engine = {(r.field, r.engine): r for r in readings}
    for field in ("expiry_date", "mfg_date", "mrp", "batch"):
        assert (field, "rapidocr") in by_field_engine
        assert (field, "easyocr") in by_field_engine
    assert by_field_engine[("batch", "rapidocr")].text == "AB1234"
    # Rotated 180 box [10, 20, 150, 40] on (200, 400) maps back to [250, 160, 390, 180].
    assert by_field_engine[("batch", "rapidocr")].box == [250.0, 160.0, 390.0, 180.0]
    assert any(r.kind == "label" for r in regions)


def test_scan_to_stock_sideways_ocr_90_deg_when_upright_is_empty(monkeypatch):
    # Ensure 90-degree sideways text is found even when upright has 0 rows (where standard _detect_label_region stops).
    bgr = np.zeros((200, 400, 3), dtype=np.uint8)

    def side_engine(img):
        h, w = img.shape[:2]
        if (h, w) == (400, 200):  # 90-deg rotated
            return [("EXP 12/2027", 0.92), ("MFG 06/2026", 0.90), ("MRP Rs. 45.00", 0.91), ("B.No AB1234", 0.88)]
        return []

    monkeypatch.setitem(
        __import__("packvision.vision", fromlist=["_ENGINE_BUILDERS"])._ENGINE_BUILDERS,
        "rapidocr",
        lambda: side_engine,
    )
    monkeypatch.setitem(
        __import__("packvision.vision", fromlist=["_ENGINE_BUILDERS"])._ENGINE_BUILDERS,
        "easyocr",
        lambda: side_engine,
    )

    reader = load_ocr_reader(("rapidocr", "easyocr"))
    assert reader is not None
    # Standard Inspect/Stock-in/Batch path stays unchanged: upright had 0 rows, so label_first skips rotation.
    assert reader(bgr) == []
    # Scan-to-Stock path finds all 4 fields from the sideways orientation on both engines.
    s2s_readings, _, _ = reader.read_scan_to_stock(bgr)
    assert len(s2s_readings) == 8
    assert {r.engine for r in s2s_readings} == {"rapidocr", "easyocr"}


def test_analyze_scan_to_stock_photo_uses_read_scan_to_stock_when_present():
    bgr = np.full((120, 160, 3), 130, dtype=np.uint8)

    def ocr_reader(_img):
        return []

    ocr_reader.engines = ("rapidocr", "easyocr")
    ocr_reader.read_scan_to_stock = lambda _img: (
        [OcrReading.model_validate(r) for r in full_ocr()],
        [],
        "Amoxycillin 500",
    )

    analyzer = DefaultAnalyzer(ocr_reader=ocr_reader, read_barcode=False, damage_scorer=lambda _img: 0.01)
    # Normal analyze() still calls ocr_reader(_img) directly -> empty OCR.
    assert analyzer.analyze("normal", bgr).ocr == []
    # Scan-to-Stock helper calls read_scan_to_stock -> populated OCR + suggested_name.
    pa = analyze_scan_to_stock_photo(analyzer, "s2s", bgr)
    assert len(pa.evidence.ocr) == 8
    assert pa.suggested_name == "Amoxycillin 500"


def test_analyze_scan_to_stock_photo_always_preserves_damage_and_respects_custom_analyzer():
    # Sharp 640x480 image (passes quality gate)
    bgr = np.random.default_rng(11).integers(40, 210, (480, 640, 3), dtype=np.uint8)

    def ocr_reader(_img):
        return []

    ocr_reader.engines = ("rapidocr", "easyocr")
    ocr_reader.read_scan_to_stock = lambda _img: ([], [], None)

    # 1. Real DefaultAnalyzer with damage_score=0.90 and missing OCR/barcode -> FAIL always beats REVIEW
    real_az = DefaultAnalyzer(ocr_reader=ocr_reader, read_barcode=False, damage_scorer=lambda _img: 0.90)
    pa1 = analyze_scan_to_stock_photo(real_az, "dmg", bgr)
    assert pa1.evidence.damage_score == 0.90
    combined1 = combine_pack_analyses([pa1], Thresholds(), today=TODAY)
    dec1 = evaluate_pack_decision(make_spec(), combined1, Thresholds(), today=TODAY)
    assert dec1.outcome == Outcome.FAIL

    # 2. Custom Analyzer with its own analyze() -> analyze_scan_to_stock_photo must not bypass analyze()
    class CustomAnalyzer:
        def __init__(self):
            self.ocr_reader = ocr_reader
            self.last_suggested_name = "Custom Pack"

        def analyze(self, image_id, _bgr):
            return make_evidence(image_id=image_id, damage_score=0.90)

    pa2 = analyze_scan_to_stock_photo(CustomAnalyzer(), "custom", bgr)
    assert pa2.evidence.damage_score == 0.90
    assert pa2.suggested_name == "Custom Pack"
    dec2 = evaluate_pack_decision(make_spec(), combine_pack_analyses([pa2], Thresholds(), today=TODAY), Thresholds(), today=TODAY)
    assert dec2.outcome == Outcome.FAIL


# ------------------------------------------------------------------ multi-photo combining


def test_combine_multi_photo_complementary_sides_pass():
    spec = make_spec()
    th = Thresholds()
    front = PhotoAnalysis(
        evidence=make_evidence(
            image_id="p1",
            ocr=[OcrReading.model_validate(r) for r in full_ocr(skip=("batch", "mrp"))],
            barcode=BarcodeReading(decoded=False),
            damage_score=0.01,
        ),
        suggested_name="Dolo 650",
    )
    back = PhotoAnalysis(
        evidence=make_evidence(
            image_id="p2",
            ocr=[OcrReading.model_validate(r) for r in full_ocr(skip=("expiry_date", "mfg_date"))],
            barcode=BarcodeReading(decoded=True, value=GTIN, box=[10, 10, 100, 60]),
            damage_score=0.02,
        ),
        suggested_name=None,
    )

    combined = combine_pack_analyses([front, back], th, today=TODAY)
    decision = evaluate_pack_decision(spec, combined, th, today=TODAY)

    assert decision.outcome == Outcome.PASS
    assert combined.suggested_name == "Dolo 650"
    for f in ("barcode", "expiry_date", "mfg_date", "batch", "mrp"):
        assert combined.field_states[f].status == "confirmed"
    assert combined.field_states["barcode"].photo_index == 1


def test_combine_multi_photo_worst_damage_wins():
    spec = make_spec()
    th = Thresholds()
    good_side = PhotoAnalysis(evidence=make_evidence(image_id="p1", damage_score=0.01))
    crushed_side = PhotoAnalysis(evidence=make_evidence(image_id="p2", damage_score=0.82))

    combined = combine_pack_analyses([good_side, crushed_side], th, today=TODAY)
    decision = evaluate_pack_decision(spec, combined, th, today=TODAY)

    assert combined.evidence.damage_score == 0.82
    assert decision.outcome == Outcome.FAIL


def test_combine_multi_photo_detector_worst_box_wins_without_classifier():
    spec = make_spec()
    th = Thresholds()
    good_side = PhotoAnalysis(evidence=make_evidence(image_id="p1", detections=[], damage_score=None))
    bad_side = PhotoAnalysis(
        evidence=make_evidence(
            image_id="p2",
            detections=[Detection(label="box_damage", confidence=0.75, box=[10, 10, 80, 80])],
            damage_score=None,
        )
    )
    combined = combine_pack_analyses([good_side, bad_side], th, today=TODAY)
    decision = evaluate_pack_decision(spec, combined, th, today=TODAY)
    assert decision.outcome == Outcome.FAIL


def test_combine_multi_photo_any_recapture_causes_recapture():
    spec = make_spec()
    th = Thresholds()
    sharp = PhotoAnalysis(evidence=make_evidence(image_id="p1", damage_score=0.01))
    blurry = PhotoAnalysis(
        evidence=make_evidence(
            image_id="p2",
            quality=QualityReport(blur_score=15.0, brightness=130.0, framing_ok=True),
            damage_score=0.01,
        )
    )
    combined = combine_pack_analyses([sharp, blurry], th, today=TODAY)
    decision = evaluate_pack_decision(spec, combined, th, today=TODAY)
    assert decision.outcome == Outcome.RECAPTURE


def test_combine_multi_photo_ocr_disagreement_goes_to_review():
    spec = make_spec()
    th = Thresholds()
    p1 = PhotoAnalysis(
        evidence=make_evidence(
            image_id="p1",
            ocr=[OcrReading.model_validate(r) for r in full_ocr(batch=("AB1234", "AB1234"))],
            damage_score=0.01,
        )
    )
    p2 = PhotoAnalysis(
        evidence=make_evidence(
            image_id="p2",
            ocr=[OcrReading.model_validate(r) for r in full_ocr(batch=("CD9999", "CD9999"))],
            damage_score=0.01,
        )
    )
    combined = combine_pack_analyses([p1, p2], th, today=TODAY)
    decision = evaluate_pack_decision(spec, combined, th, today=TODAY)

    assert "batch" in combined.disagreed_fields
    assert combined.field_states["batch"].status == "please_check"
    assert combined.field_states["batch"].value is None
    assert decision.outcome == Outcome.REVIEW


def test_combine_multi_photo_barcode_disagreement_goes_to_review_even_without_spec_gtin():
    spec = make_spec(gtin=None)
    th = Thresholds()
    p1 = PhotoAnalysis(
        evidence=make_evidence(
            image_id="p1",
            barcode=BarcodeReading(decoded=True, value=GTIN),
            damage_score=0.01,
        )
    )
    p2 = PhotoAnalysis(
        evidence=make_evidence(
            image_id="p2",
            barcode=BarcodeReading(decoded=True, value="4006381333931"),
            damage_score=0.01,
        )
    )
    combined = combine_pack_analyses([p1, p2], th, today=TODAY)
    decision = evaluate_pack_decision(spec, combined, th, today=TODAY)

    assert "barcode" in combined.disagreed_fields
    assert combined.field_states["barcode"].status == "please_check"
    assert decision.outcome == Outcome.REVIEW
    assert any(r.code == "PHOTOS_DISAGREE" for r in decision.reasons)


def test_combine_single_engine_or_low_conf_marks_please_check_and_review():
    spec = make_spec()
    th = Thresholds()
    only_rapid = [
        OcrReading(field="expiry_date", engine="rapidocr", text="12/2027", confidence=0.92),
        OcrReading(field="mfg_date", engine="rapidocr", text="06/2026", confidence=0.92),
        OcrReading(field="mfg_date", engine="easyocr", text="06/2026", confidence=0.90),
        OcrReading(field="mrp", engine="rapidocr", text="45.00", confidence=0.90),
        OcrReading(field="mrp", engine="easyocr", text="45.00", confidence=0.40),  # below 0.60
        OcrReading(field="batch", engine="rapidocr", text="AB1234", confidence=0.91),
        OcrReading(field="batch", engine="easyocr", text="AB1234", confidence=0.91),
    ]
    p1 = PhotoAnalysis(evidence=make_evidence(image_id="p1", ocr=only_rapid, damage_score=0.01))
    combined = combine_pack_analyses([p1], th, today=TODAY)
    decision = evaluate_pack_decision(spec, combined, th, today=TODAY)

    assert combined.field_states["expiry_date"].status == "please_check"
    assert combined.field_states["expiry_date"].value == "2027-12-31"
    assert combined.field_states["mrp"].status == "please_check"
    assert combined.field_states["mrp"].value == "45.00"
    assert combined.field_states["batch"].status == "confirmed"
    assert decision.outcome == Outcome.REVIEW
