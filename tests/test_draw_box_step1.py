"""Step 1 tests for Draw a Box to Read: box parsing, crop-only OCR/barcode, conflicts, and Point 1-3 rules."""

from __future__ import annotations

import numpy as np

from helpers import GTIN, TODAY, full_ocr, make_evidence, make_spec
from packvision.models import BarcodeReading, OcrReading, Outcome
from packvision.ocr import parse_boxed_field
from packvision.scan_stock import (
    PhotoAnalysis,
    apply_box_read_to_combined,
    combine_pack_analyses,
    evaluate_pack_decision,
    read_pack_box,
)
from packvision.service import DefaultAnalyzer
from packvision.thresholds import Thresholds
from packvision.vision import load_ocr_reader


# ------------------------------------------------------------------ Point 1 & Point 2: box parser rules


def test_parse_boxed_field_flags_multiple_dates_or_prices_instead_of_picking_one():
    r_dates = parse_boxed_field("expiry_date", [("06/2026 12/2027", 0.94)])
    assert r_dates.value is None and r_dates.issue and "multiple dates" in r_dates.issue.lower()

    r_two_lines = parse_boxed_field("mfg_date", [("06/2026", 0.92), ("12/2027", 0.91)])
    assert r_two_lines.value is None and r_two_lines.issue and "multiple dates" in r_two_lines.issue.lower()

    r_prices = parse_boxed_field("mrp", [("Rs. 45.00 Rs. 50.00", 0.95)])
    assert r_prices.value is None and r_prices.issue and "multiple prices" in r_prices.issue.lower()

    # Pack quantity next to one price must still read the single price cleanly.
    r_pack_price = parse_boxed_field("mrp", [("10 Tablets Rs. 45.00", 0.93)])
    assert r_pack_price.value == "45.00" and r_pack_price.issue is None


def test_parse_boxed_field_flags_foreign_field_keyword():
    r1 = parse_boxed_field("expiry_date", [("MFG 06/2026", 0.95)])
    assert r1.value is None and r1.issue and "mfg_date" in r1.issue

    r2 = parse_boxed_field("expiry_date", [("MFG 06/2026 EXP 12/2027", 0.95)])
    assert r2.value is None and r2.issue and "mfg_date" in r2.issue

    r3 = parse_boxed_field("batch", [("EXP 12/2027", 0.95)])
    assert r3.value is None and r3.issue and "expiry_date" in r3.issue

    r4 = parse_boxed_field("mfg_date", [("MRP Rs. 45.00", 0.95)])
    assert r4.value is None and r4.issue and "mrp" in r4.issue


def test_parse_boxed_field_reads_tight_box_without_keyword():
    assert parse_boxed_field("expiry_date", [("12/2027", 0.91)]).value == "12/2027"
    assert parse_boxed_field("mfg_date", [("06/2026", 0.90)]).value == "06/2026"
    assert parse_boxed_field("mrp", [("45.00", 0.92)]).value == "45.00"
    assert parse_boxed_field("batch", [("BAP1 035 D", 0.89)]).value == "BAP1035D"


# ------------------------------------------------------------------ crop-only reading & rotation & timing logs


def test_read_pack_box_cuts_only_selected_area_enlarges_rotates_and_logs_time(monkeypatch):
    # Full 800x600 image has totally different regions; only the tiny 80x30 box [100, 400, 180, 430] is bright (200)
    # while the rest is dark (20), so OCR engines can verify they only received the enlarged crop.
    full = np.full((600, 800, 3), 20, dtype=np.uint8)
    full[400:430, 100:180] = 200
    seen_shapes: list[tuple[int, int]] = []
    seen_means: list[float] = []

    def crop_engine(img):
        h, w = img.shape[:2]
        seen_shapes.append((h, w))
        seen_means.append(float(img.mean()))
        # Expect enlarged crop (short side >= 180 + 2*16 border = 212) and rotated 90 deg CW -> taller than wide
        if h > w and float(img.mean()) > 150:
            return [("12/2027", 0.92)]
        return [("EXP 01/2020", 0.99)]  # never returned if whole photo wasn't passed

    builders = __import__("packvision.vision", fromlist=["_ENGINE_BUILDERS"])._ENGINE_BUILDERS
    monkeypatch.setitem(builders, "rapidocr", lambda: crop_engine)
    monkeypatch.setitem(builders, "easyocr", lambda: crop_engine)

    ocr_reader = load_ocr_reader(("rapidocr", "easyocr"))
    analyzer = DefaultAnalyzer(ocr_reader=ocr_reader, read_barcode=False)
    logs: list[str] = []

    res = read_pack_box(
        analyzer,
        full,
        "expiry_date",
        [100, 400, 180, 430],
        rotation_deg=90,
        th=Thresholds(),
        log_fn=logs.append,
    )

    assert res.status == "confirmed"
    assert res.value == "2027-12-31"
    assert res.elapsed_seconds >= 0.0
    assert res.pixel_box == (100, 400, 180, 430)
    assert res.crop_bgr.shape[:2] == (80, 30)  # rotated 90 deg from 30x80
    assert all(m > 150 for m in seen_means)  # never saw the dark whole photo
    assert all(min(h, w) >= 200 for h, w in seen_shapes)  # small crop was enlarged + padded
    assert any("box_ocr field=expiry_date" in line for line in logs)
    assert any("box_read field=expiry_date time=" in line for line in logs)


def test_read_pack_box_barcode_uses_zxing_on_crop_only(monkeypatch):
    full = np.zeros((400, 500, 3), dtype=np.uint8)
    full[50:150, 60:260] = 240
    seen = []

    def fake_bc(img):
        seen.append((img.shape[:2], float(img.mean())))
        return BarcodeReading(decoded=True, value=GTIN, symbology="EAN13")

    monkeypatch.setattr("packvision.scan_stock.barcode_from_image", fake_bc)
    res = read_pack_box(DefaultAnalyzer(), full, "barcode", [60, 50, 260, 150])
    assert res.status == "confirmed"
    assert res.value == GTIN
    assert len(seen) == 1 and seen[0][1] > 200  # read only the white cropped region

    # Invalid GTIN -> please_check
    monkeypatch.setattr("packvision.scan_stock.barcode_from_image", lambda _img: BarcodeReading(decoded=True, value="12345"))
    bad = read_pack_box(DefaultAnalyzer(), full, "barcode", [60, 50, 260, 150])
    assert bad.status == "please_check" and bad.value == "12345"

    # Nothing decoded -> not_found
    monkeypatch.setattr("packvision.scan_stock.barcode_from_image", lambda _img: BarcodeReading(decoded=False))
    none_bc = read_pack_box(DefaultAnalyzer(), full, "barcode", [60, 50, 260, 150])
    assert none_bc.status == "not_found" and none_bc.value is None


# ------------------------------------------------------------------ Point 3 & conflict & single-field update


def test_box_reading_never_removes_earlier_disagreement():
    spec = make_spec()
    th = Thresholds()
    # Earlier scan disagreed on batch (paddle=AB1234 vs easyocr=AB1284)
    p1 = PhotoAnalysis(
        evidence=make_evidence(
            image_id="p1",
            ocr=[OcrReading.model_validate(r) for r in full_ocr(batch=("AB1234", "AB1284"))],
            damage_score=0.01,
        )
    )
    combined = combine_pack_analyses([p1], th, today=TODAY)
    assert combined.field_states["batch"].status == "please_check"

    # Box read gets clean dual-engine agreement on AB1234 -> MUST NOT clear earlier disagreement
    box_res = read_pack_box(
        DefaultAnalyzer(
            ocr_reader=lambda _img: [
                OcrReading(field="batch", engine="rapidocr", text="AB1234", confidence=0.95),
                OcrReading(field="batch", engine="easyocr", text="AB1234", confidence=0.94),
            ],
            read_barcode=False,
        ),
        np.zeros((200, 200, 3), dtype=np.uint8),
        "batch",
        [10, 10, 100, 60],
        th=th,
    )
    assert box_res.status == "confirmed" and box_res.value == "AB1234"

    updated, meta = apply_box_read_to_combined(combined, box_res, 0, th, today=TODAY)
    decision = evaluate_pack_decision(spec, updated, th, today=TODAY)

    assert meta["conflict"] is True
    assert "batch" in updated.disagreed_fields
    assert updated.field_states["batch"].status == "please_check"
    assert updated.field_states["batch"].value is None
    assert "AB1234" in meta["choices"] and "AB1284" in meta["choices"]
    assert decision.outcome == Outcome.REVIEW


def test_box_value_differs_from_earlier_reading_shows_both_and_marks_please_check():
    spec = make_spec()
    th = Thresholds()
    p1 = PhotoAnalysis(
        evidence=make_evidence(
            image_id="p1",
            ocr=[OcrReading.model_validate(r) for r in full_ocr(mrp=("45.00", "45.00"))],
            damage_score=0.01,
        )
    )
    combined = combine_pack_analyses([p1], th, today=TODAY)
    assert combined.field_states["mrp"].status == "confirmed"

    box_res = read_pack_box(
        DefaultAnalyzer(
            ocr_reader=lambda _img: [
                OcrReading(field="mrp", engine="rapidocr", text="50.00", confidence=0.94),
                OcrReading(field="mrp", engine="easyocr", text="50.00", confidence=0.93),
            ],
            read_barcode=False,
        ),
        np.zeros((200, 200, 3), dtype=np.uint8),
        "mrp",
        [10, 10, 100, 60],
        th=th,
    )
    updated, meta = apply_box_read_to_combined(combined, box_res, 0, th, today=TODAY)
    decision = evaluate_pack_decision(spec, updated, th, today=TODAY)

    assert meta["conflict"] is True
    assert meta["previous_value"] == "45.00"
    assert meta["box_value"] == "50.00"
    assert meta["choices"] == ["45.00", "50.00"]
    assert updated.field_states["mrp"].status == "please_check"
    assert updated.field_states["mrp"].value is None
    # Other fields stay unchanged
    assert updated.field_states["batch"].value == "AB1234"
    assert updated.field_states["batch"].status == "confirmed"
    assert decision.outcome == Outcome.REVIEW


def test_box_reading_with_two_dates_or_wrong_keyword_keeps_pack_in_review():
    spec = make_spec(text_fields=[])  # even if spec doesn't require expiry_date, box issue must still force REVIEW
    th = Thresholds()
    p1 = PhotoAnalysis(
        evidence=make_evidence(
            image_id="p1",
            ocr=[OcrReading.model_validate(r) for r in full_ocr(skip=("expiry_date",))],
            damage_score=0.01,
        )
    )
    combined = combine_pack_analyses([p1], th, today=TODAY)

    def two_dates_engine(_img):
        return [("06/2026 12/2027", 0.95)]

    from packvision.vision import _read_box_with_engines

    ocr_reader = lambda _img: []
    ocr_reader.read_box_ocr = lambda crop, field, log_fn=None: _read_box_with_engines(
        {"rapidocr": two_dates_engine, "easyocr": two_dates_engine}, crop, field, log_fn=log_fn
    )
    box_res = read_pack_box(
        DefaultAnalyzer(ocr_reader=ocr_reader, read_barcode=False),
        np.zeros((200, 200, 3), dtype=np.uint8),
        "expiry_date",
        [10, 10, 100, 60],
        th=th,
    )
    assert box_res.status == "please_check" and box_res.value is None and box_res.issues

    updated, _ = apply_box_read_to_combined(combined, box_res, 0, th, today=TODAY)
    decision = evaluate_pack_decision(spec, updated, th, today=TODAY)
    assert updated.field_states["expiry_date"].status == "please_check"
    assert decision.outcome == Outcome.REVIEW
    assert any(r.code == "BOX_CHECK_ISSUE" for r in decision.reasons)


def test_clean_box_fills_missing_field_and_updates_only_that_field():
    spec = make_spec()
    th = Thresholds()
    p1 = PhotoAnalysis(
        evidence=make_evidence(
            image_id="p1",
            ocr=[OcrReading.model_validate(r) for r in full_ocr(skip=("expiry_date",))],
            damage_score=0.01,
        )
    )
    combined = combine_pack_analyses([p1], th, today=TODAY)
    assert combined.field_states["expiry_date"].status == "not_found"
    assert evaluate_pack_decision(spec, combined, th, today=TODAY).outcome == Outcome.REVIEW

    box_res = read_pack_box(
        DefaultAnalyzer(
            ocr_reader=lambda _img: [
                OcrReading(field="expiry_date", engine="rapidocr", text="12/2027", confidence=0.92),
                OcrReading(field="expiry_date", engine="easyocr", text="12/2027", confidence=0.90),
            ],
            read_barcode=False,
        ),
        np.zeros((200, 200, 3), dtype=np.uint8),
        "expiry_date",
        [10, 10, 100, 60],
        th=th,
    )
    updated, meta = apply_box_read_to_combined(combined, box_res, 0, th, today=TODAY)
    decision = evaluate_pack_decision(spec, updated, th, today=TODAY)

    assert meta["conflict"] is False
    assert updated.field_states["expiry_date"].status == "confirmed"
    assert updated.field_states["expiry_date"].value == "2027-12-31"
    # Other fields untouched
    assert updated.field_states["batch"].value == "AB1234"
    assert updated.field_states["mrp"].value == "45.00"
    assert decision.outcome == Outcome.PASS
