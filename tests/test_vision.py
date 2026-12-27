"""Vision loading: failures leave parts out (never invent), OCR rows are grouped, engines run independently."""

import numpy as np
import pytest

from packvision import vision
from packvision.vision import _fit, _group_rows, analyzer_from_env, load_detector, load_ocr_reader


def test_group_rows_joins_pieces_on_one_line_in_reading_order():
    pieces = [
        (200, 100, 20, "Rs. 45.00", 0.9),  # same row, to the right
        (10, 102, 20, "MRP", 0.8),
        (10, 300, 20, "Batch: AB1234", 0.95),
        (10, 20, 20, "EXP 12/2027", 0.99),
    ]
    assert _group_rows(pieces) == [("EXP 12/2027", 0.99), ("MRP Rs. 45.00", 0.8), ("Batch: AB1234", 0.95)]


def test_group_rows_skips_blank_pieces():
    assert _group_rows([(0, 0, 10, "  ", 0.9)]) == []


def test_fit_shrinks_only_when_too_big():
    big = np.zeros((2000, 1000, 3), dtype=np.uint8)
    small = np.zeros((500, 400, 3), dtype=np.uint8)
    assert max(_fit(big, 1000).shape[:2]) == 1000
    assert _fit(small, 1000) is small


def test_load_detector_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_detector(tmp_path / "nope.pt")


def test_vision_off_gives_a_bare_analyzer():
    a = analyzer_from_env({"PACKVISION_VISION": "off"})
    assert a.detector is None and a.ocr_reader is None


def test_bad_detector_path_is_logged_and_left_out(tmp_path):
    a = analyzer_from_env({"PACKVISION_DETECTOR": str(tmp_path / "nope.pt"), "PACKVISION_OCR": ""})
    assert a.detector is None and a.ocr_reader is None


def test_unknown_ocr_engine_loads_nothing():
    assert load_ocr_reader(("does-not-exist",)) is None


def test_ocr_engines_run_independently(monkeypatch):
    def good():
        return lambda bgr: [("EXP: 12/2027", 0.95)]

    def broken():
        def read(bgr):
            raise RuntimeError("engine crashed")

        return read

    def missing():
        raise ImportError("not installed")

    monkeypatch.setattr(vision, "_ENGINE_BUILDERS", {"easyocr": good, "rapidocr": broken, "other": missing})
    reader = load_ocr_reader(("easyocr", "rapidocr", "other"))
    assert reader.engines == ("easyocr", "rapidocr")  # the one that is not installed is left out
    readings = reader(np.zeros((50, 50, 3), dtype=np.uint8))
    assert [(r.engine, r.field) for r in readings] == [("easyocr", "expiry_date")]  # the crash did not hide it


def test_two_agreeing_engines_feed_the_two_engine_rule(monkeypatch):
    monkeypatch.setattr(
        vision,
        "_ENGINE_BUILDERS",
        {"easyocr": lambda: (lambda b: [("MRP Rs 45.00", 0.9)]), "rapidocr": lambda: (lambda b: [("MRP 45.00", 0.8)])},
    )
    reader = load_ocr_reader(("easyocr", "rapidocr"))
    got = {(r.engine, r.field, r.text) for r in reader(np.zeros((50, 50, 3), dtype=np.uint8))}
    assert got == {("easyocr", "mrp", "45.00"), ("rapidocr", "mrp", "45.00")}


SIDEWAYS_LINES = [("EXP 12/2027", 0.9), ("MFG 05/2026", 0.9), ("MRP Rs. 45.00", 0.9), ("Batch No: AB1234", 0.9)]


def test_text_printed_sideways_is_found_by_turning_the_photo():
    seen = []

    def engine(bgr):  # only "sees" the text when the photo is taller than wide, like text along a strip's edge
        seen.append(bgr.shape[:2])
        return SIDEWAYS_LINES if bgr.shape[0] > bgr.shape[1] else []

    wide = np.zeros((100, 300, 3), dtype=np.uint8)
    fields = vision._read_fields(engine, wide)
    assert {k: v[0] for k, v in fields.items()} == {
        "expiry_date": "12/2027", "mfg_date": "05/2026", "mrp": "45.00", "batch": "AB1234"}
    assert seen[0] == (100, 300)  # the upright photo is always tried first


def test_a_good_upright_reading_is_not_re_read_or_overwritten():
    calls = []

    def engine(bgr):
        calls.append(1)
        return SIDEWAYS_LINES

    vision._read_fields(engine, np.zeros((100, 300, 3), dtype=np.uint8))
    assert len(calls) == 1  # four fields found upright: no extra passes (they cost time)

    def partly(bgr):  # upright finds expiry only; the turned photo disagrees about it and adds the rest
        if bgr.shape[0] < bgr.shape[1]:
            return [("EXP 12/2027", 0.9)]
        return [("EXP 01/2030", 0.9), ("MRP Rs. 45.00", 0.9)]

    fields = vision._read_fields(partly, np.zeros((100, 300, 3), dtype=np.uint8))
    assert fields["expiry_date"][0] == "12/2027" and fields["mrp"][0] == "45.00"


def test_fr4_finds_label_region_and_runs_easyocr_on_full_image_when_label_present(monkeypatch):
    seen_shapes = []

    def rapid_builder():
        def read_boxes(bgr):
            return [
                ("EXP 12/2027", 0.95, [20.0, 20.0, 120.0, 45.0]),
                ("MFG 05/2026", 0.95, [20.0, 50.0, 120.0, 75.0]),
                ("MRP Rs. 45.00", 0.95, [20.0, 80.0, 140.0, 105.0]),
            ]

        def read(bgr):
            return [(t, c) for t, c, _ in read_boxes(bgr)]

        read.read_boxes = read_boxes
        return read

    def easy_builder():
        def read_boxes(bgr):
            seen_shapes.append(bgr.shape[:2])
            return [
                ("EXP 12/2027", 0.90, [20.0, 20.0, 120.0, 45.0]),
                ("MFG 05/2026", 0.90, [20.0, 50.0, 120.0, 75.0]),
                ("MRP Rs. 45.00", 0.90, [20.0, 80.0, 140.0, 105.0]),
            ]

        def read(bgr):
            return [(t, c) for t, c, _ in read_boxes(bgr)]

        read.read_boxes = read_boxes
        return read

    monkeypatch.setattr(vision, "_ENGINE_BUILDERS", {"rapidocr": rapid_builder, "easyocr": easy_builder})
    reader = load_ocr_reader(("easyocr", "rapidocr"))
    img = np.zeros((1000, 1000, 3), dtype=np.uint8)
    readings, regions = reader.read_with_regions(img)
    assert len(regions) == 1 and regions[0].kind == "label"
    assert seen_shapes == [(1000, 1000)]  # Option A keeps full 1100px image for EasyOCR so cropping never loses a field
    assert {(r.engine, r.field, r.text) for r in readings} == {
        ("rapidocr", "expiry_date", "12/2027"),
        ("rapidocr", "mfg_date", "05/2026"),
        ("rapidocr", "mrp", "45.00"),
        ("easyocr", "expiry_date", "12/2027"),
        ("easyocr", "mfg_date", "05/2026"),
        ("easyocr", "mrp", "45.00"),
    }


def test_fr4_skips_easyocr_when_no_label_found(monkeypatch):
    easy_calls = []

    def rapid_builder():
        def read_boxes(bgr):
            return [("Paracetamol 500mg", 0.99, [10.0, 10.0, 200.0, 40.0])]

        def read(bgr):
            return [(t, c) for t, c, _ in read_boxes(bgr)]

        read.read_boxes = read_boxes
        return read

    def easy_builder():
        def read(bgr):
            easy_calls.append(1)
            return []

        return read

    monkeypatch.setattr(vision, "_ENGINE_BUILDERS", {"rapidocr": rapid_builder, "easyocr": easy_builder})
    reader = load_ocr_reader(("easyocr", "rapidocr"))
    readings, regions = reader.read_with_regions(np.zeros((200, 200, 3), dtype=np.uint8))
    assert readings == [] and regions == []
    assert easy_calls == []


def test_fr4_rotation_hints_skip_upright_easyocr_when_only_sideways_label_found(monkeypatch):
    easy_shapes = []

    def rapid_builder():
        def read_boxes(bgr):
            if bgr.shape[0] > bgr.shape[1]:
                return [
                    ("EXP 12/2027", 0.95, [20.0, 20.0, 120.0, 45.0]),
                    ("MFG 05/2026", 0.95, [20.0, 50.0, 120.0, 75.0]),
                    ("MRP Rs. 45.00", 0.95, [20.0, 80.0, 140.0, 105.0]),
                ]
            return [("Brand Name", 0.99, [10.0, 10.0, 100.0, 30.0])]

        def read(bgr):
            return [(t, c) for t, c, _ in read_boxes(bgr)]

        read.read_boxes = read_boxes
        return read

    def easy_builder():
        def read(bgr):
            easy_shapes.append(bgr.shape[:2])
            return SIDEWAYS_LINES[:3] if bgr.shape[0] > bgr.shape[1] else []

        return read

    monkeypatch.setattr(vision, "_ENGINE_BUILDERS", {"rapidocr": rapid_builder, "easyocr": easy_builder})
    reader = load_ocr_reader(("easyocr", "rapidocr"))
    readings, regions = reader.read_with_regions(np.zeros((200, 600, 3), dtype=np.uint8))
    assert len(regions) == 1
    assert easy_shapes == [(600, 200)]  # skipped the 200x600 upright pass
    assert {(r.engine, r.field) for r in readings if r.engine == "easyocr"} == {
        ("easyocr", "expiry_date"),
        ("easyocr", "mfg_date"),
        ("easyocr", "mrp"),
    }


def test_packvision_ocr_mode_full_runs_both_engines_on_full_photo_without_skipping(monkeypatch):
    easy_calls = []

    def rapid_builder():
        return lambda bgr: [("Paracetamol 500mg", 0.99)]

    def easy_builder():
        def read(bgr):
            easy_calls.append(bgr.shape[:2])
            return [("EXP 12/2027", 0.90)]

        return read

    monkeypatch.setattr(vision, "_ENGINE_BUILDERS", {"rapidocr": rapid_builder, "easyocr": easy_builder})
    a = analyzer_from_env({"PACKVISION_VISION": "on", "PACKVISION_DETECTOR": "", "PACKVISION_DAMAGE_MODEL": "", "PACKVISION_OCR_MODE": "full"})
    assert a.ocr_reader.mode == "full"
    easy_calls.clear()  # ignore startup warm-up dummy read before measuring the real scan
    readings, regions = a.ocr_reader.read_with_regions(np.zeros((200, 200, 3), dtype=np.uint8))
    assert regions == []
    assert len(easy_calls) == 3  # 0 deg + 90 CW + 90 CCW even though RapidOCR found no label
    assert [(r.engine, r.field) for r in readings] == [("easyocr", "expiry_date")]


def test_default_analyzer_attaches_fr4_label_region(monkeypatch):
    from packvision.service import DefaultAnalyzer

    def rapid_builder():
        def read_boxes(bgr):
            return [
                ("EXP 12/2027", 0.95, [20.0, 20.0, 120.0, 45.0]),
                ("MFG 05/2026", 0.95, [20.0, 50.0, 120.0, 75.0]),
                ("MRP Rs. 45.00", 0.95, [20.0, 80.0, 140.0, 105.0]),
            ]

        def read(bgr):
            return [(t, c) for t, c, _ in read_boxes(bgr)]

        read.read_boxes = read_boxes
        return read

    monkeypatch.setattr(vision, "_ENGINE_BUILDERS", {"rapidocr": rapid_builder})
    reader = load_ocr_reader(("rapidocr",))
    ev = DefaultAnalyzer(ocr_reader=reader, read_barcode=False).analyze("id", np.zeros((500, 500, 3), dtype=np.uint8))
    assert len(ev.regions) == 1 and ev.regions[0].kind == "label"
