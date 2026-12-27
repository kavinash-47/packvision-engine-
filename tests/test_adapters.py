"""Adapters: real image / tool output -> Evidence -> decision.

Skipped automatically where OpenCV, zxing-cpp or python-barcode are not installed.
"""

from datetime import date

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("zxingcpp")
barcode_lib = pytest.importorskip("barcode")

from barcode.writer import ImageWriter  # noqa: E402

from packvision import Outcome, decide  # noqa: E402
from packvision.adapters import (  # noqa: E402
    barcode_from_image,
    build_evidence,
    detections_from_yolo,
    quality_from_image,
)

from helpers import GTIN, make_spec  # noqa: E402

TODAY = date(2026, 10, 7)


# ------------------------------- test pictures ------------------------------


def textured(brightness=120, size=(600, 800), seed=0):
    rng = np.random.default_rng(seed)
    img = rng.normal(brightness, 25, (*size, 3))
    return np.clip(img, 0, 255).astype("uint8")


def barcode_png(tmp_path, digits_without_check="890123456789"):
    path = tmp_path / "bc"
    saved = barcode_lib.EAN13(digits_without_check, writer=ImageWriter()).save(str(path))
    return cv2.imread(saved)


def pack_photo(tmp_path):
    """A textured grey 'pack' with a printed EAN-13 pasted on it."""
    canvas = textured()
    bc = cv2.resize(barcode_png(tmp_path), (400, 250))
    canvas[200:450, 200:600] = bc
    return canvas


# fake of what Ultralytics returns, enough for the adapter
class _T:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class _Boxes:
    def __init__(self, cls, conf, xyxy):
        self.cls, self.conf, self.xyxy = _T(cls), _T(conf), _T(xyxy)

    def __len__(self):
        return len(self.cls.values)


class _Result:
    names = {0: "box_damage", 1: "missing_cap"}

    def __init__(self, boxes):
        self.boxes = boxes


# ----------------------------------- quality --------------------------------


def test_sharp_photo_scores_higher_than_a_blurred_copy():
    sharp = textured()
    blurred = cv2.GaussianBlur(sharp, (0, 0), 6)
    assert quality_from_image(sharp).blur_score > 5 * quality_from_image(blurred).blur_score


def test_brightness_follows_the_image():
    assert quality_from_image(textured(40)).brightness < 60
    assert quality_from_image(textured(230)).brightness > 200


def test_blur_score_does_not_depend_on_resolution():
    img = textured(size=(480, 640))
    big = cv2.resize(img, (1280, 960), interpolation=cv2.INTER_NEAREST)
    a, b = quality_from_image(img).blur_score, quality_from_image(big).blur_score
    assert a == pytest.approx(b, rel=0.35)


# ----------------------------------- barcode --------------------------------


def test_barcode_is_read(tmp_path):
    bc = barcode_from_image(barcode_png(tmp_path))
    assert bc.decoded and bc.value == GTIN


def test_qr_code_does_not_hide_the_product_barcode(tmp_path):
    qr = cv2.QRCodeEncoder.create().encode("https://example.test/batch/AB1234")
    qr = cv2.cvtColor(cv2.resize(qr, (300, 300), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    bc = cv2.resize(barcode_png(tmp_path), (400, 250))
    canvas = np.full((400, 900, 3), 255, dtype="uint8")
    canvas[50:350, 20:320] = qr  # QR on the left, so a scanner meets it first
    canvas[75:325, 450:850] = bc
    got = barcode_from_image(canvas)
    assert got.decoded and got.value == GTIN
    assert got.symbology.upper().startswith("EAN")


def test_no_barcode_reports_not_decoded():
    assert barcode_from_image(textured()).decoded is False


def test_a_small_barcode_missed_in_the_whole_photo_is_found_in_a_closer_tile():
    from types import SimpleNamespace

    import numpy as np

    from packvision.adapters import _barcodes_in_tiles

    hit = SimpleNamespace(format=SimpleNamespace(name="EAN13"), text="8904250602521")
    photo = np.zeros((1000, 2000, 3), dtype=np.uint8)
    only_close_up = SimpleNamespace(read_barcodes=lambda img: [hit] if img.shape[0] < 600 else [])
    assert _barcodes_in_tiles(photo, only_close_up) == [hit]
    nothing = SimpleNamespace(read_barcodes=lambda img: [])
    assert _barcodes_in_tiles(photo, nothing) == []
    not_retail = SimpleNamespace(read_barcodes=lambda img: [SimpleNamespace(format=SimpleNamespace(name="QRCode"), text="x")])
    assert _barcodes_in_tiles(photo, not_retail) == []  # a QR code alone is not the product barcode


# ---------------------------------- detections ------------------------------


def test_yolo_result_is_converted():
    res = _Result(_Boxes([0, 1], [0.91, 0.40], [[10, 20, 110, 220], [5, 5, 50, 60]]))
    dets = detections_from_yolo(res)
    assert [(d.label, d.confidence) for d in dets] == [("box_damage", 0.91), ("missing_cap", 0.40)]
    assert dets[0].box == [10.0, 20.0, 110.0, 220.0]


def test_empty_yolo_result_gives_no_detections():
    assert detections_from_yolo(_Result(_Boxes([], [], []))) == []
    assert detections_from_yolo(_Result(None)) == []


# ------------------------------ end to end with engine ----------------------


def test_clean_photo_end_to_end_passes_and_names_skipped_checks(tmp_path):
    spec = make_spec(text_fields=[])
    ev = build_evidence("photo-1", pack_photo(tmp_path), _Result(_Boxes([], [], [])))
    d = decide(spec, ev, today=TODAY)
    assert d.outcome == Outcome.PASS
    assert "anomaly" in d.summary and "text" in d.summary


def test_damage_in_photo_end_to_end_fails(tmp_path):
    spec = make_spec(text_fields=[])
    res = _Result(_Boxes([0], [0.90], [[100, 100, 300, 300]]))
    d = decide(spec, build_evidence("photo-2", pack_photo(tmp_path), res), today=TODAY)
    assert d.outcome == Outcome.FAIL


def test_wrong_product_barcode_end_to_end_fails(tmp_path):
    spec = make_spec(text_fields=[], gtin="8909876543210")
    d = decide(spec, build_evidence("photo-3", pack_photo(tmp_path)), today=TODAY)
    assert d.outcome == Outcome.FAIL


def test_blurry_photo_end_to_end_asks_for_recapture(tmp_path):
    blurred = cv2.GaussianBlur(pack_photo(tmp_path), (0, 0), 8)
    d = decide(make_spec(text_fields=[]), build_evidence("photo-4", blurred), today=TODAY)
    assert d.outcome == Outcome.RECAPTURE
