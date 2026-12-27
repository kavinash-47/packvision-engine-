"""Small builders so each test only states what it changes."""

from __future__ import annotations

from datetime import date

from packvision.models import Evidence
from packvision.spec import SkuSpec

TODAY = date(2026, 10, 7)
GTIN = "8901234567890"

DEFAULT_TEXT = {
    "expiry_date": "12/2027",
    "mfg_date": "06/2026",
    "mrp": "MRP Rs. 45.00",
    "batch": "AB1234",
}


def make_spec(**overrides) -> SkuSpec:
    data = {
        "sku": "TEST-SKU",
        "name": "Test product",
        "gtin": GTIN,
        "forbidden_labels": ["box_damage", "label_print_defect"],
        "text_fields": [
            {"name": "expiry_date", "kind": "expiry_date"},
            {"name": "mfg_date", "kind": "mfg_date"},
            {"name": "mrp", "kind": "price", "expected": "45.00"},
            {"name": "batch", "kind": "text", "pattern": "[A-Z]{2}[0-9]{4}"},
        ],
    }
    data.update(overrides)
    return SkuSpec.model_validate(data)


def full_ocr(skip=(), conf=0.9, **overrides) -> list[dict]:
    """Two engines per field. overrides: field=(text_from_paddle, text_from_easyocr)."""
    readings: list[dict] = []
    for field, text in DEFAULT_TEXT.items():
        if field in skip:
            continue
        a, b = overrides.get(field, (text, text))
        readings.append({"field": field, "engine": "paddle", "text": a, "confidence": conf})
        readings.append({"field": field, "engine": "easyocr", "text": b, "confidence": conf})
    return readings


def make_evidence(**overrides) -> Evidence:
    data = {
        "image_id": "img-001",
        "quality": {"blur_score": 250, "brightness": 130, "framing_ok": True},
        "detections": [],
        "ocr": full_ocr(),
        "barcode": {"decoded": True, "value": GTIN},
        "anomaly_score": 0.1,
    }
    data.update(overrides)
    return Evidence.model_validate(data)


def codes(result) -> set[str]:
    """All reason codes in a CheckResult or Decision."""
    return {r.code for r in result.reasons}
