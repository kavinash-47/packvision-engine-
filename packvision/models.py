"""Data contracts.

Evidence  = everything the vision parts (detector, OCR, barcode reader, quality
            gate, anomaly model) report about ONE photo.  The decision engine
            only ever reads this object, so each vision part can be swapped or
            improved without touching the decision rules.
Decision  = what the engine answers: outcome + reasons + per-check details.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Outcome(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    REVIEW = "REVIEW"
    RECAPTURE = "RECAPTURE"


class CheckStatus(str, Enum):
    OK = "OK"
    FAIL = "FAIL"
    REVIEW = "REVIEW"
    RECAPTURE = "RECAPTURE"
    SKIPPED = "SKIPPED"


# ----------------------------- evidence (input) -----------------------------


class Detection(BaseModel):
    """One box from the damage detector (YOLO)."""

    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    box: Optional[list[float]] = None  # x1, y1, x2, y2 in pixels (optional)


class OcrReading(BaseModel):
    """One OCR engine's reading of one field (e.g. expiry date)."""

    field: str
    engine: str
    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    box: Optional[list[float]] = None  # x1, y1, x2, y2 in pixels (optional)


class EvidenceCrop(BaseModel):
    """One saved crop from an inspection image (damage box, region, or OCR field)."""

    index: int
    kind: str  # detection | region | ocr
    label: str
    field: Optional[str] = None
    engine: Optional[str] = None
    box: list[float]  # x1, y1, x2, y2 in pixels
    path: str  # relative path inside the data directory


class BarcodeReading(BaseModel):
    decoded: bool
    value: Optional[str] = None
    symbology: Optional[str] = None
    box: Optional[list[float]] = None  # x1, y1, x2, y2 in pixels, when the reader reports where the code is


class QualityReport(BaseModel):
    """Photo-quality numbers from the quality gate."""

    blur_score: float  # Laplacian variance: higher = sharper
    brightness: float  # mean pixel value, 0-255
    framing_ok: bool = True


class Region(BaseModel):
    """One region found by the zone detector: package, label, barcode, date_block, cap, blister."""

    kind: str
    confidence: float = Field(ge=0.0, le=1.0)
    box: list[float]  # x1, y1, x2, y2 in pixels
    angle_deg: Optional[float] = None  # tilt of the region's rotated box, -45..45, 0 = upright


class Evidence(BaseModel):
    image_id: str
    quality: QualityReport
    detections: list[Detection] = Field(default_factory=list)
    # False when no damage detector was run on this photo. "No detections" then means
    # "never looked", not "looked and found nothing", so the damage check must not say OK.
    detector_ran: bool = True
    regions: list[Region] = Field(default_factory=list)
    ocr: list[OcrReading] = Field(default_factory=list)
    barcode: Optional[BarcodeReading] = None
    anomaly_score: Optional[float] = None  # 0 = looks normal, 1 = very odd
    # Whole-photo damage classifier (own-photo model): 0 = looks undamaged, 1 = looks damaged.
    # None = the classifier did not run.
    damage_score: Optional[float] = None
    # Evidence record metadata & saved artifact paths (populated on photo inspections).
    model_versions: dict[str, str] = Field(default_factory=dict)
    annotated_image_path: Optional[str] = None
    crops: list[EvidenceCrop] = Field(default_factory=list)
    # Only used by tests / demo scenarios, never by the engine:
    note: str = ""
    expected_outcome: Optional[Outcome] = None


# ----------------------------- decision (output) ----------------------------


class Reason(BaseModel):
    check: str
    code: str
    severity: CheckStatus
    message: str


class CheckResult(BaseModel):
    check: str
    status: CheckStatus
    reasons: list[Reason] = Field(default_factory=list)
    note: str = ""


class Decision(BaseModel):
    image_id: str
    sku: str
    outcome: Outcome
    summary: str
    reasons: list[Reason]
    checks: list[CheckResult]
    thresholds_version: str
    inspected_on: date
    # FR9 ordinal quality score, 0-100, for sorting and trend charts only. It never changes the outcome.
    # None on decisions stored before the score existed.
    quality_score: Optional[int] = None


def finalize(check: str, reasons: list[Reason], *, skipped: bool = False) -> CheckResult:
    """Turn a list of reasons into a CheckResult (worst severity wins)."""
    if skipped:
        return CheckResult(check=check, status=CheckStatus.SKIPPED, reasons=reasons)
    severities = {r.severity for r in reasons}
    if CheckStatus.RECAPTURE in severities:
        status = CheckStatus.RECAPTURE
    elif CheckStatus.FAIL in severities:
        status = CheckStatus.FAIL
    elif CheckStatus.REVIEW in severities:
        status = CheckStatus.REVIEW
    else:
        status = CheckStatus.OK
    return CheckResult(check=check, status=status, reasons=reasons)
