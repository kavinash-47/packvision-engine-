"""Multi-photo analysis helpers for the Scan-to-Stock workflow.

Used ONLY by Scan to Stock; Inspect, Stock in, and Batch keep using DefaultAnalyzer.analyze()
without changes.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from .adapters import barcode_from_image, detections_from_yolo, quality_from_image
from .artifacts import _clamp_box
from .checks.barcode import gtin_is_valid
from .checks.quality import check_quality
from .checks.text import parse_date, parse_price
from .engine import decide, quality_score
from .inventory import _canonical
from .models import (
    BarcodeReading,
    CheckStatus,
    Decision,
    Evidence,
    OcrReading,
    Outcome,
    QualityReport,
    Reason,
)
from .service import DefaultAnalyzer
from .spec import SkuSpec, TextFieldSpec
from .thresholds import Thresholds

FieldStatus = Literal["confirmed", "please_check", "not_found"]

_OCR_FIELDS: tuple[tuple[str, str], ...] = (
    ("expiry_date", "expiry_date"),
    ("mfg_date", "mfg_date"),
    ("batch", "text"),
    ("mrp", "price"),
)


@dataclass
class PhotoAnalysis:
    """Single-photo output from Scan-to-Stock analysis."""

    evidence: Evidence
    suggested_name: Optional[str] = None


@dataclass
class FieldState:
    """Per-field summary for the Scan-to-Stock form."""

    field: str
    value: Optional[str] = None
    status: FieldStatus = "not_found"
    reason: Optional[str] = None
    photo_index: Optional[int] = None
    box: Optional[list[float]] = None


@dataclass
class CombinedPackAnalysis:
    """Merged evidence and field statuses across 1..N photos of one pack."""

    evidence: Evidence
    field_states: dict[str, FieldState]
    disagreed_fields: list[str] = field(default_factory=list)
    box_issues: dict[str, str] = field(default_factory=dict)
    suggested_name: Optional[str] = None
    photo_evidences: list[Evidence] = field(default_factory=list)


def analyze_scan_to_stock_photo(
    analyzer: Any,
    image_id: str,
    bgr: Any,
    *,
    log_fn: Optional[Callable[[str], None]] = None,
) -> PhotoAnalysis:
    """Analyze one photo for Scan to Stock (extra sideways OCR + name suggestion when available)."""
    t_all = time.perf_counter()
    analyze_s2s = getattr(analyzer, "analyze_scan_to_stock", None)
    if analyze_s2s is not None:
        ev, suggested_name = analyze_s2s(image_id, bgr, log_fn=log_fn)
        return PhotoAnalysis(evidence=ev, suggested_name=suggested_name)
    ocr_reader = getattr(analyzer, "ocr_reader", None)
    read_s2s = getattr(ocr_reader, "read_scan_to_stock", None) if ocr_reader is not None else None
    if not isinstance(analyzer, DefaultAnalyzer) or read_s2s is None:
        ev = analyzer.analyze(image_id, bgr)
        if log_fn is not None:
            log_fn(f"photo {image_id}: analyze={time.perf_counter() - t_all:.2f}s")
        return PhotoAnalysis(evidence=ev, suggested_name=getattr(analyzer, "last_suggested_name", None))

    t0 = time.perf_counter()
    barcode = None
    if getattr(analyzer, "read_barcode", True):
        try:
            barcode = barcode_from_image(bgr)
        except ImportError:
            barcode = None
    t_bc = time.perf_counter() - t0
    if log_fn is not None:
        log_fn(f"photo {image_id}: barcode={t_bc:.2f}s decoded={bool(barcode and barcode.decoded)}")

    t0 = time.perf_counter()
    regions = analyzer.region_detector(bgr) if getattr(analyzer, "region_detector", None) else []
    try:
        ocr, ocr_regions, suggested_name = read_s2s(bgr, log_fn=log_fn)
    except TypeError:
        ocr, ocr_regions, suggested_name = read_s2s(bgr)
    t_ocr = time.perf_counter() - t0
    if log_fn is not None:
        log_fn(f"photo {image_id}: ocr_total={t_ocr:.2f}s readings={len(ocr)}")

    if not regions:
        regions = ocr_regions
    if barcode is not None and barcode.decoded and barcode.box and not any(r.kind == "barcode" for r in regions):
        from .models import Region

        regions = [*regions, Region(kind="barcode", confidence=1.0, box=barcode.box)]

    t0 = time.perf_counter()
    quality = quality_from_image(bgr)
    t_q = time.perf_counter() - t0

    detector = getattr(analyzer, "detector", None)
    t0 = time.perf_counter()
    detections = detections_from_yolo(detector(bgr)) if detector else []
    t_det = time.perf_counter() - t0

    anomaly_scorer = getattr(analyzer, "anomaly_scorer", None)
    damage_scorer = getattr(analyzer, "damage_scorer", None)
    t0 = time.perf_counter()
    dmg = float(damage_scorer(bgr)) if damage_scorer else None
    t_dmg = time.perf_counter() - t0

    if log_fn is not None:
        log_fn(
            f"photo {image_id}: quality={t_q:.2f}s detector={t_det:.2f}s "
            f"damage={t_dmg:.2f}s total={time.perf_counter() - t_all:.2f}s"
        )

    ev = Evidence(
        image_id=image_id,
        quality=quality,
        detections=detections,
        detector_ran=detector is not None,
        regions=regions,
        ocr=ocr,
        barcode=barcode,
        anomaly_score=float(anomaly_scorer(bgr)) if anomaly_scorer else None,
        damage_score=dmg,
        model_versions=dict(getattr(analyzer, "model_versions", {})),
    )
    return PhotoAnalysis(evidence=ev, suggested_name=suggested_name)


def _worst_quality(evidences: list[Evidence], th: Thresholds) -> QualityReport:
    """Pick the worst photo quality: any RECAPTURE wins over OK; otherwise lowest blur_score."""
    recap = [ev.quality for ev in evidences if check_quality(ev, th).status == CheckStatus.RECAPTURE]
    if recap:
        return recap[0]
    return min((ev.quality for ev in evidences), key=lambda q: q.blur_score)


def _barcode_key(value: str) -> str:
    clean = re.sub(r"\s", "", value)
    return clean.zfill(14) if gtin_is_valid(clean) else clean


def _combine_barcode(
    analyses: list[PhotoAnalysis],
) -> tuple[Optional[BarcodeReading], FieldState, bool]:
    """Merge barcode readings across photos. Disagreement across photos -> please_check + REVIEW."""
    seen_any_obj = any(pa.evidence.barcode is not None for pa in analyses)
    decoded: list[tuple[int, BarcodeReading, str]] = []
    for idx, pa in enumerate(analyses):
        bc = pa.evidence.barcode
        if bc and bc.decoded and bc.value:
            clean = re.sub(r"\s", "", bc.value)
            if clean:
                decoded.append((idx, bc, clean))

    if not decoded:
        return (
            BarcodeReading(decoded=False) if seen_any_obj else None,
            FieldState(field="barcode", value=None, status="not_found"),
            False,
        )

    keys = {_barcode_key(val) for _, _, val in decoded}
    if len(keys) > 1:
        first_idx, first_bc, _ = decoded[0]
        return (
            BarcodeReading(decoded=False),
            FieldState(
                field="barcode",
                value=None,
                status="please_check",
                reason="Photos read different barcodes.",
                photo_index=first_idx,
                box=first_bc.box,
            ),
            True,
        )

    # All decoded barcodes agree; prefer one with a bounding box for cropping.
    chosen_idx, chosen_bc, clean_val = next(
        ((idx, bc, val) for idx, bc, val in decoded if bc.box is not None),
        decoded[0],
    )
    if gtin_is_valid(clean_val):
        return (
            chosen_bc,
            FieldState(
                field="barcode",
                value=clean_val,
                status="confirmed",
                photo_index=chosen_idx,
                box=chosen_bc.box,
            ),
            False,
        )
    return (
        chosen_bc,
        FieldState(
            field="barcode",
            value=clean_val,
            status="please_check",
            reason=f"Decoded '{clean_val}' is not a valid GTIN.",
            photo_index=chosen_idx,
            box=chosen_bc.box,
        ),
        False,
    )


def _parse_confirmed_value(kind: str, text: str) -> Optional[str]:
    if kind == "expiry_date":
        d = parse_date(text, end_of_month=True)
        return d.isoformat() if d else None
    if kind == "mfg_date":
        d = parse_date(text, end_of_month=False)
        return d.isoformat() if d else None
    if kind == "price":
        p = parse_price(text)
        return str(p) if p is not None else None
    return _canonical("text", text)


def _grade_ocr_readings(
    name: str,
    kind: str,
    all_hits: list[tuple[int, OcrReading]],
    th: Thresholds,
    *,
    disagree_prefix: str = "OCR engines disagree",
    photos_disagree: bool = False,
) -> tuple[list[OcrReading], FieldState, bool]:
    """Grade (photo_index, OcrReading) items under the two-engine agreement rule."""
    if not all_hits:
        return [], FieldState(field=name, value=None, status="not_found"), False

    best_idx, best_r = max(all_hits, key=lambda pair: (pair[1].confidence, pair[1].box is not None))
    all_canons = {_canonical(kind, r.text) for _, r in all_hits}
    if len(all_canons) > 1:
        seen = ", ".join(f"{r.engine}='{r.text}'" for _, r in all_hits[:4])
        return (
            [r for _, r in all_hits],
            FieldState(
                field=name,
                value=None,
                status="please_check",
                reason=f"{disagree_prefix}: {seen}.",
                photo_index=best_idx,
                box=best_r.box,
            ),
            True,
        )

    best_by_engine: dict[str, tuple[int, OcrReading]] = {}
    for idx, r in all_hits:
        prev = best_by_engine.get(r.engine)
        if prev is None or (r.confidence, r.box is not None) > (prev[1].confidence, prev[1].box is not None):
            best_by_engine[r.engine] = (idx, r)
    kept = [r for _, r in best_by_engine.values()]
    parsed = _parse_confirmed_value(kind, best_r.text)

    if len(best_by_engine) < 2:
        return (
            kept,
            FieldState(
                field=name,
                value=parsed,
                status="please_check",
                reason="Only one OCR engine read this field.",
                photo_index=best_idx,
                box=best_r.box,
            ),
            photos_disagree,
        )

    weakest = min(r.confidence for r in kept)
    if weakest < th.min_ocr_confidence:
        return (
            kept,
            FieldState(
                field=name,
                value=parsed,
                status="please_check",
                reason=f"OCR confidence {weakest:.2f} is below {th.min_ocr_confidence:.2f}.",
                photo_index=best_idx,
                box=best_r.box,
            ),
            photos_disagree,
        )

    if parsed is None:
        return (
            kept,
            FieldState(
                field=name,
                value=None,
                status="please_check",
                reason=f"Could not interpret '{best_r.text}'.",
                photo_index=best_idx,
                box=best_r.box,
            ),
            photos_disagree,
        )

    return (
        kept,
        FieldState(
            field=name,
            value=parsed,
            status="confirmed",
            photo_index=best_idx,
            box=best_r.box,
        ),
        photos_disagree,
    )


def _combine_ocr_field(
    name: str,
    kind: str,
    analyses: list[PhotoAnalysis],
    th: Thresholds,
) -> tuple[list[OcrReading], FieldState, bool]:
    """Merge one OCR field across photos while preserving two-engine agreement."""
    per_photo: list[tuple[int, list[OcrReading]]] = []
    for idx, pa in enumerate(analyses):
        hits = [r for r in pa.evidence.ocr if r.field == name]
        if hits:
            per_photo.append((idx, hits))

    if not per_photo:
        return [], FieldState(field=name, value=None, status="not_found"), False

    all_hits = [(idx, r) for idx, hits in per_photo for r in hits]
    photo_canon_sets = [{_canonical(kind, r.text) for r in hits} for _, hits in per_photo]
    photos_disagree = len(per_photo) > 1 and len(set().union(*photo_canon_sets)) > 1
    prefix = "Photos read different values" if photos_disagree else "OCR engines disagree"
    return _grade_ocr_readings(
        name,
        kind,
        all_hits,
        th,
        disagree_prefix=prefix,
        photos_disagree=photos_disagree,
    )


def _apply_cross_date_rules(field_states: dict[str, FieldState], today: date) -> None:
    """Never treat an impossible or unverified past expiry as confirmed."""
    exp_st = field_states["expiry_date"]
    mfg_st = field_states["mfg_date"]
    if exp_st.status == "confirmed" and exp_st.value:
        exp_d = date.fromisoformat(exp_st.value)
        if mfg_st.status == "confirmed" and mfg_st.value:
            mfg_d = date.fromisoformat(mfg_st.value)
            if exp_d <= mfg_d:
                exp_st.status = "please_check"
                exp_st.reason = "Expiry date is not after manufacture date."
        elif exp_d < today:
            exp_st.status = "please_check"
            exp_st.reason = "Expiry date is in the past and manufacture date was not confirmed."


def combine_pack_analyses(
    analyses: list[PhotoAnalysis],
    th: Optional[Thresholds] = None,
    today: Optional[date] = None,
) -> CombinedPackAnalysis:
    """Combine 1..N photo analyses of the same pack using worst-case safety rules."""
    if not analyses:
        raise ValueError("At least one photo analysis is required.")
    th = th or Thresholds()
    today = today or date.today()

    quality = _worst_quality([a.evidence for a in analyses], th)
    damage_scores = [a.evidence.damage_score for a in analyses if a.evidence.damage_score is not None]
    anomaly_scores = [a.evidence.anomaly_score for a in analyses if a.evidence.anomaly_score is not None]
    detections = [d for a in analyses for d in a.evidence.detections]
    detector_ran = any(a.evidence.detector_ran for a in analyses)

    disagreed_fields: list[str] = []
    field_states: dict[str, FieldState] = {}

    barcode, bc_state, bc_disagreed = _combine_barcode(analyses)
    field_states["barcode"] = bc_state
    if bc_disagreed:
        disagreed_fields.append("barcode")

    combined_ocr: list[OcrReading] = []
    for name, kind in _OCR_FIELDS:
        readings, f_state, disagreed = _combine_ocr_field(name, kind, analyses, th)
        combined_ocr.extend(readings)
        field_states[name] = f_state
        if disagreed:
            disagreed_fields.append(name)

    _apply_cross_date_rules(field_states, today)

    model_versions: dict[str, str] = {}
    for a in analyses:
        model_versions.update(a.evidence.model_versions)

    suggested_name = next((a.suggested_name for a in analyses if a.suggested_name), None)
    combined_ev = Evidence(
        image_id=analyses[0].evidence.image_id,
        quality=quality,
        detections=detections,
        detector_ran=detector_ran,
        regions=[r for a in analyses for r in a.evidence.regions],
        ocr=combined_ocr,
        barcode=barcode,
        anomaly_score=max(anomaly_scores) if anomaly_scores else None,
        damage_score=max(damage_scores) if damage_scores else None,
        model_versions=model_versions,
    )
    return CombinedPackAnalysis(
        evidence=combined_ev,
        field_states=field_states,
        disagreed_fields=disagreed_fields,
        suggested_name=suggested_name,
        photo_evidences=[a.evidence for a in analyses],
    )


def evaluate_pack_decision(
    spec: SkuSpec,
    combined: CombinedPackAnalysis,
    th: Optional[Thresholds] = None,
    today: Optional[date] = None,
) -> Decision:
    """Run decide() and ensure cross-photo disagreements always produce REVIEW (never PASS)."""
    th = th or Thresholds()
    today = today or date.today()
    decision = decide(spec, combined.evidence, th, today)
    if decision.outcome == Outcome.RECAPTURE or (not combined.disagreed_fields and not combined.box_issues):
        return decision

    extra_reasons: list[Reason] = []
    checks = [c.model_copy(deep=True) for c in decision.checks]
    for fname in combined.disagreed_fields:
        check_name = "barcode" if fname == "barcode" else "text"
        r = Reason(
            check=check_name,
            code="PHOTOS_DISAGREE",
            severity=CheckStatus.REVIEW,
            message=f"[{fname}] Photos or readings of this pack disagree.",
        )
        extra_reasons.append(r)
        target = next((c for c in checks if c.check == check_name), None)
        if target is not None:
            target.reasons.append(r)
            if target.status in (CheckStatus.OK, CheckStatus.SKIPPED):
                target.status = CheckStatus.REVIEW

    for fname, msg in combined.box_issues.items():
        check_name = "barcode" if fname == "barcode" else "text"
        r = Reason(
            check=check_name,
            code="BOX_CHECK_ISSUE",
            severity=CheckStatus.REVIEW,
            message=f"[{fname}] {msg}",
        )
        extra_reasons.append(r)
        target = next((c for c in checks if c.check == check_name), None)
        if target is not None:
            target.reasons.append(r)
            if target.status in (CheckStatus.OK, CheckStatus.SKIPPED):
                target.status = CheckStatus.REVIEW

    all_reasons = sorted(
        [*decision.reasons, *extra_reasons],
        key=lambda r: {CheckStatus.RECAPTURE: 0, CheckStatus.FAIL: 1, CheckStatus.REVIEW: 2}.get(r.severity, 9),
    )
    outcome = Outcome.FAIL if decision.outcome == Outcome.FAIL else Outcome.REVIEW
    summary = (
        decision.summary
        if outcome == Outcome.FAIL
        else f"REVIEW: {'; '.join(r.message for r in all_reasons[:3])}."
    )
    return Decision(
        image_id=decision.image_id,
        sku=decision.sku,
        outcome=outcome,
        summary=summary,
        reasons=all_reasons,
        checks=checks,
        thresholds_version=decision.thresholds_version,
        inspected_on=decision.inspected_on,
        quality_score=quality_score(outcome, checks),
    )


DEFAULT_FORBIDDEN_LABELS: tuple[str, ...] = (
    "box_damage",
    "bottle_crushed",
    "missing_cap",
    "cap_surface_defect",
    "broken_blister",
    "missing_pill",
    "label_print_defect",
)


def default_new_product_spec(
    *,
    sku: str,
    name: str,
    gtin: Optional[str] = None,
    pack_type: Optional[str] = None,
    brand: Optional[str] = None,
    category: Optional[str] = None,
    net_quantity: Optional[str] = None,
    low_stock_level: int = 5,
    reminder_days: int = 7,
) -> SkuSpec:
    """New product spec from Scan to Stock. Always requires all 4 label fields; MRP has no exact expected yet."""
    return SkuSpec(
        sku=sku,
        name=name,
        gtin=gtin,
        pack_type=pack_type,
        brand=brand,
        category=category,
        net_quantity=net_quantity,
        low_stock_level=low_stock_level,
        reminder_days=reminder_days,
        forbidden_labels=list(DEFAULT_FORBIDDEN_LABELS),
        text_fields=[
            TextFieldSpec(name="expiry_date", kind="expiry_date", required=True),
            TextFieldSpec(name="mfg_date", kind="mfg_date", required=True),
            TextFieldSpec(name="batch", kind="text", required=True),
            TextFieldSpec(name="mrp", kind="price", required=True, expected=None),
        ],
    )


def suggest_sku(name: Optional[str], barcode: Optional[str]) -> str:
    """Create a clean suggested SKU code from suggested name or barcode (empty if neither)."""
    if name:
        slug = re.sub(r"[^A-Za-z0-9]+", "-", name.upper()).strip("-")[:24]
        if slug:
            return slug
    if barcode:
        return f"SKU-{barcode[-8:]}"
    return ""


def save_draft_crops(
    bgr_images: list[Any],
    field_states: dict[str, FieldState],
    crops_dir: Path,
) -> dict[str, Optional[str]]:
    """Write temporary crop JPEGs for preview fields and return {field: filename_or_None}."""
    import cv2

    crops_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Optional[str]] = {}
    for fname, fs in field_states.items():
        if fs.photo_index is None or fs.box is None or not (0 <= fs.photo_index < len(bgr_images)):
            saved[fname] = None
            continue
        bgr = bgr_images[fs.photo_index]
        h, w = bgr.shape[:2]
        coords = _clamp_box(fs.box, w, h, pad=12)
        if not coords:
            saved[fname] = None
            continue
        x1, y1, x2, y2 = coords
        crop = bgr[y1:y2, x1:x2]
        if crop.size == 0:
            saved[fname] = None
            continue
        out_name = f"{fname}.jpg"
        if cv2.imwrite(str(crops_dir / out_name), crop, [cv2.IMWRITE_JPEG_QUALITY, 88]):
            saved[fname] = out_name
        else:
            saved[fname] = None
    return saved


def resolve_stock_state(
    outcome: Outcome,
    final_expiry: Optional[date],
    today: date,
    *,
    typed_fields: list[str],
    is_new_product: bool,
    product_approved: bool,
) -> tuple[Optional[str], bool, str]:
    """Return (stock_status_or_None, needs_approval, note/approval_reason) under Scan-to-Stock safety rules."""
    if outcome == Outcome.RECAPTURE:
        return None, False, "Not added to stock: the photo could not be judged. Retake it."
    if outcome == Outcome.FAIL:
        return "damaged", False, ""
    if outcome == Outcome.REVIEW:
        return "held", False, "Waiting for a person to decide (see the review queue)."
    # Outcome.PASS
    if final_expiry is not None and final_expiry < today:
        return "held", False, "Expiry date is in the past; expired packs can never be sellable."
    if final_expiry is None:
        return "held", False, "Passed, but the expiry date could not be read. Enter it to release this pack."

    reasons: list[str] = []
    if is_new_product or not product_approved:
        reasons.append("new product awaiting supervisor approval")
    if typed_fields:
        reasons.append(f"typed correction ({', '.join(typed_fields)}) awaiting supervisor approval")
    if reasons:
        msg = "Held: " + "; ".join(reasons) + "."
        return "held", True, msg
    return "sellable", False, ""


BOX_FIELDS: tuple[str, ...] = ("barcode", "batch", "mfg_date", "expiry_date", "mrp", "product_name")
_FIELD_KIND_MAP: dict[str, str] = dict(_OCR_FIELDS)


@dataclass
class BoxReadResult:
    """Result of reading only a user-drawn box from the full-size photo."""

    field: str
    value: Optional[str]
    status: FieldStatus
    reason: Optional[str]
    elapsed_seconds: float
    crop_bgr: Any
    pixel_box: tuple[int, int, int, int]
    ocr_readings: list[OcrReading] = field(default_factory=list)
    barcode: Optional[BarcodeReading] = None
    issues: list[str] = field(default_factory=list)


def read_pack_box(
    analyzer: Any,
    full_bgr: Any,
    field: str,
    box: list[float],
    *,
    rotation_deg: int = 0,
    normalized: bool = False,
    th: Optional[Thresholds] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> BoxReadResult:
    """Cut `box` from full-size `full_bgr`, enlarge it, and read ONLY that crop."""
    import cv2

    from .vision import cut_and_enlarge_box

    if field not in BOX_FIELDS:
        raise ValueError(f"Unsupported box field '{field}'.")
    th = th or Thresholds()
    raw_crop, enlarged, pixel_box = cut_and_enlarge_box(
        full_bgr, box, rotation_deg=rotation_deg, normalized=normalized
    )
    t0 = time.perf_counter()

    if field == "barcode":
        bc: Optional[BarcodeReading] = None
        if getattr(analyzer, "read_barcode", True):
            try:
                bc = barcode_from_image(enlarged)
                if not (bc and bc.decoded and bc.value):
                    bc_rot = barcode_from_image(cv2.rotate(enlarged, cv2.ROTATE_90_CLOCKWISE))
                    if bc_rot and bc_rot.decoded and bc_rot.value:
                        bc = bc_rot
            except ImportError:
                bc = None
        elapsed = time.perf_counter() - t0
        if log_fn is not None:
            log_fn(
                f"box_read field=barcode time={elapsed:.2f}s decoded={bool(bc and bc.decoded)} "
                f"val={(bc.value if bc and bc.decoded else None)!r}"
            )
        if bc and bc.decoded and bc.value:
            clean = re.sub(r"\s", "", bc.value)
            if gtin_is_valid(clean):
                return BoxReadResult(
                    field="barcode",
                    value=clean,
                    status="confirmed",
                    reason=None,
                    elapsed_seconds=elapsed,
                    crop_bgr=raw_crop,
                    pixel_box=pixel_box,
                    barcode=BarcodeReading(decoded=True, value=clean, symbology=bc.symbology, box=list(pixel_box)),
                )
            return BoxReadResult(
                field="barcode",
                value=clean,
                status="please_check",
                reason=f"Decoded '{clean}' is not a valid GTIN.",
                elapsed_seconds=elapsed,
                crop_bgr=raw_crop,
                pixel_box=pixel_box,
                barcode=BarcodeReading(decoded=True, value=clean, symbology=bc.symbology, box=list(pixel_box)),
            )
        return BoxReadResult(
            field="barcode",
            value=None,
            status="not_found",
            reason=None,
            elapsed_seconds=elapsed,
            crop_bgr=raw_crop,
            pixel_box=pixel_box,
            barcode=BarcodeReading(decoded=False),
        )

    ocr_reader = getattr(analyzer, "ocr_reader", None)
    read_box_ocr = getattr(ocr_reader, "read_box_ocr", None) if ocr_reader is not None else None
    issues: list[str] = []
    readings: list[OcrReading] = []

    if isinstance(analyzer, DefaultAnalyzer) and read_box_ocr is not None:
        readings, issues, _ = read_box_ocr(enlarged, field, log_fn=log_fn)
    elif ocr_reader is not None:
        raw_ocr = ocr_reader(enlarged)
        readings = [r for r in raw_ocr if r.field == field]
    elif hasattr(analyzer, "analyze"):
        ev = analyzer.analyze("box", enlarged)
        if field == "product_name":
            name = getattr(analyzer, "last_suggested_name", None)
            if name:
                readings = [OcrReading(field="product_name", engine="custom", text=name, confidence=0.9)]
        else:
            readings = [r for r in ev.ocr if r.field == field]

    elapsed = time.perf_counter() - t0
    if log_fn is not None:
        log_fn(f"box_read field={field} time={elapsed:.2f}s readings={len(readings)} issues={issues}")

    if field == "product_name":
        if not readings:
            return BoxReadResult(
                field="product_name",
                value=None,
                status="not_found",
                reason=None,
                elapsed_seconds=elapsed,
                crop_bgr=raw_crop,
                pixel_box=pixel_box,
                ocr_readings=[],
            )
        best = max(readings, key=lambda r: r.confidence)
        return BoxReadResult(
            field="product_name",
            value=best.text,
            status="please_check",
            reason="Product name is a suggestion only.",
            elapsed_seconds=elapsed,
            crop_bgr=raw_crop,
            pixel_box=pixel_box,
            ocr_readings=readings,
        )

    if issues:
        return BoxReadResult(
            field=field,
            value=None,
            status="please_check",
            reason=issues[0],
            elapsed_seconds=elapsed,
            crop_bgr=raw_crop,
            pixel_box=pixel_box,
            ocr_readings=readings,
            issues=issues,
        )

    kind = _FIELD_KIND_MAP[field]
    kept, fs, _ = _grade_ocr_readings(field, kind, [(0, r) for r in readings], th)
    return BoxReadResult(
        field=field,
        value=fs.value,
        status=fs.status,
        reason=fs.reason,
        elapsed_seconds=elapsed,
        crop_bgr=raw_crop,
        pixel_box=pixel_box,
        ocr_readings=kept,
    )


def apply_box_read_to_combined(
    combined: CombinedPackAnalysis,
    box_res: BoxReadResult,
    photo_index: int,
    th: Optional[Thresholds] = None,
    today: Optional[date] = None,
) -> tuple[CombinedPackAnalysis, dict[str, Any]]:
    """Apply one box reading to ONLY its field in `combined`. Never removes earlier disagreements."""
    th = th or Thresholds()
    today = today or date.today()
    fname = box_res.field

    new_field_states = {
        k: FieldState(
            field=v.field,
            value=v.value,
            status=v.status,
            reason=v.reason,
            photo_index=v.photo_index,
            box=list(v.box) if v.box else None,
        )
        for k, v in combined.field_states.items()
    }
    new_disagreed = list(combined.disagreed_fields)
    new_box_issues = dict(combined.box_issues)
    new_ocr = list(combined.evidence.ocr)
    new_barcode = combined.evidence.barcode
    new_suggested_name = combined.suggested_name

    if fname == "product_name":
        prev_name = combined.suggested_name
        conflict = bool(prev_name and box_res.value and prev_name.strip().upper() != box_res.value.strip().upper())
        if box_res.value and not conflict:
            new_suggested_name = box_res.value
        out_comb = CombinedPackAnalysis(
            evidence=combined.evidence.model_copy(deep=True),
            field_states=new_field_states,
            disagreed_fields=new_disagreed,
            box_issues=new_box_issues,
            suggested_name=new_suggested_name,
            photo_evidences=list(combined.photo_evidences),
        )
        return out_comb, {
            "conflict": conflict,
            "previous_value": prev_name,
            "box_value": box_res.value,
            "choices": [v for v in (prev_name, box_res.value) if v] if conflict else [],
        }

    prev_state = new_field_states[fname]
    prev_val = prev_state.value
    pbox = list(box_res.pixel_box)

    if fname == "barcode":
        had_disagreement = fname in new_disagreed
        differs = (
            prev_val is not None
            and box_res.value is not None
            and _barcode_key(prev_val) != _barcode_key(box_res.value)
        )
        if had_disagreement or differs:
            if fname not in new_disagreed:
                new_disagreed.append(fname)
            new_barcode = BarcodeReading(decoded=False)
            reason = (
                "Earlier disagreement on barcode; a box reading cannot clear it. Choose or enter a value."
                if had_disagreement
                else f"Box barcode ({box_res.value}) differs from earlier reading ({prev_val}). Choose one."
            )
            new_field_states[fname] = FieldState(
                field="barcode",
                value=None,
                status="please_check",
                reason=reason,
                photo_index=photo_index,
                box=pbox,
            )
            conflict = bool(box_res.value and (differs or had_disagreement))
            choices = []
            for v in (prev_val, box_res.value):
                if v and v not in choices:
                    choices.append(v)
        elif box_res.status == "not_found" and prev_val is not None:
            new_field_states[fname] = FieldState(
                field="barcode",
                value=prev_val,
                status=prev_state.status,
                reason=prev_state.reason or "Box read found no barcode; kept earlier reading.",
                photo_index=photo_index,
                box=pbox,
            )
            conflict, choices = False, []
        else:
            new_barcode = box_res.barcode
            new_field_states[fname] = FieldState(
                field="barcode",
                value=box_res.value,
                status=box_res.status,
                reason=box_res.reason,
                photo_index=photo_index,
                box=pbox,
            )
            new_box_issues.pop("barcode", None)
            conflict, choices = False, []

        out_ev = combined.evidence.model_copy(update={"barcode": new_barcode, "ocr": new_ocr})
        out_comb = CombinedPackAnalysis(
            evidence=out_ev,
            field_states=new_field_states,
            disagreed_fields=new_disagreed,
            box_issues=new_box_issues,
            suggested_name=new_suggested_name,
            photo_evidences=list(combined.photo_evidences),
        )
        return out_comb, {
            "conflict": conflict,
            "previous_value": prev_val,
            "box_value": box_res.value,
            "choices": choices,
        }

    # OCR fields: batch, mfg_date, expiry_date, mrp
    kind = _FIELD_KIND_MAP[fname]
    earlier_readings = [r for r in new_ocr if r.field == fname]
    earlier_canons = {_canonical(kind, r.text) for r in earlier_readings}
    had_disagreement = (fname in new_disagreed) or (len(earlier_canons) > 1)
    if prev_val is None and len(earlier_canons) == 1:
        prev_val = _parse_confirmed_value(kind, earlier_readings[0].text)

    differs = prev_val is not None and box_res.value is not None and box_res.value != prev_val
    if had_disagreement or differs:
        if fname not in new_disagreed:
            new_disagreed.append(fname)
        new_ocr.extend(box_res.ocr_readings)
        reason = (
            f"Earlier disagreement on {fname}; a box reading cannot clear it. Choose or enter a value."
            if had_disagreement
            else f"Box value ({box_res.value}) differs from earlier reading ({prev_val}). Choose one."
        )
        new_field_states[fname] = FieldState(
            field=fname,
            value=None,
            status="please_check",
            reason=reason,
            photo_index=photo_index,
            box=pbox,
        )
        choices = []
        for r in earlier_readings:
            pv = _parse_confirmed_value(kind, r.text)
            if pv and pv not in choices:
                choices.append(pv)
        if prev_val and prev_val not in choices:
            choices.append(prev_val)
        if box_res.value and box_res.value not in choices:
            choices.append(box_res.value)
        conflict = True
    elif box_res.issues:
        new_ocr = [r for r in new_ocr if r.field != fname]
        new_box_issues[fname] = box_res.issues[0]
        new_field_states[fname] = FieldState(
            field=fname,
            value=None,
            status="please_check",
            reason=box_res.issues[0],
            photo_index=photo_index,
            box=pbox,
        )
        conflict, choices = False, []
    elif box_res.status == "not_found" and prev_val is not None:
        new_field_states[fname] = FieldState(
            field=fname,
            value=prev_val,
            status=prev_state.status,
            reason=prev_state.reason or "Box read found nothing; kept earlier reading.",
            photo_index=photo_index,
            box=pbox,
        )
        conflict, choices = False, []
    else:
        new_ocr = [r for r in new_ocr if r.field != fname]
        new_ocr.extend(box_res.ocr_readings)
        new_box_issues.pop(fname, None)
        new_field_states[fname] = FieldState(
            field=fname,
            value=box_res.value,
            status=box_res.status,
            reason=box_res.reason,
            photo_index=photo_index,
            box=pbox,
        )
        conflict, choices = False, []

    _apply_cross_date_rules(new_field_states, today)
    out_ev = combined.evidence.model_copy(update={"barcode": new_barcode, "ocr": new_ocr})
    out_comb = CombinedPackAnalysis(
        evidence=out_ev,
        field_states=new_field_states,
        disagreed_fields=new_disagreed,
        box_issues=new_box_issues,
        suggested_name=new_suggested_name,
        photo_evidences=list(combined.photo_evidences),
    )
    return out_comb, {
        "conflict": conflict,
        "previous_value": prev_val,
        "box_value": box_res.value,
        "choices": choices,
    }
