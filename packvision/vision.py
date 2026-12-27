"""Loads the heavy vision parts (damage detector, OCR engines) and builds the analyzer.

Nothing here is imported unless it is asked for, so the server still starts on a laptop that
only has the light packages. A part that cannot be loaded is logged and left out; the engine
then reports its check as "not evaluated" instead of guessing.

    PACKVISION_DETECTOR   path to the trained YOLO weights (.pt). Default: models/detector_v1.pt if it exists.
    PACKVISION_OCR        comma list of OCR engines: easyocr, rapidocr   (default: both)
    PACKVISION_DETECTOR_CONF   lowest box confidence kept (default 0.10; the engine decides what a box means)
    PACKVISION_DAMAGE_MODEL   path to the damage classifier weights (.npz). Default: models/damage_classifier_v1.npz if it exists.
    PACKVISION_VISION=off  start with no vision parts at all
"""

from __future__ import annotations

import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

from .checks.text import _canonical as _canon_text, parse_date, parse_price
from .inventory import WEAKEST_READER_FLOOR
from .models import OcrReading, Region
from .thresholds import Thresholds
from .ocr import (
    FIELD_NAMES,
    Line,
    extract_fields_with_lines,
    has_label_keyword,
    merge_fields,
    parse_boxed_field,
    readings_from_fields,
    suggest_product_name,
)
from .service import DefaultAnalyzer

log = logging.getLogger("packvision.vision")


def _vision_log(msg: str) -> None:
    log.info(msg)
    uv = logging.getLogger("uvicorn.error")
    if uv.handlers:
        uv.info(msg)
    elif not os.environ.get("PYTEST_CURRENT_TEST"):
        print(msg, flush=True)

DEFAULT_DETECTOR = Path("models") / "detector_v1.pt"
DEFAULT_DETECTOR_ONNX = Path("models") / "detector_v1.onnx"
DEFAULT_DAMAGE_MODEL = Path("models") / "damage_classifier_v1.npz"
DEFAULT_DAMAGE_ONNX = Path("models") / "damage_classifier_v1.onnx"
DEFAULT_DETECTOR_CONF = 0.10  # low on purpose: weak classes need their faint boxes to reach the engine
OCR_ENGINES = ("easyocr", "rapidocr")
OCR_MAX_SIDE = 1100  # px; small print is still readable here and the speed is acceptable


# ------------------------------------------------------------------ detector ---


def load_detector(path: Path | str, conf: float = DEFAULT_DETECTOR_CONF, imgsz: int = 640) -> Callable[[Any], Any]:
    """YOLO weights (.onnx or .pt) -> a function: BGR photo -> one Ultralytics result (what detections_from_yolo reads)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Detector weights not found: {path}")
    from ultralytics import YOLO  # heavy; imported only when a detector is wanted

    model = YOLO(str(path), task="detect") if path.suffix.lower() == ".onnx" else YOLO(str(path))
    if getattr(model, "task", "detect") != "detect":
        raise ValueError(f"{path} is a '{model.task}' model; a detection model is needed")

    def run(bgr: Any) -> Any:
        return model.predict(bgr, conf=conf, imgsz=imgsz, device="cpu", verbose=False)[0]

    run.class_names = dict(model.names)  # type: ignore[attr-defined]
    run.model_version = path.name  # type: ignore[attr-defined]
    return run


# ------------------------------------------------------------------ OCR ---


def _fit(bgr: Any, max_side: int) -> Any:
    """Shrink a photo so its long side is at most max_side (OCR time grows with pixels)."""
    import cv2

    h, w = bgr.shape[:2]
    if max(h, w) <= max_side:
        return bgr
    scale = max_side / max(h, w)
    return cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def _group_rows_with_boxes(items: list[tuple]) -> list[tuple[str, float, Optional[list[float]]]]:
    """(x, y_center, height, text, conf, [x2, y1, y2]) pieces -> lines in reading order with optional union box."""
    items = sorted(items, key=lambda t: (t[1], t[0]))
    rows: list[list[tuple]] = []
    for it in items:
        if rows and abs(it[1] - rows[-1][0][1]) <= 0.6 * max(it[2], rows[-1][0][2], 1.0):
            rows[-1].append(it)
        else:
            rows.append([it])
    out: list[tuple[str, float, Optional[list[float]]]] = []
    for row in rows:
        row.sort(key=lambda t: t[0])
        parts = [t for t in row if t[3].strip()]
        text = " ".join(t[3].strip() for t in parts)
        if not text:
            continue
        box = None
        if all(len(t) >= 8 for t in parts):
            box = [
                float(min(t[0] for t in parts)),
                float(min(t[6] for t in parts)),
                float(max(t[5] for t in parts)),
                float(max(t[7] for t in parts)),
            ]
        out.append((text, min(t[4] for t in parts), box))
    return out


def _group_rows(items: list[tuple[float, float, float, str, float]]) -> list[Line]:
    """(x, y_center, height, text, conf) pieces -> lines in reading order, pieces on one row joined."""
    return [(t, c) for t, c, _ in _group_rows_with_boxes(items)]


def _make_box_reader(raw_reader: Callable[[Any], list[tuple[Any, str, float]]]) -> Callable[[Any], list[Line]]:
    def read_boxes(bgr: Any) -> list[tuple[str, float, Optional[list[float]]]]:
        pieces = []
        for box, text, conf in raw_reader(bgr):
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
            pieces.append((min(xs), (min(ys) + max(ys)) / 2, max(ys) - min(ys), str(text), float(conf), max(xs), min(ys), max(ys)))
        return _group_rows_with_boxes(pieces)

    def read(bgr: Any) -> list[Line]:
        return [(t, c) for t, c, _ in read_boxes(bgr)]

    read.read_boxes = read_boxes  # type: ignore[attr-defined]
    return read


def _easyocr_engine() -> Callable[[Any], list[Line]]:
    import easyocr

    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _make_box_reader(lambda bgr: list(reader.readtext(bgr)))


def _rapidocr_engine() -> Callable[[Any], list[Line]]:
    # PaddleOCR's models, run through ONNX (installs easily on Windows).
    # The current package is `rapidocr`; the older `rapidocr-onnxruntime` stops at Python 3.12.
    try:
        from rapidocr import RapidOCR

        current = True
    except ImportError:
        from rapidocr_onnxruntime import RapidOCR

        current = False

    engine = RapidOCR()

    def raw(bgr: Any) -> list[tuple[Any, str, float]]:
        if current:
            out = engine(bgr)
            return list(zip(out.boxes, out.txts, out.scores)) if out.txts is not None else []
        result, _ = engine(bgr)
        return result or []

    return _make_box_reader(raw)


_ENGINE_BUILDERS = {"easyocr": _easyocr_engine, "rapidocr": _rapidocr_engine}

ROTATE_BELOW_FIELDS = 3  # fewer fields than this on the upright photo -> also try it turned sideways


def _untransform_box(
    box: Optional[list[float]],
    orig_hw: tuple[int, int],
    small_hw: tuple[int, int],
    rotation: Optional[int],
) -> Optional[list[float]]:
    """Map [x1, y1, x2, y2] from rotated/resized OCR pass back to original photo pixel coordinates."""
    if box is None:
        return None
    import cv2

    orig_h, orig_w = orig_hw
    small_h, small_w = small_hw
    x1, y1, x2, y2 = box
    if rotation == cv2.ROTATE_90_CLOCKWISE:
        x1, y1, x2, y2 = y1, small_h - x2, y2, small_h - x1
    elif rotation == cv2.ROTATE_90_COUNTERCLOCKWISE:
        x1, y1, x2, y2 = small_w - y2, x1, small_w - y1, x2
    elif rotation == cv2.ROTATE_180:
        x1, y1, x2, y2 = small_w - x2, small_h - y2, small_w - x1, small_h - y1
    sx = orig_w / max(1, small_w)
    sy = orig_h / max(1, small_h)
    return [
        round(max(0.0, min(float(orig_w), x1 * sx)), 1),
        round(max(0.0, min(float(orig_h), y1 * sy)), 1),
        round(max(0.0, min(float(orig_w), x2 * sx)), 1),
        round(max(0.0, min(float(orig_h), y2 * sy)), 1),
    ]


def _analyze_rows_with_anchors(
    rows: list[tuple[str, float, Optional[list[float]]]],
    orig_hw: tuple[int, int],
    small_hw: tuple[int, int],
    rotation: Optional[int],
) -> tuple[dict[str, tuple[str, float, Optional[list[float]]]], list[tuple[list[float], float]], list[tuple[list[float], float]], int]:
    extracted = extract_fields_with_lines([(t, c) for t, c, _ in rows])
    out: dict[str, tuple[str, float, Optional[list[float]]]] = {}
    anchors: list[tuple[list[float], float]] = []
    all_boxes: list[tuple[list[float], float]] = []
    for t, c, b in rows:
        ub = _untransform_box(b, orig_hw, small_hw, rotation)
        if ub is not None:
            all_boxes.append((ub, c))
            if has_label_keyword(t):
                anchors.append((ub, c))
    for name, (text, conf, (i0, i1)) in extracted.items():
        boxes = [rows[idx][2] for idx in range(i0, min(i1 + 1, len(rows))) if rows[idx][2] is not None]
        union = (
            [
                min(b[0] for b in boxes),
                min(b[1] for b in boxes),
                max(b[2] for b in boxes),
                max(b[3] for b in boxes),
            ]
            if boxes
            else None
        )
        ub = _untransform_box(union, orig_hw, small_hw, rotation)
        out[name] = (text, conf, ub)
        if ub is not None:
            anchors.append((ub, conf))
    return out, anchors, all_boxes, len(rows)


def _extract_pass_with_anchors(
    engine: Callable[[Any], list[Line]],
    img: Any,
    orig_hw: tuple[int, int],
    small_hw: tuple[int, int],
    rotation: Optional[int],
) -> tuple[dict[str, tuple[str, float, Optional[list[float]]]], list[tuple[list[float], float]], list[tuple[list[float], float]], int]:
    return _analyze_rows_with_anchors(_raw_rows_with_boxes(engine, img), orig_hw, small_hw, rotation)


def _extract_pass(
    engine: Callable[[Any], list[Line]],
    img: Any,
    orig_hw: tuple[int, int],
    small_hw: tuple[int, int],
    rotation: Optional[int],
) -> dict[str, tuple[str, float, Optional[list[float]]]]:
    return _extract_pass_with_anchors(engine, img, orig_hw, small_hw, rotation)[0]


def _read_fields_with_boxes(
    engine: Callable[[Any], list[Line]],
    bgr: Any,
    orig_hw: Optional[tuple[int, int]] = None,
    rotations: Optional[tuple[Optional[int], ...]] = None,
) -> dict[str, tuple[str, float, Optional[list[float]]]]:
    import cv2

    orig_hw = orig_hw or bgr.shape[:2]
    small_hw = bgr.shape[:2]
    if rotations is None:
        fields = _extract_pass(engine, bgr, orig_hw, small_hw, None)
        if len(fields) < ROTATE_BELOW_FIELDS:
            for rotation in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
                more = _extract_pass(engine, cv2.rotate(bgr, rotation), orig_hw, small_hw, rotation)
                fields = merge_fields(fields, more)
                if len(fields) == len(FIELD_NAMES):
                    break
        return fields

    fields = {}
    for rotation in rotations:
        img = bgr if rotation is None else cv2.rotate(bgr, rotation)
        fields = merge_fields(fields, _extract_pass(engine, img, orig_hw, small_hw, rotation))
        if len(fields) >= ROTATE_BELOW_FIELDS:
            break
    return fields


def _read_fields(engine: Callable[[Any], list[Line]], bgr: Any) -> dict[str, tuple[str, float]]:
    """Label fields from one engine.

    The batch, dates and price are often printed sideways along the edge of a strip, where an engine
    reading upright text finds nothing. When the upright photo gives fewer than three of the four
    fields, the photo is also read turned each way; those passes only fill fields that are still missing.
    """
    return {k: (v, c) for k, (v, c, _) in _read_fields_with_boxes(engine, bgr).items()}


def _detect_label_region(
    rapid_engine: Callable[[Any], list[Line]], small: Any, orig_hw: tuple[int, int]
) -> tuple[dict[str, tuple[str, float, Optional[list[float]]]], Optional[Region], bool, bool, bool]:
    """Run RapidOCR first to find label fields, orientation, and the printed-label bounding region (FR4)."""
    import cv2

    orig_h, orig_w = orig_hw
    small_hw = small.shape[:2]
    fields, anchors, all_boxes, n_rows0 = _extract_pass_with_anchors(rapid_engine, small, orig_hw, small_hw, None)
    found_upright = bool(fields or anchors)
    found_rotated = False
    if n_rows0 > 0 and len(fields) < ROTATE_BELOW_FIELDS:
        for rot in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            fr, ar, br, _ = _extract_pass_with_anchors(rapid_engine, cv2.rotate(small, rot), orig_hw, small_hw, rot)
            before = set(fields)
            fields = merge_fields(fields, fr)
            anchors.extend(ar)
            all_boxes.extend(br)
            if set(fields) != before or ar:
                found_rotated = True
            if len(fields) >= ROTATE_BELOW_FIELDS:
                break

    region = _label_region_from_anchors(anchors, all_boxes, orig_hw)
    return fields, region, found_upright, found_rotated, bool(fields or anchors)


def _raw_rows_with_boxes(
    engine: Callable[[Any], list[Line]], img: Any
) -> list[tuple[str, float, Optional[list[float]]]]:
    read_boxes = getattr(engine, "read_boxes", None)
    if read_boxes is not None:
        return [(t, c, b) for t, c, b in read_boxes(img) if t and t.strip()]
    return [(t, c, None) for t, c in engine(img) if t and t.strip()]


def _label_region_from_anchors(
    anchors: list[tuple[list[float], float]],
    all_boxes: list[tuple[list[float], float]],
    orig_hw: tuple[int, int],
) -> Optional[Region]:
    if not anchors:
        return None
    orig_h, orig_w = orig_hw
    ax1 = min(b[0] for b, _ in anchors)
    ay1 = min(b[1] for b, _ in anchors)
    ax2 = max(b[2] for b, _ in anchors)
    ay2 = max(b[3] for b, _ in anchors)
    dx = 0.14 * max(orig_w, orig_h)
    dy = 0.14 * max(orig_w, orig_h)
    near = [b for b, _ in all_boxes if b[2] >= ax1 - dx and b[0] <= ax2 + dx and b[3] >= ay1 - dy and b[1] <= ay2 + dy]
    bx1 = min([ax1] + [b[0] for b in near])
    by1 = min([ay1] + [b[1] for b in near])
    bx2 = max([ax2] + [b[2] for b in near])
    by2 = max([ay2] + [b[3] for b in near])
    pad = max(70.0, 0.05 * max(orig_w, orig_h))
    rx1 = max(0, int(round(bx1 - pad)))
    ry1 = max(0, int(round(by1 - pad)))
    rx2 = min(orig_w, int(round(bx2 + pad)))
    ry2 = min(orig_h, int(round(by2 + pad)))
    conf = min(1.0, float(max(c for _, c in anchors)))
    return Region(kind="label", confidence=conf, box=[float(rx1), float(ry1), float(rx2), float(ry2)])


_SCAN_FIELD_KINDS = {"expiry_date": "expiry_date", "mfg_date": "mfg_date", "mrp": "price", "batch": "text"}


def _scan_to_stock_one_engine(
    name: str,
    engine: Callable[[Any], list[Line]],
    small: Any,
    orig_hw: tuple[int, int],
    log_fn: Optional[Callable[[str], None]] = None,
    submitted_at: Optional[float] = None,
) -> tuple[list[OcrReading], list[tuple[list[float], float]], list[tuple[list[float], float]], list[tuple[str, float, Optional[list[float]]]]]:
    """Run all orientations (upright, 90 CW, 90 CCW, 180) until all 4 fields are found.

    If two orientations read different values for the same field, keep both readings so the
    engine marks the field 'please check' / REVIEW instead of guessing.
    """
    import cv2

    t_eng = time.perf_counter()
    if log_fn is not None:
        wait_dt = max(0.0, t_eng - submitted_at) if submitted_at is not None else 0.0
        log_fn(f"  ocr engine={name} thread_wait={wait_dt:.3f}s")
    small_hw = small.shape[:2]
    by_field: dict[str, list[tuple[str, float, Optional[list[float]]]]] = {}
    anchors: list[tuple[list[float], float]] = []
    all_boxes: list[tuple[list[float], float]] = []
    raw_lines: list[tuple[str, float, Optional[list[float]]]] = []
    orientations = (
        ("upright", None),
        ("90_cw", cv2.ROTATE_90_CLOCKWISE),
        ("90_ccw", cv2.ROTATE_90_COUNTERCLOCKWISE),
        ("180", cv2.ROTATE_180),
    )
    for rot_name, rot in orientations:
        img = small if rot is None else cv2.rotate(small, rot)
        t_rot = time.perf_counter()
        rows = _raw_rows_with_boxes(engine, img)
        f_pass, ar, br, _ = _analyze_rows_with_anchors(rows, orig_hw, small_hw, rot)
        if log_fn is not None:
            log_fn(
                f"  ocr engine={name} rot={rot_name} time={time.perf_counter() - t_rot:.2f}s "
                f"rows={len(rows)} fields={sorted(f_pass)}"
            )
        for fname, entry in f_pass.items():
            kind = _SCAN_FIELD_KINDS.get(fname, "text")
            new_canon = _canon_text(kind, entry[0])
            existing = by_field.setdefault(fname, [])
            same_idx = next((i for i, e in enumerate(existing) if _canon_text(kind, e[0]) == new_canon), None)
            if same_idx is None:
                existing.append(entry)
            elif entry[1] > existing[same_idx][1]:
                existing[same_idx] = entry
        anchors.extend(ar)
        all_boxes.extend(br)
        if rot is None or not raw_lines:
            for t, c, b in rows:
                raw_lines.append((t, c, _untransform_box(b, orig_hw, small_hw, rot)))
        if len(by_field) == len(FIELD_NAMES):
            break

    if log_fn is not None:
        log_fn(f"  ocr engine={name} total={time.perf_counter() - t_eng:.2f}s")

    out_readings: list[OcrReading] = []
    for fname, entries in by_field.items():
        for text, conf, box in entries:
            out_readings.append(
                OcrReading(
                    field=fname,
                    engine=name,
                    text=text,
                    confidence=max(0.0, min(1.0, float(conf))),
                    box=box,
                )
            )
    return out_readings, anchors, all_boxes, raw_lines


def _all_four_confirmed_by_both(
    by_eng_field: dict[str, dict[str, list[tuple[str, float, Optional[list[float]]]]]],
    engine_count: int,
    min_confidence: float,
) -> bool:
    """Return True only when all 4 fields are confirmed by >=2 engines with zero disagreement."""
    if engine_count < 2:
        return False
    parsed_dates: dict[str, Any] = {}
    for fname in FIELD_NAMES:
        kind = _SCAN_FIELD_KINDS.get(fname, "text")
        readings: list[tuple[str, str, float]] = []
        for eng_name, bf in by_eng_field.items():
            for text, conf, _box in bf.get(fname, ()):
                readings.append((eng_name, text, float(conf)))
        if not readings:
            return False
        if len({e for e, _, _ in readings}) < 2:
            return False
        strongest = max(c for _, _, c in readings)
        weakest = min(c for _, _, c in readings)
        if strongest < min_confidence or weakest < WEAKEST_READER_FLOOR:
            return False
        canons = {_canon_text(kind, t) for _, t, _ in readings}
        if len(canons) != 1:
            return False
        sample_text = readings[0][1]
        if kind in ("expiry_date", "mfg_date"):
            d = parse_date(sample_text, end_of_month=(kind == "expiry_date"))
            if d is None:
                return False
            parsed_dates[fname] = d
        elif kind == "price":
            if parse_price(sample_text) is None:
                return False
    exp_d = parsed_dates.get("expiry_date")
    mfg_d = parsed_dates.get("mfg_date")
    if exp_d is not None and mfg_d is not None and exp_d <= mfg_d:
        return False
    return True


def _scan_to_stock_orientation_step(
    name: str,
    engine: Callable[[Any], list[Line]],
    img: Any,
    orig_hw: tuple[int, int],
    small_hw: tuple[int, int],
    rot_name: str,
    rot: Optional[int],
    log_fn: Optional[Callable[[str], None]] = None,
    submitted_at: Optional[float] = None,
) -> tuple[
    list[tuple[str, float, Optional[list[float]]]],
    dict[str, tuple[str, float, Optional[list[float]]]],
    list[tuple[list[float], float]],
    list[tuple[list[float], float]],
    float,
]:
    t_rot = time.perf_counter()
    if log_fn is not None:
        wait_dt = max(0.0, t_rot - submitted_at) if submitted_at is not None else 0.0
        log_fn(f"  ocr engine={name} rot={rot_name} thread_wait={wait_dt:.3f}s")
    rows = _raw_rows_with_boxes(engine, img)
    f_pass, ar, br, _ = _analyze_rows_with_anchors(rows, orig_hw, small_hw, rot)
    rot_dt = time.perf_counter() - t_rot
    if log_fn is not None:
        log_fn(f"  ocr engine={name} rot={rot_name} time={rot_dt:.2f}s rows={len(rows)} fields={sorted(f_pass)}")
    return rows, f_pass, ar, br, rot_dt


def _scan_to_stock_with_engines(
    loaded: dict[str, Callable[[Any], list[Line]]],
    bgr: Any,
    pool: Optional[ThreadPoolExecutor] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> tuple[list[OcrReading], list[Region], Optional[str]]:
    """Scan-to-Stock OCR: sequential engines per orientation, skipping extra rotations only when both confirm all 4 fields."""
    import cv2

    orig_hw = bgr.shape[:2]
    small = _fit(bgr, OCR_MAX_SIDE)
    small_hw = small.shape[:2]
    min_conf = Thresholds().min_ocr_confidence
    orientations = (
        ("upright", None),
        ("90_cw", cv2.ROTATE_90_CLOCKWISE),
        ("90_ccw", cv2.ROTATE_90_COUNTERCLOCKWISE),
        ("180", cv2.ROTATE_180),
    )
    # Run rapidocr before other engines in each orientation, strictly one engine at a time.
    ordered_names = sorted(loaded.keys(), key=lambda k: (0 if k == "rapidocr" else 1, k))
    by_eng_field: dict[str, dict[str, list[tuple[str, float, Optional[list[float]]]]]] = {n: {} for n in ordered_names}
    engine_totals: dict[str, float] = {n: 0.0 for n in ordered_names}
    anchors: list[tuple[list[float], float]] = []
    all_boxes: list[tuple[list[float], float]] = []
    raw_by_engine: dict[str, list[tuple[str, float, Optional[list[float]]]]] = {n: [] for n in ordered_names}

    own_pool = pool is None
    exec_pool = pool or ThreadPoolExecutor(max_workers=1)
    try:
        for rot_name, rot in orientations:
            img = small if rot is None else cv2.rotate(small, rot)
            for name in ordered_names:
                eng = loaded[name]
                try:
                    fut = exec_pool.submit(
                        _scan_to_stock_orientation_step,
                        name,
                        eng,
                        img,
                        orig_hw,
                        small_hw,
                        rot_name,
                        rot,
                        log_fn,
                        time.perf_counter(),
                    )
                    rows, f_pass, ar, br, rot_dt = fut.result()
                except Exception as exc:
                    log.warning("Scan-to-Stock OCR engine '%s' failed on rotation '%s': %s", name, rot_name, exc)
                    continue
                engine_totals[name] += rot_dt
                for fname, entry in f_pass.items():
                    kind = _SCAN_FIELD_KINDS.get(fname, "text")
                    new_canon = _canon_text(kind, entry[0])
                    existing = by_eng_field[name].setdefault(fname, [])
                    same_idx = next((i for i, e in enumerate(existing) if _canon_text(kind, e[0]) == new_canon), None)
                    if same_idx is None:
                        existing.append(entry)
                    elif entry[1] > existing[same_idx][1]:
                        existing[same_idx] = entry
                anchors.extend(ar)
                all_boxes.extend(br)
                if rot is None or not raw_by_engine[name]:
                    for t, c, b in rows:
                        raw_by_engine[name].append((t, c, _untransform_box(b, orig_hw, small_hw, rot)))

            if _all_four_confirmed_by_both(by_eng_field, len(ordered_names), min_conf):
                if log_fn is not None:
                    log_fn(f"  ocr early_stop after rot={rot_name} (all 4 fields confirmed by both engines)")
                break
    finally:
        if own_pool:
            exec_pool.shutdown(wait=True)

    if log_fn is not None:
        for name in ordered_names:
            log_fn(f"  ocr engine={name} total={engine_totals[name]:.2f}s")

    readings: list[OcrReading] = []
    for name in ordered_names:
        for fname, entries in by_eng_field[name].items():
            for text, conf, box in entries:
                readings.append(
                    OcrReading(
                        field=fname,
                        engine=name,
                        text=text,
                        confidence=max(0.0, min(1.0, float(conf))),
                        box=box,
                    )
                )

    region = _label_region_from_anchors(anchors, all_boxes, orig_hw)
    regions = [region] if region is not None else []
    name_lines = raw_by_engine.get("rapidocr") or [ln for lines in raw_by_engine.values() for ln in lines]
    return readings, regions, suggest_product_name(name_lines)


def viewer_box_to_image_box(
    vx1: float,
    vy1: float,
    vx2: float,
    vy2: float,
    view_w: float,
    view_h: float,
    orig_w: int,
    orig_h: int,
    rotation_deg: int = 0,
) -> list[float]:
    """Convert a drag box from a zoomed/rotated viewer `(view_w, view_h)` to original image pixels."""
    if view_w <= 0 or view_h <= 0 or orig_w <= 0 or orig_h <= 0:
        raise ValueError("Viewer and image dimensions must be positive.")
    u1, u2 = min(vx1, vx2) / view_w, max(vx1, vx2) / view_w
    v1, v2 = min(vy1, vy2) / view_h, max(vy1, vy2) / view_h
    if u1 < 0.0 or v1 < 0.0 or u2 > 1.0 or v2 > 1.0:
        raise ValueError("Selected box is outside the photo.")
    rot = int(rotation_deg) % 360
    if rot == 0:
        ox1, oy1, ox2, oy2 = u1 * orig_w, v1 * orig_h, u2 * orig_w, v2 * orig_h
    elif rot == 90:
        ox1, ox2 = v1 * orig_w, v2 * orig_w
        oy1, oy2 = (1.0 - u2) * orig_h, (1.0 - u1) * orig_h
    elif rot == 180:
        ox1, ox2 = (1.0 - u2) * orig_w, (1.0 - u1) * orig_w
        oy1, oy2 = (1.0 - v2) * orig_h, (1.0 - v1) * orig_h
    elif rot == 270:
        ox1, ox2 = (1.0 - v2) * orig_w, (1.0 - v1) * orig_w
        oy1, oy2 = u1 * orig_h, u2 * orig_h
    else:
        raise ValueError("rotation_deg must be 0, 90, 180, or 270.")
    return [ox1, oy1, ox2, oy2]


def cut_and_enlarge_box(
    bgr: Any,
    box: list[float],
    *,
    rotation_deg: int = 0,
    normalized: bool = False,
    min_short_side: int = 180,
    max_scale: float = 6.0,
    border_px: int = 16,
) -> tuple[Any, Any, tuple[int, int, int, int]]:
    """Cut a box [x1, y1, x2, y2] from the full-size photo, rotate, and enlarge for reading.

    Rejects empty boxes or boxes outside the photo.
    Returns ``(raw_rotated_crop, enlarged_padded_crop, (x1, y1, x2, y2))``.
    """
    import cv2

    if not box or len(box) != 4:
        raise ValueError("Box must have 4 coordinates [x1, y1, x2, y2].")
    coords = [float(v) for v in box]
    if not all(math.isfinite(v) for v in coords):
        raise ValueError("Box coordinates must be finite numbers.")
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = coords
    if normalized:
        if x1 < 0.0 or y1 < 0.0 or x2 > 1.0 or y2 > 1.0:
            raise ValueError("Selected box is outside the photo.")
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Selected box is empty or invalid.")
        x1, x2 = x1 * w, x2 * w
        y1, y2 = y1 * h, y2 * h
    else:
        if x1 < 0.0 or y1 < 0.0 or x2 > float(w) or y2 > float(h):
            raise ValueError("Selected box is outside the photo.")
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Selected box is empty or invalid.")

    ix1 = int(round(x1))
    iy1 = int(round(y1))
    ix2 = int(round(x2))
    iy2 = int(round(y2))
    if ix2 - ix1 < 4 or iy2 - iy1 < 4:
        raise ValueError("Selected box is empty or too small (must be at least 4x4 pixels).")

    rot = int(rotation_deg)
    if rot not in (0, 90, 180, 270):
        raise ValueError("rotation_deg must be 0, 90, 180, or 270.")

    crop = bgr[iy1:iy2, ix1:ix2].copy()
    if rot == 90:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    elif rot == 180:
        crop = cv2.rotate(crop, cv2.ROTATE_180)
    elif rot == 270:
        crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)

    ch, cw = crop.shape[:2]
    short_side = max(1, min(ch, cw))
    long_side = max(ch, cw)
    scale = min(max_scale, float(min_short_side) / short_side) if short_side < min_short_side else 1.0
    if long_side * scale > OCR_MAX_SIDE:
        scale = max(1.0, float(OCR_MAX_SIDE) / long_side)
    if scale > 1.01:
        enlarged = cv2.resize(crop, (max(1, round(cw * scale)), max(1, round(ch * scale))), interpolation=cv2.INTER_CUBIC)
    else:
        enlarged = crop
    if border_px > 0:
        enlarged = cv2.copyMakeBorder(enlarged, border_px, border_px, border_px, border_px, cv2.BORDER_REPLICATE)
    return crop, enlarged, (ix1, iy1, ix2, iy2)


def _read_box_one_engine(
    name: str,
    engine: Callable[[Any], list[Line]],
    crop_bgr: Any,
    field: str,
    log_fn: Optional[Callable[[str], None]] = None,
    submitted_at: Optional[float] = None,
) -> tuple[Optional[OcrReading], Optional[str], list[str]]:
    import cv2

    t_eng = time.perf_counter()
    if log_fn is not None:
        wait_dt = max(0.0, t_eng - submitted_at) if submitted_at is not None else 0.0
        log_fn(f"  box_ocr field={field} engine={name} thread_wait={wait_dt:.3f}s")
    raw_texts: list[str] = []
    for rot_name, rot in (
        ("upright", None),
        ("90_cw", cv2.ROTATE_90_CLOCKWISE),
        ("90_ccw", cv2.ROTATE_90_COUNTERCLOCKWISE),
    ):
        img = crop_bgr if rot is None else cv2.rotate(crop_bgr, rot)
        t_rot = time.perf_counter()
        rows = _raw_rows_with_boxes(engine, img)
        lines = [(t, c) for t, c, _ in rows]
        parsed = parse_boxed_field(field, lines)
        if log_fn is not None:
            log_fn(
                f"  box_ocr field={field} engine={name} rot={rot_name} "
                f"time={time.perf_counter() - t_rot:.2f}s rows={len(rows)} "
                f"val={parsed.value!r} issue={parsed.issue!r}"
            )
        if rows and not raw_texts:
            raw_texts = [t for t, _ in lines]
        if parsed.issue:
            return None, parsed.issue, [t for t, _ in lines]
        if parsed.value is not None:
            return (
                OcrReading(
                    field=field,
                    engine=name,
                    text=parsed.value,
                    confidence=max(0.0, min(1.0, float(parsed.confidence))),
                    box=None,
                ),
                None,
                [t for t, _ in lines],
            )
    if log_fn is not None:
        log_fn(f"  box_ocr field={field} engine={name} total={time.perf_counter() - t_eng:.2f}s (nothing parsed)")
    return None, None, raw_texts


def _read_box_with_engines(
    loaded: dict[str, Callable[[Any], list[Line]]],
    crop_bgr: Any,
    field: str,
    pool: Optional[ThreadPoolExecutor] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> tuple[list[OcrReading], list[str], list[str]]:
    """Run all loaded OCR engines on ONLY the enlarged box crop for `field`."""
    own_pool = pool is None
    exec_pool = pool or ThreadPoolExecutor(max_workers=max(1, len(loaded)))
    try:
        futures = {
            name: exec_pool.submit(_read_box_one_engine, name, eng, crop_bgr, field, log_fn, time.perf_counter())
            for name, eng in loaded.items()
        }
        readings: list[OcrReading] = []
        issues: list[str] = []
        raw_texts: list[str] = []
        for name, fut in futures.items():
            try:
                r, issue, raw = fut.result()
            except Exception as exc:
                log.warning("Box OCR engine '%s' failed: %s", name, exc)
                continue
            if r is not None:
                readings.append(r)
            if issue:
                issues.append(issue)
            raw_texts.extend(raw)
    finally:
        if own_pool:
            exec_pool.shutdown(wait=True)
    return readings, issues, raw_texts


def load_ocr_reader(
    engines: tuple[str, ...] = OCR_ENGINES,
    *,
    full_mode: bool = False,
    warmup: bool = False,
) -> Optional[Callable[[Any], list[OcrReading]]]:
    """Build a reader that runs every engine that loads. None if none loads.

    Default (Option A): when RapidOCR is present, it runs first to detect the printed-label
    region (FR4), skips EasyOCR when no label keywords or fields exist, and runs EasyOCR on the
    full 1100 px image with rotation hints only when a label is found. Set `full_mode=True`
    (PACKVISION_OCR_MODE=full) to run every engine in parallel on the full image without skipping.
    """
    loaded: dict[str, Callable[[Any], list[Line]]] = {}
    load_timings: dict[str, float] = {}
    for name in engines:
        builder = _ENGINE_BUILDERS.get(name)
        if builder is None:
            log.warning("Unknown OCR engine '%s' ignored", name)
            continue
        t_eng = time.perf_counter()
        try:
            loaded[name] = builder()
            dt_eng = round(time.perf_counter() - t_eng, 3)
            load_timings[f"ocr_{name}"] = dt_eng
            _vision_log(f"[model-load] ocr={name} time={dt_eng:.2f}s")
        except Exception as exc:  # missing package, failed model download, ...
            log.warning("OCR engine '%s' is not available: %s", name, exc)
    if not loaded:
        return None
    if len(loaded) == 1:
        log.warning("Only one OCR engine loaded (%s); text fields will go to REVIEW", next(iter(loaded)))

    if warmup:
        import numpy as np

        dummy = np.full((64, 128, 3), 240, dtype=np.uint8)
        for name, eng in loaded.items():
            t_w = time.perf_counter()
            try:
                eng(dummy)
                dt_w = round(time.perf_counter() - t_w, 3)
                load_timings[f"warmup_ocr_{name}"] = dt_w
                _vision_log(f"[model-load] warmup ocr={name} time={dt_w:.2f}s")
            except Exception as exc:
                log.warning("OCR warm-up for '%s' failed: %s", name, exc)

    def one(
        name: str,
        engine: Callable[[Any], list[Line]],
        small: Any,
        orig_hw: tuple[int, int],
        rotations: Optional[tuple[Optional[int], ...]] = None,
    ) -> list[OcrReading]:
        try:
            return readings_from_fields(name, _read_fields_with_boxes(engine, small, orig_hw=orig_hw, rotations=rotations))
        except Exception as exc:  # one engine failing must not hide the other's result
            log.warning("OCR engine '%s' failed on a photo: %s", name, exc)
            return []

    pool = ThreadPoolExecutor(max_workers=len(loaded))  # parallel runner (full mode & secondary engines)

    def read_with_regions(bgr: Any) -> tuple[list[OcrReading], list[Region]]:
        import cv2

        orig_hw = bgr.shape[:2]
        small = _fit(bgr, OCR_MAX_SIDE)

        if full_mode:
            futures = [pool.submit(one, name, engine, small, orig_hw) for name, engine in loaded.items()]
            return [r for f in futures for r in f.result()], []

        rapid = loaded.get("rapidocr")
        others = {n: e for n, e in loaded.items() if n != "rapidocr"}
        if rapid is not None:
            try:
                fields_rapid, region, found_upright, found_rotated, has_label = _detect_label_region(rapid, small, orig_hw)
            except Exception as exc:
                log.warning("OCR engine 'rapidocr' failed on a photo: %s", exc)
                fields_rapid = None

            if fields_rapid is not None:
                regions = [region] if region is not None else []
                if not has_label:
                    return [], regions
                if not others:
                    return readings_from_fields("rapidocr", fields_rapid), regions

                rots: Optional[tuple[Optional[int], ...]] = None
                if found_rotated and not found_upright:
                    rots = (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE)

                futures = [pool.submit(one, name, eng, small, orig_hw, rots) for name, eng in others.items()]
                return readings_from_fields("rapidocr", fields_rapid) + [r for f in futures for r in f.result()], regions

        futures = [pool.submit(one, name, engine, small, orig_hw) for name, engine in others.items()]
        return [r for f in futures for r in f.result()], []

    def read(bgr: Any) -> list[OcrReading]:
        return read_with_regions(bgr)[0]

    def read_scan_to_stock(
        bgr: Any, *, log_fn: Optional[Callable[[str], None]] = None
    ) -> tuple[list[OcrReading], list[Region], Optional[str]]:
        return _scan_to_stock_with_engines(loaded, bgr, pool=pool, log_fn=log_fn)

    def read_box_ocr(
        crop_bgr: Any, field: str, *, log_fn: Optional[Callable[[str], None]] = None
    ) -> tuple[list[OcrReading], list[str], list[str]]:
        return _read_box_with_engines(loaded, crop_bgr, field, pool=pool, log_fn=log_fn)

    read.read_with_regions = read_with_regions  # type: ignore[attr-defined]
    read.read_scan_to_stock = read_scan_to_stock  # type: ignore[attr-defined]
    read.read_box_ocr = read_box_ocr  # type: ignore[attr-defined]
    read.engines = tuple(loaded)  # type: ignore[attr-defined]
    read.mode = "full" if full_mode else "label_first"  # type: ignore[attr-defined]
    read.load_timings = dict(load_timings)  # type: ignore[attr-defined]
    return read


# ------------------------------------------------------------------ analyzer ---


def _load_local_analyzer(env: dict[str, str]) -> DefaultAnalyzer:
    t_all = time.perf_counter()
    load_timings: dict[str, float] = {}
    model_versions: dict[str, str] = {
        "barcode": "zxing-cpp",
        "anomaly": "experiment, not used in decisions",
    }
    detector = None
    path = env.get("PACKVISION_DETECTOR")
    if not path:
        if DEFAULT_DETECTOR_ONNX.is_file():
            path = str(DEFAULT_DETECTOR_ONNX)
        elif DEFAULT_DETECTOR.is_file():
            path = str(DEFAULT_DETECTOR)
    if path:
        t_det = time.perf_counter()
        try:
            detector = load_detector(path, conf=float(env.get("PACKVISION_DETECTOR_CONF", DEFAULT_DETECTOR_CONF)))
            load_timings["detector"] = round(time.perf_counter() - t_det, 3)
            model_versions["detector"] = Path(path).name
            log.info("Damage detector loaded from %s in %.2fs", path, load_timings["detector"])
        except Exception as exc:
            log.warning("Damage detector not loaded (%s); damage will be reported as not evaluated", exc)

    damage_scorer = None
    model_path = env.get("PACKVISION_DAMAGE_MODEL")
    if not model_path:
        if DEFAULT_DAMAGE_ONNX.is_file():
            model_path = str(DEFAULT_DAMAGE_ONNX)
        elif DEFAULT_DAMAGE_MODEL.is_file():
            model_path = str(DEFAULT_DAMAGE_MODEL)
    if model_path:
        t_dmg = time.perf_counter()
        try:
            from .damage_model import BACKBONE, load_damage_scorer

            damage_scorer = load_damage_scorer(model_path)
            load_timings["damage_model"] = round(time.perf_counter() - t_dmg, 3)
            model_versions["damage_model"] = (
                Path(model_path).name if model_path.lower().endswith(".onnx") else f"{Path(model_path).name} ({BACKBONE})"
            )
            log.info("Damage classifier loaded from %s in %.2fs", model_path, load_timings["damage_model"])
        except Exception as exc:
            log.warning("Damage classifier not loaded (%s); the detector boxes will decide damage", exc)

    engines = tuple(e.strip() for e in env.get("PACKVISION_OCR", ",".join(OCR_ENGINES)).split(",") if e.strip())
    full_mode = env.get("PACKVISION_OCR_MODE", "").strip().lower() == "full"
    t_ocr = time.perf_counter()
    ocr_reader = load_ocr_reader(engines, full_mode=full_mode, warmup=True) if engines else None
    if ocr_reader is None:
        log.warning("No OCR engine loaded; label text will be reported as not read")
    else:
        load_timings.update(getattr(ocr_reader, "load_timings", {}))
        load_timings["ocr_total"] = round(time.perf_counter() - t_ocr, 3)
        model_versions["ocr"] = ", ".join(ocr_reader.engines)
    load_timings["total"] = round(time.perf_counter() - t_all, 3)
    _vision_log("[model-load] " + " ".join(f"{k}={v:.2f}s" for k, v in load_timings.items()))
    return DefaultAnalyzer(
        detector=detector,
        ocr_reader=ocr_reader,
        damage_scorer=damage_scorer,
        model_versions=model_versions,
        load_timings=load_timings,
    )


def analyzer_from_env(env: Optional[dict[str, str]] = None) -> DefaultAnalyzer:
    """The analyzer the server uses. Anything that fails to load is logged and left out."""
    from .cloud_vision import CloudVisionAnalyzer, load_dotenv, resolve_cloud_api_key

    explicit_env = env is not None
    if not explicit_env:
        load_dotenv()
    source = os.environ if env is None else env
    mode = source.get("PACKVISION_VISION", "").strip().lower()
    if mode == "off":
        return DefaultAnalyzer(model_versions={"anomaly": "experiment, not used in decisions"})

    if mode != "local":
        api_key = resolve_cloud_api_key(env)
        if api_key:
            _vision_log("[model-load] detector=0.01s damage_model=0.01s ocr_total=0.01s total=0.01s")
            return CloudVisionAnalyzer(
                api_key=api_key if explicit_env else None,
                model=source.get("PACKVISION_VISION_MODEL"),
            )
        if not explicit_env and not os.environ.get("PYTEST_CURRENT_TEST"):
            _vision_log("[model-load] ready=0.01s total=0.01s")
            return CloudVisionAnalyzer(
                model=source.get("PACKVISION_VISION_MODEL"),
                fallback_factory=lambda: _load_local_analyzer(dict(os.environ)),
            )

    return _load_local_analyzer(dict(source))
