"""Adapters: turn the real vision tools' output into an Evidence object.

Heavy libraries (OpenCV, zxing-cpp) are imported inside the functions, so the
decision engine itself still runs with only pydantic + pyyaml installed.

    quality_from_image   OpenCV            -> QualityReport
    barcode_from_image   zxing-cpp         -> BarcodeReading
    detections_from_yolo Ultralytics result -> list[Detection]
    build_evidence       all of the above  -> Evidence

OCR and the anomaly score are passed in when available; the engine reports any
check that did not run as SKIPPED.
"""

from __future__ import annotations

from typing import Any, Optional

from .models import BarcodeReading, Detection, Evidence, OcrReading, QualityReport

# Photos are resized so the blur number does not depend on camera resolution.
_QUALITY_LONG_SIDE = 640


def quality_from_image(bgr: Any) -> QualityReport:
    """Blur (variance of the Laplacian) and brightness (mean grey) of a BGR image.

    framing_ok is always True for now: a framing check needs a decision about
    what 'in frame' means for your own photo setup.
    """
    import cv2

    h, w = bgr.shape[:2]
    scale = _QUALITY_LONG_SIDE / max(h, w)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    small = cv2.resize(bgr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interp)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return QualityReport(
        blur_score=float(cv2.Laplacian(grey, cv2.CV_64F).var()),
        brightness=float(grey.mean()),
        framing_ok=True,
    )


TILE_FRACTIONS = (0.5, 0.4, 0.33, 0.25)  # tile sizes (share of the photo) tried when the whole photo reads nothing


def _is_retail(barcode: Any) -> bool:
    return str(barcode.format.name).upper().startswith(("EAN", "UPC"))


def _barcodes_in_tiles(bgr: Any, zxingcpp: Any) -> tuple[list, tuple[int, int]]:
    """A small barcode in a big, busy photo is often missed as a whole but read from a closer crop.

    Overlapping tiles of several sizes are tried (about a second in total); the first tile that holds a
    retail (EAN/UPC) code wins. Check digits are verified later, so a wrong read is not trusted."""
    h, w = bgr.shape[:2]
    for frac in TILE_FRACTIONS:
        th, tw = max(1, int(h * frac)), max(1, int(w * frac))
        step_y, step_x = max(1, th // 2), max(1, tw // 2)
        for y in range(0, max(1, h - th + 1), step_y):
            for x in range(0, max(1, w - tw + 1), step_x):
                found = zxingcpp.read_barcodes(bgr[y:y + th, x:x + tw])
                if any(_is_retail(b) for b in found):
                    return found, (x, y)
    return [], (0, 0)


def _barcode_box(barcode: Any, offset: tuple[int, int] = (0, 0)) -> Optional[list[float]]:
    """x1, y1, x2, y2 of a zxing-cpp result in full-photo pixels (None if the library gives no position)."""
    pos = getattr(barcode, "position", None)
    if pos is None:
        return None
    try:
        pts = [pos.top_left, pos.top_right, pos.bottom_right, pos.bottom_left]
        xs = [float(p.x) + offset[0] for p in pts]
        ys = [float(p.y) + offset[1] for p in pts]
    except (AttributeError, TypeError):
        return None
    return [min(xs), min(ys), max(xs), max(ys)]


def barcode_from_image(bgr: Any) -> BarcodeReading:
    """First barcode found. 'Nothing found' and 'unreadable' look the same to a
    camera, so both are reported as decoded=False (the engine sends both to REVIEW)."""
    import zxingcpp

    found = zxingcpp.read_barcodes(bgr)
    # A pack can carry a QR code (website, batch tracking) next to its product barcode.
    # The product check needs the retail code, so prefer EAN/UPC — and if the whole photo
    # only caught a QR code, still search tiles for an EAN/UPC before falling back to QR.
    retail = [b for b in found if _is_retail(b)]
    offset = (0, 0)
    if not retail:
        tile_found, tile_offset = _barcodes_in_tiles(bgr, zxingcpp)
        if tile_found:
            found, offset = tile_found, tile_offset
            retail = [b for b in found if _is_retail(b)]
    if not found:
        return BarcodeReading(decoded=False)
    chosen = retail[0] if retail else found[0]
    return BarcodeReading(
        decoded=True, value=chosen.text, symbology=str(chosen.format.name), box=_barcode_box(chosen, offset)
    )


def detections_from_yolo(result: Any, names: Optional[dict[int, str]] = None) -> list[Detection]:
    """One Ultralytics `Results` object -> Detections (boxes in pixels)."""
    names = names if names is not None else result.names
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    out: list[Detection] = []
    for cls, conf, xyxy in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()):
        out.append(
            Detection(
                label=str(names[int(cls)]),
                confidence=max(0.0, min(1.0, float(conf))),
                box=[float(v) for v in xyxy],
            )
        )
    return out


def build_evidence(
    image_id: str,
    bgr: Any,
    yolo_result: Any = None,
    *,
    ocr: Optional[list[OcrReading]] = None,
    anomaly_score: Optional[float] = None,
    read_barcode: bool = True,
) -> Evidence:
    """Everything known about one photo, in the shape the engine reads."""
    return Evidence(
        image_id=image_id,
        quality=quality_from_image(bgr),
        detections=detections_from_yolo(yolo_result) if yolo_result is not None else [],
        detector_ran=yolo_result is not None,
        ocr=ocr or [],
        barcode=barcode_from_image(bgr) if read_barcode else None,
        anomaly_score=anomaly_score,
    )
