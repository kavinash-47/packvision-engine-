"""Evidence record artifacts: annotated photo + cropped boxes (detections, regions, OCR fields).

All paths returned are relative to `data_dir` so they work across machines and tests.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from .models import Evidence, EvidenceCrop

_CROP_PADDING_PX = 10


def _clamp_box(box: Optional[list[float]], width: int, height: int, pad: int = 0) -> Optional[tuple[int, int, int, int]]:
    if not box or len(box) != 4 or width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = (float(v) for v in box)
    if x2 <= x1 or y2 <= y1:
        return None
    ix1 = max(0, min(width - 1, int(round(x1)) - pad))
    iy1 = max(0, min(height - 1, int(round(y1)) - pad))
    ix2 = max(0, min(width, int(round(x2)) + pad))
    iy2 = max(0, min(height, int(round(y2)) + pad))
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    return ix1, iy1, ix2, iy2


def _draw_box(canvas: Any, coords: tuple[int, int, int, int], text: str, color: tuple[int, int, int]) -> None:
    import cv2

    x1, y1, x2, y2 = coords
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    (tw, th), baseline = cv2.getTextSize(text, font, scale, 1)
    ty = y1 - 6 if y1 - th - 8 >= 0 else min(canvas.shape[0] - 4, y1 + th + 8)
    bg_y1 = max(0, ty - th - 4)
    bg_y2 = min(canvas.shape[0], ty + baseline + 2)
    cv2.rectangle(canvas, (x1, bg_y1), (min(canvas.shape[1], x1 + tw + 6), bg_y2), color, -1)
    cv2.putText(canvas, text, (x1 + 3, max(th + 2, ty)), font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def _iter_boxed_items(evidence: Evidence, width: int, height: int) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for d in evidence.detections:
        coords = _clamp_box(d.box, width, height)
        if coords:
            items.append({
                "kind": "detection",
                "label": d.label,
                "field": None,
                "engine": None,
                "text": f"{d.label} {d.confidence:.2f}",
                "color": (0, 0, 220),
                "coords": coords,
                "raw_box": [float(v) for v in d.box],  # type: ignore[union-attr]
            })
    for r in evidence.regions:
        coords = _clamp_box(r.box, width, height)
        if coords:
            items.append({
                "kind": "region",
                "label": r.kind,
                "field": None,
                "engine": None,
                "text": f"{r.kind} {r.confidence:.2f}",
                "color": (210, 110, 0),
                "coords": coords,
                "raw_box": [float(v) for v in r.box],
            })
    for o in evidence.ocr:
        coords = _clamp_box(o.box, width, height)
        if coords:
            items.append({
                "kind": "ocr",
                "label": o.field,
                "field": o.field,
                "engine": o.engine,
                "text": f"{o.field} ({o.engine})",
                "color": (0, 150, 40),
                "coords": coords,
                "raw_box": [float(v) for v in o.box],  # type: ignore[union-attr]
            })
    return items


def save_evidence_artifacts(bgr: Any, evidence: Evidence, data_dir: Path, inspection_id: int) -> Evidence:
    """Save annotated photo and crops under `data_dir/evidence/` when boxes exist."""
    if bgr is None:
        return evidence
    import cv2

    h, w = bgr.shape[:2]
    items = _iter_boxed_items(evidence, w, h)
    if not items:
        return evidence

    annotated = bgr.copy()
    for it in items:
        _draw_box(annotated, it["coords"], it["text"], it["color"])

    ann_rel = f"evidence/{inspection_id}_annotated.jpg"
    ann_path = data_dir / ann_rel
    ann_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(ann_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        return evidence

    crops_dir_rel = f"evidence/{inspection_id}_crops"
    (data_dir / crops_dir_rel).mkdir(parents=True, exist_ok=True)
    crops: list[EvidenceCrop] = []
    for idx, it in enumerate(items):
        padded = _clamp_box(it["raw_box"], w, h, pad=_CROP_PADDING_PX)
        if not padded:
            continue
        x1, y1, x2, y2 = padded
        crop_img = bgr[y1:y2, x1:x2]
        if crop_img.size == 0:
            continue
        safe_label = re.sub(r"[^A-Za-z0-9_-]", "_", it["label"])[:32] or "box"
        crop_rel = f"{crops_dir_rel}/{idx}_{it['kind']}_{safe_label}.jpg"
        if cv2.imwrite(str(data_dir / crop_rel), crop_img, [cv2.IMWRITE_JPEG_QUALITY, 88]):
            crops.append(
                EvidenceCrop(
                    index=idx,
                    kind=it["kind"],
                    label=it["label"],
                    field=it["field"],
                    engine=it["engine"],
                    box=it["raw_box"],
                    path=crop_rel,
                )
            )

    return evidence.model_copy(update={"annotated_image_path": ann_rel, "crops": crops})
