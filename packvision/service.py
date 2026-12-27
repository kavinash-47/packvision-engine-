"""Turns an uploaded photo into Evidence.

The decision engine never sees pixels. This module is the one place that runs the vision
parts, so each can be plugged in (or swapped for a better one) without touching the rules:

    detector         photo -> Ultralytics result    (damage detector)
    region_detector  photo -> list[Region]          (package / label / barcode / date block)
    ocr_reader       photo -> list[OcrReading]      (two engines per field)
    anomaly_scorer   photo -> float 0..1            (PatchCore)
    damage_scorer    photo -> float 0..1            (whole-photo damage classifier)

A part that is not plugged in simply leaves its check as "not evaluated"; the engine then
says so in the summary. Nothing is ever invented.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional, Protocol

from .adapters import barcode_from_image, detections_from_yolo, quality_from_image
from .models import Evidence, OcrReading, Region

log = logging.getLogger("packvision.service")

MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_IMAGE_SIDE = 8000
MAX_IMAGE_PIXELS = 50_000_000  # about 8000 x 6000; stops a tiny file that claims to be a huge picture
MIN_IMAGE_SIDE = 32


class ImageError(ValueError):
    """The upload is not a usable image."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _header_size(data: bytes) -> Optional[tuple[int, int]]:
    """Width and height from the file header, without decoding the pixels (None if unknown).

    Pillow refuses to even open a picture far above its pixel limit; that is reported as "too large" here,
    so such a file never reaches the full decoder (which would try to allocate gigabytes)."""
    import io
    import warnings

    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as im:
                return int(im.width), int(im.height)
    except Image.DecompressionBombError as exc:
        raise ImageError(
            f"The image has more than {MAX_IMAGE_PIXELS // 1_000_000} million pixels.", status_code=413
        ) from exc
    except Exception:  # noqa: BLE001 - any unknown/odd format: let OpenCV decide
        return None


def decode_image(data: bytes) -> Any:
    """Bytes -> BGR numpy image. Raises ImageError for anything that is not a normal photo."""
    import cv2
    import numpy as np

    if not data:
        raise ImageError("The uploaded file is empty.")
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageError(f"The image is larger than {MAX_IMAGE_BYTES // (1024 * 1024)} MB.", status_code=413)
    size = _header_size(data)
    if size is not None:
        _check_size(*size)
    try:
        img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ImageError("The file is not a readable JPEG, PNG or WebP image.") from exc
    if img is None:
        raise ImageError("The file is not a readable JPEG, PNG or WebP image.")
    h, w = img.shape[:2]
    _check_size(w, h)
    return img


def _check_size(w: int, h: int) -> None:
    if max(h, w) > MAX_IMAGE_SIDE:
        raise ImageError(f"The image is larger than {MAX_IMAGE_SIDE} pixels on one side.", status_code=413)
    if w * h > MAX_IMAGE_PIXELS:
        raise ImageError(f"The image has more than {MAX_IMAGE_PIXELS // 1_000_000} million pixels.", status_code=413)
    if min(h, w) < MIN_IMAGE_SIDE:
        raise ImageError(f"The image is too small to inspect (under {MIN_IMAGE_SIDE} pixels on one side).")


def image_extension(data: bytes) -> str:
    """File extension from the first bytes (never from the user's file name)."""
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".img"


class Analyzer(Protocol):
    def analyze(self, image_id: str, bgr: Any) -> Evidence: ...


class DefaultAnalyzer:
    def __init__(
        self,
        detector: Optional[Callable[[Any], Any]] = None,
        region_detector: Optional[Callable[[Any], list[Region]]] = None,
        ocr_reader: Optional[Callable[[Any], list[OcrReading]]] = None,
        anomaly_scorer: Optional[Callable[[Any], float]] = None,
        damage_scorer: Optional[Callable[[Any], float]] = None,
        read_barcode: bool = True,
        model_versions: Optional[dict[str, str]] = None,
        load_timings: Optional[dict[str, float]] = None,
    ) -> None:
        self.detector = detector
        self.region_detector = region_detector
        self.ocr_reader = ocr_reader
        self.anomaly_scorer = anomaly_scorer
        self.damage_scorer = damage_scorer
        self.read_barcode = read_barcode
        self.load_timings = dict(load_timings or {})
        if model_versions is not None:
            self.model_versions = dict(model_versions)
        else:
            versions: dict[str, str] = {}
            if detector is not None and getattr(detector, "model_version", None):
                versions["detector"] = str(detector.model_version)
            if ocr_reader is not None and getattr(ocr_reader, "engines", None):
                versions["ocr"] = ", ".join(ocr_reader.engines)
            if read_barcode:
                versions["barcode"] = "zxing-cpp"
            if anomaly_scorer is not None:
                versions["anomaly"] = str(getattr(anomaly_scorer, "model_version", "custom"))
            self.model_versions = versions

    def analyze(self, image_id: str, bgr: Any) -> Evidence:
        barcode = None
        if self.read_barcode:
            try:
                barcode = barcode_from_image(bgr)
            except ImportError:
                # zxing-cpp is not installed: leave the barcode unread so the engine asks for REVIEW.
                log.warning("zxing-cpp is not installed; barcodes will not be read")
        ocr: list[OcrReading] = []
        regions: list[Region] = []
        if self.region_detector:
            regions = self.region_detector(bgr)
        if self.ocr_reader:
            with_regions = getattr(self.ocr_reader, "read_with_regions", None)
            if with_regions is not None and self.region_detector is None:
                ocr, regions = with_regions(bgr)
            else:
                ocr = self.ocr_reader(bgr)
        if barcode is not None and barcode.decoded and barcode.box and not any(r.kind == "barcode" for r in regions):
            # FR4: the barcode reader already knows where the code is, so record it as a region.
            regions = [*regions, Region(kind="barcode", confidence=1.0, box=barcode.box)]
        return Evidence(
            image_id=image_id,
            quality=quality_from_image(bgr),
            detections=detections_from_yolo(self.detector(bgr)) if self.detector else [],
            detector_ran=self.detector is not None,
            regions=regions,
            ocr=ocr,
            barcode=barcode,
            anomaly_score=float(self.anomaly_scorer(bgr)) if self.anomaly_scorer else None,
            damage_score=float(self.damage_scorer(bgr)) if self.damage_scorer else None,
            model_versions=dict(self.model_versions),
        )
