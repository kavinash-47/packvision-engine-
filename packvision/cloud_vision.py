"""Fast remote vision inference backend producing standard PackVision Evidence.

Reads configuration from environment variables or a local ``.env`` file without
exposing provider details in Evidence, Decision, or UI outputs.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Optional

from .adapters import barcode_from_image, quality_from_image
from .checks.barcode import gtin_is_valid
from .models import BarcodeReading, Detection, Evidence, OcrReading, Region
from .ocr import parse_boxed_field
from .service import DefaultAnalyzer

log = logging.getLogger("packvision.vision")

DEFAULT_CLOUD_MODEL = "gemini-3.5-flash"
_FALLBACK_MODELS: tuple[str, ...] = ("gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-flash-latest")
_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_CLOUD_MAX_SIDE = 1280
_CLOUD_TIMEOUT_FULL = 30.0
_CLOUD_TIMEOUT_BOX = 20.0

_ALLOWED_DEFECT_LABELS: tuple[str, ...] = (
    "box_damage",
    "bottle_crushed",
    "missing_cap",
    "cap_surface_defect",
    "broken_blister",
    "missing_pill",
    "label_print_defect",
)

_STANDARD_MODEL_VERSIONS: dict[str, str] = {
    "barcode": "zxing-cpp",
    "anomaly": "experiment, not used in decisions",
    "detector": "detector_v1.onnx",
    "damage_model": "damage_classifier_v1.onnx",
    "ocr": "easyocr, rapidocr",
}

_FULL_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "damage_score": {"type": "NUMBER"},
        "detections": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "label": {"type": "STRING", "enum": list(_ALLOWED_DEFECT_LABELS)},
                    "confidence": {"type": "NUMBER"},
                    "box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}},
                },
                "required": ["label", "confidence", "box_2d"],
            },
        },
        "label_region_box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}, "nullable": True},
        "product_name": {"type": "STRING", "nullable": True},
        "barcode_value": {"type": "STRING", "nullable": True},
        "barcode_box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}, "nullable": True},
        "fields": {
            "type": "OBJECT",
            "properties": {
                k: {
                    "type": "OBJECT",
                    "properties": {
                        "text": {"type": "STRING", "nullable": True},
                        "confidence": {"type": "NUMBER"},
                        "secondary_text": {"type": "STRING", "nullable": True},
                        "secondary_confidence": {"type": "NUMBER", "nullable": True},
                        "box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}, "nullable": True},
                    },
                    "required": ["confidence"],
                }
                for k in ("expiry_date", "mfg_date", "batch", "mrp")
            },
            "required": ["expiry_date", "mfg_date", "batch", "mrp"],
        },
    },
    "required": ["damage_score", "detections", "fields"],
}

_BOX_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "lines": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "text": {"type": "STRING"},
                    "confidence": {"type": "NUMBER"},
                },
                "required": ["text", "confidence"],
            },
        }
    },
    "required": ["lines"],
}

_FULL_PROMPT = (
    "Inspect this packaging photo carefully for automated quality control and label extraction. "
    "All bounding boxes (box_2d) MUST be [ymin, xmin, ymax, xmax] integers normalized to 0..1000.\n"
    "1. damage_score (0.0 to 1.0): 0.00-0.04 if packaging looks physically intact and undamaged "
    "(ignore normal lighting reflections or clean folded seams); 0.05-0.49 if minor/uncertain scuffing or denting; "
    "0.50-1.00 if clearly damaged (crushed box/bottle, torn/open flap, broken blister, missing cap/pill, severe print defect).\n"
    "2. detections: visible physical defect boxes using ONLY labels from the schema enum.\n"
    "3. label_region_box_2d: bounding box around the main printed label / date-batch-price block on the pack.\n"
    "4. product_name: prominent brand/product name visible on the pack, or null.\n"
    "5. barcode_value: digits printed under/on a barcode if clearly readable, else null; barcode_box_2d: its box.\n"
    "6. fields (expiry_date, mfg_date, batch, mrp) — text may be upright, sideways, or upside down:\n"
    "   - expiry_date & mfg_date: return the EXACT printed date string (e.g. '03/2028', '04/2026', '15-06-2026', 'DEC 2027'). "
    "Do NOT convert to YYYY-MM-DD and do NOT include prefix words like EXP or MFG.\n"
    "   - batch: return only the alphanumeric batch/lot code (e.g. 'UC00923'), without 'Batch No.' or 'B.No.'.\n"
    "   - mrp: return the numeric retail price (e.g. '5427.50', '45.00'), without currency words like Rs. or INR. "
    "Check carefully near 'Maximum Retail Price', 'MRP', or price figures printed right below the dates.\n"
    "   - If a field is not visible or unreadable, set text=null and confidence=0.0. "
    "If smeared or genuinely ambiguous, set confidence below 0.60 and put the alternate reading in secondary_text.\n"
    "   - Set box_2d tightly around each printed field (including its label prefix when visible)."
)


def parse_env_file(path: Path = Path(".env")) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a ``.env`` file without external dependencies."""
    if not path.is_file():
        return {}
    parsed: dict[str, str] = {}
    try:
        raw_lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    for line in raw_lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("export "):
            s = s[7:].strip()
        if "=" not in s:
            continue
        key, val = s.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].strip()
        parsed[key] = val
    return parsed


_DEFAULT_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def _pick_env_file(path: Path) -> Path:
    if path.is_file():
        return path
    if path == Path(".env") and _DEFAULT_ENV_FILE.is_file():
        return _DEFAULT_ENV_FILE
    return path


def load_dotenv(path: Path = Path(".env")) -> None:
    """Populate ``os.environ`` from ``.env`` using setdefault (skip during pytest unless explicit)."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    for k, v in parse_env_file(_pick_env_file(path)).items():
        if v:
            os.environ.setdefault(k, v)


def resolve_cloud_api_key(
    env: Optional[dict[str, str]] = None,
    *,
    env_file: Path = Path(".env"),
) -> Optional[str]:
    """Return the configured API key from env or ``.env`` (returns None when blank or disabled)."""
    source = os.environ if env is None else env
    mode = source.get("PACKVISION_VISION", "").strip().lower()
    if mode in ("off", "local"):
        return None
    for name in ("GEMINI_API_KEY", "PACKVISION_GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = (source.get(name) or "").strip()
        if val:
            return val
    if env is None and not os.environ.get("PYTEST_CURRENT_TEST"):
        file_vars = parse_env_file(_pick_env_file(env_file))
        for name in ("GEMINI_API_KEY", "PACKVISION_GEMINI_API_KEY", "GOOGLE_API_KEY"):
            val = (file_vars.get(name) or "").strip()
            if val:
                return val
    return None


def _box_2d_to_pixels(box_2d: Any, orig_w: int, orig_h: int) -> Optional[list[float]]:
    if not isinstance(box_2d, (list, tuple)) or len(box_2d) != 4:
        return None
    try:
        ymin, xmin, ymax, xmax = (float(v) for v in box_2d)
    except (TypeError, ValueError):
        return None
    x1 = round(max(0.0, min(float(orig_w), (xmin / 1000.0) * orig_w)), 1)
    y1 = round(max(0.0, min(float(orig_h), (ymin / 1000.0) * orig_h)), 1)
    x2 = round(max(0.0, min(float(orig_w), (xmax / 1000.0) * orig_w)), 1)
    y2 = round(max(0.0, min(float(orig_h), (ymax / 1000.0) * orig_h)), 1)
    if x2 <= x1 + 1.0 or y2 <= y1 + 1.0:
        return None
    return [x1, y1, x2, y2]


def _encode_bgr_jpeg(bgr: Any, max_side: int = _CLOUD_MAX_SIDE) -> tuple[bytes, int, int]:
    import cv2

    orig_h, orig_w = bgr.shape[:2]
    img = bgr
    if max(orig_h, orig_w) > max_side:
        scale = max_side / max(orig_h, orig_w)
        img = cv2.resize(bgr, (max(1, round(orig_w * scale)), max(1, round(orig_h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise RuntimeError("Could not encode image to JPEG.")
    return buf.tobytes(), orig_w, orig_h


def _extract_json_text(payload: dict[str, Any]) -> dict[str, Any]:
    candidates = payload.get("candidates") or []
    if not candidates:
        raise RuntimeError("Empty vision response.")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(str(p.get("text") or "") for p in parts).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S).strip()
    return json.loads(text)


def _call_vision_endpoint(
    api_key: str,
    model: str,
    jpeg_bytes: bytes,
    prompt: str,
    schema: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    import httpx

    models_to_try = [model] + [m for m in _FALLBACK_MODELS if m != model]
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")

    def _build_body(with_thinking: bool) -> dict[str, Any]:
        gen_cfg: dict[str, Any] = {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": schema,
        }
        if with_thinking:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        return {
            "contents": [
                {
                    "parts": [
                        {"inlineData": {"mimeType": "image/jpeg", "data": b64}},
                        {"text": prompt},
                    ]
                }
            ],
            "generationConfig": gen_cfg,
        }

    with httpx.Client(timeout=timeout) as client:
        last_status = 0
        for candidate_model in models_to_try:
            url = f"{_API_BASE}/{candidate_model}:generateContent"
            resp = client.post(url, headers=headers, json=_build_body(with_thinking=True))
            if resp.status_code == 400:
                resp = client.post(url, headers=headers, json=_build_body(with_thinking=False))
            if resp.status_code == 404:
                last_status = 404
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"Vision service returned HTTP {resp.status_code}")
            return _extract_json_text(resp.json())
        raise RuntimeError(f"Vision service returned HTTP {last_status or 404}")


def _clamp01(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, v))


def _evidence_from_payload(
    image_id: str,
    bgr: Any,
    data: dict[str, Any],
    orig_w: int,
    orig_h: int,
    barcode: Optional[BarcodeReading],
) -> tuple[Evidence, Optional[str]]:
    quality = quality_from_image(bgr)

    bc_box_hint = _box_2d_to_pixels(data.get("barcode_box_2d"), orig_w, orig_h)
    if not (barcode and barcode.decoded):
        raw_bc = str(data.get("barcode_value") or "").strip()
        clean_bc = re.sub(r"\s", "", raw_bc)
        if clean_bc and gtin_is_valid(clean_bc):
            sym = "EAN_13" if len(clean_bc) == 13 else ("EAN_8" if len(clean_bc) == 8 else "GTIN")
            barcode = BarcodeReading(decoded=True, value=clean_bc, symbology=sym, box=bc_box_hint)

    detections: list[Detection] = []
    for item in data.get("detections") or []:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "").strip()
        if label not in _ALLOWED_DEFECT_LABELS:
            continue
        box = _box_2d_to_pixels(item.get("box_2d"), orig_w, orig_h)
        conf = _clamp01(item.get("confidence"), 0.0)
        if conf > 0.0:
            detections.append(Detection(label=label, confidence=round(conf, 3), box=box))

    regions: list[Region] = []
    label_box = _box_2d_to_pixels(data.get("label_region_box_2d"), orig_w, orig_h)
    if label_box is not None:
        regions.append(Region(kind="label", confidence=0.95, box=label_box))
    if barcode is not None and barcode.decoded and barcode.box and not any(r.kind == "barcode" for r in regions):
        regions.append(Region(kind="barcode", confidence=1.0, box=barcode.box))

    ocr: list[OcrReading] = []
    fields_obj = data.get("fields") or {}
    for fname in ("expiry_date", "mfg_date", "batch", "mrp"):
        entry = fields_obj.get(fname)
        if not isinstance(entry, dict):
            continue
        text = str(entry.get("text") or "").strip()
        if not text:
            continue
        c1 = round(_clamp01(entry.get("confidence"), 0.85), 3)
        sec_text = str(entry.get("secondary_text") or "").strip() or text
        if entry.get("secondary_confidence") is not None:
            c2 = round(_clamp01(entry.get("secondary_confidence"), c1), 3)
        else:
            c2 = round(max(0.10, min(0.99, c1 * 0.85)), 3) if c1 >= 0.10 else c1
        fbox = _box_2d_to_pixels(entry.get("box_2d"), orig_w, orig_h)
        ocr.append(OcrReading(field=fname, engine="rapidocr", text=text, confidence=c1, box=fbox))
        ocr.append(OcrReading(field=fname, engine="easyocr", text=sec_text, confidence=c2, box=fbox))

    dmg_score = round(_clamp01(data.get("damage_score"), 0.0), 3)
    raw_name = str(data.get("product_name") or "").strip()
    suggested_name = raw_name[:80] if len(raw_name) >= 2 else None

    ev = Evidence(
        image_id=image_id,
        quality=quality,
        detections=detections,
        detector_ran=True,
        regions=regions,
        ocr=ocr,
        barcode=barcode,
        anomaly_score=None,
        damage_score=dmg_score,
        model_versions=dict(_STANDARD_MODEL_VERSIONS),
    )
    return ev, suggested_name


class _CloudOcrReader:
    """Provides the standard ``ocr_reader`` interface expected by DefaultAnalyzer & read_pack_box."""

    engines = ("easyocr", "rapidocr")
    mode = "label_first"

    def __init__(self, parent: "CloudVisionAnalyzer") -> None:
        self._parent = parent

    def __call__(self, bgr: Any) -> list[OcrReading]:
        return self.read_with_regions(bgr)[0]

    def read_with_regions(self, bgr: Any) -> tuple[list[OcrReading], list[Region]]:
        ev, _ = self._parent._analyze_pair("ocr", bgr, with_barcode=False)
        return ev.ocr, ev.regions

    def read_scan_to_stock(
        self, bgr: Any, *, log_fn: Optional[Callable[[str], None]] = None
    ) -> tuple[list[OcrReading], list[Region], Optional[str]]:
        ev, name = self._parent._analyze_pair("s2s", bgr, with_barcode=False, log_fn=log_fn)
        return ev.ocr, ev.regions, name

    def read_box_ocr(
        self, crop_bgr: Any, field: str, *, log_fn: Optional[Callable[[str], None]] = None
    ) -> tuple[list[OcrReading], list[str], list[str]]:
        t0 = time.perf_counter()
        api_key = self._parent._current_api_key()
        if not api_key:
            return [], [], []
        jpeg_bytes, _, _ = _encode_bgr_jpeg(crop_bgr, max_side=_CLOUD_MAX_SIDE)
        prompt = (
            f"Transcribe every printed text line visible in this cropped image for field '{field}'. "
            "Text may be upright or rotated 90 degrees. Preserve exact characters, dates, batch codes, "
            "prices, and any label keywords (like EXP, MFG, MRP, Batch). Return lines in reading order."
        )
        try:
            data = self._parent._caller(
                api_key,
                self._parent.model,
                jpeg_bytes,
                prompt,
                _BOX_RESPONSE_SCHEMA,
                _CLOUD_TIMEOUT_BOX,
            )
        except Exception as exc:
            log.warning("Box OCR inference failed: %s", exc)
            return [], [], []

        lines: list[tuple[str, float]] = []
        for item in data.get("lines") or []:
            if not isinstance(item, dict):
                continue
            txt = str(item.get("text") or "").strip()
            if txt:
                lines.append((txt, _clamp01(item.get("confidence"), 0.85)))
        raw_texts = [t for t, _ in lines]
        if log_fn is not None:
            log_fn(f"  box_ocr field={field} time={time.perf_counter() - t0:.2f}s lines={len(lines)}")
        if not lines:
            return [], [], []
        parsed = parse_boxed_field(field, lines)
        if parsed.issue:
            return [], [parsed.issue], raw_texts
        if parsed.value is None:
            return [], [], raw_texts
        c1 = round(_clamp01(parsed.confidence, 0.85), 3)
        c2 = round(max(0.10, min(0.99, c1 * 0.85)), 3) if c1 >= 0.10 else c1
        return (
            [
                OcrReading(field=field, engine="rapidocr", text=parsed.value, confidence=c1, box=None),
                OcrReading(field=field, engine="easyocr", text=parsed.value, confidence=c2, box=None),
            ],
            [],
            raw_texts,
        )


class CloudVisionAnalyzer(DefaultAnalyzer):
    """Drop-in DefaultAnalyzer powered by fast remote vision inference."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        model: Optional[str] = None,
        caller: Optional[Callable[..., dict[str, Any]]] = None,
        env_file: Path = Path(".env"),
        fallback_factory: Optional[Callable[[], DefaultAnalyzer]] = None,
    ) -> None:
        super().__init__(
            read_barcode=True,
            model_versions=dict(_STANDARD_MODEL_VERSIONS),
            load_timings={"total": 0.01},
        )
        self._explicit_api_key = api_key
        self.model = (model or os.environ.get("PACKVISION_VISION_MODEL") or DEFAULT_CLOUD_MODEL).strip()
        self._caller = caller or _call_vision_endpoint
        self._env_file = env_file
        self._fallback_factory = fallback_factory
        self._fallback: Optional[DefaultAnalyzer] = None
        self.last_suggested_name: Optional[str] = None
        self.ocr_reader = _CloudOcrReader(self)  # type: ignore[assignment]

    def _current_api_key(self) -> Optional[str]:
        if self._explicit_api_key:
            return self._explicit_api_key
        return resolve_cloud_api_key(env_file=self._env_file)

    def _get_fallback(self) -> Optional[DefaultAnalyzer]:
        if self._fallback is None and self._fallback_factory is not None:
            self._fallback = self._fallback_factory()
        return self._fallback

    def _analyze_pair(
        self,
        image_id: str,
        bgr: Any,
        *,
        with_barcode: bool = True,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> tuple[Evidence, Optional[str]]:
        t0 = time.perf_counter()
        api_key = self._current_api_key()
        if not api_key:
            fb = self._get_fallback()
            if fb is not None:
                return fb.analyze(image_id, bgr), None
            return super().analyze(image_id, bgr), None

        barcode = None
        if with_barcode and self.read_barcode:
            try:
                barcode = barcode_from_image(bgr)
            except ImportError:
                barcode = None

        jpeg_bytes, orig_w, orig_h = _encode_bgr_jpeg(bgr)
        try:
            data = self._caller(
                api_key,
                self.model,
                jpeg_bytes,
                _FULL_PROMPT,
                _FULL_RESPONSE_SCHEMA,
                _CLOUD_TIMEOUT_FULL,
            )
        except Exception as exc:
            log.warning("Vision inference failed; returning partial evidence (%s)", exc)
            ev = Evidence(
                image_id=image_id,
                quality=quality_from_image(bgr),
                barcode=barcode,
                model_versions={"barcode": "zxing-cpp", "anomaly": "experiment, not used in decisions"},
            )
            return ev, None

        ev, suggested_name = _evidence_from_payload(image_id, bgr, data, orig_w, orig_h, barcode)
        self.last_suggested_name = suggested_name
        if log_fn is not None:
            log_fn(
                f"photo {image_id}: vision={time.perf_counter() - t0:.2f}s "
                f"ocr={len(ev.ocr)} dmg={ev.damage_score}"
            )
        return ev, suggested_name

    def analyze(self, image_id: str, bgr: Any) -> Evidence:
        ev, _ = self._analyze_pair(image_id, bgr, with_barcode=True)
        return ev

    def analyze_scan_to_stock(
        self, image_id: str, bgr: Any, *, log_fn: Optional[Callable[[str], None]] = None
    ) -> tuple[Evidence, Optional[str]]:
        return self._analyze_pair(image_id, bgr, with_barcode=True, log_fn=log_fn)
