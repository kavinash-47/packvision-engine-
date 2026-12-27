"""PHASE A TRIAL ONLY: Compare Windows.Media.Ocr, RapidOCR, and EasyOCR on practice photos.

NEVER imported by the packvision web app, decision engine, thresholds, or models.
NEVER open or pass final_test/ photos.

Windows OCR access on this Python (.venv lacks winrt/winsdk/win32com):
    Calls Windows PowerShell (.NET System.Runtime.WindowsRuntime) in a persistent worker
    running Windows.Media.Ocr.OcrEngine.TryCreateFromUserProfileLanguages().
    Because Windows.Media.Ocr does not provide per-line confidence, a fixed 0.90 trial score
    is passed to packvision.ocr.extract_fields() ONLY for this comparison script.

Usage (from repo root):
    .\\.venv\\Scripts\\python.exe tools\\benchmarks\\compare_windows_ocr.py
    .\\.venv\\Scripts\\python.exe tools\\benchmarks\\compare_windows_ocr.py --engines windows rapidocr
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable, Optional

import cv2

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from packvision import inventory, vision  # noqa: E402
from packvision.adapters import quality_from_image  # noqa: E402
from packvision.checks.text import _canonical as _canon_text  # noqa: E402
from packvision.models import Evidence, OcrReading  # noqa: E402
from packvision.ocr import FIELD_NAMES, extract_fields, has_label_keyword, suggest_product_name  # noqa: E402
from packvision.thresholds import Thresholds  # noqa: E402

FIELD_KINDS = {
    "expiry_date": "expiry_date",
    "mfg_date": "mfg_date",
    "mrp": "price",
    "batch": "text",
}

ORIENTATIONS = (
    ("upright", None),
    ("90_cw", cv2.ROTATE_90_CLOCKWISE),
    ("90_ccw", cv2.ROTATE_90_COUNTERCLOCKWISE),
    ("180", cv2.ROTATE_180),
)

AI_GT_DISCLAIMER = (
    "WARNING: tools/strip_ground_truth.csv was read by AI and NOT checked by a person. "
    "These right / wrong / missed counts are NOT an accuracy figure."
)

_PS_WORKER = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType=WindowsRuntime]
$null = [System.IO.WindowsRuntimeStreamExtensions]
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($op, $type) {
    $m = $asTask.MakeGenericMethod($type)
    $t = $m.Invoke($null, @($op))
    $t.Wait()
    return $t.Result
}
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if (-not $engine) {
    [Console]::Out.WriteLine('{"error":"no_engine"}')
    exit 1
}
[Console]::Out.WriteLine(('{"ready":"' + $engine.RecognizerLanguage.LanguageTag + '"}'))
[Console]::Out.Flush()

while ($null -ne ($line = [Console]::In.ReadLine())) {
    $p = $line.Trim()
    if (-not $p) { continue }
    if ($p -eq 'QUIT') { break }
    try {
        $fs = [System.IO.File]::OpenRead($p)
        $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fs)
        $dec = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bmp = Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $res = Await ($engine.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
        $outLines = @()
        foreach ($ln in $res.Lines) {
            $x1 = [double]::PositiveInfinity
            $y1 = [double]::PositiveInfinity
            $x2 = [double]::NegativeInfinity
            $y2 = [double]::NegativeInfinity
            foreach ($w in $ln.Words) {
                $r = $w.BoundingRect
                if ($r.X -lt $x1) { $x1 = $r.X }
                if ($r.Y -lt $y1) { $y1 = $r.Y }
                if (($r.X + $r.Width) -gt $x2) { $x2 = $r.X + $r.Width }
                if (($r.Y + $r.Height) -gt $y2) { $y2 = $r.Y + $r.Height }
            }
            $box = if ([double]::IsInfinity($x1)) {
                $null
            } else {
                @([math]::Round($x1,1), [math]::Round($y1,1), [math]::Round($x2,1), [math]::Round($y2,1))
            }
            $outLines += @{ text = $ln.Text; box = $box }
        }
        $bmp.Dispose()
        $stream.Dispose()
        $fs.Dispose()
        $json = if ($outLines.Count) { ConvertTo-Json -InputObject $outLines -Compress -Depth 4 } else { '[]' }
        [Console]::Out.WriteLine($json)
    } catch {
        $msg = $_.Exception.Message
        if ($_.Exception.InnerException) { $msg += ' | ' + $_.Exception.InnerException.Message }
        [Console]::Out.WriteLine(('{"error":' + (ConvertTo-Json $msg -Compress) + '}'))
    }
    [Console]::Out.Flush()
}
"""


class WindowsOcrUnavailableError(RuntimeError):
    """Raised cleanly when Windows.Media.Ocr cannot run on this machine or fails."""


class WindowsOcrSession:
    """Persistent PowerShell WinRT OCR session with clean startup/shutdown and safe errors."""

    def __init__(self, *, powershell_bin: Optional[str] = None, platform_system: Optional[str] = None) -> None:
        sys_name = platform_system or platform.system()
        if sys_name != "Windows":
            raise WindowsOcrUnavailableError(f"Windows.Media.Ocr only runs on Windows (got {sys_name}).")
        ps_exe = powershell_bin or shutil.which("powershell") or shutil.which("powershell.exe")
        if not ps_exe:
            raise WindowsOcrUnavailableError("powershell.exe was not found on PATH.")
        self._tmp = tempfile.TemporaryDirectory(prefix="packvision_winocr_")
        self._tmp_dir = Path(self._tmp.name)
        self._ps_file = self._tmp_dir / "winocr_worker.ps1"
        self._ps_file.write_text(_PS_WORKER, encoding="utf-8")
        self._seq = 0
        self.language_tag: str = ""
        try:
            self._proc = subprocess.Popen(
                [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(self._ps_file)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            ready_line = (self._proc.stdout.readline() if self._proc.stdout else "").strip()
            info = json.loads(ready_line) if ready_line else {}
            if "ready" not in info:
                err = info.get("error") or (self._proc.stderr.read() if self._proc.stderr else "startup failed")
                raise WindowsOcrUnavailableError(f"Windows.Media.Ocr failed to start: {err}")
            self.language_tag = str(info["ready"])
        except WindowsOcrUnavailableError:
            self.close()
            raise
        except Exception as exc:
            self.close()
            raise WindowsOcrUnavailableError(f"Windows.Media.Ocr worker failed: {exc}") from exc

    def read_boxes(self, bgr: Any) -> list[tuple[str, float, Optional[list[float]]]]:
        if self._proc is None or self._proc.poll() is not None:
            raise WindowsOcrUnavailableError("Windows.Media.Ocr worker is not running.")
        self._seq += 1
        img_path = self._tmp_dir / f"frame_{self._seq}.png"
        if not cv2.imwrite(str(img_path), bgr):
            raise WindowsOcrUnavailableError("Failed to write temporary PNG for Windows.Media.Ocr.")
        try:
            assert self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(str(img_path) + "\n")
            self._proc.stdin.flush()
            resp_line = self._proc.stdout.readline().strip()
        finally:
            try:
                img_path.unlink(missing_ok=True)
            except OSError:
                pass
        if not resp_line:
            raise WindowsOcrUnavailableError("Windows.Media.Ocr worker returned an empty response.")
        payload = json.loads(resp_line)
        if isinstance(payload, dict):
            if "error" in payload:
                raise WindowsOcrUnavailableError(f"Windows.Media.Ocr error: {payload['error']}")
            payload = [payload]
        rows: list[tuple[str, float, Optional[list[float]]]] = []
        for item in payload:
            txt = str(item.get("text") or "").strip()
            if not txt:
                continue
            box = item.get("box")
            rows.append((txt, 0.90, [float(v) for v in box] if isinstance(box, list) and len(box) == 4 else None))
        return rows

    def close(self) -> None:
        proc = getattr(self, "_proc", None)
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin and proc.poll() is None:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        tmp = getattr(self, "_tmp", None)
        if tmp is not None:
            try:
                tmp.cleanup()
            except Exception:
                pass

    def __enter__(self) -> "WindowsOcrSession":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def _box_reader_from_engine(engine_fn: Callable[[Any], list[tuple[str, float]]]):
    rb = getattr(engine_fn, "read_boxes", None)
    if rb is not None:
        return rb
    return lambda bgr: [(t, float(c), None) for t, c in engine_fn(bgr)]


def build_trial_engines(
    requested: tuple[str, ...],
    *,
    win_builder: Optional[Callable[[], Any]] = None,
    rapid_builder: Optional[Callable[[], Any]] = None,
    easy_builder: Optional[Callable[[], Any]] = None,
) -> tuple[dict[str, Callable[[Any], list[tuple[str, float, Optional[list[float]]]]]], dict[str, str], list[Any]]:
    """Load requested trial engines independently; any unavailable engine fails safely with a clear note."""
    loaded: dict[str, Callable[[Any], list[tuple[str, float, Optional[list[float]]]]]] = {}
    errors: dict[str, str] = {}
    closables: list[Any] = []

    for name in requested:
        try:
            if name == "windows":
                sess = (win_builder or WindowsOcrSession)()
                closables.append(sess)
                loaded["windows"] = sess.read_boxes
            elif name == "rapidocr":
                eng = (rapid_builder or vision._rapidocr_engine)()
                loaded["rapidocr"] = _box_reader_from_engine(eng)
            elif name == "easyocr":
                eng = (easy_builder or vision._easyocr_engine)()
                loaded["easyocr"] = _box_reader_from_engine(eng)
            else:
                errors[name] = f"Unknown engine '{name}'"
        except Exception as exc:
            errors[name] = str(exc)
    return loaded, errors, closables


def check_windows_ocr_safe_fallback(
    *,
    win_builder: Optional[Callable[[], Any]] = None,
    rapid_builder: Optional[Callable[[], Any]] = None,
) -> dict[str, Any]:
    """Verify that if Windows OCR is unavailable/fails, existing engines still load cleanly."""
    def _failing_win() -> Any:
        raise WindowsOcrUnavailableError("Simulated missing Windows.Media.Ocr")

    loaded, errors, closables = build_trial_engines(
        ("windows", "rapidocr"),
        win_builder=win_builder or _failing_win,
        rapid_builder=rapid_builder or (lambda: (lambda _bgr: [("EXP 03/2027", 0.9)])),
    )
    for c in closables:
        c.close()
    return {
        "windows_failed_safely": "windows" in errors and "windows" not in loaded,
        "fallback_engines_loaded": tuple(loaded.keys()),
        "windows_error": errors.get("windows", ""),
    }


@dataclass
class EnginePhotoResult:
    engine: str
    total_time: float
    rot_times: dict[str, float]
    fields: dict[str, Optional[str]]
    conflicts: list[str] = field(default_factory=list)
    suggested_name: Optional[str] = None


def evaluate_engine_on_full_photo(
    engine_name: str,
    read_boxes_fn: Callable[[Any], list[tuple[str, float, Optional[list[float]]]]],
    bgr: Any,
) -> EnginePhotoResult:
    """Run one engine across all 4 rotations on the FULL photo and parse with existing OCR helpers."""
    rot_times: dict[str, float] = {}
    by_field_canons: dict[str, dict[str, str]] = {}
    raw_lines: list[tuple[str, float, Optional[list[float]]]] = []
    t_all = time.perf_counter()

    for rot_name, rot in ORIENTATIONS:
        img = bgr if rot is None else cv2.rotate(bgr, rot)
        t0 = time.perf_counter()
        rows = read_boxes_fn(img)
        rot_times[rot_name] = time.perf_counter() - t0
        if rot is None or not raw_lines:
            raw_lines = list(rows)
        parsed = extract_fields([(t, float(c)) for t, c, _ in rows])
        for fname, (text, _conf) in parsed.items():
            kind = FIELD_KINDS[fname]
            canon = _canon_text(kind, text)
            by_field_canons.setdefault(fname, {}).setdefault(canon, text)

    total_time = time.perf_counter() - t_all
    fields_out: dict[str, Optional[str]] = {}
    conflicts: list[str] = []
    for fname in FIELD_NAMES:
        variants = by_field_canons.get(fname, {})
        if not variants:
            fields_out[fname] = None
        elif len(variants) == 1:
            fields_out[fname] = next(iter(variants.values()))
        else:
            conflicts.append(fname)
            fields_out[fname] = "CONFLICT(" + " / ".join(variants.values()) + ")"

    return EnginePhotoResult(
        engine=engine_name,
        total_time=total_time,
        rot_times=rot_times,
        fields=fields_out,
        conflicts=conflicts,
        suggested_name=suggest_product_name(raw_lines),
    )


def load_strip_ground_truth(csv_path: Path) -> dict[str, dict[str, str]]:
    """Read included strip rows from tools/strip_ground_truth.csv."""
    rows: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if (row.get("status") or "").strip().lower() == "included":
                rows[row["photo"].strip()] = {k: (row.get(k) or "").strip() for k in FIELD_NAMES}
    return rows


def score_against_csv(
    parsed_fields: dict[str, Optional[str]],
    gt_row: dict[str, str],
) -> tuple[int, int, int, dict[str, str]]:
    """Return (right, wrong, missed, per_field_status) for one photo against strip_ground_truth.csv."""
    right = wrong = missed = 0
    statuses: dict[str, str] = {}
    for fname in FIELD_NAMES:
        gt_val = gt_row.get(fname, "")
        if not gt_val:
            continue
        read_val = parsed_fields.get(fname)
        if not read_val:
            missed += 1
            statuses[fname] = "missed"
            continue
        if read_val.startswith("CONFLICT("):
            wrong += 1
            statuses[fname] = "wrong(conflict)"
            continue
        kind = FIELD_KINDS[fname]
        if _canon_text(kind, read_val) == _canon_text(kind, gt_val):
            right += 1
            statuses[fname] = "right"
        else:
            wrong += 1
            statuses[fname] = "wrong"
    return right, wrong, missed, statuses


_SCOUT_KEYWORD_RE = re.compile(
    r"(?:\b(?:EXP|MFG|MFD|PKD|B\.?\s?NO|BATCH|LOT|M\.?\s?R\.?\s?P|RS\.?|INR)\b|₹)",
    re.I,
)


def _wrap_for_vision(read_boxes_fn: Callable[[Any], list[tuple[str, float, Optional[list[float]]]]]):
    def _read(bgr: Any) -> list[tuple[str, float]]:
        return [(t, float(c)) for t, c, _ in read_boxes_fn(bgr)]

    _read.read_boxes = read_boxes_fn  # type: ignore[attr-defined]
    return _read


def detect_label_words_in_rows(rows: list[tuple[str, float, Optional[list[float]]]]) -> bool:
    """True when any OCR line shows label keywords (EXP, MFG, B.No, MRP, Rs) or a parsed field."""
    if any(has_label_keyword(t) or _SCOUT_KEYWORD_RE.search(t) for t, _c, _b in rows if t):
        return True
    return bool(extract_fields([(t, float(c)) for t, c, _ in rows if t]))


def pick_scout_rotations(
    read_boxes_fn: Callable[[Any], list[tuple[str, float, Optional[list[float]]]]],
    img_for_ocr: Any,
    orig_hw: tuple[int, int],
) -> tuple[list[str], bool, float, dict[str, list[tuple[str, float, Optional[list[float]]]]], list[tuple[list[float], float]], list[tuple[list[float], float]]]:
    """Run one scout engine across all 4 rotations; return rotations that have label words (or all 4 fallback)."""
    small_hw = img_for_ocr.shape[:2]
    t0 = time.perf_counter()
    picked: list[str] = []
    rows_by_rot: dict[str, list[tuple[str, float, Optional[list[float]]]]] = {}
    anchors: list[tuple[list[float], float]] = []
    all_boxes: list[tuple[list[float], float]] = []
    for rot_name, rot in ORIENTATIONS:
        rot_img = img_for_ocr if rot is None else cv2.rotate(img_for_ocr, rot)
        rows = read_boxes_fn(rot_img)
        rows_by_rot[rot_name] = rows
        _f_pass, ar, br, _ = vision._analyze_rows_with_anchors(rows, orig_hw, small_hw, rot)
        anchors.extend(ar)
        all_boxes.extend(br)
        if detect_label_words_in_rows(rows):
            picked.append(rot_name)
    dt = time.perf_counter() - t0
    used_fallback = False
    if not picked:
        picked = [r for r, _ in ORIENTATIONS]
        used_fallback = True
    return picked, used_fallback, dt, rows_by_rot, anchors, all_boxes


def readings_from_rotations(
    eng_name: str,
    read_boxes_fn: Callable[[Any], list[tuple[str, float, Optional[list[float]]]]],
    small: Any,
    orig_hw: tuple[int, int],
    rot_names: list[str],
) -> tuple[list[OcrReading], float, dict[str, list[tuple[str, float, Optional[list[float]]]]]]:
    """Run one OCR engine on selected rotations (keeping conflicting values across rotations)."""
    small_hw = small.shape[:2]
    rot_map = dict(ORIENTATIONS)
    by_field: dict[str, list[tuple[str, float, Optional[list[float]]]]] = {}
    raw_by_rot: dict[str, list[tuple[str, float, Optional[list[float]]]]] = {}
    t0 = time.perf_counter()
    for rot_name in rot_names:
        rot = rot_map[rot_name]
        img = small if rot is None else cv2.rotate(small, rot)
        rows = read_boxes_fn(img)
        raw_by_rot[rot_name] = rows
        f_pass, _ar, _br, _ = vision._analyze_rows_with_anchors(rows, orig_hw, small_hw, rot)
        for fname, entry in f_pass.items():
            kind = FIELD_KINDS[fname]
            nc = _canon_text(kind, entry[0])
            existing = by_field.setdefault(fname, [])
            same_idx = next((i for i, e in enumerate(existing) if _canon_text(kind, e[0]) == nc), None)
            if same_idx is None:
                existing.append(entry)
            elif entry[1] > existing[same_idx][1]:
                existing[same_idx] = entry
    dt = time.perf_counter() - t0
    out: list[OcrReading] = []
    for fname, entries in by_field.items():
        for text, conf, box in entries:
            out.append(
                OcrReading(
                    field=fname,
                    engine=eng_name,
                    text=text,
                    confidence=max(0.0, min(1.0, float(conf))),
                    box=box,
                )
            )
    return out, dt, raw_by_rot


def evaluate_two_engine_agreement(
    readings: list[OcrReading],
    bgr: Any,
    gt_row: Optional[dict[str, str]],
    th: Thresholds,
    today: date,
) -> dict[str, Any]:
    """Summarize confirmed, wrong-but-confirmed (vs AI CSV), conflicts (please check), and not_found."""
    ev = Evidence(image_id="trial", quality=quality_from_image(bgr), ocr=readings, barcode=None)
    det = inventory.read_details(ev, th.min_ocr_confidence, today=today)
    confirmed: dict[str, str] = {}
    if det.expiry_date is not None:
        confirmed["expiry_date"] = det.expiry_date.isoformat()
    if det.mfg_date is not None:
        confirmed["mfg_date"] = det.mfg_date.isoformat()
    if det.batch is not None:
        confirmed["batch"] = det.batch
    if det.mrp is not None:
        confirmed["mrp"] = det.mrp

    conflicts = sorted(det.unsure)
    seen = {r.field for r in readings} | set(confirmed) | set(conflicts)
    not_found = [f for f in FIELD_NAMES if f not in seen]

    wrong_confirmed: list[str] = []
    if gt_row:
        for fname, val in confirmed.items():
            gt_val = gt_row.get(fname, "")
            if gt_val and _canon_text(FIELD_KINDS[fname], val) != _canon_text(FIELD_KINDS[fname], gt_val):
                wrong_confirmed.append(fname)

    return {
        "confirmed": confirmed,
        "wrong_confirmed": wrong_confirmed,
        "conflicts": conflicts,
        "not_found": not_found,
    }


def run_windows_on_label_crops(
    win_read_boxes: Callable[[Any], list[tuple[str, float, Optional[list[float]]]]],
    bgr: Any,
    anchors: list[tuple[list[float], float]],
    all_boxes: list[tuple[list[float], float]],
    scales: tuple[int, ...] = (2, 3, 4),
) -> dict[int, EnginePhotoResult]:
    """Crop the detected label box from the original photo and test Windows OCR at 2x, 3x, 4x."""
    orig_hw = bgr.shape[:2]
    region = vision._label_region_from_anchors(anchors, all_boxes, orig_hw)
    if region is None or region.box is None:
        return {}
    x1, y1, x2, y2 = [int(round(v)) for v in region.box]
    ix1 = max(0, min(orig_hw[1] - 1, x1))
    iy1 = max(0, min(orig_hw[0] - 1, y1))
    ix2 = max(ix1 + 1, min(orig_hw[1], x2))
    iy2 = max(iy1 + 1, min(orig_hw[0], y2))
    crop = bgr[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        return {}
    out: dict[int, EnginePhotoResult] = {}
    for scale in scales:
        ch, cw = crop.shape[:2]
        eff_scale = min(float(scale), 8000.0 / max(1, ch, cw))
        enlarged = cv2.resize(
            crop,
            (max(1, round(cw * eff_scale)), max(1, round(ch * eff_scale))),
            interpolation=cv2.INTER_CUBIC,
        )
        out[scale] = evaluate_engine_on_full_photo(f"win_{scale}x", win_read_boxes, enlarged)
    return out


def _run_phase_a2(
    loaded: dict[str, Callable[[Any], list[tuple[str, float, Optional[list[float]]]]]],
    photos: list[Path],
    gt_rows: dict[str, dict[str, str]],
) -> None:
    th = Thresholds()
    today = date(2026, 12, 11)
    has_rapid = "rapidocr" in loaded
    has_easy = "easyocr" in loaded
    has_win = "windows" in loaded

    # Warm up RapidOCR / EasyOCR once so trial timings match warm scans.
    dummy = cv2.cvtColor(cv2.UMat(64, 128, cv2.CV_8UC1).get(), cv2.COLOR_GRAY2BGR)
    for eng_name in ("rapidocr", "easyocr"):
        if eng_name in loaded:
            loaded[eng_name](dummy)

    modes = ("baseline", "scout_win", "scout_rapid")
    agg = {
        m: {"time": 0.0, "photos": 0, "csv_photos": 0, "conf": 0, "wrong_conf": 0, "lost": 0, "conflicts": 0, "not_found": 0}
        for m in modes
    }
    crop_agg = {
        s: {"time": 0.0, "photos": 0, "csv_photos": 0, "crops": 0, "right": 0, "wrong": 0, "missed": 0}
        for s in (2, 3, 4)
    }

    for ph in photos:
        bgr = cv2.imread(str(ph))
        if bgr is None:
            _p(f"\nMissing photo: {ph}")
            continue
        gt = gt_rows.get(ph.name)
        orig_hw = bgr.shape[:2]
        small = vision._fit(bgr, vision.OCR_MAX_SIDE)
        _p(f"\n=== {ph.name} ({bgr.shape[1]}x{bgr.shape[0]} -> app {small.shape[1]}x{small.shape[0]})" + (" [AI strip CSV]" if gt else " [no CSV row]") + " ===")

        # 1. BASELINE (as app does now)
        base_summary: Optional[dict[str, Any]] = None
        if has_rapid and has_easy:
            eng_map = {"rapidocr": _wrap_for_vision(loaded["rapidocr"]), "easyocr": _wrap_for_vision(loaded["easyocr"])}
            t0 = time.perf_counter()
            base_readings, _, _ = vision._scan_to_stock_with_engines(eng_map, bgr)
            base_dt = time.perf_counter() - t0
            base_summary = evaluate_two_engine_agreement(base_readings, bgr, gt, th, today)
            agg["baseline"]["time"] += base_dt
            agg["baseline"]["photos"] += 1
            if gt:
                agg["baseline"]["csv_photos"] += 1
            agg["baseline"]["conf"] += len(base_summary["confirmed"])
            agg["baseline"]["wrong_conf"] += len(base_summary["wrong_confirmed"])
            agg["baseline"]["conflicts"] += len(base_summary["conflicts"])
            agg["baseline"]["not_found"] += len(base_summary["not_found"])
            _p(
                f"  BASELINE    | {base_dt:5.2f}s | confirmed={len(base_summary['confirmed'])} {base_summary['confirmed']} | "
                f"wrong_conf={base_summary['wrong_confirmed']} | conflicts={base_summary['conflicts']} | not_found={base_summary['not_found']}"
            )
        else:
            _p("  BASELINE    | NOT TESTED (needs rapidocr + easyocr)")

        # Run RapidOCR 4 rotations at 1100 px once (reused for scout_rapid, scout_win safety, and label crop)
        rapid_picked: list[str] = []
        rapid_fb = False
        rapid_dt = 0.0
        rapid_anchors: list[tuple[list[float], float]] = []
        rapid_boxes: list[tuple[list[float], float]] = []
        rapid_readings: list[OcrReading] = []
        if has_rapid:
            rapid_picked, rapid_fb, rapid_dt, _, rapid_anchors, rapid_boxes = pick_scout_rotations(
                loaded["rapidocr"], small, orig_hw
            )
            rapid_readings, _, _ = readings_from_rotations(
                "rapidocr", loaded["rapidocr"], small, orig_hw, [r for r, _ in ORIENTATIONS]
            )
            _p(f"  RapidScout  | picked={rapid_picked} (fallback_all4={rapid_fb}) in {rapid_dt:.2f}s")

        # 2A. SCOUT: Windows OCR picks EasyOCR rotations (full photo for Windows; 1100 px for Rapid+Easy)
        win_picked: list[str] = []
        win_fb = False
        win_dt = 0.0
        if has_win:
            win_picked, win_fb, win_dt, _, win_anchors, win_boxes = pick_scout_rotations(loaded["windows"], bgr, orig_hw)
            _p(f"  WinScout    | picked={win_picked} (fallback_all4={win_fb}) in {win_dt:.2f}s")
            if has_rapid and has_easy:
                easy_w_readings, easy_w_dt, _ = readings_from_rotations("easyocr", loaded["easyocr"], small, orig_hw, win_picked)
                sw_dt = win_dt + rapid_dt + easy_w_dt
                sw_sum = evaluate_two_engine_agreement(rapid_readings + easy_w_readings, bgr, gt, th, today)
                lost_w = sorted(set(base_summary["confirmed"]) - set(sw_sum["confirmed"])) if base_summary else []
                agg["scout_win"]["time"] += sw_dt
                agg["scout_win"]["photos"] += 1
                if gt:
                    agg["scout_win"]["csv_photos"] += 1
                agg["scout_win"]["conf"] += len(sw_sum["confirmed"])
                agg["scout_win"]["wrong_conf"] += len(sw_sum["wrong_confirmed"])
                agg["scout_win"]["lost"] += len(lost_w)
                agg["scout_win"]["conflicts"] += len(sw_sum["conflicts"])
                agg["scout_win"]["not_found"] += len(sw_sum["not_found"])
                _p(
                    f"  SCOUT_WIN   | {sw_dt:5.2f}s (win={win_dt:.2f} rapid={rapid_dt:.2f} easy={easy_w_dt:.2f}) | "
                    f"confirmed={len(sw_sum['confirmed'])} {sw_sum['confirmed']} | lost_vs_base={lost_w} | "
                    f"wrong_conf={sw_sum['wrong_confirmed']} | conflicts={sw_sum['conflicts']} | not_found={sw_sum['not_found']}"
                )
            else:
                _p("  SCOUT_WIN   | 2-engine EasyOCR step NOT TESTED (needs rapidocr + easyocr)")

        # 2B. SCOUT: RapidOCR picks EasyOCR rotations
        if has_rapid and has_easy:
            easy_r_readings, easy_r_dt, _ = readings_from_rotations("easyocr", loaded["easyocr"], small, orig_hw, rapid_picked)
            sr_dt = rapid_dt + easy_r_dt
            sr_sum = evaluate_two_engine_agreement(rapid_readings + easy_r_readings, bgr, gt, th, today)
            lost_r = sorted(set(base_summary["confirmed"]) - set(sr_sum["confirmed"])) if base_summary else []
            agg["scout_rapid"]["time"] += sr_dt
            agg["scout_rapid"]["photos"] += 1
            if gt:
                agg["scout_rapid"]["csv_photos"] += 1
            agg["scout_rapid"]["conf"] += len(sr_sum["confirmed"])
            agg["scout_rapid"]["wrong_conf"] += len(sr_sum["wrong_confirmed"])
            agg["scout_rapid"]["lost"] += len(lost_r)
            agg["scout_rapid"]["conflicts"] += len(sr_sum["conflicts"])
            agg["scout_rapid"]["not_found"] += len(sr_sum["not_found"])
            _p(
                f"  SCOUT_RAPID | {sr_dt:5.2f}s (rapid={rapid_dt:.2f} easy={easy_r_dt:.2f}) | "
                f"confirmed={len(sr_sum['confirmed'])} {sr_sum['confirmed']} | lost_vs_base={lost_r} | "
                f"wrong_conf={sr_sum['wrong_confirmed']} | conflicts={sr_sum['conflicts']} | not_found={sr_sum['not_found']}"
            )
        else:
            _p("  SCOUT_RAPID | 2-engine EasyOCR step NOT TESTED (needs rapidocr + easyocr)")

        # 3. Windows OCR on enlarged label crops (2x, 3x, 4x)
        if has_win and has_rapid:
            crop_results = run_windows_on_label_crops(loaded["windows"], bgr, rapid_anchors, rapid_boxes)
            if not crop_results:
                _p("  WIN_CROPS   | no label region detected")
                for s in (2, 3, 4):
                    crop_agg[s]["photos"] += 1
                    if gt:
                        crop_agg[s]["csv_photos"] += 1
                        crop_agg[s]["missed"] += sum(1 for f in FIELD_NAMES if gt.get(f))
            else:
                for s, cres in crop_results.items():
                    crop_agg[s]["time"] += cres.total_time
                    crop_agg[s]["photos"] += 1
                    crop_agg[s]["crops"] += 1
                    csv_msg = ""
                    if gt:
                        rt, wr, ms, _ = score_against_csv(cres.fields, gt)
                        crop_agg[s]["csv_photos"] += 1
                        crop_agg[s]["right"] += rt
                        crop_agg[s]["wrong"] += wr
                        crop_agg[s]["missed"] += ms
                        csv_msg = f" | vs_AI_CSV: right={rt} wrong={wr} missed={ms}"
                    _p(
                        f"  WIN_CROP_{s}X | {cres.total_time:5.2f}s{csv_msg} | exp={cres.fields['expiry_date']!r} "
                        f"mfg={cres.fields['mfg_date']!r} batch={cres.fields['batch']!r} mrp={cres.fields['mrp']!r}"
                    )

    _p("\n" + "=" * 86)
    _p("PHASE A2 SUMMARY: 2-ENGINE APP AGREEMENT (13 practice photos total; wrong_conf checked on 11 AI CSV strips)")
    _p(AI_GT_DISCLAIMER)
    _p(
        f"{'Mode':12s} | {'Photos':>6s} | {'CSV':>3s} | {'Total s':>7s} | {'Avg s':>6s} | "
        f"{'Confirmed':>9s} | {'Lost':>4s} | {'WrongConf':>9s} | {'Conflicts':>9s} | {'NotFound':>8s}"
    )
    _p("-" * 86)
    for m in modes:
        st = agg[m]
        if st["photos"] == 0:
            _p(f"{m:12s} | {'NOT TESTED (needs rapidocr + easyocr)':>70s}")
            continue
        _p(
            f"{m:12s} | {st['photos']:6d} | {st['csv_photos']:3d} | {st['time']:7.2f} | {st['time'] / st['photos']:6.2f} | "
            f"{st['conf']:9d} | {st['lost']:4d} | {st['wrong_conf']:9d} | {st['conflicts']:9d} | {st['not_found']:8d}"
        )

    _p("\nWINDOWS OCR ON ENLARGED LABEL CROPS (2x, 3x, 4x) — vs 11 AI strip CSV photos (44 fields)")
    _p(f"{'Scale':12s} | {'Photos':>6s} | {'Crops':>5s} | {'CSV':>3s} | {'Total s':>7s} | {'Right':>5s} | {'Wrong':>5s} | {'Missed':>6s}")
    _p("-" * 86)
    for s in (2, 3, 4):
        st = crop_agg[s]
        _p(
            f"{f'win_crop_{s}x':12s} | {st['photos']:6d} | {st['crops']:5d} | {st['csv_photos']:3d} | "
            f"{st['time']:7.2f} | {st['right']:5d} | {st['wrong']:5d} | {st['missed']:6d}"
        )
    _p("=" * 86)
    _p(AI_GT_DISCLAIMER)


def default_practice_photos(repo_root: Path, gt_rows: dict[str, dict[str, str]]) -> list[Path]:
    """Return p0009, p0025, p0300, p0299 and the other included strip photos (never final_test/)."""
    names: list[str] = ["p0009.jpg", "p0025.jpg", "p0300.jpg", "p0299.jpg"]
    for pname in sorted(gt_rows):
        if pname not in names:
            names.append(pname)
    return [repo_root / "photo_check" / "photos" / n for n in names]


def _p(*args: Any, **kwargs: Any) -> None:
    kwargs["flush"] = True
    print(*args, **kwargs)


def main() -> None:
    ap = argparse.ArgumentParser(description="Trial comparison of Windows OCR vs RapidOCR vs EasyOCR (Phase A only).")
    ap.add_argument("--engines", nargs="+", default=["windows", "rapidocr", "easyocr"])
    ap.add_argument("--photos", nargs="*", default=None)
    ap.add_argument("--phase", choices=["a", "a2"], default="a2")
    args = ap.parse_args()

    gt_path = REPO / "tools" / "strip_ground_truth.csv"
    gt_rows = load_strip_ground_truth(gt_path)
    photos = (
        [Path(p) if Path(p).is_absolute() else REPO / p for p in args.photos]
        if args.photos
        else default_practice_photos(REPO, gt_rows)
    )
    for ph in photos:
        if "final_test" in str(ph).lower():
            raise SystemExit("Refusing to open or read final_test/.")

    _p("=" * 78)
    _p(AI_GT_DISCLAIMER)
    _p("=" * 78)

    fb = check_windows_ocr_safe_fallback()
    _p(
        f"Fallback test (when Windows OCR missing/fails): "
        f"safe={fb['windows_failed_safely']} fallback_engines={fb['fallback_engines_loaded']}"
    )

    loaded, load_errors, closables = build_trial_engines(tuple(args.engines))
    for name in args.engines:
        if name in loaded:
            extra = ""
            if name == "windows":
                sess = next((c for c in closables if isinstance(c, WindowsOcrSession)), None)
                extra = f" (PowerShell WinRT language={sess.language_tag if sess else '?'})"
            _p(f"Engine loaded: {name}{extra}")
        else:
            _p(f"Engine NOT loaded ({name}): {load_errors.get(name)}")

    if not loaded:
        _p("No OCR engines available; exiting.")
        return

    totals: dict[str, dict[str, Any]] = {
        name: {"time": 0.0, "photos": 0, "csv_photos": 0, "right": 0, "wrong": 0, "missed": 0}
        for name in loaded
    }

    if args.phase == "a2":
        try:
            _run_phase_a2(loaded, photos, gt_rows)
        finally:
            for c in closables:
                c.close()
        return

    try:
        for ph in photos:
            bgr = cv2.imread(str(ph))
            if bgr is None:
                _p(f"\nMissing photo: {ph}")
                continue
            gt = gt_rows.get(ph.name)
            _p(f"\n=== {ph.name} ({bgr.shape[1]}x{bgr.shape[0]})" + (" [has AI strip CSV]" if gt else " [no strip CSV row]") + " ===")
            for name, read_boxes in loaded.items():
                res = evaluate_engine_on_full_photo(name, read_boxes, bgr)
                totals[name]["time"] += res.total_time
                totals[name]["photos"] += 1
                rot_str = " ".join(f"{r}={res.rot_times[r]:.2f}s" for r, _ in ORIENTATIONS)
                csv_msg = ""
                if gt:
                    rt, wr, ms, _ = score_against_csv(res.fields, gt)
                    totals[name]["csv_photos"] += 1
                    totals[name]["right"] += rt
                    totals[name]["wrong"] += wr
                    totals[name]["missed"] += ms
                    csv_msg = f" | vs_AI_CSV: right={rt} wrong={wr} missed={ms}"
                _p(
                    f"  {name:9s} | total={res.total_time:5.2f}s ({rot_str}){csv_msg}\n"
                    f"             exp={res.fields['expiry_date']!r} mfg={res.fields['mfg_date']!r} "
                    f"batch={res.fields['batch']!r} mrp={res.fields['mrp']!r} name={res.suggested_name!r}"
                )

        _p("\n" + "=" * 78)
        _p("SUMMARY: 13 PRACTICE PHOTOS TOTAL; RIGHT/WRONG/MISSED ONLY ON 11 AI STRIP CSV PHOTOS")
        _p(AI_GT_DISCLAIMER)
        _p(
            f"{'Engine':10s} | {'Photos':>6s} | {'CSV strips':>10s} | {'Total s':>8s} | "
            f"{'Avg s':>6s} | {'Right':>5s} | {'Wrong':>5s} | {'Missed':>6s}"
        )
        _p("-" * 78)
        for name, st in totals.items():
            avg = st["time"] / max(1, st["photos"])
            _p(
                f"{name:10s} | {st['photos']:6d} | {st['csv_photos']:10d} | {st['time']:8.2f} | {avg:6.2f} | "
                f"{st['right']:5d} | {st['wrong']:5d} | {st['missed']:6d}"
            )
        _p("=" * 78)
        _p(AI_GT_DISCLAIMER)
    finally:
        for c in closables:
            c.close()


if __name__ == "__main__":
    main()
