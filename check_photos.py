"""Check a pile of photos in one go.

Unpacks the zip files (attachments*.zip by default), drops duplicate photos, runs the same analyzer
as the server (blur, brightness, ONNX damage classifier/detector) and makes numbered contact sheets
so you can mark each pack good or damaged without opening 1,000 files.

Run it from the engine folder with the virtual environment on:

    python check_photos.py "C:\\Users\\you\\Downloads"
    python check_photos.py "C:\\Users\\you\\Downloads" --out photo_check --ocr

Results go to the folder photo_check (or --out):
    results.csv     one row per unique photo; fill the last two columns (pack_id, your_label)
    sheets/         contact sheets, 30 photos each, every photo shows its number
    photos/         one copy of every unique photo, named p0001.jpg, p0002.jpg ...
    summary.txt     the counts printed at the end

Nothing is deleted or changed: the zips stay as they are.
--ocr also reads the label text (expiry, manufacture date, MRP, batch). On CPU with FR4 Option A,
OCR averages about 10-14 seconds per photo (2-8 s without label text, 17-38 s on dense labels).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterator, Optional

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE_BYTES = 30 * 1024 * 1024
TILE_W, TILE_H, COLS, ROWS = 300, 400, 5, 6
CAPTION_H = 22
OCR_FIELDS = ("expiry_date", "mfg_date", "mrp", "batch")
HERE = Path(__file__).resolve().parent

CSV_COLUMNS = [
    "photo",
    "source_zip",
    "original_name",
    "quality",
    "detector_result",
    "detector_label",
    "detector_confidence",
    "blur_score",
    "brightness",
    "width",
    "height",
]
OCR_COLUMNS = ["ocr_expiry_date", "ocr_mfg_date", "ocr_mrp", "ocr_batch"]
LABEL_COLUMNS = ["pack_id", "your_label_good_or_damaged"]


# ------------------------------------------------------------------ reading the zips ---


def safe_name(name: str) -> bool:
    """False for names that try to leave the folder, and for macOS junk entries."""
    p = PurePosixPath(name.replace("\\", "/"))
    return not p.is_absolute() and ".." not in p.parts and "__MACOSX" not in p.parts and not p.name.startswith("._")


def zip_order(p: Path) -> tuple[str, int, str]:
    """attachments.zip, attachments (1).zip, ... attachments (10).zip: the order the downloads were made."""
    m = re.match(r"^(.*?)(?: \((\d+)\))?(\.[^.]*)?$", p.name)
    base, n, ext = (m.group(1), int(m.group(2) or 0), m.group(3) or "") if m else (p.name, 0, "")
    return base.lower(), n, ext.lower()


def find_sources(paths: list[str], pattern: str, say: Callable[[str], None] = print) -> list[Path]:
    found: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            found.extend(sorted(p.glob(pattern), key=zip_order))
        elif p.is_file():
            found.append(p)
        else:
            say(f"Not found: {p}")
    return found


def iter_images(sources: list[Path], say: Callable[[str], None] = print) -> Iterator[tuple[str, str, bytes]]:
    """(source name, name inside, file bytes) for every image in the zips (or loose image files)."""
    for src in sources:
        if src.suffix.lower() in IMAGE_EXT:
            yield src.name, src.name, src.read_bytes()
            continue
        try:
            z = zipfile.ZipFile(src)
        except (zipfile.BadZipFile, OSError) as exc:
            say(f"Skipped {src.name}: not a readable zip ({exc})")
            continue
        with z:
            for info in z.infolist():
                if info.is_dir() or not safe_name(info.filename):
                    continue
                if Path(info.filename).suffix.lower() not in IMAGE_EXT:
                    continue
                if info.file_size > MAX_IMAGE_BYTES:
                    say(f"Skipped {info.filename} in {src.name}: larger than 30 MB")
                    continue
                try:
                    yield src.name, info.filename, z.read(info)
                except Exception as exc:  # a damaged entry must not stop the rest
                    say(f"Skipped {info.filename} in {src.name}: {exc}")


# ------------------------------------------------------------------ grading ---


def damage_status(detections: list, th: Any) -> tuple[str, Optional[Any]]:
    """Same rule as the engine's detector fallback: at/above fail_min FAIL, at/above review_min REVIEW."""
    status, top = "clean", None
    for d in sorted(detections, key=lambda d: -d.confidence):
        t = th.damage_for(d.label)
        if d.confidence >= t.fail_min:
            return "FAIL", d
        if d.confidence >= t.review_min and top is None:
            status, top = "REVIEW", d
    return status, top


def damage_result(ev: Any, th: Any, spec: Any) -> tuple[str, str, Any]:
    """Judge damage the exact same way as the server's check_damage (classifier first, detector fallback)."""
    from packvision.checks.damage import check_damage
    from packvision.models import CheckStatus

    if ev.damage_score is not None:
        res = check_damage(spec, ev, th)
        status = "FAIL" if res.status == CheckStatus.FAIL else "REVIEW" if res.status == CheckStatus.REVIEW else "clean"
        return status, "damage_model", round(float(ev.damage_score), 3)
    if ev.detector_ran:
        status, top = damage_status(ev.detections, th)
        return status, (top.label if top else ""), (round(top.confidence, 2) if top else "")
    return "not run", "", ""


def _build_analyzer(args: argparse.Namespace) -> Any:
    """Build the same analyzer the server uses (analyzer_from_env), respecting CLI flags."""
    from packvision.vision import analyzer_from_env, load_ocr_reader

    if args.no_detector:
        analyzer = analyzer_from_env({**os.environ, "PACKVISION_VISION": "off"})
        if args.ocr:
            analyzer.ocr_reader = load_ocr_reader()
            if analyzer.ocr_reader is None:
                print("No OCR engine loaded; label text will not be read.")
        return analyzer

    env = dict(os.environ)
    if args.weights:
        env["PACKVISION_DETECTOR"] = args.weights
    if not args.ocr:
        env["PACKVISION_OCR"] = ""
    analyzer = analyzer_from_env(env)
    if analyzer.damage_scorer is None and analyzer.detector is None:
        print("Damage classifier and detector not loaded. Continuing with photo-quality checks only.")
    if args.ocr and analyzer.ocr_reader is None:
        print("No OCR engine loaded; label text will not be read.")
    return analyzer


def quality_label(q: Any, th: Any) -> str:
    if q.blur_score < th.min_blur:
        return "blurry"
    if q.brightness < th.min_brightness:
        return "dark"
    if q.brightness > th.max_brightness:
        return "bright"
    return "ok"


def ocr_summary(readings: list) -> dict[str, str]:
    out: dict[str, str] = {}
    for fld in OCR_FIELDS:
        vals = {r.engine: r.text for r in readings if r.field == fld}
        if not vals:
            out[f"ocr_{fld}"] = ""
        elif len(set(vals.values())) == 1:
            out[f"ocr_{fld}"] = next(iter(vals.values())) + ("" if len(vals) > 1 else " (one engine)")
        else:
            out[f"ocr_{fld}"] = "DISAGREE: " + " | ".join(f"{k}={v}" for k, v in sorted(vals.items()))
    return out


# ------------------------------------------------------------------ contact sheets ---


def _outlined_text(img: Any, text: str, org: tuple[int, int], scale: float) -> None:
    import cv2

    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), 2, cv2.LINE_AA)


def make_tile(img: Any, photo_id: str, caption: str) -> Any:
    import cv2
    import numpy as np

    h, w = img.shape[:2]
    s = min(TILE_W / w, TILE_H / h)
    small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    tile = np.full((TILE_H + CAPTION_H, TILE_W, 3), 30, dtype=np.uint8)
    y0, x0 = (TILE_H - small.shape[0]) // 2, (TILE_W - small.shape[1]) // 2
    tile[y0 : y0 + small.shape[0], x0 : x0 + small.shape[1]] = small
    _outlined_text(tile, photo_id, (6, 30), 0.9)
    cv2.putText(tile, caption, (6, TILE_H + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def write_sheet(tiles: list, path: Path) -> None:
    import cv2
    import numpy as np

    blank = np.full_like(tiles[0], 30)
    padded = tiles + [blank] * (COLS * ROWS - len(tiles))
    rows = [np.hstack(padded[r * COLS : (r + 1) * COLS]) for r in range(ROWS)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


# ------------------------------------------------------------------ main ---


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Unpack zips, drop duplicates, grade photos, make labelling sheets.")
    ap.add_argument("sources", nargs="+", help="a folder holding the zips, or zip / image files")
    ap.add_argument("--pattern", default="attachments*.zip", help="which zips to read inside a folder")
    ap.add_argument("--out", default="photo_check", help="output folder")
    ap.add_argument("--weights", default=None, help="override damage detector weights (default: server setting)")
    ap.add_argument("--no-detector", action="store_true", help="only check photo quality")
    ap.add_argument("--ocr", action="store_true", help="also read the label text (slow)")
    args = ap.parse_args(argv)

    import cv2
    import numpy as np

    sys.path.insert(0, str(HERE))
    from packvision.packs import PACK_DEFECTS
    from packvision.spec import SkuSpec
    from packvision.thresholds import Thresholds

    sources = find_sources(args.sources, args.pattern)
    if not sources:
        print(f"No zip files matching '{args.pattern}' found. Check the folder name.")
        return 1

    analyzer = _build_analyzer(args)
    all_labels = sorted({lbl for labels in PACK_DEFECTS.values() for lbl in labels})
    spec = SkuSpec(sku="CHECK", name="Check", forbidden_labels=all_labels)

    out = Path(args.out)
    (out / "photos").mkdir(parents=True, exist_ok=True)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    th = Thresholds()
    columns = CSV_COLUMNS + (OCR_COLUMNS if args.ocr else []) + LABEL_COLUMNS

    seen: dict[str, str] = {}
    per_zip: dict[str, Counter] = {}
    quality_counts: Counter = Counter()
    damage_counts: Counter = Counter()
    tiles: list = []
    sheet_no = 0

    with open(out / "results.csv", "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for zip_name, inner_name, data in iter_images(sources):
            stats = per_zip.setdefault(zip_name, Counter())
            digest = hashlib.sha256(data).hexdigest()
            if digest in seen:
                stats["duplicate"] += 1
                continue
            img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                stats["unreadable"] += 1
                continue
            photo_id = f"p{len(seen) + 1:04d}"
            seen[digest] = photo_id
            stats["new"] += 1
            ext = ".jpg" if Path(inner_name).suffix.lower() in (".jpg", ".jpeg") else Path(inner_name).suffix.lower()
            (out / "photos" / f"{photo_id}{ext}").write_bytes(data)

            ev = analyzer.analyze(photo_id, img)
            q = ev.quality
            status, det_label, det_conf = damage_result(ev, th, spec)
            row = {
                "photo": photo_id,
                "source_zip": zip_name,
                "original_name": Path(inner_name).name,
                "quality": quality_label(q, th),
                "detector_result": status,
                "detector_label": det_label,
                "detector_confidence": det_conf,
                "blur_score": round(q.blur_score),
                "brightness": round(q.brightness),
                "width": img.shape[1],
                "height": img.shape[0],
                "pack_id": "",
                "your_label_good_or_damaged": "",
            }
            if args.ocr:
                row.update(ocr_summary(ev.ocr))
            writer.writerow(row)
            fh.flush()
            quality_counts[row["quality"]] += 1
            damage_counts[status] += 1

            caption = f"{row['quality']} | {status} {row['detector_confidence']}".strip()
            tiles.append(make_tile(img, photo_id, caption))
            if len(tiles) == COLS * ROWS:
                sheet_no += 1
                write_sheet(tiles, out / "sheets" / f"sheet_{sheet_no:02d}.jpg")
                tiles = []
            if len(seen) % 25 == 0:
                print(f"  ...{len(seen)} unique photos done")
    if tiles:
        sheet_no += 1
        write_sheet(tiles, out / "sheets" / f"sheet_{sheet_no:02d}.jpg")

    lines = [f"Unique photos: {len(seen)}  (zips read: {len(per_zip)})", "", "Per zip (new / duplicate of an earlier photo / unreadable):"]
    for name, c in per_zip.items():
        lines.append(f"  {name}: {c['new']} new, {c['duplicate']} duplicate, {c['unreadable']} unreadable")
    lines += ["", f"Photo quality: {dict(quality_counts)}", f"Damage detector: {dict(damage_counts)}", ""]
    lines.append(f"Contact sheets: {sheet_no} in {out / 'sheets'}")
    lines.append("Next: open results.csv, fill pack_id and your_label_good_or_damaged for each photo number.")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
