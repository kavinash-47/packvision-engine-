"""Batch intake: many photos in, ranked review queue and report out.

A receiving team does not look at 200 photos one by one.  They want the packs that
need a person, worst first, and a clear count of everything else.  This module takes
a manifest (one row per photo), runs the decision engine on each photo against the
rules for that photo's pack type, and returns:

    items   every photo with its outcome (nothing is silently dropped)
    queue   only the photos that need a person, ranked: FAIL, then REVIEW, then RECAPTURE
    counts  how many of each outcome, and the share that needs a person

How the evidence is produced (YOLO, OCR, barcode ...) is injected as a function, so
this module has no heavy dependencies and can be tested without any photos.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from .adapters import quality_from_image
from .db import Product, make_session_factory, save_inspection_record
from .engine import decide
from .models import CheckStatus, Decision, Evidence, Outcome, QualityReport, Reason
from .packs import PACK_DEFECTS, spec_for_pack
from .reports import batch_pdf, batch_summary_csv
from .service import DefaultAnalyzer, decode_image
from .spec import SkuSpec
from .thresholds import Thresholds

log = logging.getLogger("packvision.batch")

_RANK = {Outcome.FAIL: 0, Outcome.REVIEW: 1, Outcome.RECAPTURE: 2, Outcome.PASS: 3}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_BATCH_FILES = 200
MAX_VIDEO_BYTES = 100 * 1024 * 1024
MAX_VIDEO_KEPT_FRAMES = 60


class BatchItem(BaseModel):
    image: str
    pack_type: str
    lot: str = ""
    outcome: Outcome
    top_reason: str = "-"
    score: float = 0.0  # strongest matching damage detection or classifier score, used to rank the queue
    inspection_id: Optional[int] = None
    summary: str = ""
    decision: Decision


class BatchReport(BaseModel):
    lot: str = ""
    inspected_on: date
    thresholds_version: str
    total: int
    counts: dict[str, int]
    needs_person: int
    needs_person_share: float
    queue: list[BatchItem]
    items: list[BatchItem]


def read_manifest(path: str | Path) -> list[dict[str, str]]:
    """CSV with columns image, pack_type and (optional) lot."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [{k.strip().lower(): (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(f)]
    for i, r in enumerate(rows, start=2):
        if not r.get("image") or not r.get("pack_type"):
            raise ValueError(f"manifest row {i}: needs both 'image' and 'pack_type'")
    return rows


def _error_decision(row: dict[str, str], spec: Optional[SkuSpec], th: Thresholds, today: date, why: str) -> Decision:
    return Decision(
        image_id=row.get("image", "?"),
        sku=spec.sku if spec else "UNKNOWN",
        outcome=Outcome.REVIEW,
        summary="Could not be processed automatically; a person must look at this pack.",
        reasons=[Reason(check="intake", code="PROCESSING_ERROR", severity=CheckStatus.REVIEW, message=why)],
        checks=[],
        thresholds_version=th.version,
        inspected_on=today,
    )


def run_batch(
    rows: list[dict[str, str]],
    evidence_for: Callable[[dict[str, str]], Evidence],
    thresholds: Optional[Thresholds] = None,
    today: Optional[date] = None,
    spec_for: Callable[[str], SkuSpec] = spec_for_pack,
) -> BatchReport:
    """Run every manifest row.  A photo that cannot be read or has an unknown pack type
    becomes a REVIEW item with the reason, so one bad file never hides or aborts the rest."""
    th = thresholds or Thresholds()
    today = today or date.today()
    items: list[BatchItem] = []

    for row in rows:
        spec: Optional[SkuSpec] = None
        try:
            spec = spec_for(row["pack_type"])
            ev = evidence_for(row)
            d = decide(spec, ev, th, today)
            score = max(
                (det.confidence for det in ev.detections if det.label in spec.forbidden_labels),
                default=0.0,
            )
        except Exception as exc:  # noqa: BLE001 - deliberate: report, never drop
            d = _error_decision(row, spec, th, today, f"{type(exc).__name__}: {exc}")
            score = 0.0
        items.append(
            BatchItem(
                image=row.get("image", "?"),
                pack_type=row.get("pack_type", "?"),
                lot=row.get("lot", ""),
                outcome=d.outcome,
                top_reason=d.reasons[0].code if d.reasons else "-",
                score=round(score, 3),
                decision=d,
            )
        )

    queue = sorted((i for i in items if i.outcome != Outcome.PASS), key=lambda i: (_RANK[i.outcome], -i.score, i.image))
    counts = {o.value: sum(1 for i in items if i.outcome == o) for o in Outcome}
    lots = {i.lot for i in items if i.lot}
    return BatchReport(
        lot=next(iter(lots)) if len(lots) == 1 else "",
        inspected_on=today,
        thresholds_version=th.version,
        total=len(items),
        counts=counts,
        needs_person=len(queue),
        needs_person_share=round(len(queue) / len(items), 3) if items else 0.0,
        queue=queue,
        items=items,
    )


def write_outputs(report: BatchReport, out_dir: str | Path) -> dict[str, Path]:
    """report.json (full evidence) and queue.csv (what the team works through)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jpath, cpath = out / "report.json", out / "queue.csv"
    jpath.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    with open(cpath, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "image", "pack_type", "outcome", "top_reason", "score"])
        for n, i in enumerate(report.queue, start=1):
            w.writerow([n, i.image, i.pack_type, i.outcome.value, i.top_reason, i.score])
    return {"report": jpath, "queue": cpath}


def write_batch_bundle(
    report: BatchReport,
    out_dir: str | Path,
    *,
    source_label: str = "",
    video_stats: Optional[dict[str, int]] = None,
) -> dict[str, Path]:
    """Write report.json, queue.csv, summary.csv, and batch_report.pdf."""
    paths = write_outputs(report, out_dir)
    out = Path(out_dir)
    spath = out / "summary.csv"
    ppath = out / "batch_report.pdf"
    spath.write_text(batch_summary_csv(report), encoding="utf-8")
    ppath.write_bytes(batch_pdf(report, source_label=source_label, video_stats=video_stats))
    paths["summary"] = spath
    paths["pdf"] = ppath
    return paths


def resolve_spec(spec_ref: str | Path, session: Optional[Session] = None) -> SkuSpec:
    """Resolve a spec file path, a registered DB product (by SKU or barcode), or a demo pack type."""
    raw = str(spec_ref).strip()
    p = Path(raw)
    if p.is_file():
        return SkuSpec.from_file(p)
    if session is not None:
        product = session.get(Product, raw)
        if product is None:
            product = session.scalar(select(Product).where(Product.gtin == raw))
        if product is not None:
            return SkuSpec.model_validate_json(product.spec_json)
    norm = raw.lower().replace(" ", "_").replace("-", "_")
    if norm in PACK_DEFECTS:
        return spec_for_pack(norm)
    raise ValueError(f"Unknown spec, product SKU/barcode, or pack type: '{spec_ref}'")


def ensure_product_in_db(session: Session, spec: SkuSpec) -> Product:
    """Ensure the spec exists in products table so Inspection.sku FK can reference it."""
    product = session.get(Product, spec.sku)
    if product is None:
        product = Product(sku=spec.sku, name=spec.name, gtin=spec.gtin, spec_json=spec.model_dump_json())
        session.add(product)
        session.commit()
    return product


def collect_folder_entries(folder: Path) -> list[tuple[str, bytes, Optional[Any]]]:
    """Read image files from a folder in sorted name order (unreadable bytes stay in the batch as REVIEW)."""
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise ValueError(f"No image files ({', '.join(sorted(IMAGE_EXTS))}) found in {folder}")
    if len(files) > MAX_BATCH_FILES:
        raise ValueError(f"Folder has {len(files)} images; maximum per batch is {MAX_BATCH_FILES}.")
    return [(p.name, p.read_bytes(), None) for p in files]


def extract_video_frames(
    video_path: Path,
    sample_fps: float = 1.0,
    th: Optional[Thresholds] = None,
    max_frames: int = MAX_VIDEO_KEPT_FRAMES,
    dedup_diff_min: float = 6.0,
) -> tuple[list[tuple[str, bytes, Any]], dict[str, int]]:
    """Sample a video at fixed FPS, keep quality-passing frames, and drop near-identical frames.

    Limit: one pack can appear across several frames and cross-frame tracking is not performed.
    """
    import cv2
    import numpy as np

    if sample_fps <= 0:
        raise ValueError("sample_fps must be greater than 0")
    th = th or Thresholds()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video file: {video_path}")

    kept: list[tuple[str, bytes, Any]] = []
    stats = {"sampled": 0, "kept": 0, "dropped_quality": 0, "dropped_duplicate": 0}
    prev_tiny = None
    frame_idx = 0
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if native_fps <= 0 or native_fps > 240:
            native_fps = 25.0
        step = max(1, int(round(native_fps / sample_fps)))
        while len(kept) < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_idx % step == 0:
                stats["sampled"] += 1
                q = quality_from_image(frame)
                quality_ok = (
                    q.blur_score >= th.min_blur
                    and th.min_brightness <= q.brightness <= th.max_brightness
                )
                if not quality_ok:
                    stats["dropped_quality"] += 1
                else:
                    tiny = cv2.cvtColor(cv2.resize(frame, (64, 64)), cv2.COLOR_BGR2GRAY)
                    if prev_tiny is not None and float(np.mean(cv2.absdiff(tiny, prev_tiny))) < dedup_diff_min:
                        stats["dropped_duplicate"] += 1
                    else:
                        enc_ok, buf = cv2.imencode(".jpg", frame)
                        if enc_ok:
                            prev_tiny = tiny
                            kept.append((f"frame_{frame_idx:05d}.jpg", buf.tobytes(), frame))
                            stats["kept"] += 1
            frame_idx += 1
    finally:
        cap.release()
    return kept, stats


def _item_score(spec: SkuSpec, ev: Evidence) -> float:
    if ev.damage_score is not None:
        return round(float(ev.damage_score), 3)
    return round(
        max((d.confidence for d in ev.detections if d.label in spec.forbidden_labels), default=0.0),
        3,
    )


def _rank_key(item: BatchItem) -> tuple[int, float, str]:
    return (_RANK[item.outcome], -item.score, item.image)


def inspect_batch_items(
    entries: Iterable[tuple[str, bytes, Optional[Any]]],
    spec: SkuSpec,
    analyzer: Any,
    session_factory: sessionmaker[Session],
    data_dir: Path,
    *,
    created_by: str = "batch",
    thresholds: Optional[Thresholds] = None,
    today: Optional[date] = None,
    lot: str = "",
    total_hint: Optional[int] = None,
    on_progress: Optional[Callable[[int, int, BatchItem], None]] = None,
) -> BatchReport:
    """Inspect each item, save one DB Inspection + FR10 evidence record per item, and never add stock."""
    th = thresholds or Thresholds()
    today = today or date.today()
    entry_list = list(entries)
    total = total_hint if total_hint is not None else len(entry_list)

    with session_factory() as s:
        ensure_product_in_db(s, spec)

    items: list[BatchItem] = []
    for idx, (name, raw_bytes, pre_bgr) in enumerate(entry_list, start=1):
        dec: Decision
        ev: Evidence
        bgr = None
        img_to_save: Optional[bytes] = None
        score = 0.0
        try:
            bgr = pre_bgr if pre_bgr is not None else decode_image(raw_bytes)
            img_to_save = raw_bytes
            ev = analyzer.analyze(name, bgr)
            dec = decide(spec, ev, th, today)
            score = _item_score(spec, ev)
        except Exception as exc:  # noqa: BLE001 - bad photo must become REVIEW, never abort batch
            why = f"{type(exc).__name__}: {exc}"
            log.warning("Batch item '%s' failed; recording as REVIEW: %s", name, why)
            dec = _error_decision({"image": name}, spec, th, today, why)
            ev = Evidence(
                image_id=name,
                quality=QualityReport(blur_score=0.0, brightness=0.0, framing_ok=False),
            )
            bgr = None
            img_to_save = None

        with session_factory() as s:
            insp = save_inspection_record(
                s,
                data_dir,
                spec.sku,
                dec,
                ev,
                created_by,
                image=img_to_save,
                bgr=bgr,
            )
            insp_id = insp.id

        item = BatchItem(
            image=name,
            pack_type=spec.sku,
            lot=lot,
            outcome=dec.outcome,
            top_reason=dec.reasons[0].code if dec.reasons else "-",
            score=score,
            inspection_id=insp_id,
            summary=dec.summary,
            decision=dec,
        )
        items.append(item)
        if on_progress is not None:
            on_progress(idx, total, item)

    queue = sorted((i for i in items if i.outcome != Outcome.PASS), key=_rank_key)
    counts = {o.value: sum(1 for i in items if i.outcome == o) for o in Outcome}
    return BatchReport(
        lot=lot,
        inspected_on=today,
        thresholds_version=th.version,
        total=len(items),
        counts=counts,
        needs_person=len(queue),
        needs_person_share=round(len(queue) / len(items), 3) if items else 0.0,
        queue=queue,
        items=items,
    )


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect a folder of photos or a video, saving inspections + reports.")
    ap.add_argument("source", help="folder of photos or video file")
    ap.add_argument("--spec", required=True, help="spec YAML/JSON path, registered SKU/barcode, or demo pack type")
    ap.add_argument("--out", default="batch_out", help="output folder for report.json, queue.csv, summary.csv, batch_report.pdf")
    ap.add_argument("--db", default="sqlite:///packvision.db", help="database URL")
    ap.add_argument("--data", default="data", help="evidence artifact directory")
    ap.add_argument("--fps", type=float, default=1.0, help="video frame sample rate (frames per second)")
    ap.add_argument("--today", default=None, help="override inspection date (YYYY-MM-DD)")
    ap.add_argument("--user", default="batch-cli", help="username recorded on inspections")
    ap.add_argument("--no-vision", action="store_true", help="run without AI vision models")
    args = ap.parse_args(argv)

    source = Path(args.source)
    if not source.exists():
        print(f"Source not found: {source}", file=sys.stderr)
        return 1

    sessions = make_session_factory(args.db)
    with sessions() as s:
        spec = resolve_spec(args.spec, s)
    th = Thresholds()
    today_val = date.fromisoformat(args.today) if args.today else date.today()

    video_stats: Optional[dict[str, int]] = None
    if source.is_dir():
        entries = collect_folder_entries(source)
    elif source.is_file() and source.suffix.lower() in VIDEO_EXTS:
        entries, video_stats = extract_video_frames(source, sample_fps=args.fps, th=th)
    elif source.is_file() and source.suffix.lower() in IMAGE_EXTS:
        entries = [(source.name, source.read_bytes(), None)]
    else:
        print(f"Unsupported source (expected folder, video, or image): {source}", file=sys.stderr)
        return 1

    if args.no_vision:
        analyzer = DefaultAnalyzer()
    else:
        from .vision import analyzer_from_env

        analyzer = analyzer_from_env()

    t0 = time.perf_counter()
    report = inspect_batch_items(
        entries,
        spec,
        analyzer,
        sessions,
        Path(args.data),
        created_by=args.user,
        thresholds=th,
        today=today_val,
    )
    elapsed = time.perf_counter() - t0
    paths = write_batch_bundle(report, args.out, source_label=source.name, video_stats=video_stats)

    per_pack = (elapsed / report.total) if report.total else 0.0
    print(f"Batch complete: {report.total} item(s) in {elapsed:.2f}s ({per_pack:.2f}s/pack)")
    print(f"Counts: {report.counts} | Needs person: {report.needs_person}")
    if video_stats is not None:
        print(f"Video frames: {video_stats}")
    print(f"Outputs: {', '.join(f'{k}={v}' for k, v in paths.items())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
