"""Benchmark PackVision AI on real photos (OCR Option A vs full mode, and full per-step pipeline).

Usage:
    python tools/benchmarks/benchmark_pipeline.py --ocr-compare
    python tools/benchmarks/benchmark_pipeline.py --full-pipeline
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from packvision import inventory, vision  # noqa: E402
from packvision.adapters import barcode_from_image, detections_from_yolo, quality_from_image  # noqa: E402
from packvision.engine import decide  # noqa: E402
from packvision.models import Evidence  # noqa: E402
from packvision.spec import SkuSpec  # noqa: E402
from packvision.thresholds import Thresholds  # noqa: E402


def _confirmed(readings) -> dict[str, str | None]:
    ev = Evidence(image_id="eval", quality={"blur_score": 200, "brightness": 120}, ocr=readings)
    d = inventory.read_details(ev, 0.60)
    return {
        "expiry_date": d.expiry_date.isoformat() if d.expiry_date else None,
        "mfg_date": d.mfg_date.isoformat() if d.mfg_date else None,
        "batch": d.batch,
        "mrp": d.mrp,
    }


def run_ocr_compare(out_path: Path | None = None) -> None:
    """Compare Option A (label_first) vs PACKVISION_OCR_MODE=full on 12 photo_check strips + 24 new_photos."""
    os.chdir(REPO)
    easy = vision._easyocr_engine()
    rapid = vision._rapidocr_engine()
    vision._ENGINE_BUILDERS = {"easyocr": lambda: easy, "rapidocr": lambda: rapid}
    opt_a = vision.load_ocr_reader(("easyocr", "rapidocr"), full_mode=False)
    full_reader = vision.load_ocr_reader(("easyocr", "rapidocr"), full_mode=True)

    pc = sorted((REPO / "photo_check" / "photos").glob("p03*.jpg"))[:12]  # p0300..p0311
    np_all = sorted((REPO / "new_photos").glob("*.jpg"))  # all 24
    photos = [("photo_check", p) for p in pc] + [("new_photos", p) for p in np_all]

    # Warmup on first photo (excluded from timings)
    wb = cv2.imread(str(photos[0][1]))
    _ = full_reader.read_with_regions(wb)
    _ = opt_a.read_with_regions(wb)

    spec = SkuSpec(sku="EVAL", name="Eval")
    th = Thresholds()
    today = date(2026, 12, 10)

    rows = []
    for ds, p in photos:
        bgr = cv2.imread(str(p))
        q = quality_from_image(bgr)

        t0 = time.perf_counter()
        full_ocr, _ = full_reader.read_with_regions(bgr)
        t_full = time.perf_counter() - t0

        t0 = time.perf_counter()
        new_ocr, regions = opt_a.read_with_regions(bgr)
        t_new = time.perf_counter() - t0

        fc = _confirmed(full_ocr)
        nc = _confirmed(new_ocr)
        fd = decide(spec, Evidence(image_id=p.name, quality=q, ocr=full_ocr), th, today).outcome.value
        nd = decide(spec, Evidence(image_id=p.name, quality=q, ocr=new_ocr, regions=regions), th, today).outcome.value
        changed = {k: [fc[k], nc[k]] for k in fc if fc[k] != nc[k]}

        rows.append({
            "dataset": ds,
            "photo": p.name,
            "full_s": round(t_full, 2),
            "opt_a_s": round(t_new, 2),
            "full_conf": fc,
            "opt_a_conf": nc,
            "changed": changed,
            "full_dec": fd,
            "opt_a_dec": nd,
            "has_region": len(regions) > 0,
        })
        print(f"[{ds}] {p.name}: full={t_full:.2f}s -> optA={t_new:.2f}s | region={len(regions)>0} | changed={changed or 'none'} | dec={fd}->{nd}")

    for ds in ("photo_check", "new_photos"):
        sub = [r for r in rows if r["dataset"] == ds]
        mf = sum(r["full_s"] for r in sub) / len(sub)
        mn = sum(r["opt_a_s"] for r in sub) / len(sub)
        chg = [r for r in sub if r["changed"]]
        dchg = [r for r in sub if r["full_dec"] != r["opt_a_dec"]]
        print(f"\n=== {ds} ({len(sub)} photos) ===")
        print(f"  Mean OCR time: full={mf:.2f}s -> optA={mn:.2f}s ({mf / mn:.2f}x faster)")
        print(f"  Changed/lost fields: {len(chg)} | Decision changes: {len(dchg)}")

    if out_path:
        out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def run_full_pipeline(out_path: Path | None = None) -> None:
    """Measure per-step CPU times with the server's real analyzer_from_env on the 24 Task-3 photos."""
    os.chdir(REPO)
    analyzer = vision.analyzer_from_env()
    print(
        f"Loaded analyzer: model_versions={analyzer.model_versions}, "
        f"ocr_mode={getattr(analyzer.ocr_reader, 'mode', None)}"
    )

    pc = sorted((REPO / "photo_check" / "photos").glob("*.jpg"))[:12]  # p0001..p0012
    np_12 = sorted((REPO / "new_photos").glob("*.jpg"))[:12]  # 1000375921..1000375954
    photos = pc + np_12

    spec = SkuSpec(
        sku="BENCH",
        name="Benchmark",
        forbidden_labels=[
            "box_damage",
            "label_print_defect",
            "broken_blister",
            "missing_pill",
            "bottle_crushed",
            "missing_cap",
            "cap_surface_defect",
        ],
    )
    th = Thresholds()
    today = date(2026, 12, 10)

    # Warmup on 1 photo (excluded from timings)
    warm_bgr = cv2.imread(str(photos[0]))
    _ = analyzer.analyze(photos[0].name, warm_bgr)

    steps = ("quality", "barcode", "damage_model", "detector", "ocr", "decide")
    times = {s: [] for s in steps}
    per_photo = []

    for p in photos:
        bgr = cv2.imread(str(p))

        t0 = time.perf_counter()
        q = quality_from_image(bgr)
        tq = time.perf_counter() - t0

        t0 = time.perf_counter()
        bc = barcode_from_image(bgr)
        tbc = time.perf_counter() - t0

        t0 = time.perf_counter()
        dmg = float(analyzer.damage_scorer(bgr)) if analyzer.damage_scorer else None
        tdmg = time.perf_counter() - t0

        t0 = time.perf_counter()
        dets = detections_from_yolo(analyzer.detector(bgr)) if analyzer.detector else []
        tdet = time.perf_counter() - t0

        t0 = time.perf_counter()
        ocr, regions = analyzer.ocr_reader.read_with_regions(bgr) if analyzer.ocr_reader else ([], [])
        tocr = time.perf_counter() - t0

        ev = Evidence(
            image_id=p.name,
            quality=q,
            detections=dets,
            detector_ran=analyzer.detector is not None,
            regions=regions,
            ocr=ocr,
            barcode=bc,
            damage_score=dmg,
            model_versions=dict(analyzer.model_versions),
        )
        t0 = time.perf_counter()
        dec = decide(spec, ev, th, today)
        tdec = time.perf_counter() - t0

        for k, v in zip(steps, (tq, tbc, tdmg, tdet, tocr, tdec)):
            times[k].append(v)
        tot = tq + tbc + tdmg + tdet + tocr + tdec
        per_photo.append({"photo": p.name, "total_s": round(tot, 3), "ocr_s": round(tocr, 3), "outcome": dec.outcome.value})
        print(f"  {p.name}: total={tot:.2f}s (ocr={tocr:.2f}s, dmg={tdmg*1000:.0f}ms, det={tdet*1000:.0f}ms, bc={tbc*1000:.0f}ms) -> {dec.outcome.value}")

    means_ms = {s: round(1000 * sum(times[s]) / len(photos), 2) for s in steps}
    total_ms = round(sum(means_ms.values()), 2)
    print(f"\nMean CPU time per pack across {len(photos)} photos:")
    for s in steps:
        print(f"  {s:14s}: {means_ms[s]:8.2f} ms")
    print(f"  {'TOTAL':14s}: {total_ms:8.2f} ms ({total_ms / 1000:.2f} s)")

    if out_path:
        out_path.write_text(
            json.dumps({"n_photos": len(photos), "means_ms": means_ms, "total_ms": total_ms, "per_photo": per_photo}, indent=2),
            encoding="utf-8",
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr-compare", action="store_true")
    ap.add_argument("--full-pipeline", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.ocr_compare:
        run_ocr_compare(args.out)
    if args.full_pipeline:
        run_full_pipeline(args.out)
    if not args.ocr_compare and not args.full_pipeline:
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
