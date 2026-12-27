"""Objective 4: compare the system with manual inspection on the held-out photos.

    python tools/objective4.py                      # uses final_test/ and the AI models
    python tools/objective4.py --check-only         # only checks that truth.csv and manual.csv are complete

Reads (all filled BEFORE this is run, by people):
    final_test/truth.csv   photo,damaged_or_good,...   the answer key (a person looked at each real pack)
    final_test/manual.csv  photo,manual_result,seconds a teammate's timed hand inspection (tools/manual_timer.py)
Runs the system on exactly the photos listed in truth.csv (one at a time, timed), and writes to --out:
    per_photo.csv          truth, manual result, system result and time for every photo
    results.json           every number below
    OBJECTIVE4_RESULTS.md  the comparison in plain words, ready for the report

What is compared (good / damaged only; label text and barcode are measured separately in the final test):
    missed defects     damaged pack called good by the person   vs   damaged pack called PASS by the system
    false alarms       good pack called damaged by the person   vs   good pack sent to FAIL / REVIEW
    person time        all packs by hand                        vs   only the packs the system could not
                                                                     settle (REVIEW + RECAPTURE), each costing
                                                                     the person's own measured average time
This tool changes no code, model or threshold, and uses its own temporary database (never data/).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from packvision.batch import BatchItem, BatchReport, inspect_batch_items  # noqa: E402
from packvision.db import make_session_factory  # noqa: E402
from packvision.evaluate import score, wilson  # noqa: E402
from packvision.models import Outcome  # noqa: E402
from packvision.spec import SkuSpec  # noqa: E402
from packvision.thresholds import Thresholds  # noqa: E402

GOOD, DAMAGED = "good", "damaged"


class InputError(ValueError):
    pass


def _rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise InputError(f"{path} not found.")
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{(k or "").strip().lower(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def read_truth(path: Path) -> dict[str, str]:
    truth: dict[str, str] = {}
    problems = []
    for n, r in enumerate(_rows(path), start=2):
        photo, label = r.get("photo", ""), r.get("damaged_or_good", "").lower()
        if not photo:
            continue
        if label not in (GOOD, DAMAGED):
            problems.append(f"row {n} ({photo}): damaged_or_good is '{label or 'empty'}', must be good or damaged")
            continue
        if photo in truth:
            problems.append(f"row {n}: {photo} appears twice")
        truth[photo] = label
    if problems:
        raise InputError("truth.csv is not complete:\n  " + "\n  ".join(problems))
    if not truth:
        raise InputError("truth.csv has no rows.")
    return truth


def read_manual(path: Path, photos: set[str]) -> dict[str, tuple[str, float]]:
    manual: dict[str, tuple[str, float]] = {}
    problems = []
    for n, r in enumerate(_rows(path), start=2):
        photo, res = r.get("photo", ""), r.get("manual_result", "").lower()
        if not photo:
            continue
        try:
            secs = float(r.get("seconds", ""))
        except ValueError:
            secs = -1.0
        if res not in (GOOD, DAMAGED) or secs <= 0:
            problems.append(f"row {n} ({photo}): needs manual_result good/damaged and seconds > 0")
            continue
        manual[photo] = (res, secs)
    missing = sorted(photos - set(manual))
    if missing:
        problems.append("no manual result for: " + ", ".join(missing))
    if problems:
        raise InputError("manual.csv is not complete:\n  " + "\n  ".join(problems))
    return manual


def _rate(r) -> str:
    if r.total == 0:
        return "n/a (no packs of this kind)"
    return f"{r.hits} of {r.total} = {r.value:.0%} (95% range {r.low:.0%}-{r.high:.0%})"


def run(args: argparse.Namespace) -> int:
    folder = Path(args.folder)
    truth = read_truth(folder / "truth.csv")
    manual = read_manual(folder / "manual.csv", set(truth))
    missing_photos = sorted(p for p in truth if not (folder / p).is_file())
    if missing_photos:
        raise InputError("photos listed in truth.csv but not in the folder: " + ", ".join(missing_photos))
    n_dam = sum(1 for v in truth.values() if v == DAMAGED)
    print(f"Inputs OK: {len(truth)} photos ({n_dam} damaged, {len(truth) - n_dam} good) with truth and manual results.")
    if n_dam < 5:
        print(f"WARNING: only {n_dam} damaged pack(s). Missed-defect rates will be very uncertain; add more damaged photos.")
    if args.check_only:
        return 0

    spec = SkuSpec.from_file(args.spec)
    th = Thresholds()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="pv-obj4-", dir=out))
    sessions = make_session_factory(f"sqlite:///{(work / 'objective4.db').as_posix()}")
    if args.no_vision:
        from packvision.service import DefaultAnalyzer

        analyzer = DefaultAnalyzer()
        vision_note = "AI models OFF (--no-vision): this run is only a tool check, not a real result."
    else:
        from packvision.vision import analyzer_from_env

        analyzer = analyzer_from_env()
        vision_note = "AI models on (same analyzer as the web app)."
    photos = sorted(truth)

    # warm-up on the first photo so model loading is not counted as inspection time
    first = (folder / photos[0]).read_bytes()
    inspect_batch_items([(photos[0], first, None)], spec, analyzer, sessions, work / "data", created_by="warmup", thresholds=th)

    times: dict[str, float] = {}
    items: list[BatchItem] = []
    for i, p in enumerate(photos, 1):
        raw = (folder / p).read_bytes()
        t0 = time.perf_counter()
        rep = inspect_batch_items([(p, raw, None)], spec, analyzer, sessions, work / "data", created_by="objective4",
                                  thresholds=th, today=date.fromisoformat(args.today) if args.today else None)
        times[p] = time.perf_counter() - t0
        items.extend(rep.items)
        print(f"  {i:>3}/{len(photos)} {p}: {rep.items[0].outcome.value} ({times[p]:.1f} s)", flush=True)

    counts = {o.value: sum(1 for it in items if it.outcome == o) for o in Outcome}
    report = BatchReport(inspected_on=items[0].decision.inspected_on, thresholds_version=th.version, total=len(items),
                         counts=counts, needs_person=counts["REVIEW"] + counts["RECAPTURE"],
                         needs_person_share=(counts["REVIEW"] + counts["RECAPTURE"]) / len(items), queue=[], items=items)
    s = score(report, {p: {"image": p, "truth": t} for p, t in truth.items()})

    # manual inspection scores
    m_missed = [p for p, t in truth.items() if t == DAMAGED and manual[p][0] == GOOD]
    m_false = [p for p, t in truth.items() if t == GOOD and manual[p][0] == DAMAGED]
    m_secs = [manual[p][1] for p in photos]
    manual_total = sum(m_secs)
    manual_avg = statistics.mean(m_secs)
    sys_total = sum(times.values())
    flagged = [it.image for it in items if it.outcome in (Outcome.REVIEW, Outcome.RECAPTURE)]
    person_after = len(flagged) * manual_avg
    saved = manual_total - person_after
    by_out = {it.image: it for it in items}

    res = {
        "photos": len(photos), "damaged": n_dam, "good": len(photos) - n_dam, "spec": spec.sku,
        "thresholds_version": th.version, "vision": vision_note, "inspected_on": str(report.inspected_on),
        "system": {
            "counts": counts,
            "missed_damaged": s.missed, "missed_photos": s.missed_images,
            "catch_rate": s.catch_rate.model_dump(), "miss_rate": s.miss_rate.model_dump(),
            "false_alarm_rate": s.false_alarm_rate.model_dump(), "false_alarm_photos": s.false_alarm_images,
            "recapture": s.retake,
            "machine_seconds_total": round(sys_total, 1), "machine_seconds_per_pack": round(sys_total / len(photos), 2),
            "machine_seconds_slowest": round(max(times.values()), 2),
        },
        "manual": {
            "missed_damaged": len(m_missed), "missed_photos": m_missed,
            "miss_rate": wilson(len(m_missed), n_dam).model_dump(),
            "false_alarms": len(m_false), "false_alarm_photos": m_false,
            "false_alarm_rate": wilson(len(m_false), len(photos) - n_dam).model_dump(),
            "seconds_total": round(manual_total, 1), "seconds_per_pack": round(manual_avg, 2),
        },
        "time": {
            "packs_needing_a_person_after_system": len(flagged),
            "assumed_person_seconds_per_flagged_pack": round(manual_avg, 2),
            "person_seconds_with_system": round(person_after, 1),
            "person_seconds_saved": round(saved, 1),
            "person_time_saved_share": round(saved / manual_total, 3) if manual_total else None,
            "end_to_end_seconds_with_system": round(sys_total + person_after, 1),
        },
    }
    (out / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    with open(out / "per_photo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["photo", "truth", "manual_result", "manual_seconds", "system_outcome", "system_seconds", "system_top_reason"])
        for p in photos:
            it = by_out[p]
            w.writerow([p, truth[p], manual[p][0], manual[p][1], it.outcome.value, round(times[p], 2), it.top_reason])

    def pct(x):
        return "n/a" if x is None else f"{x:.0%}"

    md = f"""# Objective 4 - system vs manual inspection

Held-out photos: **{len(photos)}** ({n_dam} damaged, {len(photos) - n_dam} good), folder `{folder.name}/`, never used to change
the system. Answer key filled by a person before the run. Spec `{spec.sku}` (damage + printed dates), thresholds
`{th.version}`. {vision_note} Run on {report.inspected_on}.

## Missed defects (the dangerous mistake)

| | Damaged packs missed | Miss rate |
|---|---|---|
| Manual inspection | {len(m_missed)} of {n_dam} | {_rate(wilson(len(m_missed), n_dam))} |
| PackVision (called PASS) | {s.missed} of {s.judged_damaged} | {_rate(s.miss_rate)} |

System: {s.caught_confirmed} damaged pack(s) as FAIL, {s.caught_for_review} sent to REVIEW, {s.retake} photo(s) to RECAPTURE (not judged).
Missed by the system: {", ".join(s.missed_images) or "none"}. Missed by the person: {", ".join(m_missed) or "none"}.

## False alarms (good packs flagged)

| | Good packs flagged | Rate |
|---|---|---|
| Manual inspection | {len(m_false)} of {len(photos) - n_dam} | {_rate(wilson(len(m_false), len(photos) - n_dam))} |
| PackVision (FAIL or REVIEW) | {s.false_alarm_review + s.false_alarm_fail} of {s.judged_good} | {_rate(s.false_alarm_rate)} |

## Time

| | Seconds |
|---|---|
| Manual: all {len(photos)} packs by hand | {manual_total:.0f} ({manual_avg:.1f} s per pack) |
| System machine time (runs without a person) | {sys_total:.0f} ({sys_total / len(photos):.1f} s per pack, slowest {max(times.values()):.1f} s) |
| Person time with the system: {len(flagged)} REVIEW/RECAPTURE pack(s) x {manual_avg:.1f} s | {person_after:.0f} |
| **Person time saved** | **{saved:.0f} ({pct(res["time"]["person_time_saved_share"])})** |

Assumption: a pack the system sends to REVIEW or RECAPTURE costs the person their own measured average time per pack
({manual_avg:.1f} s). FAIL packs are treated as settled by the system. {"The system did NOT save person time on this set." if saved <= 0 else ""}

## Limits
- {len(photos)} photos, {n_dam} damaged: the 95% ranges above are wide; quote them with the counts.
- Truth is "is this pack damaged", not label text or barcode (those are in the final test report).
- One inspector timed by hand; another person may be faster or slower.
"""
    (out / "OBJECTIVE4_RESULTS.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Written: {out / 'OBJECTIVE4_RESULTS.md'}, results.json, per_photo.csv")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default=str(ROOT / "final_test"))
    ap.add_argument("--spec", default=str(ROOT / "examples" / "specs" / "mixed_incoming_lot.yaml"))
    ap.add_argument("--out", default=str(ROOT / "final_test_results"))
    ap.add_argument("--today", default=None, help="inspection date YYYY-MM-DD (default: today)")
    ap.add_argument("--no-vision", action="store_true", help="tool check only, without the AI models")
    ap.add_argument("--check-only", action="store_true", help="only check that truth.csv and manual.csv are complete")
    args = ap.parse_args(argv)
    try:
        return run(args)
    except InputError as e:
        print("Cannot run yet:\n" + str(e), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
