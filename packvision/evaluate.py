"""Score the system against a human answer key.

Per photo, a person records the truth: ``good`` or ``damaged``.  We compare it with what the
system said and count, separately, the things that matter to a receiving team:

    damaged packs:  caught (FAIL or REVIEW)   |  MISSED (PASS - the dangerous mistake)
    good packs:     correctly passed          |  false alarms (REVIEW or FAIL - costs time)
    RECAPTURE:      the photo was too poor to judge; counted apart, never as right or wrong

Rates come with a 95% Wilson interval, because with a few dozen photos a single number
such as "92%" hides how uncertain it is.  Report the interval and the counts.

An important limit: the truth here is "is there damage on this pack", not "did the
detector draw the box in the right place".  That is a different, harder test.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from .batch import BatchReport
from .models import Outcome


class Rate(BaseModel):
    hits: int
    total: int
    value: Optional[float] = None
    low: Optional[float] = None
    high: Optional[float] = None


class Scores(BaseModel):
    judged_damaged: int
    judged_good: int
    caught_confirmed: int  # damaged -> FAIL
    caught_for_review: int  # damaged -> REVIEW
    missed: int  # damaged -> PASS
    correct_pass: int  # good -> PASS
    false_alarm_review: int  # good -> REVIEW
    false_alarm_fail: int  # good -> FAIL
    retake: int  # RECAPTURE, either truth
    catch_rate: Rate
    miss_rate: Rate
    false_alarm_rate: Rate
    unlabelled_photos: list[str]
    key_rows_without_photo: list[str]
    missed_images: list[str]
    false_alarm_images: list[str]


def wilson(hits: int, total: int, z: float = 1.96) -> Rate:
    """Rate with a Wilson score interval (sane even for tiny samples, unlike value +/- error)."""
    if total == 0:
        return Rate(hits=hits, total=0)
    p = hits / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return Rate(hits=hits, total=total, value=round(p, 3), low=round(max(0.0, centre - half), 3),
                high=round(min(1.0, centre + half), 3))


def read_answer_key(path: str | Path) -> dict[str, dict[str, str]]:
    """CSV with columns image, truth (good|damaged) and optional pack_type, note."""
    key: dict[str, dict[str, str]] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for n, r in enumerate(csv.DictReader(f), start=2):
            r = {k.strip().lower(): (v or "").strip() for k, v in r.items() if k}
            truth = r.get("truth", "").lower()
            if not r.get("image") or truth not in ("good", "damaged"):
                raise ValueError(f"answer key row {n}: needs 'image' and truth = good or damaged")
            if r["image"] in key:
                raise ValueError(f"answer key row {n}: '{r['image']}' appears twice")
            key[r["image"]] = {**r, "truth": truth}
    return key


def score(report: BatchReport, key: dict[str, dict[str, str]]) -> Scores:
    c = dict(caught_confirmed=0, caught_for_review=0, missed=0, correct_pass=0,
             false_alarm_review=0, false_alarm_fail=0, retake=0)
    unlabelled: list[str] = []
    missed_images: list[str] = []
    false_alarm_images: list[str] = []
    seen: set[str] = set()

    for item in report.items:
        row = key.get(item.image)
        if row is None:
            unlabelled.append(item.image)
            continue
        seen.add(item.image)
        truth, out = row["truth"], item.outcome
        if out == Outcome.RECAPTURE:
            c["retake"] += 1
        elif truth == "damaged":
            if out == Outcome.FAIL:
                c["caught_confirmed"] += 1
            elif out == Outcome.REVIEW:
                c["caught_for_review"] += 1
            else:
                c["missed"] += 1
                missed_images.append(item.image)
        else:
            if out == Outcome.PASS:
                c["correct_pass"] += 1
            else:
                c["false_alarm_fail" if out == Outcome.FAIL else "false_alarm_review"] += 1
                false_alarm_images.append(item.image)

    judged_damaged = c["caught_confirmed"] + c["caught_for_review"] + c["missed"]
    judged_good = c["correct_pass"] + c["false_alarm_review"] + c["false_alarm_fail"]
    return Scores(
        judged_damaged=judged_damaged,
        judged_good=judged_good,
        **c,
        catch_rate=wilson(c["caught_confirmed"] + c["caught_for_review"], judged_damaged),
        miss_rate=wilson(c["missed"], judged_damaged),
        false_alarm_rate=wilson(c["false_alarm_review"] + c["false_alarm_fail"], judged_good),
        unlabelled_photos=unlabelled,
        key_rows_without_photo=sorted(set(key) - seen),
        missed_images=missed_images,
        false_alarm_images=false_alarm_images,
    )


def _fmt(r: Rate) -> str:
    if r.total == 0:
        return "n/a (no photos)"
    return f"{r.hits}/{r.total} = {r.value:.0%}  (95% interval {r.low:.0%} to {r.high:.0%})"


def format_scores(s: Scores) -> str:
    lines = [
        f"Damaged packs judged: {s.judged_damaged}",
        f"  caught as FAIL: {s.caught_confirmed}   caught as REVIEW: {s.caught_for_review}   MISSED (called PASS): {s.missed}",
        f"  catch rate:  {_fmt(s.catch_rate)}",
        f"  miss rate:   {_fmt(s.miss_rate)}",
        f"Good packs judged: {s.judged_good}",
        f"  correctly passed: {s.correct_pass}   false alarms: {s.false_alarm_review + s.false_alarm_fail}",
        f"  false-alarm rate: {_fmt(s.false_alarm_rate)}",
        f"Sent to RECAPTURE (not judged): {s.retake}",
    ]
    if s.missed_images:
        lines.append("MISSED defects (look at these first): " + ", ".join(s.missed_images))
    if s.unlabelled_photos:
        lines.append(f"Photos with no answer-key row (ignored): {len(s.unlabelled_photos)}")
    if s.key_rows_without_photo:
        lines.append(f"Answer-key rows with no photo in the batch: {len(s.key_rows_without_photo)}")
    return "\n".join(lines)
