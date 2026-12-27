from datetime import date

import pytest

from packvision.batch import run_batch
from packvision.evaluate import format_scores, read_answer_key, score, wilson
from packvision.models import Detection, Evidence, QualityReport

TODAY = date(2026, 10, 7)


def _ev(image, dets=(), blur=500.0):
    return Evidence(image_id=image, quality=QualityReport(blur_score=blur, brightness=120),
                    detections=[Detection(label=l, confidence=c) for l, c in dets])


# 2 damaged caught (FAIL, REVIEW), 1 damaged missed, 2 good passed, 1 good false alarm, 1 retake
WORLD = {
    "d_fail": _ev("d_fail", [("box_damage", 0.9)]),
    "d_review": _ev("d_review", [("box_damage", 0.3)]),
    "d_missed": _ev("d_missed"),
    "g_ok1": _ev("g_ok1"),
    "g_ok2": _ev("g_ok2"),
    "g_alarm": _ev("g_alarm", [("box_damage", 0.3)]),
    "blurry": _ev("blurry", blur=5.0),
    "no_key": _ev("no_key"),
}
KEY = {k: {"truth": "damaged" if k.startswith("d_") else "good"} for k in
       ["d_fail", "d_review", "d_missed", "g_ok1", "g_ok2", "g_alarm", "blurry", "ghost"]}


def _report():
    rows = [{"image": k, "pack_type": "carton"} for k in WORLD]
    return run_batch(rows, lambda r: WORLD[r["image"]], today=TODAY)


def test_counts():
    s = score(_report(), KEY)
    assert (s.caught_confirmed, s.caught_for_review, s.missed) == (1, 1, 1)
    assert (s.correct_pass, s.false_alarm_review, s.false_alarm_fail) == (2, 1, 0)
    assert s.retake == 1
    assert s.judged_damaged == 3 and s.judged_good == 3


def test_rates():
    s = score(_report(), KEY)
    assert s.catch_rate.value == pytest.approx(2 / 3, abs=1e-3)
    assert s.miss_rate.value == pytest.approx(1 / 3, abs=1e-3)
    assert s.false_alarm_rate.value == pytest.approx(1 / 3, abs=1e-3)


def test_missed_and_bookkeeping_lists():
    s = score(_report(), KEY)
    assert s.missed_images == ["d_missed"]
    assert s.false_alarm_images == ["g_alarm"]
    assert s.unlabelled_photos == ["no_key"]
    assert s.key_rows_without_photo == ["ghost"]


def test_recapture_is_never_counted_as_right_or_wrong():
    s = score(_report(), KEY)
    assert s.judged_good + s.judged_damaged + s.retake == 7  # 8 photos minus the unlabelled one


def test_wilson_interval_is_wide_for_small_samples_and_tight_for_large():
    small, big = wilson(9, 10), wilson(900, 1000)
    assert small.value == big.value == 0.9
    assert (small.high - small.low) > 4 * (big.high - big.low)
    assert 0.0 <= small.low <= small.value <= small.high <= 1.0


def test_wilson_edges():
    assert wilson(0, 0).value is None
    assert wilson(10, 10).high == 1.0 and wilson(0, 10).low == 0.0


def test_no_damaged_packs_does_not_crash_or_invent_a_rate():
    only_good = {k: v for k, v in KEY.items() if v["truth"] == "good"}
    s = score(_report(), only_good)
    assert s.judged_damaged == 0 and s.catch_rate.value is None
    assert "n/a" in format_scores(s)


def test_answer_key_reading_and_validation(tmp_path):
    p = tmp_path / "key.csv"
    p.write_text("image,pack_type,truth,note\na.jpg,carton,Damaged,corner crushed\nb.jpg,carton,good,\n", encoding="utf-8")
    k = read_answer_key(p)
    assert k["a.jpg"]["truth"] == "damaged" and k["b.jpg"]["truth"] == "good"
    p.write_text("image,truth\na.jpg,maybe\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_answer_key(p)
    p.write_text("image,truth\na.jpg,good\na.jpg,damaged\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_answer_key(p)


def test_report_text_names_the_missed_defect():
    assert "d_missed" in format_scores(score(_report(), KEY))
