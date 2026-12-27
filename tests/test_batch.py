import csv
import json
from datetime import date

import pytest

from packvision import Outcome
from packvision.batch import read_manifest, run_batch, write_outputs
from packvision.models import Detection, Evidence, QualityReport

TODAY = date(2026, 10, 7)


def _evidence(image, dets=(), blur=500.0):
    return Evidence(
        image_id=image,
        quality=QualityReport(blur_score=blur, brightness=120),
        detections=[Detection(label=l, confidence=c) for l, c in dets],
    )


# what the fake "vision" returns for each photo
WORLD = {
    "good.jpg": _evidence("good.jpg"),
    "dent_strong.jpg": _evidence("dent_strong.jpg", [("box_damage", 0.90)]),
    "dent_maybe_hi.jpg": _evidence("dent_maybe_hi.jpg", [("box_damage", 0.40)]),
    "dent_maybe_lo.jpg": _evidence("dent_maybe_lo.jpg", [("box_damage", 0.20)]),
    "blurry.jpg": _evidence("blurry.jpg", blur=5.0),
}


def _rows(*names, pack="carton"):
    return [{"image": n, "pack_type": pack, "lot": "LOT-7"} for n in names]


def _fake(row):
    return WORLD[row["image"]]


def test_queue_is_ranked_fail_then_review_then_recapture_and_excludes_pass():
    rep = run_batch(_rows("good.jpg", "blurry.jpg", "dent_maybe_lo.jpg", "dent_strong.jpg", "dent_maybe_hi.jpg"),
                    _fake, today=TODAY)
    assert [i.image for i in rep.queue] == ["dent_strong.jpg", "dent_maybe_hi.jpg", "dent_maybe_lo.jpg", "blurry.jpg"]
    assert rep.counts == {"PASS": 1, "FAIL": 1, "REVIEW": 2, "RECAPTURE": 1}
    assert rep.total == 5 and rep.needs_person == 4 and rep.needs_person_share == 0.8


def test_every_photo_appears_in_items_even_when_passing():
    rep = run_batch(_rows("good.jpg", "dent_strong.jpg"), _fake, today=TODAY)
    assert {i.image for i in rep.items} == {"good.jpg", "dent_strong.jpg"}


def test_unreadable_photo_becomes_review_not_a_crash():
    def broken(row):
        if row["image"] == "bad.jpg":
            raise ValueError("cannot read image")
        return WORLD[row["image"]]

    rep = run_batch(_rows("good.jpg", "bad.jpg"), broken, today=TODAY)
    bad = next(i for i in rep.items if i.image == "bad.jpg")
    assert bad.outcome == Outcome.REVIEW and bad.top_reason == "PROCESSING_ERROR"
    assert rep.counts["PASS"] == 1  # the good photo was still processed


def test_unknown_pack_type_becomes_review():
    rep = run_batch([{"image": "good.jpg", "pack_type": "sachet"}], _fake, today=TODAY)
    assert rep.items[0].outcome == Outcome.REVIEW and rep.items[0].top_reason == "PROCESSING_ERROR"


def test_pack_rules_are_applied_per_row():
    # the same box_damage detection counts on a carton but is not a blister-strip defect
    rows = [{"image": "dent_strong.jpg", "pack_type": "carton"}, {"image": "dent_strong.jpg", "pack_type": "blister_strip"}]
    a, b = run_batch(rows, _fake, today=TODAY).items
    assert a.outcome == Outcome.FAIL and b.outcome == Outcome.PASS


def test_single_lot_is_reported_mixed_lots_are_not():
    assert run_batch(_rows("good.jpg"), _fake, today=TODAY).lot == "LOT-7"
    mixed = [{"image": "good.jpg", "pack_type": "carton", "lot": "A"}, {"image": "good.jpg", "pack_type": "carton", "lot": "B"}]
    assert run_batch(mixed, _fake, today=TODAY).lot == ""


def test_empty_batch():
    rep = run_batch([], _fake, today=TODAY)
    assert rep.total == 0 and rep.needs_person_share == 0.0 and rep.queue == []


def test_manifest_reading_and_validation(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text("Image, Pack_Type ,lot\na.jpg,carton,L1\nb.jpg,bottle,\n", encoding="utf-8")
    rows = read_manifest(p)
    assert rows[0] == {"image": "a.jpg", "pack_type": "carton", "lot": "L1"} and rows[1]["lot"] == ""
    p.write_text("image,pack_type\na.jpg,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_manifest(p)


def test_outputs_are_written(tmp_path):
    rep = run_batch(_rows("good.jpg", "dent_strong.jpg"), _fake, today=TODAY)
    paths = write_outputs(rep, tmp_path / "out")
    q = list(csv.DictReader(open(paths["queue"], encoding="utf-8")))
    assert q[0]["rank"] == "1" and q[0]["image"] == "dent_strong.jpg" and q[0]["outcome"] == "FAIL"
    assert json.loads(paths["report"].read_text(encoding="utf-8"))["total"] == 2
