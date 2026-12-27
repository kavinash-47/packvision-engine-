from datetime import date

import pytest

from packvision import Outcome, Thresholds, decide
from packvision.models import Detection, Evidence, QualityReport
from packvision.packs import PACK_DEFECTS, spec_for_pack

TODAY = date(2026, 10, 7)


def _ev(*dets):
    return Evidence(
        image_id="t",
        quality=QualityReport(blur_score=500, brightness=120),
        detections=[Detection(label=l, confidence=c) for l, c in dets],
    )


def test_every_pack_type_only_lists_known_detector_classes():
    known = {"box_damage", "bottle_crushed", "missing_cap", "cap_surface_defect",
             "broken_blister", "missing_pill", "label_print_defect"}
    for labels in PACK_DEFECTS.values():
        assert set(labels) <= known


def test_defect_on_the_right_pack_fails():
    spec = spec_for_pack("blister_strip")
    assert decide(spec, _ev(("missing_pill", 0.9)), Thresholds(), TODAY).outcome == Outcome.FAIL


def test_defect_that_cannot_occur_on_this_pack_is_ignored():
    # a 'missing_cap' box on a blister strip is a detector mistake, not a defect of this pack
    spec = spec_for_pack("blister_strip")
    assert decide(spec, _ev(("missing_cap", 0.9)), Thresholds(), TODAY).outcome == Outcome.PASS


def test_folder_style_names_are_accepted():
    assert spec_for_pack("Blister-Strip").forbidden_labels == PACK_DEFECTS["blister_strip"]


def test_unknown_pack_type_is_rejected():
    with pytest.raises(ValueError):
        spec_for_pack("sachet")
