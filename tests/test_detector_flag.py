"""A damage check must never say OK when no damage detector looked at the photo."""

import numpy as np
from helpers import TODAY, make_evidence, make_spec

from packvision import decide
from packvision.models import CheckStatus
from packvision.service import DefaultAnalyzer


def damage_status(decision):
    return next(c.status for c in decision.checks if c.check == "damage")


def test_damage_not_evaluated_when_no_detector_ran():
    d = decide(make_spec(), make_evidence(detector_ran=False), today=TODAY)
    assert damage_status(d) == CheckStatus.SKIPPED
    assert "damage" in d.summary  # a PASS names the checks that did not run


def test_damage_ok_when_detector_ran_and_found_nothing():
    d = decide(make_spec(), make_evidence(detector_ran=True), today=TODAY)
    assert damage_status(d) == CheckStatus.OK


def test_default_analyzer_records_whether_a_detector_ran():
    img = np.random.default_rng(0).integers(0, 255, (100, 100, 3), dtype=np.uint8)

    class EmptyResult:  # a detector that looked and found nothing
        names: dict = {}
        boxes = None

    assert DefaultAnalyzer(read_barcode=False).analyze("a", img).detector_ran is False
    assert DefaultAnalyzer(detector=lambda bgr: EmptyResult(), read_barcode=False).analyze("a", img).detector_ran is True
