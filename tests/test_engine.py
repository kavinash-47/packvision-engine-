"""The decision engine: precedence, honesty about doubt, and the output record."""

from datetime import date

from packvision import Decision, Outcome, Thresholds, decide
from packvision.models import CheckStatus

from helpers import TODAY, codes, full_ocr, make_evidence, make_spec

SPEC = make_spec()


def go(**ev_overrides):
    return decide(SPEC, make_evidence(**ev_overrides), today=TODAY)


def test_clean_pack_passes():
    d = go()
    assert d.outcome == Outcome.PASS and d.reasons == []


def test_pass_summary_names_checks_that_did_not_run():
    d = go(anomaly_score=None)
    assert d.outcome == Outcome.PASS and "anomaly" in d.summary


def test_confident_damage_fails():
    assert go(detections=[{"label": "box_damage", "confidence": 0.9}]).outcome == Outcome.FAIL


def test_doubt_becomes_review_never_pass():
    assert go(anomaly_score=0.9).outcome == Outcome.REVIEW
    assert go(barcode={"decoded": False}).outcome == Outcome.REVIEW
    assert go(ocr=full_ocr(skip=("expiry_date",))).outcome == Outcome.REVIEW


def test_fail_beats_review_and_reasons_are_sorted_worst_first():
    d = go(
        detections=[{"label": "box_damage", "confidence": 0.9}],
        anomaly_score=0.9,
    )
    assert d.outcome == Outcome.FAIL
    assert [r.severity for r in d.reasons] == [CheckStatus.FAIL, CheckStatus.REVIEW]


def test_recapture_beats_everything_and_skips_other_checks():
    d = go(
        quality={"blur_score": 10, "brightness": 130},
        detections=[{"label": "box_damage", "confidence": 0.99}],
        barcode={"decoded": True, "value": "8909876543210"},
    )
    assert d.outcome == Outcome.RECAPTURE
    assert [c.check for c in d.checks] == ["quality"]
    assert codes(d) == {"BLURRY"}


def test_every_failure_reason_is_reported_not_just_the_first():
    d = go(
        detections=[{"label": "box_damage", "confidence": 0.9}],
        barcode={"decoded": True, "value": "8909876543210"},
        ocr=full_ocr(mrp=("MRP Rs. 49.00", "MRP Rs. 49.00")),
    )
    assert {"DAMAGE_CONFIRMED", "BARCODE_MISMATCH", "MRP_MISMATCH"} <= codes(d)


def test_custom_thresholds_change_the_answer_and_are_recorded():
    ev = make_evidence(detections=[{"label": "box_damage", "confidence": 0.45}])
    default = decide(SPEC, ev, today=TODAY)
    strict = Thresholds(
        version="strict-test",
        damage_by_label={"box_damage": {"review_min": 0.1, "fail_min": 0.4}},
    )
    strict_decision = decide(SPEC, ev, strict, TODAY)
    assert default.outcome == Outcome.REVIEW
    assert strict_decision.outcome == Outcome.FAIL
    assert strict_decision.thresholds_version == "strict-test"


def test_the_inspection_date_changes_expiry_results():
    ev = make_evidence(ocr=full_ocr(expiry_date=("12/2027", "12/2027")))
    assert decide(SPEC, ev, today=date(2027, 6, 1)).outcome == Outcome.PASS
    assert decide(SPEC, ev, today=date(2028, 1, 1)).outcome == Outcome.FAIL


def test_decision_is_a_complete_json_serialisable_record():
    d = go(detections=[{"label": "box_damage", "confidence": 0.9}])
    again = Decision.model_validate_json(d.model_dump_json())
    assert again == d
    assert again.sku == "TEST-SKU" and again.image_id == "img-001"
    assert again.inspected_on == TODAY
