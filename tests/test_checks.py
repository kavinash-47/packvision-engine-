"""Quality, damage, barcode and anomaly checks."""

import pytest

from packvision.checks import (
    check_anomaly,
    check_barcode,
    check_damage,
    check_quality,
    gtin_is_valid,
)
from packvision.models import CheckStatus
from packvision.thresholds import DamageThreshold, Thresholds

from helpers import GTIN, codes, make_evidence, make_spec

TH = Thresholds()


# ------------------------------- quality gate -------------------------------


def test_quality_good_photo_is_ok():
    assert check_quality(make_evidence(), TH).status == CheckStatus.OK


def test_quality_blurry_asks_for_recapture():
    ev = make_evidence(quality={"blur_score": 40, "brightness": 130})
    r = check_quality(ev, TH)
    assert r.status == CheckStatus.RECAPTURE and "BLURRY" in codes(r)


def test_quality_too_dark_and_overexposed():
    dark = check_quality(make_evidence(quality={"blur_score": 250, "brightness": 20}), TH)
    bright = check_quality(make_evidence(quality={"blur_score": 250, "brightness": 245}), TH)
    assert "TOO_DARK" in codes(dark) and "OVEREXPOSED" in codes(bright)


def test_quality_bad_framing():
    ev = make_evidence(quality={"blur_score": 250, "brightness": 130, "framing_ok": False})
    assert "BAD_FRAMING" in codes(check_quality(ev, TH))


# ------------------------------- damage check -------------------------------


def det(label, conf):
    return {"label": label, "confidence": conf}


def test_damage_below_review_line_is_ignored():
    ev = make_evidence(detections=[det("box_damage", 0.05)])
    assert check_damage(make_spec(), ev, TH).status == CheckStatus.OK


def test_damage_review_band():
    ev = make_evidence(detections=[det("box_damage", 0.30)])
    r = check_damage(make_spec(), ev, TH)
    assert r.status == CheckStatus.REVIEW and "DAMAGE_POSSIBLE" in codes(r)


def test_damage_confident_fail():
    ev = make_evidence(detections=[det("box_damage", 0.80)])
    r = check_damage(make_spec(), ev, TH)
    assert r.status == CheckStatus.FAIL and "DAMAGE_CONFIRMED" in codes(r)


def test_damage_label_not_in_spec_is_ignored():
    ev = make_evidence(detections=[det("missing_pill", 0.99)])
    assert check_damage(make_spec(), ev, TH).status == CheckStatus.OK


def test_damage_skipped_when_spec_lists_no_defects():
    r = check_damage(make_spec(forbidden_labels=[]), make_evidence(), TH)
    assert r.status == CheckStatus.SKIPPED


def test_damage_weak_classes_get_an_earlier_review_line():
    # 0.20 is below the generic review line (0.25) but above box_damage's (0.15)
    spec = make_spec(forbidden_labels=["box_damage", "bottle_crushed"])
    box = check_damage(spec, make_evidence(detections=[det("box_damage", 0.20)]), TH)
    other = check_damage(spec, make_evidence(detections=[det("bottle_crushed", 0.20)]), TH)
    assert box.status == CheckStatus.REVIEW and other.status == CheckStatus.OK


def test_damage_thresholds_must_be_ordered():
    with pytest.raises(ValueError):
        DamageThreshold(review_min=0.9, fail_min=0.5)


# ------------------------------- barcode check ------------------------------


def test_gtin_checksum():
    assert gtin_is_valid(GTIN)
    assert not gtin_is_valid("8901234567891")
    assert not gtin_is_valid("12345")
    assert not gtin_is_valid("89012345678AB")
    assert gtin_is_valid("036000291452")  # a valid 12-digit UPC-A


def test_barcode_match_is_ok():
    assert check_barcode(make_spec(), make_evidence(), TH).status == CheckStatus.OK


def test_barcode_other_product_fails():
    ev = make_evidence(barcode={"decoded": True, "value": "8909876543210"})
    r = check_barcode(make_spec(), ev, TH)
    assert r.status == CheckStatus.FAIL and "BARCODE_MISMATCH" in codes(r)


def test_barcode_bad_checksum_goes_to_review_not_fail():
    ev = make_evidence(barcode={"decoded": True, "value": "8901234567891"})
    r = check_barcode(make_spec(), ev, TH)
    assert r.status == CheckStatus.REVIEW and "BARCODE_CHECKSUM" in codes(r)


def test_barcode_unreadable_and_missing_go_to_review():
    unreadable = check_barcode(make_spec(), make_evidence(barcode={"decoded": False}), TH)
    missing = check_barcode(make_spec(), make_evidence(barcode=None), TH)
    assert unreadable.status == CheckStatus.REVIEW and "BARCODE_UNREADABLE" in codes(unreadable)
    assert missing.status == CheckStatus.REVIEW and "BARCODE_MISSING" in codes(missing)


def test_barcode_upc_a_matches_its_ean13_form():
    spec = make_spec(gtin="0036000291452")
    ev = make_evidence(barcode={"decoded": True, "value": "036000291452"})
    assert check_barcode(spec, ev, TH).status == CheckStatus.OK


def test_barcode_skipped_when_spec_has_no_gtin():
    assert check_barcode(make_spec(gtin=None), make_evidence(), TH).status == CheckStatus.SKIPPED


# ------------------------------- anomaly check ------------------------------


def test_anomaly_levels():
    assert check_anomaly(make_evidence(anomaly_score=None), TH).status == CheckStatus.SKIPPED
    assert check_anomaly(make_evidence(anomaly_score=0.2), TH).status == CheckStatus.OK
    assert check_anomaly(make_evidence(anomaly_score=0.9), TH).status == CheckStatus.REVIEW


def test_anomaly_can_never_fail():
    assert check_anomaly(make_evidence(anomaly_score=1.0), TH).status != CheckStatus.FAIL
