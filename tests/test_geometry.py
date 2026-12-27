"""Label geometry check, per-product spec fields and per-product threshold overrides."""

import pytest
from pydantic import ValidationError

from packvision import decide
from packvision.checks import check_label_geometry
from packvision.models import CheckStatus, Outcome
from packvision.thresholds import Thresholds

from helpers import TODAY, codes, make_evidence, make_spec

GEO = {"expected_center": [0.5, 0.5], "tolerance": 0.10, "max_skew_deg": 5.0}
PACKAGE = {"kind": "package", "confidence": 0.95, "box": [0, 0, 400, 400]}


def label(cx=200, cy=200, conf=0.9, angle=0.0, half=60):
    return {"kind": "label", "confidence": conf, "box": [cx - half, cy - half, cx + half, cy + half], "angle_deg": angle}


def run(regions, **spec_over):
    spec = make_spec(label_geometry=GEO, **spec_over)
    ev = make_evidence(regions=regions)
    return check_label_geometry(spec, ev, Thresholds())


def test_skipped_when_spec_has_no_geometry():
    r = check_label_geometry(make_spec(), make_evidence(regions=[PACKAGE, label()]), Thresholds())
    assert r.status == CheckStatus.SKIPPED


def test_centred_straight_label_is_ok():
    assert run([PACKAGE, label()]).status == CheckStatus.OK


def test_missing_label_fails():
    r = run([PACKAGE])
    assert r.status == CheckStatus.FAIL and codes(r) == {"LABEL_MISSING"}


def test_very_weak_label_counts_as_missing():
    assert run([PACKAGE, label(conf=0.1)]).status == CheckStatus.FAIL


def test_unsure_label_goes_to_review():
    r = run([PACKAGE, label(conf=0.35)])
    assert r.status == CheckStatus.REVIEW and codes(r) == {"LABEL_UNSURE"}


def test_package_not_found_goes_to_review_not_fail():
    r = run([label()])
    assert r.status == CheckStatus.REVIEW and codes(r) == {"PACKAGE_NOT_LOCATED"}


def test_no_regions_at_all_goes_to_review():
    assert run([]).status == CheckStatus.REVIEW


def test_small_offset_within_tolerance_is_ok():
    assert run([PACKAGE, label(cx=230)]).status == CheckStatus.OK  # 7.5% off


def test_offset_slightly_beyond_tolerance_is_review():
    r = run([PACKAGE, label(cx=250)])  # 12.5% off, limit 10%, fail beyond 15%
    assert r.status == CheckStatus.REVIEW and codes(r) == {"LABEL_OFFSET"}


def test_offset_far_beyond_tolerance_fails():
    r = run([PACKAGE, label(cx=300)])  # 25% off
    assert r.status == CheckStatus.FAIL and codes(r) == {"LABEL_OFFSET"}


def test_skew_review_and_fail_bands():
    assert run([PACKAGE, label(angle=7)]).status == CheckStatus.REVIEW  # limit 5, fail beyond 7.5
    r = run([PACKAGE, label(angle=-12)])
    assert r.status == CheckStatus.FAIL and codes(r) == {"LABEL_SKEW"}


def test_missing_angle_skips_only_the_skew_part():
    r = run([PACKAGE, {"kind": "label", "confidence": 0.9, "box": [140, 140, 260, 260]}])
    assert r.status == CheckStatus.OK


def test_best_confidence_region_wins():
    r = run([PACKAGE, label(conf=0.3, cx=350), label(conf=0.9)])
    assert r.status == CheckStatus.OK


def test_offset_and_skew_both_reported():
    r = run([PACKAGE, label(cx=300, angle=20)])
    assert codes(r) == {"LABEL_OFFSET", "LABEL_SKEW"}


def test_engine_fails_pack_with_misplaced_label():
    spec = make_spec(label_geometry=GEO)
    d = decide(spec, make_evidence(regions=[PACKAGE, label(cx=320)]), today=TODAY)
    assert d.outcome == Outcome.FAIL and "LABEL_OFFSET" in codes(d)


def test_engine_passes_good_pack_with_geometry():
    spec = make_spec(label_geometry=GEO)
    d = decide(spec, make_evidence(regions=[PACKAGE, label()]), today=TODAY)
    assert d.outcome == Outcome.PASS


# ---- spec validation -------------------------------------------------------


def test_geometry_center_must_be_inside_pack():
    with pytest.raises(ValidationError):
        make_spec(label_geometry={"expected_center": [1.4, 0.5]})


def test_unknown_check_name_is_rejected():
    with pytest.raises(ValidationError):
        make_spec(active_checks=["damage", "telepathy"])


def test_inactive_check_is_reported_as_not_evaluated():
    spec = make_spec(active_checks=["damage", "text", "barcode", "anomaly"], label_geometry=GEO)
    d = decide(spec, make_evidence(regions=[PACKAGE, label(cx=330)]), today=TODAY)
    assert d.outcome == Outcome.PASS  # geometry switched off for this product
    assert "label_geometry" in d.summary


def test_spec_loads_product_details():
    spec = make_spec(pack_type="carton", brand="Acme", category="snacks", net_quantity="200 g")
    assert (spec.pack_type, spec.brand, spec.net_quantity) == ("carton", "Acme", "200 g")


# ---- per-product threshold overrides ---------------------------------------


def test_override_changes_threshold_and_is_recorded_in_version():
    ev = make_evidence(quality={"blur_score": 90, "brightness": 130, "framing_ok": True})
    plain = decide(make_spec(), ev, today=TODAY)
    assert plain.outcome == Outcome.RECAPTURE  # 90 < default min_blur 100
    tuned = decide(make_spec(thresholds_override={"min_blur": 80}), ev, today=TODAY)
    assert tuned.outcome != Outcome.RECAPTURE
    assert tuned.thresholds_version.endswith("+TEST-SKU")


def test_invalid_override_is_rejected_when_deciding():
    with pytest.raises(ValidationError):
        decide(make_spec(thresholds_override={"min_blur": "not-a-number"}), make_evidence(), today=TODAY)
