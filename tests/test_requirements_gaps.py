"""FR4 barcode region and FR9 quality score (added during the Synopsis requirement check)."""

import json
import warnings
from datetime import date

import pytest

from packvision.engine import decide, quality_score
from packvision.models import CheckResult, CheckStatus, Evidence, Outcome, QualityReport
from packvision.spec import SkuSpec

TODAY = date(2026, 12, 11)


def _spec(**kw):
    base = dict(sku="T-1", name="Test", gtin="4006381333931", active_checks=["damage", "barcode"], text_fields=[])
    base.update(kw)
    return SkuSpec.model_validate(base)


def _ev(**kw):
    base = dict(image_id="x", quality=QualityReport(blur_score=500, brightness=120), damage_score=0.0)
    base.update(kw)
    return Evidence.model_validate(base)


def test_score_bands_follow_the_outcome():
    checks = lambda *st: [CheckResult(check=f"c{i}", status=s) for i, s in enumerate(st)]  # noqa: E731
    assert quality_score(Outcome.PASS, checks(CheckStatus.OK, CheckStatus.OK)) == 100
    assert 70 <= quality_score(Outcome.PASS, checks(*[CheckStatus.SKIPPED] * 10)) <= 100
    assert 40 <= quality_score(Outcome.REVIEW, checks(CheckStatus.REVIEW)) <= 69
    assert 0 <= quality_score(Outcome.FAIL, checks(CheckStatus.FAIL)) <= 39
    assert quality_score(Outcome.RECAPTURE, checks(CheckStatus.RECAPTURE)) == 0


def test_the_anomaly_experiment_costs_no_points():
    with_anomaly = [CheckResult(check="damage", status=CheckStatus.OK), CheckResult(check="anomaly", status=CheckStatus.SKIPPED)]
    assert quality_score(Outcome.PASS, with_anomaly) == 100


def test_decision_carries_a_deterministic_score_that_never_changes_the_outcome():
    spec = _spec()
    ev = _ev(barcode={"decoded": False})
    d1, d2 = decide(spec, ev, today=TODAY), decide(spec, ev, today=TODAY)
    assert d1.outcome == Outcome.REVIEW
    assert d1.quality_score == d2.quality_score and 40 <= d1.quality_score <= 69
    assert "quality_score" in json.loads(d1.model_dump_json())


def test_old_stored_decisions_without_a_score_still_load():
    spec = _spec()
    raw = json.loads(decide(spec, _ev(barcode={"decoded": False}), today=TODAY).model_dump_json())
    raw.pop("quality_score")
    from packvision.models import Decision

    assert Decision.model_validate(raw).quality_score is None


def test_a_decoded_barcode_is_recorded_as_a_region():
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    zxingcpp = pytest.importorskip("zxingcpp")
    from packvision.service import DefaultAnalyzer

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        code = np.array(zxingcpp.write_barcode(zxingcpp.BarcodeFormat.EAN13, "4006381333931", width=300, height=120))
    page = np.full((600, 800), 255, dtype=np.uint8)
    page[200:200 + code.shape[0], 300:300 + code.shape[1]] = code
    bgr = cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)
    ev = DefaultAnalyzer().analyze("bc", bgr)
    assert ev.barcode.decoded and ev.barcode.value == "4006381333931"
    regions = [r for r in ev.regions if r.kind == "barcode"]
    assert len(regions) == 1
    x1, y1, x2, y2 = regions[0].box
    assert 280 <= x1 < x2 <= 660 and 180 <= y1 < y2 <= 380  # inside where the code was pasted


def test_no_barcode_region_when_nothing_is_decoded():
    np = pytest.importorskip("numpy")
    pytest.importorskip("zxingcpp")
    from packvision.service import DefaultAnalyzer

    ev = DefaultAnalyzer().analyze("blank", np.full((200, 200, 3), 255, dtype=np.uint8))
    assert not any(r.kind == "barcode" for r in ev.regions)
