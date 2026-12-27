"""Damage classifier: logistic maths, weight loading, and how the damage check uses its score."""

import numpy as np
import pytest
from helpers import TODAY, make_evidence, make_spec

from packvision import decide
from packvision.damage_model import FEATURES, load_damage_scorer, load_weights, score_from_embedding
from packvision.models import CheckStatus, Outcome
from packvision.service import DefaultAnalyzer


def damage_check(decision):
    return next(c for c in decision.checks if c.check == "damage")


def test_score_is_a_probability_and_stable_for_extreme_inputs():
    assert score_from_embedding([1.0, 1.0], 0.0, [0.0, 0.0]) == pytest.approx(0.5)
    assert score_from_embedding([1.0], 0.0, [800.0]) == pytest.approx(1.0)
    assert score_from_embedding([1.0], 0.0, [-800.0]) == pytest.approx(0.0, abs=1e-12)


def test_weights_load_from_npz_without_pickle(tmp_path):
    p = tmp_path / "w.npz"
    np.savez(p, coef=np.full(FEATURES, 0.01, dtype="float32"), intercept=np.float32(-1.0))
    coef, intercept = load_weights(p)
    assert len(coef) == FEATURES and intercept == pytest.approx(-1.0)
    scorer = load_damage_scorer(p, embed=lambda bgr: [1.0] * FEATURES)  # fake embedder: no model download
    assert scorer(None) == pytest.approx(1 / (1 + np.exp(-(FEATURES * 0.01 - 1.0))), rel=1e-4)


def test_wrong_size_or_missing_weights_are_refused(tmp_path):
    np.savez(tmp_path / "bad.npz", coef=np.zeros(5), intercept=0.0)
    with pytest.raises(ValueError):
        load_weights(tmp_path / "bad.npz")
    with pytest.raises(FileNotFoundError):
        load_weights(tmp_path / "missing.npz")


def test_the_real_shipped_weights_have_the_right_shape():
    coef, intercept = load_weights("models/damage_classifier_v1.npz")
    assert len(coef) == FEATURES and -10 < intercept < 10


@pytest.mark.parametrize(
    "score, status",
    [(0.01, CheckStatus.OK), (0.049, CheckStatus.OK), (0.05, CheckStatus.REVIEW), (0.49, CheckStatus.REVIEW), (0.50, CheckStatus.FAIL), (0.99, CheckStatus.FAIL)],
)
def test_classifier_bands(score, status):
    d = decide(make_spec(), make_evidence(damage_score=score), today=TODAY)
    assert damage_check(d).status == status


def test_classifier_fail_makes_the_pack_fail_with_a_clear_reason():
    d = decide(make_spec(), make_evidence(damage_score=0.9), today=TODAY)
    assert d.outcome == Outcome.FAIL
    assert any(r.code == "DAMAGE_MODEL_CONFIRMED" for r in d.reasons)


def test_when_the_classifier_ran_detector_boxes_do_not_decide():
    boxes = [{"label": "box_damage", "confidence": 0.9}]
    d = decide(make_spec(), make_evidence(detections=boxes, damage_score=0.01), today=TODAY)
    assert damage_check(d).status == CheckStatus.OK


def test_without_the_classifier_detector_boxes_still_decide():
    boxes = [{"label": "box_damage", "confidence": 0.9}]
    d = decide(make_spec(), make_evidence(detections=boxes), today=TODAY)
    assert damage_check(d).status == CheckStatus.FAIL


def test_classifier_alone_is_enough_to_evaluate_damage_without_a_detector():
    d = decide(make_spec(), make_evidence(detector_ran=False, damage_score=0.01), today=TODAY)
    assert damage_check(d).status == CheckStatus.OK


def test_analyzer_records_the_damage_score():
    img = np.random.default_rng(0).integers(0, 255, (100, 100, 3), dtype=np.uint8)
    ev = DefaultAnalyzer(damage_scorer=lambda bgr: 0.42, read_barcode=False).analyze("a", img)
    assert ev.damage_score == pytest.approx(0.42)
    assert DefaultAnalyzer(read_barcode=False).analyze("a", img).damage_score is None


def test_the_classifier_judges_damage_even_when_no_detector_labels_are_ticked():
    d = decide(make_spec(forbidden_labels=[]), make_evidence(damage_score=0.9), today=TODAY)
    assert damage_check(d).status == CheckStatus.FAIL


def test_no_labels_and_no_classifier_still_means_not_evaluated():
    d = decide(make_spec(forbidden_labels=[]), make_evidence(), today=TODAY)
    assert damage_check(d).status == CheckStatus.SKIPPED
