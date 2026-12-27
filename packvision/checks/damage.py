"""Damage check.

Two sources, never mixed up:

1. The whole-photo damage classifier (trained on the team's own photos). When it ran, it decides:
       score >= classifier_fail_min    -> FAIL    (looks damaged)
       score >= classifier_review_min  -> REVIEW  (a human should look)
2. The YOLO detector's boxes (trained on public photos). Used for the decision ONLY when the
   classifier did not run. On the team's own photos it flagged 52% of good packs, so next to the
   classifier its boxes stay in the evidence record (and on the annotated image) but are not reasons.

       confidence >= fail_min    -> FAIL
       confidence >= review_min  -> REVIEW
       below review_min          -> ignored

Only labels listed in the SKU spec's forbidden_labels count as defects.
"""

from __future__ import annotations

from ..models import CheckResult, CheckStatus, Evidence, Reason, finalize
from ..spec import SkuSpec
from ..thresholds import Thresholds


def check_damage(spec: SkuSpec, ev: Evidence, th: Thresholds) -> CheckResult:
    # The classifier judges the whole photo, so it does not need any detector labels to be ticked.
    if ev.damage_score is not None:
        return finalize("damage", _from_classifier(ev.damage_score, th))

    # The detector path only looks for the labels the product lists as defects.
    if not spec.forbidden_labels or not ev.detector_ran:
        return finalize("damage", [], skipped=True)
    return finalize("damage", _from_detector(spec, ev, th))


def _from_classifier(score: float, th: Thresholds) -> list[Reason]:
    if score >= th.classifier_fail_min:
        return [
            Reason(
                check="damage",
                code="DAMAGE_MODEL_CONFIRMED",
                severity=CheckStatus.FAIL,
                message=f"Damage model score {score:.2f} (fail at {th.classifier_fail_min:.2f}): the pack looks damaged.",
            )
        ]
    if score >= th.classifier_review_min:
        return [
            Reason(
                check="damage",
                code="DAMAGE_MODEL_POSSIBLE",
                severity=CheckStatus.REVIEW,
                message=f"Damage model score {score:.2f} (review from {th.classifier_review_min:.2f}): a person should look.",
            )
        ]
    return []


def _from_detector(spec: SkuSpec, ev: Evidence, th: Thresholds) -> list[Reason]:
    reasons: list[Reason] = []
    for det in sorted(ev.detections, key=lambda d: -d.confidence):
        if det.label not in spec.forbidden_labels:
            continue
        t = th.damage_for(det.label)
        if det.confidence >= t.fail_min:
            reasons.append(
                Reason(
                    check="damage",
                    code="DAMAGE_CONFIRMED",
                    severity=CheckStatus.FAIL,
                    message=f"{det.label} detected with confidence {det.confidence:.2f} (fail at {t.fail_min:.2f}).",
                )
            )
        elif det.confidence >= t.review_min:
            reasons.append(
                Reason(
                    check="damage",
                    code="DAMAGE_POSSIBLE",
                    severity=CheckStatus.REVIEW,
                    message=f"Possible {det.label}, confidence {det.confidence:.2f} (review from {t.review_min:.2f}).",
                )
            )
    return reasons
