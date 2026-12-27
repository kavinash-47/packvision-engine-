"""The decision engine.

Precedence (strongest first):

    RECAPTURE  the photo is too poor to judge  -> nothing else is evaluated
    FAIL       at least one check is confidently violated
    REVIEW     no confident violation, but at least one check is unsure
    PASS       every evaluated check is clean

Design rule: the engine never guesses. Doubt always becomes REVIEW or RECAPTURE.
A PASS only means "every check that ran was clean" - skipped checks are named
in the summary so nobody mistakes a PASS for more than it is.
"""

from __future__ import annotations

from datetime import date
from typing import Optional

from .checks import (
    check_anomaly,
    check_barcode,
    check_damage,
    check_label_geometry,
    check_quality,
    check_text,
)
from .models import CheckResult, CheckStatus, Decision, Evidence, Outcome, Reason, finalize
from .spec import SkuSpec
from .thresholds import Thresholds

_SEVERITY_ORDER = {CheckStatus.RECAPTURE: 0, CheckStatus.FAIL: 1, CheckStatus.REVIEW: 2}


def decide(
    spec: SkuSpec,
    evidence: Evidence,
    thresholds: Optional[Thresholds] = None,
    today: Optional[date] = None,
) -> Decision:
    th = thresholds or Thresholds()
    if spec.thresholds_override:
        # Per-product tuning: the version string records that overrides were applied.
        th = Thresholds.model_validate(
            {**th.model_dump(), **spec.thresholds_override, "version": f"{th.version}+{spec.sku}"}
        )
    today = today or date.today()

    quality = check_quality(evidence, th)
    if quality.status == CheckStatus.RECAPTURE:
        checks: list[CheckResult] = [quality]  # other evidence is unreliable on a bad photo
        outcome = Outcome.RECAPTURE
    else:
        runners = {
            "damage": lambda: check_damage(spec, evidence, th),
            "text": lambda: check_text(spec, evidence, th, today),
            "barcode": lambda: check_barcode(spec, evidence, th),
            "anomaly": lambda: check_anomaly(evidence, th),
            "label_geometry": lambda: check_label_geometry(spec, evidence, th),
        }
        checks = [quality]
        for name, run in runners.items():
            # A check the product does not use is reported as "not evaluated", never silently dropped.
            checks.append(run() if name in spec.active_checks else finalize(name, [], skipped=True))
        statuses = {c.status for c in checks}
        if CheckStatus.FAIL in statuses:
            outcome = Outcome.FAIL
        elif CheckStatus.REVIEW in statuses:
            outcome = Outcome.REVIEW
        else:
            outcome = Outcome.PASS

    reasons = sorted(
        (r for c in checks for r in c.reasons),
        key=lambda r: _SEVERITY_ORDER.get(r.severity, 9),
    )
    return Decision(
        image_id=evidence.image_id,
        sku=spec.sku,
        outcome=outcome,
        summary=_summary(outcome, reasons, checks),
        reasons=reasons,
        checks=checks,
        thresholds_version=th.version,
        inspected_on=today,
        quality_score=quality_score(outcome, checks),
    )


# FR9 quality score. Points taken off a perfect 100 for each check result; then capped by the outcome,
# so a FAIL always scores below every REVIEW, and a REVIEW below every PASS. Same input, same score.
_SCORE_PENALTY = {CheckStatus.FAIL: 40, CheckStatus.REVIEW: 15, CheckStatus.SKIPPED: 5}
_SCORE_CAP = {Outcome.PASS: 100, Outcome.REVIEW: 69, Outcome.FAIL: 39, Outcome.RECAPTURE: 0}
_SCORE_FLOOR = {Outcome.PASS: 70, Outcome.REVIEW: 40, Outcome.FAIL: 0, Outcome.RECAPTURE: 0}


def quality_score(outcome: Outcome, checks: list[CheckResult]) -> int:
    """0-100. PASS 70-100, REVIEW 40-69, FAIL 0-39, RECAPTURE 0. Used for triage, never for the decision.

    A skipped check costs 5 points (less was verified); the anomaly experiment is not counted."""
    score = 100
    for c in checks:
        if c.check == "anomaly" and c.status == CheckStatus.SKIPPED:
            continue
        score -= _SCORE_PENALTY.get(c.status, 0)
    return max(_SCORE_FLOOR[outcome], min(_SCORE_CAP[outcome], score))


def _skipped_label(check_name: str) -> str:
    if check_name == "anomaly":
        return "anomaly (experiment, not used in decisions)"
    return check_name


def _summary(outcome: Outcome, reasons: list[Reason], checks: list[CheckResult]) -> str:
    if outcome == Outcome.PASS:
        skipped = [_skipped_label(c.check) for c in checks if c.status == CheckStatus.SKIPPED]
        note = f" (not evaluated: {', '.join(skipped)})" if skipped else ""
        return f"PASS: every evaluated check is clean{note}."
    shown = "; ".join(r.message for r in reasons[:3])
    extra = f" (+{len(reasons) - 3} more)" if len(reasons) > 3 else ""
    return f"{outcome.value}: {shown}{extra}"
