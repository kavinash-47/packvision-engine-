"""Anomaly check ("this does not look like a normal pack").

An anomaly model is good at saying "something is odd" but cannot say what or
how bad, so a high score only ever sends the pack to REVIEW - never to FAIL.
"""

from __future__ import annotations

from ..models import CheckResult, CheckStatus, Evidence, Reason, finalize
from ..thresholds import Thresholds


def check_anomaly(ev: Evidence, th: Thresholds) -> CheckResult:
    if ev.anomaly_score is None:
        res = finalize("anomaly", [], skipped=True)
        res.note = "experiment, not used in decisions"
        return res
    reasons: list[Reason] = []
    if ev.anomaly_score >= th.anomaly_review_min:
        reasons.append(
            Reason(
                check="anomaly",
                code="ANOMALY_HIGH",
                severity=CheckStatus.REVIEW,
                message=f"Pack looks unusual (anomaly score {ev.anomaly_score:.2f}, review from {th.anomaly_review_min:.2f}).",
            )
        )
    return finalize("anomaly", reasons)
