"""Tests for FR8 (anomaly score): Option B status, skipped slot, evidence, PDF, and custom scorer."""

from __future__ import annotations

import cv2
import numpy as np

from helpers import make_evidence, make_spec
from packvision.checks.anomaly import check_anomaly
from packvision.engine import decide
from packvision.models import CheckStatus, Outcome
from packvision.reports import inspection_pdf
from packvision.service import DefaultAnalyzer
from packvision.thresholds import Thresholds
from packvision.vision import analyzer_from_env

TH = Thresholds()


def test_fr8_marked_experiment_in_decision_and_check_when_unconnected():
    spec = make_spec()
    ev = make_evidence(anomaly_score=None)
    chk = check_anomaly(ev, TH)
    assert chk.status == CheckStatus.SKIPPED
    assert "experiment, not used in decisions" in chk.note

    dec = decide(spec, ev, TH)
    assert dec.outcome == Outcome.PASS
    assert "anomaly (experiment, not used in decisions)" in dec.summary
    anom_chk = next(c for c in dec.checks if c.check == "anomaly")
    assert anom_chk.status == CheckStatus.SKIPPED
    assert "experiment, not used in decisions" in anom_chk.note


def test_analyzer_from_env_marks_anomaly_unused_and_slot_stays_callable():
    a = analyzer_from_env({"PACKVISION_VISION": "off"})
    assert a.anomaly_scorer is None
    assert a.model_versions["anomaly"] == "experiment, not used in decisions"

    img = np.full((160, 160, 3), 128, dtype=np.uint8)
    cv2.putText(img, "ABC", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    ev = a.analyze("p1", img)
    assert ev.anomaly_score is None
    assert ev.model_versions["anomaly"] == "experiment, not used in decisions"

    # Plugging a scorer into the DefaultAnalyzer slot still works and only ever sends to REVIEW.
    custom = DefaultAnalyzer(anomaly_scorer=lambda _bgr: 1.0, read_barcode=False)
    ev_custom = custom.analyze("p2", img)
    assert ev_custom.anomaly_score == 1.0
    assert ev_custom.model_versions["anomaly"] == "custom"
    assert check_anomaly(ev_custom, TH).status == CheckStatus.REVIEW


def test_inspection_pdf_clearly_marks_fr8_experiment_not_used():
    spec = make_spec()
    ev = make_evidence(anomaly_score=None, model_versions={"anomaly": "experiment, not used in decisions"})
    dec = decide(spec, ev, TH)
    detail = {
        "id": 7,
        "sku": spec.sku,
        "outcome": dec.outcome.value,
        "summary": dec.summary,
        "thresholds_version": dec.thresholds_version,
        "created_at": "2026-12-10T10:00:00Z",
        "created_by": "op",
        "review_status": "not_needed",
        "final_outcome": None,
        "decision": dec.model_dump(mode="json"),
        "evidence": ev.model_dump(mode="json"),
        "model_versions": ev.model_versions,
        "feedback": [],
    }
    pdf = inspection_pdf(detail, "Test Product")
    assert pdf.startswith(b"%PDF")
    assert b"experiment, not used in decisions" in pdf
