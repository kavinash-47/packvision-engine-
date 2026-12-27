"""Decision thresholds.

IMPORTANT: the numbers below are STARTING VALUES, not calibrated results.
Once the team's own photos exist they are tuned on a calibration set (and the
version string is changed), then frozen before the held-out test is run.

Safety principle: a missed defect costs more than a false alarm, so the REVIEW
bands are deliberately wide and weak classes (e.g. box_damage, where the
detector misses a lot) get a LOWER review threshold.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


class DamageThreshold(BaseModel):
    review_min: float = Field(ge=0.0, le=1.0)  # at/above -> a human looks
    fail_min: float = Field(ge=0.0, le=1.0)  # at/above -> confident FAIL

    @model_validator(mode="after")
    def _ordered(self) -> "DamageThreshold":
        if self.review_min > self.fail_min:
            raise ValueError("review_min must be <= fail_min")
        return self


class Thresholds(BaseModel):
    version: str = "own-photos-v1-2026-12"

    # damage detector
    damage_default: DamageThreshold = DamageThreshold(review_min=0.25, fail_min=0.60)
    damage_by_label: dict[str, DamageThreshold] = Field(
        default_factory=lambda: {
            "box_damage": DamageThreshold(review_min=0.15, fail_min=0.55),
            "label_print_defect": DamageThreshold(review_min=0.15, fail_min=0.60),
        }
    )

    # whole-photo damage classifier (trained on the team's own photos). When it ran, it decides
    # damage; the detector boxes are then kept as evidence only (they flagged 52% of good packs).
    classifier_review_min: float = Field(default=0.05, ge=0.0, le=1.0)
    classifier_fail_min: float = Field(default=0.50, ge=0.0, le=1.0)

    # photo-quality gate
    min_blur: float = 100.0
    min_brightness: float = 60.0
    max_brightness: float = 200.0

    # OCR
    min_ocr_confidence: float = 0.60
    require_two_ocr_engines: bool = True

    # anomaly model (can only ever send a pack to REVIEW)
    anomaly_review_min: float = 0.50

    # zone detector / label geometry
    region_min_conf: float = 0.50  # a region at/above this counts as found
    region_review_conf: float = 0.20  # below this it counts as not found at all
    geometry_review_factor: float = 1.5  # beyond tolerance x factor -> FAIL, in between -> REVIEW

    def damage_for(self, label: str) -> DamageThreshold:
        return self.damage_by_label.get(label, self.damage_default)

    @classmethod
    def from_file(cls, path: str | Path) -> "Thresholds":
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
