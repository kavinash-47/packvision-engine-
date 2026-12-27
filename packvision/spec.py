"""The per-product (SKU) spec: what must be true about a good pack."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, model_validator

FieldKind = Literal["text", "price", "expiry_date", "mfg_date"]


class TextFieldSpec(BaseModel):
    name: str  # must match the OCR reading's "field", e.g. "expiry_date"
    kind: FieldKind = "text"
    required: bool = True
    expected: Optional[str] = None  # exact value the pack must show (e.g. MRP "45.00")
    pattern: Optional[str] = None  # regex the text must fully match (e.g. batch code)


class LabelGeometrySpec(BaseModel):
    """Where the label should sit inside the package, and how much error is allowed."""

    # Expected label centre as fractions (0-1) of the package width and height.
    expected_center: tuple[float, float] = (0.5, 0.5)
    tolerance: float = Field(default=0.10, gt=0.0, le=1.0)  # allowed offset, fraction of the pack
    max_skew_deg: float = Field(default=5.0, gt=0.0, le=45.0)  # allowed tilt in degrees

    @model_validator(mode="after")
    def _center_inside_pack(self) -> "LabelGeometrySpec":
        if not all(0.0 <= v <= 1.0 for v in self.expected_center):
            raise ValueError("expected_center values must be between 0 and 1")
        return self


CHECK_NAMES = ("damage", "text", "barcode", "anomaly", "label_geometry")


class SkuSpec(BaseModel):
    sku: str
    name: str
    gtin: Optional[str] = None  # the barcode number this product must carry
    # Product details (shown in reports and stock records).
    pack_type: Optional[str] = None  # blister_strip | carton | bottle
    brand: Optional[str] = None
    category: Optional[str] = None
    net_quantity: Optional[str] = None  # e.g. "10 tablets", "500 ml"
    # Stock alert: warn when fewer than this many sellable packs are left.
    low_stock_level: int = Field(default=5, ge=0, le=1_000_000)
    # Expiry reminder window in days (default 7; configurable per product by a supervisor).
    reminder_days: int = Field(default=7, ge=1, le=365)
    # Detector labels that count as defects for this product.
    forbidden_labels: list[str] = Field(default_factory=list)
    text_fields: list[TextFieldSpec] = Field(default_factory=list)
    label_geometry: Optional[LabelGeometrySpec] = None
    # Which checks run for this product (the quality gate always runs).
    active_checks: list[str] = Field(default_factory=lambda: list(CHECK_NAMES))
    # Per-product overrides of any Thresholds field, e.g. {"min_blur": 80}.
    thresholds_override: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _unique_field_names(self) -> "SkuSpec":
        names = [f.name for f in self.text_fields]
        if len(names) != len(set(names)):
            raise ValueError("text_fields must have unique names")
        unknown = [c for c in self.active_checks if c not in CHECK_NAMES]
        if unknown:
            raise ValueError(f"unknown checks {unknown}; known: {', '.join(CHECK_NAMES)}")
        return self

    @classmethod
    def from_file(cls, path: str | Path) -> "SkuSpec":
        p = Path(path)
        raw = p.read_text(encoding="utf-8")
        data = json.loads(raw) if p.suffix.lower() == ".json" else yaml.safe_load(raw)
        return cls.model_validate(data)
