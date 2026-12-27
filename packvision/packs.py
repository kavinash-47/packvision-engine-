"""Per-pack-type defect lists.

The detector knows 7 damage classes, but not every class makes sense on every pack:
a blister strip cannot have a missing cap.  Judging each pack only against the classes
that can occur on it cuts false alarms (the first real-photo trial flagged ~68% of
photos for a person, partly because every class was checked on every pack).

These lists are a starting hypothesis and must be checked on our own photos.
"""

from __future__ import annotations

from typing import Optional

from .spec import SkuSpec, TextFieldSpec

PACK_DEFECTS: dict[str, list[str]] = {
    "blister_strip": ["broken_blister", "missing_pill"],
    "carton": ["box_damage", "label_print_defect"],
    "bottle": ["bottle_crushed", "missing_cap", "cap_surface_defect", "label_print_defect"],
}


def spec_for_pack(
    pack_type: str,
    *,
    gtin: Optional[str] = None,
    text_fields: Optional[list[TextFieldSpec]] = None,
    sku: Optional[str] = None,
) -> SkuSpec:
    """A spec that only counts the defect classes that can occur on this pack type."""
    key = pack_type.strip().lower().replace(" ", "_").replace("-", "_")
    if key not in PACK_DEFECTS:
        raise ValueError(f"unknown pack type '{pack_type}'; known: {', '.join(sorted(PACK_DEFECTS))}")
    return SkuSpec(
        sku=sku or f"DEMO-{key.upper()}",
        name=key.replace("_", " "),
        gtin=gtin,
        forbidden_labels=list(PACK_DEFECTS[key]),
        text_fields=text_fields or [],
    )
