"""Label geometry check (Synopsis check A): is the label there, where it should be, and straight?

The zone detector reports a package box and a label box. The spec says where the label
centre should sit inside the package (as fractions 0-1 of package width/height) and how
much offset and tilt is tolerated.

    label confidently absent            -> FAIL    (critical rule: missing label)
    label found but only weakly         -> REVIEW  (cannot be sure)
    offset/tilt within tolerance        -> OK
    beyond tolerance, within x factor   -> REVIEW
    beyond tolerance x factor           -> FAIL

The check is SKIPPED when the product spec has no label_geometry.
If the spec has one but the package cannot be located, the answer is REVIEW:
the check cannot run, and the engine never guesses.
"""

from __future__ import annotations

from ..models import CheckResult, CheckStatus, Evidence, Reason, Region, finalize
from ..spec import SkuSpec
from ..thresholds import Thresholds


def _best(ev: Evidence, kind: str) -> Region | None:
    found = [r for r in ev.regions if r.kind == kind]
    return max(found, key=lambda r: r.confidence) if found else None


def _grade(value: float, tolerance: float, factor: float) -> CheckStatus:
    if value <= tolerance:
        return CheckStatus.OK
    return CheckStatus.REVIEW if value <= tolerance * factor else CheckStatus.FAIL


def check_label_geometry(spec: SkuSpec, ev: Evidence, th: Thresholds) -> CheckResult:
    geo = spec.label_geometry
    if geo is None:
        return finalize("label_geometry", [], skipped=True)

    def reason(code: str, severity: CheckStatus, message: str) -> Reason:
        return Reason(check="label_geometry", code=code, severity=severity, message=message)

    package = _best(ev, "package")
    if package is None or package.confidence < th.region_min_conf:
        return finalize(
            "label_geometry",
            [reason("PACKAGE_NOT_LOCATED", CheckStatus.REVIEW, "The package could not be located, so label position cannot be checked.")],
        )
    px1, py1, px2, py2 = package.box
    pw, ph = px2 - px1, py2 - py1
    if pw <= 0 or ph <= 0:
        return finalize(
            "label_geometry",
            [reason("PACKAGE_NOT_LOCATED", CheckStatus.REVIEW, "The package box is empty, so label position cannot be checked.")],
        )

    label = _best(ev, "label")
    if label is None or label.confidence < th.region_review_conf:
        return finalize("label_geometry", [reason("LABEL_MISSING", CheckStatus.FAIL, "No label was found on the package.")])
    if label.confidence < th.region_min_conf:
        return finalize(
            "label_geometry",
            [reason("LABEL_UNSURE", CheckStatus.REVIEW, f"A label may be present but confidence is low ({label.confidence:.2f}).")],
        )

    lx1, ly1, lx2, ly2 = label.box
    cx = ((lx1 + lx2) / 2 - px1) / pw
    cy = ((ly1 + ly2) / 2 - py1) / ph
    ex, ey = geo.expected_center
    offset = max(abs(cx - ex), abs(cy - ey))

    reasons: list[Reason] = []
    status = _grade(offset, geo.tolerance, th.geometry_review_factor)
    if status != CheckStatus.OK:
        reasons.append(
            reason(
                "LABEL_OFFSET",
                status,
                f"Label is off position by {offset:.0%} of the pack (allowed {geo.tolerance:.0%}).",
            )
        )

    if label.angle_deg is not None:
        skew = abs(label.angle_deg)
        status = _grade(skew, geo.max_skew_deg, th.geometry_review_factor)
        if status != CheckStatus.OK:
            reasons.append(
                reason(
                    "LABEL_SKEW",
                    status,
                    f"Label is tilted {skew:.1f} degrees (allowed {geo.max_skew_deg:.1f}).",
                )
            )
    return finalize("label_geometry", reasons)
