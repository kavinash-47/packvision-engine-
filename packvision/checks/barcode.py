"""Barcode check: did it decode, is the number a valid GTIN, is it THIS product's?

Decode failure or a bad checksum -> REVIEW (probably a misread or a damaged print).
A valid barcode for a DIFFERENT product -> FAIL (wrong label on this pack).
"""

from __future__ import annotations

import re

from ..models import CheckResult, CheckStatus, Evidence, Reason, finalize
from ..spec import SkuSpec
from ..thresholds import Thresholds


def gtin_is_valid(code: str) -> bool:
    """GTIN-8/12/13/14 mod-10 check-digit test."""
    if not code.isdigit() or len(code) not in (8, 12, 13, 14):
        return False
    body, check = code[:-1], int(code[-1])
    total = sum(int(d) * (3 if i % 2 == 0 else 1) for i, d in enumerate(reversed(body)))
    return (10 - total % 10) % 10 == check


def check_barcode(spec: SkuSpec, ev: Evidence, th: Thresholds) -> CheckResult:
    if not spec.gtin:
        return finalize("barcode", [], skipped=True)

    def reason(code: str, severity: CheckStatus, message: str) -> list[Reason]:
        return [Reason(check="barcode", code=code, severity=severity, message=message)]

    bc = ev.barcode
    if bc is None:
        return finalize("barcode", reason("BARCODE_MISSING", CheckStatus.REVIEW, "No barcode reading was provided for this photo."))
    if not bc.decoded or not bc.value:
        return finalize("barcode", reason("BARCODE_UNREADABLE", CheckStatus.REVIEW, "The barcode could not be decoded."))

    value = re.sub(r"\s", "", bc.value)
    if not gtin_is_valid(value):
        return finalize("barcode", reason("BARCODE_CHECKSUM", CheckStatus.REVIEW, f"Decoded '{value}' is not a valid GTIN (possible misread)."))
    if value.zfill(14) != spec.gtin.zfill(14):
        return finalize("barcode", reason("BARCODE_MISMATCH", CheckStatus.FAIL, f"Barcode {value} does not match this product ({spec.gtin})."))
    return finalize("barcode", [])
