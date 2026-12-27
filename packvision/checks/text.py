"""Printed-text check (expiry, manufacture date, MRP, batch code ...).

Per field, in this order:
  1. nothing read / only one OCR engine / low confidence / engines disagree
        -> REVIEW  (we are not sure what the pack says)
  2. both engines agree -> accept the value and test it against the spec
        -> FAIL    (confident violation: expired, wrong MRP, bad batch format)
  3. cross-field rule: expiry must be after manufacture -> FAIL
"""

from __future__ import annotations

import calendar
import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Optional

from ..models import CheckResult, CheckStatus, Evidence, Reason, finalize
from ..spec import SkuSpec, TextFieldSpec
from ..thresholds import Thresholds

_LABEL_PREFIX = re.compile(
    r"^(?:EXP(?:IRY)?|MFG|MFD|MANUFACTURED|BEST BEFORE|USE BY)\b\.?\s*(?:DATE)?\s*[:\-]?\s*"
)
_DAY_FORMATS = (
    "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y",
    "%d/%m/%y", "%d-%m-%y", "%d.%m.%y",
    "%d %b %Y", "%d-%b-%Y", "%d.%b.%Y",
    "%d %b %y", "%d-%b-%y", "%d.%b.%y",
)
_MONTH_FORMATS = (
    "%m/%Y", "%m-%Y", "%m.%Y", "%m/%y", "%m-%y", "%m.%y",
    "%b %Y", "%b/%Y", "%b-%Y", "%b.%Y",
    "%b %y", "%b-%y", "%b.%y",
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().upper())


def parse_date(text: str, *, end_of_month: bool) -> Optional[date]:
    """Parse '12/2027', '15-06-2026', 'DEC 2027', 'MAR.2026', 'EXP 12/27' ...

    Month-only dates mean the last day of the month for an expiry date and the
    first day for a manufacture date (the safe reading in each case).
    """
    normalized = re.sub(r"\s*\.\s*", ".", _norm(text).replace(",", " "))
    t = _norm(_LABEL_PREFIX.sub("", normalized))
    for fmt in _DAY_FORMATS:
        try:
            return datetime.strptime(t, fmt).date()
        except ValueError:
            pass
    for fmt in _MONTH_FORMATS:
        try:
            d = datetime.strptime(t, fmt).date()
        except ValueError:
            continue
        if end_of_month:
            return d.replace(day=calendar.monthrange(d.year, d.month)[1])
        return d
    return None


def parse_price(text: str) -> Optional[Decimal]:
    """'MRP Rs. 45.00' -> Decimal('45.00'); '1,299.00' -> Decimal('1299.00')."""
    cleaned = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    m = re.search(r"\d+(?:[.,]\d{1,2})?", cleaned)
    if not m:
        return None
    try:
        return Decimal(m.group(0).replace(",", ".")).quantize(Decimal("0.01"))
    except InvalidOperation:
        return None


def _canonical(kind: str, text: str) -> str:
    """A comparable form, so '12/2027' and '12-2027' count as the same reading."""
    if kind in ("expiry_date", "mfg_date"):
        d = parse_date(text, end_of_month=(kind == "expiry_date"))
        return d.isoformat() if d else _norm(text)
    if kind == "price":
        p = parse_price(text)
        return str(p) if p is not None else _norm(text)
    return _norm(text)


def check_text(spec: SkuSpec, ev: Evidence, th: Thresholds, today: date) -> CheckResult:
    if not spec.text_fields:
        return finalize("text", [], skipped=True)

    reasons: list[Reason] = []
    parsed: dict[str, date] = {}
    expiry_seen: list[tuple[TextFieldSpec, date]] = []

    def add(code: str, severity: CheckStatus, f: TextFieldSpec, message: str) -> None:
        reasons.append(Reason(check="text", code=code, severity=severity, message=f"[{f.name}] {message}"))

    for f in spec.text_fields:
        readings = [r for r in ev.ocr if r.field == f.name]
        if not readings:
            if f.required:
                add("FIELD_NOT_FOUND", CheckStatus.REVIEW, f, "Required field was not read from the photo.")
            continue

        engines = {r.engine for r in readings}
        if th.require_two_ocr_engines and len(engines) < 2:
            add("SINGLE_ENGINE", CheckStatus.REVIEW, f, "Only one OCR engine read this field, so it cannot be confirmed.")
            continue
        low = [r for r in readings if r.confidence < th.min_ocr_confidence]
        if low:
            add("LOW_CONFIDENCE", CheckStatus.REVIEW, f,
                f"OCR confidence {min(r.confidence for r in low):.2f} is below {th.min_ocr_confidence:.2f}.")
            continue
        if len({_canonical(f.kind, r.text) for r in readings}) > 1:
            seen = ", ".join(f"{r.engine}='{r.text}'" for r in readings)
            add("ENGINES_DISAGREE", CheckStatus.REVIEW, f, f"OCR engines disagree: {seen}.")
            continue

        text = readings[0].text  # engines agree, so any reading will do
        if f.kind == "expiry_date":
            d = parse_date(text, end_of_month=True)
            if d is None:
                add("UNPARSEABLE_DATE", CheckStatus.REVIEW, f, f"Could not interpret '{text}' as a date.")
            else:
                parsed["expiry"] = d  # kept even if expired, so the cross-field rule below can still run
                expiry_seen.append((f, d))
        elif f.kind == "mfg_date":
            d = parse_date(text, end_of_month=False)
            if d is None:
                add("UNPARSEABLE_DATE", CheckStatus.REVIEW, f, f"Could not interpret '{text}' as a date.")
            else:
                parsed["mfg"] = d
                if d > today:
                    add("MFG_IN_FUTURE", CheckStatus.FAIL, f, f"Manufacture date {d.isoformat()} is in the future.")
        elif f.kind == "price":
            p = parse_price(text)
            if p is None:
                add("UNPARSEABLE_PRICE", CheckStatus.REVIEW, f, f"Could not find a price in '{text}'.")
            elif f.expected is not None and p != Decimal(f.expected).quantize(Decimal("0.01")):
                add("MRP_MISMATCH", CheckStatus.FAIL, f, f"Pack shows {p}, spec requires {f.expected}.")
        else:
            norm = _norm(text)
            if f.expected is not None and norm != _norm(f.expected):
                add("VALUE_MISMATCH", CheckStatus.FAIL, f, f"Pack shows '{text}', spec requires '{f.expected}'.")
            elif f.pattern is not None and not re.fullmatch(f.pattern, norm):
                add("PATTERN_MISMATCH", CheckStatus.FAIL, f, f"'{text}' does not match the required format {f.pattern}.")

    has_confirmed_mfg = "mfg" in parsed
    for f, d in expiry_seen:
        if d < today:
            if has_confirmed_mfg:
                add("EXPIRED", CheckStatus.FAIL, f, f"Expiry {d.isoformat()} is before today ({today.isoformat()}).")
            else:
                add(
                    "EXPIRY_PAST_NO_MFG",
                    CheckStatus.REVIEW,
                    f,
                    f"Read {d.isoformat()}: this date is in the past (before {today.isoformat()}), but there is no manufacture date to check it. Please look at the pack.",
                )

    if "expiry" in parsed and "mfg" in parsed and parsed["expiry"] <= parsed["mfg"]:
        reasons.append(
            Reason(
                check="text",
                code="EXP_BEFORE_MFG",
                severity=CheckStatus.FAIL,
                message=f"Expiry {parsed['expiry'].isoformat()} is not after manufacture {parsed['mfg'].isoformat()}.",
            )
        )
    return finalize("text", reasons)
