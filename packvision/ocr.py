"""Turn raw OCR lines into the field readings the text check consumes.

An OCR engine returns messy lines such as ``"EXP: 12/2O27"`` or ``"MRP Rs 45.0O"``
with a confidence each.  This module finds the four label fields we care about
(expiry_date, mfg_date, mrp, batch) in those lines and emits one ``OcrReading``
per engine per field.  Running it once per engine and concatenating the results
is what feeds the "two engines must agree" rule in ``checks/text.py``.

No OCR library is imported here, so it is fully unit-testable.  The Colab
notebook supplies the lines from PaddleOCR and EasyOCR.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

from .checks.text import parse_date, parse_price
from .models import OcrReading

Line = tuple[str, float]  # (text, confidence 0-1)

_DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1", "S": "5", "B": "8"})

_DATE_TOKEN = re.compile(
    r"(?:\d{1,2}\s*[/\-.]\s*)?\d{1,2}\s*[/\-.]\s*\d{2,4}"  # 12/2027, 15-06-2026, 12/27
    r"|[A-Za-z]{3}[A-Za-z]*[\s\-/.]*\d{2,4}"  # DEC 2027, JAN-27
)
_DATE_TOKEN_FUZZY = re.compile(r"[0-9OolI|]{1,2}\s*[/\-.]\s*(?:[0-9OolI|]{1,2}\s*[/\-.]\s*)?[0-9OolI|]{2,4}")

_EXP_LABEL = re.compile(r"\b(?:EXP(?:IRY)?|BEST\s*BEFORE|USE\s*BY)\b\.?", re.I)
_MFG_LABEL = re.compile(
    r"\b(?:MFG|MFD|MANUFACTURED?(?:\s*ON)?|PKD|PACKED(?:\s*ON)?)\b(?!\s*\.?\s*(?:LIC(?:EN[CS]E)?|L\.?\s*(?:NO|HO)|HO)\b)\.?",
    re.I,
)
_MRP_LABEL = re.compile(r"\bM\.?\s?R\.?\s?P\.?(?=\W|$)", re.I)
_BATCH_LABEL = re.compile(r"\b(?:BATCH(?:\s*(?:NO|NUMBER|#))?|B\.?\s?NO|LOT(?:\s*NO)?)\b\.?", re.I)


def has_label_keyword(text: str) -> bool:
    """True when a line contains a label keyword (expiry, mfg, MRP, batch)."""
    return any(p.search(text) for p in (_EXP_LABEL, _MFG_LABEL, _MRP_LABEL, _BATCH_LABEL))

_MONTH_NAME = re.compile(r"(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*(?![A-Z])", re.I)
_PRICE = re.compile(r"(?:RS\.?|INR|₹)?\s*(\d[\d,]*(?:[.,]\d{1,2})?)", re.I)
_PRICE_AFTER_CURRENCY = re.compile(r"(?:RS\.?|INR|₹)\s*(\d[\d,]*(?:[.,]\d{1,2})?)", re.I)
_PACK_COUNT = re.compile(
    r"\b(?:per|for)\s+\d+\s*(?:tab(?:let)?s?|cap(?:sule)?s?|pills?|units?|strips?|ml|mg|g)\b\.?",
    re.I,
)
_BATCH_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-/]{2,}")
_BATCH_GAP_PART = re.compile(r"\s([A-Za-z0-9]{1,4})(?=\s|$)")


def _clean_date(raw: str) -> str:
    """Fix letters OCR commonly swaps for digits, but only in all-numeric dates."""
    if re.search(r"[A-Za-z]{3}", re.sub(r"[OolI]", "", raw)):
        return re.sub(r"\s+", " ", raw.strip())  # month-name date: leave it alone
    return re.sub(r"\s+", "", raw.translate(_DIGIT_FIX))


def _after(label: re.Pattern, text: str) -> Optional[str]:
    m = label.search(text)
    if not m:
        return None
    rest = text[m.end():].lstrip(" :.-=")
    return re.sub(r"^DATE\b\s*[:.\-=]*\s*", "", rest, flags=re.I)  # 'EXPIRY DATE 03/2025'


def _plausible_date(token: str) -> bool:
    """Could this text be a printed date? '94.15' (a price) and '10.00' are not; '06/2026' and 'DEC 2027' are."""
    t = _clean_date(token)
    if re.search(r"[A-Za-z]{3}", t):
        # month-name date such as DEC 2027; a word that does not start with a month ("DATE 051",
        # "exceeding 25") is label text, not a date
        return bool(_MONTH_NAME.match(re.sub(r"^[^A-Za-z]+", "", t)))
    parts = re.split(r"[/\-.]", t)
    if not all(p.isdigit() for p in parts):
        return False
    if len(parts) == 2:
        month, year = parts
        day_ok = True
        if "." in t and len(year) != 4:
            return False  # reject bare decimals such as "6.25" (6.25 mg); "06.2026" and "MAR.26" still work
    elif len(parts) == 3:
        day, month, year = parts
        day_ok = 1 <= int(day) <= 31
    else:
        return False
    if len(year) not in (2, 4):
        return False
    year_ok = int(year) >= 20 if len(year) == 2 else 2000 <= int(year) <= 2099
    return day_ok and 1 <= int(month) <= 12 and year_ok


def _find_date(label: re.Pattern, lines: list[Line], i: int) -> Optional[tuple[str, float, int]]:
    """Date after `label` on line i, or on line i+1 if line i ends at the label.

    Text that cannot be a date (a price such as 94.15) is not returned: a missing field goes to a
    person, a wrong one could be trusted."""
    rest = _after(label, lines[i][0])
    conf, end_i = lines[i][1], i
    if rest is not None and not rest.strip() and i + 1 < len(lines):
        rest, conf2 = lines[i + 1][0], lines[i + 1][1]
        conf, end_i = min(conf, conf2), i + 1
    if not rest:
        return None
    for pattern in (_DATE_TOKEN_FUZZY, _DATE_TOKEN):
        for m in pattern.finditer(rest):
            if _plausible_date(m.group(0)):
                return _clean_date(m.group(0)), conf, end_i
    return None


def _find_price(lines: list[Line], i: int) -> Optional[tuple[str, float, int]]:
    rest = _after(_MRP_LABEL, lines[i][0])
    conf, end_i = lines[i][1], i
    if rest is not None and not re.sub(r"\b(?:RS\.?|INR|₹)\b\.?", "", rest, flags=re.I).strip() and i + 1 < len(lines):
        rest, conf, end_i = lines[i + 1][0], min(conf, lines[i + 1][1]), i + 1
    if not rest:
        return None
    rest = _PACK_COUNT.sub(" ", rest)
    rest = re.sub(r"(?<=\d)[Oo](?=[\d.,\-]|$)|(?<=[.,\-])[Oo]", "0", rest)  # '45.0O' -> '45.00'
    rest = re.sub(r"(?<=\d)/-", ".00", rest)  # '120/-' -> '120.00'
    rest = re.sub(r"(?<=\d)-(?=\d{2}(?:\D|$))", ".", rest)  # '136-00' -> '136.00'
    # 'MRP FOR 10 CAPSULES Rs.103.10': the price is the number after the currency, not the first number.
    m = _PRICE_AFTER_CURRENCY.search(rest) or _PRICE.search(rest)
    if not m or not re.search(r"\d", m.group(1)):
        return None
    return m.group(1), conf, end_i


def _find_batch(lines: list[Line], i: int) -> Optional[tuple[str, float, int]]:
    rest = _after(_BATCH_LABEL, lines[i][0])
    conf, end_i = lines[i][1], i
    if rest is not None and not rest.strip() and i + 1 < len(lines):
        rest, conf, end_i = lines[i + 1][0], min(conf, lines[i + 1][1]), i + 1
    if not rest:
        return None
    tok = _BATCH_TOKEN.search(rest)
    if not tok:
        return None
    value = tok.group(0)
    # Some labels print the batch with gaps ("BAP1 035 D"): join the short digit or single-letter parts.
    tail = rest[tok.end():]
    for _ in range(3):
        part = _BATCH_GAP_PART.match(tail)
        if not part or not (part.group(1).isdigit() or len(part.group(1)) == 1):
            break
        value += part.group(1)
        tail = tail[part.end():]
    if not re.search(r"\d", value):
        return None  # a label word such as EXP or DATE, not a batch code
    if value.isdigit() and len(value) == 4 and 1990 <= int(value) <= 2100:
        return None  # a year (from the next date on the line), not a batch code
    return value.upper(), conf, end_i


def extract_fields_with_lines(lines: Iterable[Line]) -> dict[str, tuple[str, float, tuple[int, int]]]:
    """Like extract_fields, also returning (first_line_index, last_line_index) used per field."""
    ls = [(t, float(c)) for t, c in lines if t and t.strip()]
    found: dict[str, tuple[str, float, tuple[int, int]]] = {}
    for i, (text, _) in enumerate(ls):
        if "expiry_date" not in found and _EXP_LABEL.search(text):
            r = _find_date(_EXP_LABEL, ls, i)
            if r:
                found["expiry_date"] = (r[0], r[1], (i, r[2]))
        if "mfg_date" not in found and _MFG_LABEL.search(text):
            r = _find_date(_MFG_LABEL, ls, i)
            if r:
                found["mfg_date"] = (r[0], r[1], (i, r[2]))
        if "mrp" not in found and _MRP_LABEL.search(text):
            r = _find_price(ls, i)
            if r:
                found["mrp"] = (r[0], r[1], (i, r[2]))
        if "batch" not in found and _BATCH_LABEL.search(text):
            r = _find_batch(ls, i)
            if r:
                found["batch"] = (r[0], r[1], (i, r[2]))
    _flag_inconsistent_year_width(found)
    return found


def extract_fields(lines: Iterable[Line]) -> dict[str, tuple[str, float]]:
    """Find expiry_date / mfg_date / mrp / batch in one engine's OCR lines.

    Returns {field: (text, confidence)}.  A field that is not found is simply
    absent, which the text check turns into REVIEW (never a guess).
    The first match per field wins; confidence is the weakest line used.
    """
    return {k: (v, c) for k, (v, c, _) in extract_fields_with_lines(lines).items()}


def _year_digits(text: str) -> Optional[int]:
    m = re.search(r"(\d+)\s*$", text)
    return len(m.group(1)) if m else None


def _flag_inconsistent_year_width(found: dict[str, tuple]) -> None:
    """A label that prints one date as 06/2026 and the other as 12/20 has most likely
    had the second one cut off, and '12/20' would then read as an expired 2020 date.
    We cannot tell from text alone, so the shorter date's confidence is capped below the
    acceptance line and the text check sends it to REVIEW instead of a false FAIL."""
    a, b = found.get("expiry_date"), found.get("mfg_date")
    if not a or not b or not (re.search(r"\d", a[0]) and re.search(r"\d", b[0])):
        return
    wa, wb = _year_digits(a[0]), _year_digits(b[0])
    if wa is None or wb is None or wa == wb:
        return
    short = "expiry_date" if wa < wb else "mfg_date"
    entry = found[short]
    found[short] = (entry[0], min(entry[1], 0.30), *entry[2:])


FIELD_NAMES = ("expiry_date", "mfg_date", "mrp", "batch")


def merge_fields(first: dict[str, tuple], more: dict[str, tuple]) -> dict[str, tuple]:
    """Add the fields from another reading pass (e.g. the photo turned sideways) that `first` is missing."""
    merged = dict(first)
    for name, value in more.items():
        merged.setdefault(name, value)
    _flag_inconsistent_year_width(merged)
    return merged


def readings_from_fields(engine: str, fields: dict[str, tuple]) -> list[OcrReading]:
    return [
        OcrReading(
            field=f,
            engine=engine,
            text=entry[0],
            confidence=max(0.0, min(1.0, entry[1])),
            box=entry[2] if len(entry) > 2 else None,
        )
        for f, entry in fields.items()
    ]


def readings_from_engine(engine: str, lines: Iterable[Line]) -> list[OcrReading]:
    """OcrReading list for ONE engine; concatenate both engines' lists for Evidence.ocr."""
    return readings_from_fields(engine, extract_fields(lines))


_NAME_IGNORE = re.compile(
    r"\b(?:"
    r"M\.?\s?R\.?\s?P\.?|BATCH|B\.?\s?NO|LOT|EXP(?:IRY)?|MFG|MFD|PKD|PACKED|"
    r"MANUFACTURED|MARKETED|BEST\s*BEFORE|USE\s*BY|INCL(?:USIVE)?\.?\s*OF|"
    r"ALL\s*TAXES|NET\s*(?:QTY|WT|WEIGHT|VOL)|QTY|QUANTITY|STORE\s*IN|"
    r"KEEP\s*(?:OUT|IN)|DOSAGE|COMPOSITION|EACH\s+(?:TABLET|CAPSULE|ML)|"
    r"CONTAINS|SCHEDULE|WARNING|CAUTION|LIC(?:ENCE|ENSE)?|REGD|FOR\s+EXTERNAL|"
    r"PROTECT\s+FROM|LIGHT|MOISTURE|CHILDREN|PHYSICIAN|DIRECTED|INDIA|PVT|LTD"
    r")\b",
    re.I,
)
_PURE_DATE_OR_PRICE = re.compile(r"^(?:RS\.?|INR|₹)?\s*[\d.,/\-\s]+$", re.I)


def suggest_product_name(lines: Iterable[tuple]) -> Optional[str]:
    """Suggest a probable product name from prominent non-keyword OCR lines (suggestion only).

    Accepts ``(text, conf)`` or ``(text, conf, box)`` tuples. Never guesses from label keywords,
    dates, prices, or batch/barcode numbers; returns None when nothing plausible is found.
    """
    candidates: list[tuple[float, int, str]] = []
    for idx, item in enumerate(lines):
        if not item or len(item) < 2:
            continue
        raw_text = str(item[0] or "")
        conf = float(item[1])
        box = item[2] if len(item) >= 3 else None
        text = re.sub(r"\s+", " ", raw_text).strip(" :-|•*")
        if len(text) < 3 or len(text) > 80:
            continue
        if conf < 0.35:
            continue
        if has_label_keyword(text) or _NAME_IGNORE.search(text) or _PURE_DATE_OR_PRICE.match(text):
            continue
        letters = sum(c.isalpha() for c in text)
        digits = sum(c.isdigit() for c in text)
        if letters < 3 or letters < digits:
            continue
        height = (float(box[3]) - float(box[1])) if box and len(box) == 4 else 20.0
        # Prefer taller text near the top of the pack, weighted by OCR confidence.
        score = max(1.0, height) * conf * (1.15 if idx < 5 else 1.0)
        candidates.append((score, -idx, text))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][2]


@dataclass
class BoxParseResult:
    """Result of parsing OCR lines read from a user-drawn box for one chosen field."""

    value: Optional[str]
    confidence: float
    issue: Optional[str] = None


_FIELD_LABELS = {
    "expiry_date": _EXP_LABEL,
    "mfg_date": _MFG_LABEL,
    "mrp": _MRP_LABEL,
    "batch": _BATCH_LABEL,
}
_UNIT_QTY = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:tab(?:let)?s?|cap(?:sule)?s?|pills?|units?|strips?|ml|mg|g)\b\.?",
    re.I,
)


def parse_boxed_field(field: str, lines: Iterable[Line]) -> BoxParseResult:
    """Parse OCR lines from a single user-drawn box for `field`.

    Never picks one value when multiple dates/prices appear, and flags when a keyword
    for a different field (e.g. MFG inside an expiry box) is present.
    """
    ls = [(re.sub(r"\s+", " ", str(t or "")).strip(), float(c)) for t, c in lines if t and str(t).strip()]
    if not ls:
        return BoxParseResult(None, 0.0, None)
    min_conf = min(c for _, c in ls)

    if field == "product_name":
        joined = re.sub(r"\s+", " ", " ".join(t for t, _ in ls)).strip(" :-|•*")
        return BoxParseResult(joined[:80] if len(joined) >= 2 else None, min_conf, None)

    if field not in _FIELD_LABELS:
        return BoxParseResult(None, 0.0, f"Unsupported field '{field}'.")

    # Point 2: if the box contains a keyword belonging to another field, flag please_check.
    for other_name, pat in _FIELD_LABELS.items():
        if other_name != field and any(pat.search(t) for t, _ in ls):
            return BoxParseResult(None, min_conf, f"Box contains keyword for another field ({other_name}).")

    if field in ("expiry_date", "mfg_date"):
        end_of_month = field == "expiry_date"
        found_dates: dict[str, tuple[str, float]] = {}
        for text, conf in ls:
            spans: list[tuple[int, int]] = []
            for pattern in (_DATE_TOKEN_FUZZY, _DATE_TOKEN):
                for m in pattern.finditer(text):
                    if any(not (m.end() <= s or m.start() >= e) for s, e in spans):
                        continue
                    raw_tok = m.group(0)
                    if _plausible_date(raw_tok):
                        cleaned = _clean_date(raw_tok)
                        d = parse_date(cleaned, end_of_month=end_of_month)
                        if d is not None:
                            spans.append((m.start(), m.end()))
                            iso = d.isoformat()
                            if iso not in found_dates or conf > found_dates[iso][1]:
                                found_dates[iso] = (cleaned, conf)
        if len(found_dates) > 1:
            return BoxParseResult(None, min_conf, "Box contains multiple dates.")
        if len(found_dates) == 1:
            val, conf = next(iter(found_dates.values()))
            return BoxParseResult(val, conf, None)
        return BoxParseResult(None, min_conf, "Could not interpret box text as a date.")

    if field == "mrp":
        found_prices: dict[str, tuple[str, float]] = {}
        for text, conf in ls:
            rest = _MRP_LABEL.sub(" ", text)
            rest = _PACK_COUNT.sub(" ", rest)
            rest = _UNIT_QTY.sub(" ", rest)
            rest = re.sub(r"(?<=\d)[Oo](?=[\d.,\-]|$)|(?<=[.,\-])[Oo]", "0", rest)
            rest = re.sub(r"(?<=\d)/-", ".00", rest)
            rest = re.sub(r"(?<=\d)-(?=\d{2}(?:\D|$))", ".", rest)
            pat = _PRICE_AFTER_CURRENCY if re.search(r"(?:RS\.?|INR|₹)", rest, re.I) else _PRICE
            for m in pat.finditer(rest):
                raw_num = m.group(1)
                if not re.search(r"\d", raw_num):
                    continue
                p = parse_price(raw_num)
                if p is not None:
                    key = str(p)
                    if key not in found_prices or conf > found_prices[key][1]:
                        found_prices[key] = (raw_num, conf)
        if len(found_prices) > 1:
            return BoxParseResult(None, min_conf, "Box contains multiple prices.")
        if len(found_prices) == 1:
            val, conf = next(iter(found_prices.values()))
            return BoxParseResult(val, conf, None)
        return BoxParseResult(None, min_conf, "Could not find a price in the box.")

    # batch
    found_batches: dict[str, float] = {}
    for text, conf in ls:
        rest = _BATCH_LABEL.sub(" ", text)
        rest = re.sub(r"^(?:\s*[:.\-=]|\s*NO\b\.?)+", " ", rest, flags=re.I)
        pos = 0
        while pos < len(rest):
            tok = _BATCH_TOKEN.search(rest, pos)
            if not tok:
                break
            value = tok.group(0)
            tail = rest[tok.end():]
            consumed = 0
            for _ in range(3):
                part = _BATCH_GAP_PART.match(tail)
                if not part or not (part.group(1).isdigit() or len(part.group(1)) == 1):
                    break
                value += part.group(1)
                consumed += part.end()
                tail = tail[part.end():]
            pos = tok.end() + consumed
            if not re.search(r"\d", value):
                continue
            if value.isdigit() and len(value) == 4 and 1990 <= int(value) <= 2100:
                continue
            code = value.upper()
            found_batches[code] = max(found_batches.get(code, 0.0), conf)
    if len(found_batches) > 1:
        return BoxParseResult(None, min_conf, "Box contains multiple batch codes.")
    if len(found_batches) == 1:
        val, conf = next(iter(found_batches.items()))
        return BoxParseResult(val, conf, None)
    return BoxParseResult(None, min_conf, "Could not find a batch code in the box.")
