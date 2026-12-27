"""Printed-text rules: parsing, agreement between OCR engines, spec checks."""

from datetime import date
from decimal import Decimal

from packvision.checks import check_text, parse_date, parse_price
from packvision.engine import decide
from packvision.models import CheckStatus, Outcome
from packvision.thresholds import Thresholds

from helpers import TODAY, codes, full_ocr, make_evidence, make_spec

TH = Thresholds()


def run(**ev_overrides):
    return check_text(make_spec(), make_evidence(**ev_overrides), TH, TODAY)


# --------------------------------- parsing ----------------------------------


def test_parse_date_formats():
    assert parse_date("12/2027", end_of_month=True) == date(2027, 12, 31)
    assert parse_date("12/2027", end_of_month=False) == date(2027, 12, 1)
    assert parse_date("EXP 15-06-2026", end_of_month=True) == date(2026, 6, 15)
    assert parse_date("DEC 2027", end_of_month=True) == date(2027, 12, 31)
    assert parse_date("MFG: 06/26", end_of_month=False) == date(2026, 6, 1)
    assert parse_date("02/2028", end_of_month=True) == date(2028, 2, 29)  # leap year
    assert parse_date("MAR.2026", end_of_month=False) == date(2026, 3, 1)
    assert parse_date("MAR.2026", end_of_month=True) == date(2026, 3, 31)
    assert parse_date("APR.26", end_of_month=False) == date(2026, 4, 1)
    assert parse_date("APR.26", end_of_month=True) == date(2026, 4, 30)
    assert parse_date("FEB.2031", end_of_month=True) == date(2031, 2, 28)
    assert parse_date("EXP.MAR.28", end_of_month=True) == date(2028, 3, 31)
    assert parse_date("FEB . 2028", end_of_month=True) == date(2028, 2, 29)
    assert parse_date("15.MAR.2026", end_of_month=True) == date(2026, 3, 15)
    assert parse_date("not a date", end_of_month=True) is None


def test_parse_price():
    assert parse_price("MRP Rs. 45.00") == Decimal("45.00")
    assert parse_price("₹1,299.00") == Decimal("1299.00")
    assert parse_price("Rs 45") == Decimal("45.00")
    assert parse_price("FREE") is None


# ------------------------------ clean / agreement ---------------------------


def test_clean_label_is_ok():
    assert run().status == CheckStatus.OK


def test_engines_that_format_differently_still_agree():
    ocr = full_ocr(expiry_date=("EXP 12/2027", "12-2027"), mrp=("Rs. 45.00", "MRP ₹45"))
    assert run(ocr=ocr).status == CheckStatus.OK


def test_engines_disagree_goes_to_review():
    r = run(ocr=full_ocr(expiry_date=("12/2027", "12/2021")))
    assert r.status == CheckStatus.REVIEW and "ENGINES_DISAGREE" in codes(r)


def test_single_engine_cannot_confirm():
    ocr = [x for x in full_ocr() if not (x["field"] == "batch" and x["engine"] == "easyocr")]
    r = run(ocr=ocr)
    assert r.status == CheckStatus.REVIEW and "SINGLE_ENGINE" in codes(r)


def test_low_confidence_goes_to_review():
    r = run(ocr=full_ocr(conf=0.40))
    assert r.status == CheckStatus.REVIEW and "LOW_CONFIDENCE" in codes(r)


def test_required_field_not_read_goes_to_review():
    r = run(ocr=full_ocr(skip=("batch",)))
    assert r.status == CheckStatus.REVIEW and "FIELD_NOT_FOUND" in codes(r)


def test_optional_field_missing_is_fine():
    spec = make_spec(text_fields=[{"name": "batch", "kind": "text", "required": False}])
    r = check_text(spec, make_evidence(ocr=[]), TH, TODAY)
    assert r.status == CheckStatus.OK


def test_unparseable_date_goes_to_review():
    r = run(ocr=full_ocr(expiry_date=("??/????", "??/????")))
    assert r.status == CheckStatus.REVIEW and "UNPARSEABLE_DATE" in codes(r)


# ------------------------------- confident FAILs ----------------------------


def test_expired_pack_fails():
    r = run(ocr=full_ocr(expiry_date=("03/2025", "03/2025"), mfg_date=("09/2024", "09/2024")))
    assert r.status == CheckStatus.FAIL and codes(r) == {"EXPIRED"}


def test_expiry_this_month_is_still_valid_until_month_end():
    r = run(ocr=full_ocr(expiry_date=("10/2026", "10/2026")))
    assert r.status == CheckStatus.OK


def test_future_manufacture_date_fails():
    r = run(ocr=full_ocr(mfg_date=("12/2026", "12/2026")))
    assert r.status == CheckStatus.FAIL and "MFG_IN_FUTURE" in codes(r)


def test_expiry_before_manufacture_fails():
    # e.g. the two dates read the wrong way round
    r = run(ocr=full_ocr(expiry_date=("03/2025", "03/2025"), mfg_date=("06/2026", "06/2026")))
    assert r.status == CheckStatus.FAIL and "EXP_BEFORE_MFG" in codes(r)


def test_wrong_mrp_fails():
    r = run(ocr=full_ocr(mrp=("MRP Rs. 49.00", "MRP Rs. 49.00")))
    assert r.status == CheckStatus.FAIL and "MRP_MISMATCH" in codes(r)


def test_bad_batch_format_fails():
    r = run(ocr=full_ocr(batch=("1234AB", "1234AB")))
    assert r.status == CheckStatus.FAIL and "PATTERN_MISMATCH" in codes(r)


def test_exact_text_value_mismatch_fails():
    spec = make_spec(text_fields=[{"name": "brand", "kind": "text", "expected": "TASTYO"}])
    ocr = [
        {"field": "brand", "engine": "paddle", "text": "TASTYA", "confidence": 0.9},
        {"field": "brand", "engine": "easyocr", "text": "TASTYA", "confidence": 0.9},
    ]
    r = check_text(spec, make_evidence(ocr=ocr), TH, TODAY)
    assert r.status == CheckStatus.FAIL and "VALUE_MISMATCH" in codes(r)


def test_skipped_when_spec_has_no_text_fields():
    r = check_text(make_spec(text_fields=[]), make_evidence(), TH, TODAY)
    assert r.status == CheckStatus.SKIPPED


def test_past_expiry_without_confirmed_mfg_goes_to_review_and_keeps_other_fails():
    # Missing mfg_date: cannot verify whether 05/2024 is actually a manufacture date.
    r = run(ocr=full_ocr(expiry_date=("05/2024", "05/2024"), skip=("mfg_date",)))
    assert r.status == CheckStatus.REVIEW and "EXPIRY_PAST_NO_MFG" in codes(r)
    past_reason = next(x for x in r.reasons if x.code == "EXPIRY_PAST_NO_MFG")
    msg = past_reason.message.lower()
    assert "2024-05-31" in msg and "in the past" in msg and "no manufacture date" in msg

    # When mfg_date is optional and absent, EXPIRY_PAST_NO_MFG is the only reason.
    no_mfg_req = make_spec()
    no_mfg_req.text_fields = [f for f in no_mfg_req.text_fields if f.kind != "mfg_date"]
    r_opt = check_text(no_mfg_req, make_evidence(ocr=full_ocr(expiry_date=("05/2024", "05/2024"), skip=("mfg_date",))), TH, TODAY)
    assert r_opt.status == CheckStatus.REVIEW and codes(r_opt) == {"EXPIRY_PAST_NO_MFG"}

    # One-engine mfg_date is unconfirmed, so past expiry still goes to REVIEW.
    one_mfg = [o for o in full_ocr(expiry_date=("05/2024", "05/2024")) if not (o["field"] == "mfg_date" and o["engine"] == "easyocr")]
    r2 = run(ocr=one_mfg)
    assert r2.status == CheckStatus.REVIEW and "EXPIRY_PAST_NO_MFG" in codes(r2)

    # Another text FAIL (MRP mismatch) keeps check_text as FAIL.
    r3 = run(ocr=full_ocr(expiry_date=("05/2024", "05/2024"), mrp=("MRP Rs. 49.00", "MRP Rs. 49.00"), skip=("mfg_date",)))
    assert r3.status == CheckStatus.FAIL and {"EXPIRY_PAST_NO_MFG", "MRP_MISMATCH"} <= codes(r3)

    # Another check failing (damage) still produces Outcome.FAIL overall.
    d = decide(make_spec(), make_evidence(damage_score=0.85, ocr=full_ocr(expiry_date=("05/2024", "05/2024"), skip=("mfg_date",))), TH, TODAY)
    assert d.outcome == Outcome.FAIL and any(x.code == "EXPIRY_PAST_NO_MFG" for x in d.reasons)
