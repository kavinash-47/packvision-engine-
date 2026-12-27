from datetime import date

from packvision.checks.text import check_text
from packvision.models import CheckStatus, Evidence, QualityReport
from packvision.ocr import extract_fields, readings_from_engine
from packvision.spec import SkuSpec
from packvision.thresholds import Thresholds

SPEC = SkuSpec.from_file("examples/specs/demo_carton.yaml")
TODAY = date(2026, 10, 7)


def test_clean_label():
    f = extract_fields([("EXP: 12/2027", 0.95), ("MFG: 05/2026", 0.9), ("MRP Rs. 45.00", 0.92), ("Batch No: AB1234", 0.9)])
    assert f["expiry_date"][0] == "12/2027"
    assert f["mfg_date"][0] == "05/2026"
    assert f["mrp"][0] == "45.00"
    assert f["batch"][0] == "AB1234"


def test_letter_for_digit_confusions():
    f = extract_fields([("EXP 12/2O27", 0.8), ("M.R.P. Rs 45.0O", 0.8)])
    assert f["expiry_date"][0] == "12/2027"
    assert f["mrp"][0] == "45.00"


def test_value_on_next_line_takes_weaker_confidence():
    f = extract_fields([("EXPIRY DATE", 0.9), ("03/2025", 0.7)])
    assert f["expiry_date"] == ("03/2025", 0.7)


def test_month_name_date_untouched():
    assert extract_fields([("Best before DEC 2027", 0.9)])["expiry_date"][0] == "DEC 2027"


def test_rupee_symbol_and_thousands():
    assert extract_fields([("MRP ₹1,299.00", 0.9)])["mrp"][0] == "1,299.00"


def test_missing_fields_are_absent_not_guessed():
    assert extract_fields([("Plain biscuits", 0.9), ("Net wt 100 g", 0.9)]) == {}
    assert extract_fields([]) == {}


def test_confidence_clamped():
    r = readings_from_engine("e", [("MRP 45.00", 1.3)])
    assert r[0].confidence == 1.0


def _evidence(a, b):
    ocr = readings_from_engine("paddle", a) + readings_from_engine("easyocr", b)
    return Evidence(image_id="t", quality=QualityReport(blur_score=500, brightness=120), ocr=ocr)


GOOD = [("EXP: 12/2027", 0.9), ("MFG: 05/2026", 0.9), ("MRP Rs. 45.00", 0.9), ("Batch No: AB1234", 0.9)]


def test_roundtrip_good_label_ok():
    assert check_text(SPEC, _evidence(GOOD, GOOD), Thresholds(), TODAY).status == CheckStatus.OK


def test_roundtrip_wrong_mrp_fails():
    bad = [x if "MRP" not in x[0] else ("MRP Rs. 49.00", 0.9) for x in GOOD]
    assert check_text(SPEC, _evidence(bad, bad), Thresholds(), TODAY).status == CheckStatus.FAIL


def test_roundtrip_expired_fails():
    bad = [x if "EXP" not in x[0] else ("EXP: 03/2025", 0.9) for x in GOOD]
    assert check_text(SPEC, _evidence(bad, bad), Thresholds(), TODAY).status == CheckStatus.FAIL


def test_roundtrip_bad_batch_fails():
    bad = [x if "Batch" not in x[0] else ("Batch No: 1234AB", 0.9) for x in GOOD]
    assert check_text(SPEC, _evidence(bad, bad), Thresholds(), TODAY).status == CheckStatus.FAIL


def test_roundtrip_engines_disagree_reviews():
    other = [x if "MRP" not in x[0] else ("MRP Rs. 46.00", 0.9) for x in GOOD]
    assert check_text(SPEC, _evidence(GOOD, other), Thresholds(), TODAY).status == CheckStatus.REVIEW


def test_cut_off_expiry_goes_to_review_not_expired_fail():
    cut = [x if "EXP" not in x[0] else ("EXP: 12/20", 0.95) for x in GOOD]
    assert check_text(SPEC, _evidence(cut, cut), Thresholds(), TODAY).status == CheckStatus.REVIEW


def test_consistent_two_digit_years_still_work():
    two = [("EXP: 12/27", 0.9), ("MFG: 05/26", 0.9), ("MRP Rs. 45.00", 0.9), ("Batch No: AB1234", 0.9)]
    assert check_text(SPEC, _evidence(two, two), Thresholds(), TODAY).status == CheckStatus.OK


def test_roundtrip_missing_field_reviews():
    partial = [x for x in GOOD if "Batch" not in x[0]]
    assert check_text(SPEC, _evidence(partial, partial), Thresholds(), TODAY).status == CheckStatus.REVIEW


# ---- mistakes seen on real label photos (strips with sideways print) ----


def test_price_is_the_number_after_the_currency():
    f = extract_fields([("MRP FOR 10 CAPSULES Rs.103.10 (inclusive of all taxes)", 0.9)])
    assert f["mrp"][0] == "103.10"
    assert extract_fields([("MRP 45.00", 0.9)])["mrp"][0] == "45.00"  # no currency sign: still works


def test_a_price_is_never_read_as_a_date():
    assert "mfg_date" not in extract_fields([("MFG", 0.9), ("M.R.P. Rs. 94.15", 0.9)])
    assert "expiry_date" not in extract_fields([("EXP DATE", 0.9), ("56.00", 0.9)])
    assert extract_fields([("Mfg.Dt.:06/2026 M.R.P. Rs. 94.15", 0.9)])["mfg_date"][0] == "06/2026"


def test_real_dates_are_still_accepted():
    for text in ("12/2027", "06.2026", "15-06-2026", "DEC 2027", "FEB.2027", "12/27"):
        assert "expiry_date" in extract_fields([(f"EXP {text}", 0.9)]), text


def test_a_word_that_is_not_a_month_is_not_a_date():
    # seen on real photos: label text followed by digits was read as a month-name date
    assert "mfg_date" not in extract_fields([("MFG.DATE exceeding 25", 0.9)])
    assert "expiry_date" not in extract_fields([("EXPIRY DATE DATE 051", 0.9)])
    assert "mfg_date" not in extract_fields([("Mfg Sikkdm-7371", 0.9)])
    for text in ("SEP./2025", "FEB./2027", "SEPT 2027", "december 2027"):
        assert "expiry_date" in extract_fields([(f"EXP {text}", 0.9)]), text


def test_a_year_or_a_label_word_is_not_a_batch():
    assert "batch" not in extract_fields([("B.No.", 0.9), ("EXP JAN.2028", 0.9)])
    assert "batch" not in extract_fields([("B.No.", 0.9), ("2028", 0.9)])


def test_a_batch_printed_with_gaps_is_joined():
    assert extract_fields([("B.No.BAP1 035 D M.R.P. Rs.226.50", 0.9)])["batch"][0] == "BAP1035D"
    assert extract_fields([("BATCH NO.: 1758 C", 0.9)])["batch"][0] == "1758C"
    # but the next label on the line is not swallowed
    assert extract_fields([("Batch: AB1234 Mfg 06/2026", 0.9)])["batch"][0] == "AB1234"
    assert extract_fields([("Batch: AB1234 06/2026", 0.9)])["batch"][0] == "AB1234"


def test_fix1_mfg_licence_and_dot_decimal_dosage_not_read_as_mfg_date():
    # Manufacturing licence lines ("Mfg. Lic. No.") and tablet strengths ("6.25 mg") must never become mfg_date.
    f = extract_fields(
        [
            ("Carvedilol 6.25 mg Mfg. Lic. No. L/07/2023/MNB", 0.95),
            ("Mfg. Dt.: 03/2026", 0.95),
        ]
    )
    assert f["mfg_date"] == ("03/2026", 0.95)
    assert "mfg_date" not in extract_fields([("Mfg. Lic. No. L/07/2023/MNB", 0.9), ("6.25 mg", 0.9)])
    assert "expiry_date" not in extract_fields([("EXP 6.25", 0.9)])
    assert extract_fields([("EXP 06.2026", 0.9)])["expiry_date"][0] == "06.2026"


def test_fix2_mrp_ignores_pack_counts_and_normalizes_dash_formats():
    # Pack-size phrases ("per 15 tablets") must not be read as MRP, nor spill onto unrelated code lines.
    f = extract_fields(
        [
            ("M.R.P. RS. (Incl. of all taxes) per 15 tablets", 0.91),
            ("Plot No. 107-108, Namli Block, 5257308", 0.98),
        ]
    )
    assert "mrp" not in f
    assert extract_fields([("M.R.P. Rs. 136-00 (Incl. of all taxes) per 10 Tablets", 0.94)])["mrp"][0] == "136.00"
    assert extract_fields([("MRP Rs. 120/-", 0.9)])["mrp"][0] == "120.00"
