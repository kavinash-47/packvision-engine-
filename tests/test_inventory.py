"""Stock-in, selling (earliest expiry first), alerts and corrections."""

from datetime import date

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from helpers import GTIN, full_ocr, make_evidence, make_spec
from packvision import api as api_module
from packvision.api import create_app
from packvision.inventory import read_details, status_for
from packvision.models import BarcodeReading

SECRET = "test-secret-test-secret-test-secret"
ADMIN_PW = "admin-pass-123"
TODAY = date(2026, 12, 6)
OTHER_GTIN = "4006381333931"  # a valid EAN-13 that no product uses


class FakeAnalyzer:
    def __init__(self):
        self.evidence = ev()

    def analyze(self, image_id, bgr):
        return self.evidence.model_copy(update={"image_id": image_id})


def ev(expiry="12/2027", batch="AB1234", **over):
    return make_evidence(ocr=full_ocr(expiry_date=(expiry, expiry), batch=(batch, batch)), **over)


def png_bytes():
    noise = np.random.default_rng(0).integers(0, 255, (200, 200, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", noise)
    assert ok
    return buf.tobytes()


@pytest.fixture()
def analyzer():
    return FakeAnalyzer()


@pytest.fixture()
def client(tmp_path, analyzer):
    app = create_app(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        data_dir=tmp_path / "data",
        analyzer=analyzer,
        secret=SECRET,
        admin_password=ADMIN_PW,
        today=lambda: TODAY,
    )
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def sup(client):
    r = client.post("/api/auth/login", data={"username": "admin", "password": ADMIN_PW})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def add_product(client, sup, **spec):
    r = client.put("/api/products/" + spec.get("sku", "TEST-SKU"), json=make_spec(**spec).model_dump(mode="json"), headers=sup)
    assert r.status_code == 200, r.text


@pytest.fixture()
def product(client, sup):
    add_product(client, sup, brand="Demo Foods")


def scan(client, headers, analyzer, evidence, sku=None):
    analyzer.evidence = evidence
    r = client.post(
        "/api/stock/scan",
        files={"file": ("pack.png", png_bytes(), "image/png")},
        data={"sku": sku} if sku else {},
        headers=headers,
    )
    return r


def stock(client, sup, **params):
    return client.get("/api/stock", params=params, headers=sup).json()


# ------------------------------------------------------------ reading details


def test_details_are_only_taken_when_both_engines_agree():
    d = read_details(ev())
    assert (d.barcode, d.batch, str(d.expiry_date), str(d.mfg_date), d.mrp) == (GTIN, "AB1234", "2027-12-31", "2026-06-01", "45.00")
    assert d.unsure == []

    disagree = read_details(make_evidence(ocr=full_ocr(expiry_date=("12/2027", "12/2028"))))
    assert disagree.expiry_date is None and disagree.unsure == ["expiry_date"]

    one_engine = [r for r in full_ocr() if r["engine"] == "paddle"]
    assert read_details(make_evidence(ocr=one_engine)).expiry_date is None

    weak = read_details(make_evidence(ocr=full_ocr(conf=0.3)))
    assert weak.batch is None and "batch" in weak.unsure


def _two_readers(strong, weak, text="12/2027"):
    return make_evidence(ocr=[
        {"field": "expiry_date", "engine": "rapidocr", "text": text, "confidence": strong},
        {"field": "expiry_date", "engine": "easyocr", "text": text, "confidence": weak},
    ])


def test_a_confident_reader_plus_a_hesitant_one_that_agrees_is_accepted():
    ok = read_details(_two_readers(0.95, 0.30))
    assert str(ok.expiry_date) == "2027-12-31" and "expiry_date" not in ok.unsure


def test_agreement_is_refused_when_one_reader_is_almost_blind_or_neither_is_confident():
    almost_blind = read_details(_two_readers(0.95, 0.05))
    assert almost_blind.expiry_date is None and "expiry_date" in almost_blind.unsure
    nobody_sure = read_details(_two_readers(0.50, 0.40))
    assert nobody_sure.expiry_date is None and "expiry_date" in nobody_sure.unsure


def test_a_hesitant_reader_never_overrides_a_disagreement():
    d = read_details(make_evidence(ocr=[
        {"field": "expiry_date", "engine": "rapidocr", "text": "12/2027", "confidence": 0.95},
        {"field": "expiry_date", "engine": "easyocr", "text": "12/2028", "confidence": 0.30},
    ]))
    assert d.expiry_date is None and "expiry_date" in d.unsure


def test_expiry_on_or_before_manufacture_date_is_never_confirmed():
    before = read_details(make_evidence(ocr=full_ocr(expiry_date=("05/2024", "05/2024"), mfg_date=("06/2026", "06/2026"))))
    assert before.expiry_date is None and "expiry_date" in before.unsure
    same_day = read_details(make_evidence(ocr=full_ocr(expiry_date=("15/06/2026", "15/06/2026"), mfg_date=("15/06/2026", "15/06/2026"))))
    assert same_day.expiry_date is None and "expiry_date" in same_day.unsure


def test_stock_scan_holds_pack_when_confirmed_expiry_is_not_after_mfg(client, sup, analyzer):
    add_product(client, sup, sku="NOTEXT", text_fields=[], gtin=OTHER_GTIN)
    swapped = make_evidence(
        ocr=full_ocr(expiry_date=("05/2024", "05/2024"), mfg_date=("06/2026", "06/2026")),
        barcode={"decoded": True, "value": OTHER_GTIN},
    )
    body = scan(client, sup, analyzer, swapped).json()
    assert body["inspection"]["outcome"] == "PASS"
    assert body["stock_item"]["status"] == "held"
    assert body["stock_item"]["expiry_date"] is None
    assert "expiry_date" in body["not_confirmed"]


def test_past_expiry_without_confirmed_mfg_is_held_by_read_details():
    past_no_mfg = read_details(
        make_evidence(ocr=full_ocr(expiry_date=("05/2024", "05/2024"), skip=("mfg_date",))),
        today=TODAY,
    )
    assert past_no_mfg.expiry_date is None and "expiry_date" in past_no_mfg.unsure
    assert str(past_no_mfg.past_expiry_date) == "2024-05-31"

    past_with_mfg = read_details(
        make_evidence(ocr=full_ocr(expiry_date=("03/2026", "03/2026"), mfg_date=("06/2025", "06/2025"))),
        today=TODAY,
    )
    assert str(past_with_mfg.expiry_date) == "2026-03-31" and "expiry_date" not in past_with_mfg.unsure


def test_past_expiry_without_mfg_review_pdf_approve_held_and_entered_past_expiry_shows_expired(
    client, sup, analyzer, product
):
    # Product spec has expiry_date without requiring mfg_date; photo shows only past expiry 05/2024.
    spec = client.get("/api/products/TEST-SKU", headers=sup).json()
    spec["text_fields"] = [f for f in spec["text_fields"] if f["kind"] != "mfg_date"]
    assert client.put("/api/products/TEST-SKU", json=spec, headers=sup).status_code == 200

    ev_past = make_evidence(ocr=full_ocr(expiry_date=("05/2024", "05/2024"), skip=("mfg_date",)))
    body = scan(client, sup, analyzer, ev_past).json()
    insp_id = body["inspection"]["id"]
    item_id = body["stock_item"]["id"]

    # Held at stock-in; review queue, inspection detail (review page), and PDF show the date and reason.
    assert body["inspection"]["outcome"] == "REVIEW"
    assert body["stock_item"]["status"] == "held"
    assert body["stock_item"]["expiry_date"] is None
    assert "2024-05-31" in body["stock_item"]["note"] and "no manufacture date" in body["stock_item"]["note"].lower()

    queue = client.get("/api/review-queue", headers=sup).json()
    assert any(q["id"] == insp_id and any("2024-05-31" in r and "no manufacture date" in r.lower() for r in q["reasons"]) for q in queue)

    detail = client.get(f"/api/inspections/{insp_id}", headers=sup).json()
    assert "2024-05-31" in detail["summary"] and "no manufacture date" in detail["summary"].lower()

    pdf = client.get(f"/api/inspections/{insp_id}/report.pdf", headers=sup)
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    assert b"2024-05-31" in pdf.content and b"no manufacture date" in pdf.content.lower()

    # Case 1: approve without entering an expiry date -> stays held and unsellable.
    fb = client.post(
        f"/api/inspections/{insp_id}/feedback",
        json={"kind": "confirm", "new_outcome": "PASS", "note": "05/2024 is actually mfg date"},
        headers=sup,
    )
    assert fb.status_code == 201
    items = client.get("/api/stock?sku=TEST-SKU", headers=sup).json()["items"]
    row = next(x for x in items if x["id"] == item_id)
    assert row["status"] == "held" and row["expiry_date"] is None
    assert client.post("/api/stock/sell", json={"sku": "TEST-SKU", "quantity": 1}, headers=sup).status_code == 409

    # Case 2: enter a past expiry date -> shows as expired and is never sellable.
    fix = client.patch(f"/api/stock/{item_id}", json={"expiry_date": "2024-05-31"}, headers=sup)
    assert fix.status_code == 200
    assert fix.json()["expired"] is True
    assert client.post("/api/stock/sell", json={"sku": "TEST-SKU", "quantity": 1}, headers=sup).status_code == 409
    sum_row = client.get("/api/stock/summary", headers=sup).json()["products"][0]
    assert (sum_row["sellable"], sum_row["expired"]) == (0, 1)
    alerts = client.get("/api/stock/alerts", headers=sup).json()
    assert alerts["expired"][0]["expiry_date"] == "2024-05-31"


def test_past_expiry_entered_before_review_shows_expired_and_stays_unsellable(client, sup, analyzer, product):
    ev_past = make_evidence(ocr=full_ocr(expiry_date=("05/2024", "05/2024"), skip=("mfg_date",)))
    body = scan(client, sup, analyzer, ev_past).json()
    item_id = body["stock_item"]["id"]
    assert body["stock_item"]["status"] == "held"
    fix = client.patch(f"/api/stock/{item_id}", json={"expiry_date": "2024-05-31"}, headers=sup)
    assert fix.status_code == 200
    assert fix.json()["status"] == "held" and fix.json()["expired"] is True
    assert client.post("/api/stock/sell", json={"sku": "TEST-SKU", "quantity": 1}, headers=sup).status_code == 409


def test_status_rules():
    assert status_for("FAIL", None)[0] == "damaged"
    assert status_for("PASS", date(2027, 1, 1))[0] == "sellable"
    assert status_for("PASS", None)[0] == "held"
    assert status_for("REVIEW", date(2027, 1, 1))[0] == "held"


# ----------------------------------------------------------------- stock-in


def test_a_good_pack_is_found_by_barcode_and_goes_to_sellable_stock(client, sup, analyzer, product):
    r = scan(client, sup, analyzer, ev())
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["inspection"]["outcome"] == "PASS"
    assert body["product"] == {"sku": "TEST-SKU", "name": "Test product", "brand": "Demo Foods", "net_quantity": None}
    item = body["stock_item"]
    assert item["status"] == "sellable"
    assert (item["batch"], item["expiry_date"], item["mfg_date"], item["mrp"], item["barcode"]) == (
        "AB1234", "2027-12-31", "2026-06-01", "45.00", GTIN)
    assert body["stock_message"] == "Added to sellable stock."


def test_a_damaged_pack_is_counted_as_damaged_stock(client, sup, analyzer, product):
    r = scan(client, sup, analyzer, ev(damage_score=0.9))
    assert r.json()["inspection"]["outcome"] == "FAIL"
    assert r.json()["stock_item"]["status"] == "damaged"
    summary = client.get("/api/stock/summary", headers=sup).json()["products"][0]
    assert (summary["sellable"], summary["damaged"]) == (0, 1)


def test_a_doubtful_pack_is_held_until_a_person_decides(client, sup, analyzer, product):
    r = scan(client, sup, analyzer, ev(barcode={"decoded": False}), sku="TEST-SKU")
    body = r.json()
    assert body["inspection"]["outcome"] == "REVIEW"
    assert body["stock_item"]["status"] == "held"
    insp_id = body["inspection"]["id"]

    r = client.post(f"/api/inspections/{insp_id}/feedback", json={"kind": "confirm", "new_outcome": "PASS"}, headers=sup)
    assert r.status_code == 201, r.text
    assert stock(client, sup)["items"][0]["status"] == "sellable"


def test_a_person_can_reject_a_held_pack_and_it_becomes_damaged(client, sup, analyzer, product):
    body = scan(client, sup, analyzer, ev(barcode={"decoded": False}), sku="TEST-SKU").json()
    client.post(f"/api/inspections/{body['inspection']['id']}/feedback", json={"kind": "confirm", "new_outcome": "FAIL"}, headers=sup)
    assert stock(client, sup)["items"][0]["status"] == "damaged"


def test_a_supervisor_override_to_fail_moves_a_sellable_pack_to_damaged(client, sup, analyzer, product):
    body = scan(client, sup, analyzer, ev()).json()
    r = client.post(
        f"/api/inspections/{body['inspection']['id']}/feedback",
        json={"kind": "override", "new_outcome": "FAIL", "note": "dent seen in person"},
        headers=sup,
    )
    assert r.status_code == 201, r.text
    assert stock(client, sup)["items"][0]["status"] == "damaged"


def test_an_unreadable_photo_adds_nothing(client, sup, analyzer, product):
    r = scan(client, sup, analyzer, ev(quality={"blur_score": 10, "brightness": 130, "framing_ok": True}))
    body = r.json()
    assert body["inspection"]["outcome"] == "RECAPTURE"
    assert body["stock_item"] is None and "Retake" in body["stock_message"]
    assert stock(client, sup)["total"] == 0


def test_unknown_or_missing_barcode_does_not_guess_the_product(client, sup, analyzer, product):
    r = scan(client, sup, analyzer, ev(barcode={"decoded": True, "value": OTHER_GTIN}))
    assert r.status_code == 404 and r.json()["code"] == "unknown_barcode" and r.json()["barcode"] == OTHER_GTIN
    r = scan(client, sup, analyzer, ev(barcode={"decoded": False}))
    assert r.status_code == 422 and r.json()["code"] == "no_barcode"
    assert stock(client, sup)["total"] == 0


def test_a_pass_without_a_readable_expiry_is_held_until_it_is_entered(client, sup, analyzer):
    add_product(client, sup, sku="NOTEXT", text_fields=[], gtin=OTHER_GTIN)
    no_expiry = make_evidence(ocr=full_ocr(skip=("expiry_date",)), barcode={"decoded": True, "value": OTHER_GTIN})
    body = scan(client, sup, analyzer, no_expiry).json()
    assert body["inspection"]["outcome"] == "PASS"
    item = body["stock_item"]
    assert item["status"] == "held" and "expiry" in item["note"].lower()
    # never sold while held
    assert client.post("/api/stock/sell", json={"sku": "NOTEXT", "quantity": 1}, headers=sup).status_code == 409

    r = client.patch(f"/api/stock/{item['id']}", json={"expiry_date": "2027-05-31"}, headers=sup)
    assert r.status_code == 200 and r.json()["status"] == "sellable"
    # the correction is kept in the audit trail
    detail = client.get(f"/api/inspections/{body['inspection']['id']}", headers=sup).json()
    assert [f["kind"] for f in detail["feedback"]] == ["ocr_correction"]
    assert "expiry_date" in detail["feedback"][0]["note"]


# ------------------------------------------------------------------ selling


def test_selling_takes_the_earliest_expiry_first(client, sup, analyzer, product):
    for expiry, batch in (("12/2027", "AB1234"), ("03/2027", "AB1235"), ("06/2027", "AB1236")):
        assert scan(client, sup, analyzer, ev(expiry, batch=batch)).status_code == 201
    r = client.post("/api/stock/sell", json={"sku": "TEST-SKU", "quantity": 2}, headers=sup)
    assert r.status_code == 200, r.text
    assert [i["expiry_date"] for i in r.json()["sold"]] == ["2027-03-31", "2027-06-30"]
    assert all(i["status"] == "sold" and i["sold_by"] == "admin" for i in r.json()["sold"])
    assert client.get("/api/stock/summary", headers=sup).json()["products"][0]["sellable"] == 1


def test_selling_more_than_available_sells_nothing(client, sup, analyzer, product):
    scan(client, sup, analyzer, ev())
    r = client.post("/api/stock/sell", json={"sku": "TEST-SKU", "quantity": 2}, headers=sup)
    assert r.status_code == 409 and "only 1" in r.json()["detail"]
    assert client.get("/api/stock/summary", headers=sup).json()["products"][0]["sellable"] == 1


def test_expired_packs_are_never_sold_and_show_as_expired(client, sup, analyzer):
    add_product(client, sup, text_fields=[])  # no expiry rule, so an old date still passes inspection
    expired_ev = make_evidence(ocr=full_ocr(expiry_date=("03/2026", "03/2026"), mfg_date=("06/2025", "06/2025")))
    body = scan(client, sup, analyzer, expired_ev).json()
    assert body["inspection"]["outcome"] == "PASS"
    assert body["stock_item"]["status"] == "sellable" and body["stock_item"]["expired"] is True
    assert client.post("/api/stock/sell", json={"sku": "TEST-SKU", "quantity": 1}, headers=sup).status_code == 409
    summary = client.get("/api/stock/summary", headers=sup).json()["products"][0]
    assert (summary["sellable"], summary["expired"]) == (0, 1)
    alerts = client.get("/api/stock/alerts", headers=sup).json()
    assert alerts["expired"][0]["expiry_date"] == "2026-03-31" and alerts["expired"][0]["count"] == 1


def test_selling_an_unknown_product_is_a_404(client, sup):
    assert client.post("/api/stock/sell", json={"sku": "NOPE", "quantity": 1}, headers=sup).status_code == 404


# ------------------------------------------------------------------- alerts


def test_low_stock_and_near_expiry_alerts(client, sup, analyzer, product):
    scan(client, sup, analyzer, ev("12/2026", batch="AB1234"))  # expires 2026-12-31, 25 days after the test date
    scan(client, sup, analyzer, ev("12/2028", batch="AB1235"))
    alerts = client.get("/api/stock/alerts", headers=sup).json()
    assert alerts["low_stock"] == [{"sku": "TEST-SKU", "name": "Test product", "available": 2, "level": 5}]
    assert alerts["near_expiry"] == [
        {"sku": "TEST-SKU", "name": "Test product", "batch": "AB1234", "expiry_date": "2026-12-31", "days_left": 25, "count": 1}
    ]
    assert client.get("/api/stock/alerts", params={"near_days": 10}, headers=sup).json()["near_expiry"] == []
    assert alerts["held"] == 0


def test_the_low_stock_level_is_set_per_product(client, sup, analyzer):
    add_product(client, sup, low_stock_level=2)
    scan(client, sup, analyzer, ev(batch="AB1234"))
    scan(client, sup, analyzer, ev(batch="AB1235"))
    assert client.get("/api/stock/alerts", headers=sup).json()["low_stock"] == []


# -------------------------------------------------------------- corrections


def test_corrections_are_checked_and_sold_packs_are_locked(client, sup, analyzer, product):
    item = scan(client, sup, analyzer, ev()).json()["stock_item"]
    url = f"/api/stock/{item['id']}"
    assert client.patch(url, json={}, headers=sup).status_code == 422
    assert client.patch(url, json={"expiry_date": "2026-01-01"}, headers=sup).status_code == 422  # before manufacture
    assert client.patch(url, json={"mrp": "abc"}, headers=sup).status_code == 422
    ok = client.patch(url, json={"batch": " cd 5678 ", "mrp": "49.5"}, headers=sup)
    assert ok.status_code == 200 and ok.json()["batch"] == "CD5678" and ok.json()["mrp"] == "49.5"
    same = client.patch(url, json={"batch": "CD5678", "mrp": "49.5"}, headers=sup)  # exactly what is already saved
    assert same.status_code == 422 and "Nothing was changed" in same.json()["detail"]
    assert client.patch("/api/stock/9999", json={"batch": "X1"}, headers=sup).status_code == 404
    client.post("/api/stock/sell", json={"sku": "TEST-SKU", "quantity": 1}, headers=sup)
    assert client.patch(url, json={"batch": "ZZ9999"}, headers=sup).status_code == 409


# ----------------------------------------------------------------- identify


def test_identify_reads_only_the_barcode(client, sup, product, monkeypatch):
    monkeypatch.setattr(api_module, "barcode_from_image", lambda bgr: BarcodeReading(decoded=True, value=GTIN))
    r = client.post("/api/stock/identify", files={"file": ("p.png", png_bytes(), "image/png")}, headers=sup)
    assert r.json() == {"decoded": True, "barcode": GTIN, "valid_gtin": True, "product": {"sku": "TEST-SKU", "name": "Test product"}}
    monkeypatch.setattr(api_module, "barcode_from_image", lambda bgr: BarcodeReading(decoded=False))
    r = client.post("/api/stock/identify", files={"file": ("p.png", png_bytes(), "image/png")}, headers=sup)
    assert r.json() == {"decoded": False}


# ------------------------------------------------------------------- access


def test_stock_needs_login_and_operators_can_scan_and_sell(client, sup, analyzer, product):
    for path in ("/api/stock", "/api/stock/summary", "/api/stock/alerts"):
        assert client.get(path).status_code == 401
    client.post("/api/users", json={"username": "operator1", "password": "operator-pass-1", "role": "operator"}, headers=sup)
    r = client.post("/api/auth/login", data={"username": "operator1", "password": "operator-pass-1"})
    op = {"Authorization": f"Bearer {r.json()['access_token']}"}
    assert scan(client, op, analyzer, ev()).status_code == 201
    assert client.post("/api/stock/sell", json={"sku": "TEST-SKU", "quantity": 1}, headers=op).status_code == 200
