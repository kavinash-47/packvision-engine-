"""API tests: login and roles, products, inspections, review queue, feedback rules, analytics."""

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from helpers import full_ocr, make_evidence, make_spec
from packvision.api import create_app
from packvision.auth import hash_password, make_token, read_token, verify_password

SECRET = "test-secret-test-secret-test-secret"
ADMIN_PW = "admin-pass-123"
OTHER_GTIN = "4006381333931"  # a valid EAN-13 that is not the test product's


class FakeAnalyzer:
    """Stands in for the vision parts: returns whatever evidence the test sets."""

    def __init__(self):
        self.evidence = passing()

    def analyze(self, image_id, bgr):
        return self.evidence.model_copy(update={"image_id": image_id})


def passing(**over):
    ocr = full_ocr(expiry_date=("12/2099", "12/2099"))
    return make_evidence(ocr=ocr, **over)


def reviewing():  # barcode unreadable + odd-looking pack = two reasons, REVIEW
    return passing(barcode={"decoded": False}, anomaly_score=0.9)


def review_one_reason():
    return passing(barcode={"decoded": False})


def failing():
    return passing(barcode={"decoded": True, "value": OTHER_GTIN})


def recapture():
    return passing(quality={"blur_score": 10, "brightness": 130, "framing_ok": True})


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
    )
    with TestClient(app) as c:
        yield c


def login(client, username="admin", password=ADMIN_PW):
    r = client.post("/api/auth/login", data={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture()
def sup(client):
    return login(client)


@pytest.fixture()
def op(client, sup):
    r = client.post("/api/users", json={"username": "operator1", "password": "operator-pass-1", "role": "operator"}, headers=sup)
    assert r.status_code == 201
    return login(client, "operator1", "operator-pass-1")


@pytest.fixture()
def product(client, sup):
    spec = make_spec().model_dump(mode="json")
    r = client.put("/api/products/TEST-SKU", json=spec, headers=sup)
    assert r.status_code == 200, r.text
    return spec


def submit(client, headers, evidence, sku="TEST-SKU"):
    r = client.post("/api/inspections/evidence", json={"sku": sku, "evidence": evidence.model_dump(mode="json")}, headers=headers)
    assert r.status_code == 201, r.text
    return r.json()


# ------------------------------------------------------------------ auth ---


def test_health_is_open_and_everything_else_needs_login(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    for path in ("/api/products", "/api/inspections", "/api/review-queue", "/api/analytics", "/api/me"):
        assert client.get(path).status_code == 401


def test_wrong_password_and_unknown_user_are_rejected(client):
    assert client.post("/api/auth/login", data={"username": "admin", "password": "nope"}).status_code == 401
    assert client.post("/api/auth/login", data={"username": "ghost", "password": "whatever1"}).status_code == 401


def test_login_returns_role(client):
    r = client.post("/api/auth/login", data={"username": "admin", "password": ADMIN_PW})
    assert r.json()["role"] == "supervisor"


def test_tampered_and_expired_tokens_are_rejected(client):
    good = make_token(SECRET, "admin", "supervisor")
    assert client.get("/api/me", headers={"Authorization": f"Bearer {good}"}).status_code == 200
    assert client.get("/api/me", headers={"Authorization": f"Bearer {good}x"}).status_code == 401
    expired = make_token(SECRET, "admin", "supervisor", minutes=-5)
    assert client.get("/api/me", headers={"Authorization": f"Bearer {expired}"}).status_code == 401
    forged = make_token("some-other-secret-some-other-secret", "admin", "supervisor")
    assert client.get("/api/me", headers={"Authorization": f"Bearer {forged}"}).status_code == 401


def test_password_hashing_round_trip():
    stored = hash_password("correct horse")
    assert verify_password("correct horse", stored)
    assert not verify_password("wrong", stored)
    assert not verify_password("anything", "garbage")
    assert read_token(SECRET, "not-a-token") is None


def test_only_supervisor_creates_users_and_rules_are_enforced(client, sup, op):
    body = {"username": "second", "password": "second-pass-1", "role": "operator"}
    assert client.post("/api/users", json=body, headers=op).status_code == 403
    assert client.post("/api/users", json=body, headers=sup).status_code == 201
    assert client.post("/api/users", json=body, headers=sup).status_code == 409
    assert client.post("/api/users", json={**body, "username": "x2", "password": "short"}, headers=sup).status_code == 422
    assert client.post("/api/users", json={**body, "username": "x3", "role": "boss"}, headers=sup).status_code == 422
    assert client.get("/api/users", headers=op).status_code == 403


# -------------------------------------------------------------- products ---


def test_product_edit_is_supervisor_only(client, sup, op, product):
    spec = {**product, "name": "Renamed"}
    assert client.put("/api/products/TEST-SKU", json=spec, headers=op).status_code == 403
    assert client.put("/api/products/TEST-SKU", json=spec, headers=sup).status_code == 200
    assert client.get("/api/products/TEST-SKU", headers=op).json()["name"] == "Renamed"
    assert [p["sku"] for p in client.get("/api/products", headers=op).json()] == ["TEST-SKU"]


def test_product_validation(client, sup, product):
    assert client.put("/api/products/OTHER", json=product, headers=sup).status_code == 422  # sku mismatch
    bad_gtin = {**product, "gtin": "8901234567891"}  # wrong check digit
    assert client.put("/api/products/TEST-SKU", json=bad_gtin, headers=sup).status_code == 422
    bad_check = {**product, "active_checks": ["damage", "telepathy"]}
    assert client.put("/api/products/TEST-SKU", json=bad_check, headers=sup).status_code == 422
    assert client.get("/api/products/NOPE", headers=sup).status_code == 404


# ----------------------------------------------------------- inspections ---


def test_evidence_inspection_pass(client, op, product):
    out = submit(client, op, passing())
    assert out["outcome"] == "PASS" and out["review_status"] == "not_needed"
    assert out["created_by"] == "operator1"
    assert out["decision"]["thresholds_version"]


def test_unknown_product_is_404_and_bad_evidence_is_422(client, op, product):
    r = client.post("/api/inspections/evidence", json={"sku": "NOPE", "evidence": passing().model_dump(mode="json")}, headers=op)
    assert r.status_code == 404
    r = client.post("/api/inspections/evidence", json={"sku": "TEST-SKU", "evidence": {"image_id": "x"}}, headers=op)
    assert r.status_code == 422


def test_image_upload_stores_original_and_decides(client, op, product, analyzer):
    data = png_bytes()
    r = client.post("/api/inspections", data={"sku": "TEST-SKU"}, files={"file": ("photo.png", data, "image/png")}, headers=op)
    assert r.status_code == 201, r.text
    out = r.json()
    assert out["outcome"] == "PASS" and out["image_url"]
    img = client.get(out["image_url"], headers=op)
    assert img.status_code == 200 and img.content == data


def test_upload_rejects_non_images_and_empty_files(client, op, product):
    for payload in (b"this is not an image", b""):
        r = client.post("/api/inspections", data={"sku": "TEST-SKU"}, files={"file": ("x.png", payload, "image/png")}, headers=op)
        assert r.status_code == 400
    r = client.post("/api/inspections", data={"sku": "NOPE"}, files={"file": ("x.png", png_bytes(), "image/png")}, headers=op)
    assert r.status_code == 404


def test_missing_image_file_gives_404(client, op, product, tmp_path):
    out = client.post("/api/inspections", data={"sku": "TEST-SKU"}, files={"file": ("p.png", png_bytes(), "image/png")}, headers=op).json()
    for f in (tmp_path / "data" / "evidence").iterdir():
        f.unlink()
    assert client.get(out["image_url"], headers=op).status_code == 404


def test_history_filters_and_paging(client, op, product):
    for ev in (passing(), passing(), reviewing(), failing(), recapture()):
        submit(client, op, ev)
    everything = client.get("/api/inspections", headers=op).json()
    assert everything["total"] == 5
    assert everything["items"][0]["outcome"] == "RECAPTURE"  # newest first
    assert client.get("/api/inspections?outcome=PASS", headers=op).json()["total"] == 2
    assert client.get("/api/inspections?outcome=FAIL&sku=TEST-SKU", headers=op).json()["total"] == 1
    assert client.get("/api/inspections?review_status=open", headers=op).json()["total"] == 2
    page = client.get("/api/inspections?limit=2&offset=4", headers=op).json()
    assert page["total"] == 5 and len(page["items"]) == 1
    assert client.get("/api/inspections?outcome=MAYBE", headers=op).status_code == 422
    assert client.get("/api/inspections?date_from=2999-01-01", headers=op).json()["total"] == 0
    assert client.get("/api/inspections?date_to=2000-01-01", headers=op).json()["total"] == 0
    assert client.get("/api/inspections?date_from=2000-01-01&date_to=2999-01-01", headers=op).json()["total"] == 5


def test_review_queue_ranks_most_doubtful_first(client, op, product):
    one = submit(client, op, review_one_reason())
    two = submit(client, op, reviewing())
    submit(client, op, passing())
    queue = client.get("/api/review-queue", headers=op).json()
    assert [q["id"] for q in queue] == [two["id"], one["id"]]
    assert len(queue[0]["reasons"]) == 2


def test_inspection_detail_and_unknown_id(client, op, product):
    out = submit(client, op, failing())
    detail = client.get(f"/api/inspections/{out['id']}", headers=op).json()
    assert detail["outcome"] == "FAIL" and detail["feedback"] == []
    assert any(r["code"] == "BARCODE_MISMATCH" for r in detail["decision"]["reasons"])
    assert client.get("/api/inspections/9999", headers=op).status_code == 404


# -------------------------------------------------------------- feedback ---


def feedback(client, headers, insp_id, **body):
    return client.post(f"/api/inspections/{insp_id}/feedback", json=body, headers=headers)


def test_operator_resolves_review_item(client, op, product):
    item = submit(client, op, reviewing())
    assert feedback(client, op, item["id"], kind="confirm").status_code == 422  # needs a decision
    r = feedback(client, op, item["id"], kind="confirm", new_outcome="PASS", note="Barcode was just dirty")
    assert r.status_code == 201
    out = r.json()
    assert out["final_outcome"] == "PASS" and out["review_status"] == "resolved"
    assert out["outcome"] == "REVIEW"  # the engine's own answer is never overwritten
    assert out["feedback"][0]["user"] == "operator1"
    assert client.get("/api/review-queue", headers=op).json() == []


def test_confirm_on_fail_cannot_change_outcome(client, op, product):
    item = submit(client, op, failing())
    assert feedback(client, op, item["id"], kind="confirm", new_outcome="PASS").status_code == 422
    r = feedback(client, op, item["id"], kind="confirm")
    assert r.status_code == 201 and r.json()["final_outcome"] == "FAIL"


def test_override_is_supervisor_only_and_needs_reason(client, sup, op, product):
    item = submit(client, op, passing())
    assert feedback(client, op, item["id"], kind="override", new_outcome="FAIL", note="seen damage").status_code == 403
    assert feedback(client, sup, item["id"], kind="override", new_outcome="FAIL").status_code == 422  # no reason
    assert feedback(client, sup, item["id"], kind="override", new_outcome="PASS", note="same").status_code == 422
    r = feedback(client, sup, item["id"], kind="override", new_outcome="FAIL", note="dent seen on corner")
    assert r.status_code == 201
    out = r.json()
    assert out["final_outcome"] == "FAIL" and out["outcome"] == "PASS"
    assert out["feedback"][-1]["user"] == "admin" and out["feedback"][-1]["note"] == "dent seen on corner"


def test_false_positive_and_negative_rules(client, op, product):
    passed = submit(client, op, passing())
    failed = submit(client, op, failing())
    assert feedback(client, op, passed["id"], kind="false_positive").status_code == 422
    assert feedback(client, op, failed["id"], kind="false_negative").status_code == 422
    assert feedback(client, op, passed["id"], kind="false_negative", note="crease missed").status_code == 201
    assert feedback(client, op, failed["id"], kind="false_positive", note="barcode is fine").status_code == 201


def test_ocr_correction_needs_text(client, op, product):
    item = submit(client, op, reviewing())
    assert feedback(client, op, item["id"], kind="ocr_correction").status_code == 422
    assert feedback(client, op, item["id"], kind="ocr_correction", note="batch is AB1234").status_code == 201


def test_recapture_is_closed_without_an_outcome(client, op, product):
    item = submit(client, op, recapture())
    assert item["review_status"] == "open"
    assert feedback(client, op, item["id"], kind="confirm", new_outcome="PASS").status_code == 422
    r = feedback(client, op, item["id"], kind="confirm", note="retaken")
    assert r.status_code == 201
    assert r.json()["review_status"] == "resolved" and r.json()["final_outcome"] is None


def test_feedback_validation(client, op, product):
    item = submit(client, op, passing())
    assert feedback(client, op, item["id"], kind="celebrate").status_code == 422
    assert feedback(client, op, 9999, kind="confirm").status_code == 404


# ------------------------------------------------------------- analytics ---


def test_analytics_counts(client, op, product):
    for ev in (passing(), passing(), reviewing(), failing(), recapture()):
        submit(client, op, ev)
    item = submit(client, op, passing())
    feedback(client, op, item["id"], kind="false_negative", note="missed crease")
    a = client.get("/api/analytics", headers=op).json()
    assert a["total"] == 6
    assert a["outcomes"] == {"PASS": 3, "FAIL": 1, "REVIEW": 1, "RECAPTURE": 1}
    assert a["rates"]["PASS"] == pytest.approx(0.5)
    assert a["open_reviews"] == 2
    assert a["defect_distribution"]["BARCODE_MISMATCH"] == 1
    assert a["per_check"]["barcode"]["failed"] == 1
    assert a["per_check"]["quality"]["evaluated"] == 6
    assert a["feedback"] == {"false_negative": 1}
    assert client.get("/api/analytics?days=0", headers=op).status_code == 422


def test_analytics_on_an_empty_system(client, op):
    a = client.get("/api/analytics", headers=op).json()
    assert a["total"] == 0 and a["rates"]["PASS"] == 0.0 and a["per_check"] == {}
