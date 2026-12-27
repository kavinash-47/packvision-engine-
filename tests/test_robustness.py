"""No crashes: bad uploads, wrong logins, unexpected errors, two jobs at once, and an old database.

Every case must end in a clear message (4xx) or a RECAPTURE / REVIEW decision, never an unhandled 500
or a stopped server."""

from __future__ import annotations

import io
import sqlite3
import threading

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from helpers import make_spec
from packvision.api import create_app
from packvision.auth import make_token

SECRET = "robust-secret-robust-secret-robust-secret"
ADMIN_PW = "admin-pass-123"


class RealishAnalyzer:
    """Runs the real photo-quality and barcode readers (no AI models needed)."""

    def __init__(self):
        from packvision.service import DefaultAnalyzer

        self.inner = DefaultAnalyzer()

    def analyze(self, image_id, bgr):
        return self.inner.analyze(image_id, bgr)


class BrokenAnalyzer:
    def analyze(self, image_id, bgr):
        raise RuntimeError("model exploded")


def _app(tmp_path, analyzer=None, db_name="t.db"):
    return create_app(
        database_url=f"sqlite:///{tmp_path / db_name}",
        data_dir=tmp_path / "data",
        analyzer=analyzer or RealishAnalyzer(),
        secret=SECRET,
        admin_password=ADMIN_PW,
    )


def _login(c, user="admin", pw=ADMIN_PW):
    r = c.post("/api/auth/login", data={"username": user, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["access_token"]}


@pytest.fixture()
def client(tmp_path):
    c = TestClient(_app(tmp_path), raise_server_exceptions=False)
    h = _login(c)
    assert c.put("/api/products/TEST-SKU", json=make_spec().model_dump(mode="json"), headers=h).status_code == 200
    c.headers.update(h)
    return c


def _png(img: Image.Image) -> bytes:
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()


def _jpg(img: Image.Image, **kw) -> bytes:
    b = io.BytesIO()
    img.save(b, "JPEG", **kw)
    return b.getvalue()


def _photo(w=400, h=300) -> Image.Image:
    arr = np.random.default_rng(1).integers(0, 255, (h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def _exif_rotated() -> bytes:
    img = _photo(400, 200)
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees when shown
    return _jpg(img, exif=exif.tobytes())


BAD_UPLOADS = {
    "empty file": (b"", 400),
    "text renamed to jpg": (b"this is not a photo at all", 400),
    "truncated jpeg": (_jpg(_photo())[:1500], 400),
    "heic photo": (b"\x00\x00\x00\x18ftypheic" + b"\x00" * 200, 400),
    "too small (20x20)": (_png(Image.new("RGB", (20, 20))), 400),
    "too wide (9000 px)": (_png(Image.new("1", (9000, 50))), 413),
    "pixel bomb (30000x30000)": (_png(Image.new("1", (30000, 30000))), 413),
}

GOOD_ODD_UPLOADS = {
    "png with transparency": _png(Image.new("RGBA", (300, 200), (10, 20, 30, 0))),
    "cmyk jpeg": _jpg(Image.new("CMYK", (300, 200), (0, 50, 100, 0))),
    "greyscale png": _png(Image.new("L", (300, 200), 128)),
    "16-bit png": _png(Image.fromarray(np.full((120, 160), 30000, dtype=np.uint16))),
    "large 8000x6000 jpeg": _jpg(Image.new("RGB", (8000, 6000), (120, 130, 140)), quality=50),
    "exif rotated jpeg": _exif_rotated(),
}


@pytest.mark.parametrize("name", list(BAD_UPLOADS))
def test_bad_upload_gets_a_clear_message_not_a_crash(client, name):
    data, expected = BAD_UPLOADS[name]
    for route, form in (("/api/inspections", {"sku": "TEST-SKU"}), ("/api/stock/scan", {"sku": "TEST-SKU"}), ("/api/stock/identify", {})):
        r = client.post(route, data=form, files={"file": ("x.jpg", data, "image/jpeg")})
        assert r.status_code == expected, (route, r.status_code, r.text)
        assert isinstance(r.json()["detail"], str) and r.json()["detail"]


@pytest.mark.parametrize("name", list(GOOD_ODD_UPLOADS))
def test_unusual_but_valid_photo_is_inspected(client, name):
    r = client.post("/api/inspections", data={"sku": "TEST-SKU"}, files={"file": ("p.jpg", GOOD_ODD_UPLOADS[name], "image/jpeg")})
    assert r.status_code == 201, r.text
    assert r.json()["outcome"] in ("PASS", "FAIL", "REVIEW", "RECAPTURE")


def test_exif_rotation_is_applied(tmp_path):
    from packvision.service import decode_image

    assert decode_image(_exif_rotated()).shape[:2] == (400, 200)  # was 200 x 400 before turning


def test_file_name_with_spaces_and_indian_letters(client):
    name = "ಪ್ಯಾಕ್ ಫೋಟೋ पैक 1.jpg"
    r = client.post("/api/inspections", data={"sku": "TEST-SKU"}, files={"file": (name, _jpg(_photo()), "image/jpeg")})
    assert r.status_code == 201
    r = client.post("/api/batches", data={"sku": "TEST-SKU"}, files=[("files", (name, _jpg(_photo()), "image/jpeg"))])
    assert r.status_code == 202


def test_unknown_product_and_wrong_spec_give_clear_messages(client):
    r = client.post("/api/inspections", data={"sku": "NOPE"}, files={"file": ("p.jpg", _jpg(_photo()), "image/jpeg")})
    assert r.status_code == 404
    r = client.put("/api/products/BAD", json={"sku": "BAD"})  # name missing
    assert r.status_code == 422
    r = client.put("/api/products/BAD", json={"sku": "BAD", "name": "x", "active_checks": ["magic"]})
    assert r.status_code == 422
    r = client.put("/api/products/BAD", json={"sku": "BAD", "name": "x", "gtin": "123"})
    assert r.status_code == 422


def test_logins_and_roles(tmp_path, client):
    c = TestClient(_app(tmp_path, db_name="t.db"), raise_server_exceptions=False)
    assert c.get("/api/inspections").status_code == 401
    assert c.get("/api/inspections", headers={"Authorization": "Bearer not-a-token"}).status_code == 401
    expired = make_token(SECRET, "admin", "supervisor", minutes=-1)
    assert c.get("/api/inspections", headers={"Authorization": "Bearer " + expired}).status_code == 401
    forged = make_token("some-other-secret-some-other-secret-xx", "admin", "supervisor")
    assert c.get("/api/inspections", headers={"Authorization": "Bearer " + forged}).status_code == 401
    client.post("/api/users", json={"username": "op1", "password": "operator-pass", "role": "operator"})
    op = _login(c, "op1", "operator-pass")
    assert c.put("/api/products/X", json=make_spec(sku="X").model_dump(mode="json"), headers=op).status_code == 403
    assert c.get("/api/users", headers=op).status_code == 403
    assert c.post("/api/users", json={"username": "op2", "password": "operator-pass", "role": "operator"}, headers=op).status_code == 403


def test_unexpected_error_returns_json_with_an_id_and_is_logged(tmp_path):
    c = TestClient(_app(tmp_path, analyzer=BrokenAnalyzer()), raise_server_exceptions=False)
    h = _login(c)
    c.put("/api/products/TEST-SKU", json=make_spec().model_dump(mode="json"), headers=h)
    r = c.post("/api/inspections", data={"sku": "TEST-SKU"}, files={"file": ("p.jpg", _jpg(_photo()), "image/jpeg")}, headers=h)
    assert r.status_code == 500
    body = r.json()
    assert body["error_id"] and body["error_id"] in body["detail"]
    assert "Traceback" not in r.text and "exploded" not in r.text  # no internals shown to the user
    log = (tmp_path / "data" / "logs" / "errors.log").read_text(encoding="utf-8")
    assert body["error_id"] in log and "model exploded" in log
    assert c.get("/api/health").json() == {"status": "ok"}  # server still answers


def test_corrupt_and_empty_video_end_as_failed_batch_not_a_crash(client):
    import time

    for name, data in (("broken.mp4", b"\x00\x00\x00\x20ftypisom" + b"junk" * 500), ("empty.mp4", b"")):
        r = client.post("/api/batches", data={"sku": "TEST-SKU"}, files=[("files", (name, data, "video/mp4"))])
        assert r.status_code in (202, 422), r.text
        if r.status_code != 202:
            continue
        bid = r.json()["id"]
        for _ in range(100):
            job = client.get(f"/api/batches/{bid}").json()
            if job["status"] in ("done", "failed"):
                break
            time.sleep(0.05)
        assert job["status"] in ("done", "failed")
        assert job["status"] == "failed" or job["total"] == 0
    assert client.get("/api/health").status_code == 200


def test_bad_photo_inside_a_batch_becomes_review_and_the_rest_continue(client):
    import time

    files = [("files", ("good.jpg", _jpg(_photo()), "image/jpeg")), ("files", ("bad.jpg", b"not an image", "image/jpeg"))]
    bid = client.post("/api/batches", data={"sku": "TEST-SKU"}, files=files).json()["id"]
    for _ in range(200):
        job = client.get(f"/api/batches/{bid}").json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert job["status"] == "done" and job["processed"] == 2
    assert job["counts"]["REVIEW"] >= 1


def test_batch_inspect_and_stock_in_at_the_same_time(client):
    """A batch of 10 runs while two people inspect and stock in: nothing fails or locks."""
    import time

    photos = [("files", (f"p{i}.jpg", _jpg(_photo(300 + i, 240)), "image/jpeg")) for i in range(10)]
    bid = client.post("/api/batches", data={"sku": "TEST-SKU"}, files=photos).json()["id"]
    errors: list[str] = []

    def worker(route):
        for _ in range(3):
            r = client.post(route, data={"sku": "TEST-SKU"}, files={"file": ("x.jpg", _jpg(_photo()), "image/jpeg")})
            if r.status_code not in (200, 201):
                errors.append(f"{route} {r.status_code} {r.text}")

    threads = [threading.Thread(target=worker, args=(r,)) for r in ("/api/inspections", "/api/stock/scan")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    for _ in range(400):
        job = client.get(f"/api/batches/{bid}").json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert not errors, errors
    assert job["status"] == "done" and job["processed"] == 10
    assert client.get("/api/inspections?limit=500").json()["total"] >= 13


def test_server_restart_keeps_inspections_and_opens_normally(tmp_path):
    c1 = TestClient(_app(tmp_path), raise_server_exceptions=False)
    h = _login(c1)
    c1.put("/api/products/TEST-SKU", json=make_spec().model_dump(mode="json"), headers=h)
    c1.post("/api/batches", data={"sku": "TEST-SKU"}, files=[("files", ("a.jpg", _jpg(_photo()), "image/jpeg"))], headers=h)
    # "restart": a new app on the same database and data folder, while the first batch may still be running
    c2 = TestClient(_app(tmp_path), raise_server_exceptions=False)
    h2 = _login(c2)
    assert c2.get("/api/batches", headers=h2).json() == []  # batch jobs live in memory only (documented limit)
    for path in ("/api/inspections", "/api/review-queue", "/api/stock", "/api/reminders", "/api/analytics", "/"):
        assert c2.get(path, headers=h2).status_code == 200, path


def test_an_old_database_from_before_the_reminders_opens(tmp_path):
    """Build the products/inspections tables as they were before reminders and stock existed."""
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE users (id INTEGER PRIMARY KEY, username VARCHAR(64) UNIQUE, password_hash VARCHAR(256),
                            role VARCHAR(16), created_at DATETIME);
        CREATE TABLE products (sku VARCHAR(64) PRIMARY KEY, name VARCHAR(200), gtin VARCHAR(14),
                               spec_json TEXT, updated_at DATETIME);
        CREATE TABLE inspections (id INTEGER PRIMARY KEY, sku VARCHAR(64), outcome VARCHAR(16), summary TEXT,
            decision_json TEXT, evidence_json TEXT, thresholds_version VARCHAR(128), image_path VARCHAR(500),
            created_by VARCHAR(64), created_at DATETIME, review_status VARCHAR(16), final_outcome VARCHAR(16));
        CREATE TABLE feedback (id INTEGER PRIMARY KEY, inspection_id INTEGER, kind VARCHAR(24),
            new_outcome VARCHAR(16), note TEXT, user VARCHAR(64), created_at DATETIME);
        """
    )
    from datetime import date

    from helpers import make_evidence
    from packvision.engine import decide

    spec = make_spec()
    dec = decide(spec, make_evidence(), today=date(2026, 10, 7))
    raw = dec.model_dump(mode="json")
    raw.pop("quality_score")  # stored before the score existed
    import json

    con.execute(
        "INSERT INTO products VALUES (?,?,?,?,?)", (spec.sku, spec.name, spec.gtin, spec.model_dump_json(), "2026-10-01 00:00:00")
    )
    con.execute(
        "INSERT INTO inspections VALUES (1,?,?,?,?,?,?,NULL,'admin','2026-10-07 10:00:00','not_needed',NULL)",
        (spec.sku, dec.outcome.value, dec.summary, json.dumps(raw), make_evidence().model_dump_json(), dec.thresholds_version),
    )
    con.commit()
    con.close()

    c = TestClient(_app(tmp_path, db_name="old.db"), raise_server_exceptions=False)
    h = _login(c)  # admin is created because the old users table is empty
    assert (tmp_path / "old.db.bak").exists()  # a backup is taken before the upgrade
    assert c.get("/api/inspections/1", headers=h).status_code == 200
    assert c.get("/api/inspections/1/report.pdf", headers=h).status_code == 200
    for path in ("/api/products", "/api/stock", "/api/reminders", "/api/analytics", "/api/review-queue", "/api/reports/summary.pdf"):
        assert c.get(path, headers=h).status_code == 200, path


def test_a_bad_threshold_override_is_refused_when_saving(client):
    spec = make_spec().model_dump(mode="json")
    for bad in ({"no_such_threshold": 1.0}, {"classifier_fail_min": 5.0}):
        r = client.put("/api/products/TEST-SKU", json={**spec, "thresholds_override": bad})
        assert r.status_code == 422, r.text
    ok = client.put("/api/products/TEST-SKU", json={**spec, "thresholds_override": {"min_blur": 80}, "label_geometry": {"expected_center": [0.5, 0.4], "tolerance": 0.15, "max_skew_deg": 6}})
    assert ok.status_code == 200
    r = client.post("/api/inspections", data={"sku": "TEST-SKU"}, files={"file": ("p.jpg", _jpg(_photo()), "image/jpeg")})
    assert r.status_code == 201 and r.json()["thresholds_version"].endswith("+TEST-SKU")
