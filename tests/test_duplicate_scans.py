"""Duplicate scans: warn when the same barcode + batch is scanned again within a short time."""

from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from helpers import GTIN, full_ocr, make_evidence, make_spec
from test_inventory import ADMIN_PW, SECRET, png_bytes

from packvision.api import WEB_PAGE, create_app


class _FakeAnalyzer:
    def __init__(self):
        self.evidence = make_evidence(ocr=full_ocr())

    def analyze(self, image_id, bgr):
        return self.evidence.model_copy(update={"image_id": image_id})


def _setup(tmp_path, window_seconds=300):
    clock = [datetime(2026, 12, 10, 10, 0, 0, tzinfo=timezone.utc)]
    analyzer = _FakeAnalyzer()
    app = create_app(
        database_url=f"sqlite:///{tmp_path / 'dup.db'}",
        data_dir=tmp_path / "data",
        analyzer=analyzer,
        secret=SECRET,
        admin_password=ADMIN_PW,
        now=lambda: clock[0],
        duplicate_window_seconds=window_seconds,
    )
    return app, analyzer, clock


def _login(client):
    tok = client.post("/api/auth/login", data={"username": "admin", "password": ADMIN_PW}).json()["access_token"]
    return {"Authorization": f"Bearer {tok}"}


def _scan(client, headers, *, confirm_duplicate=False, sku=None):
    data = {}
    if sku:
        data["sku"] = sku
    if confirm_duplicate:
        data["confirm_duplicate"] = "true"
    return client.post(
        "/api/stock/scan",
        files={"file": ("pack.png", png_bytes(), "image/png")},
        data=data,
        headers=headers,
    )


def test_same_barcode_and_batch_within_window_warns_and_can_be_confirmed(tmp_path):
    app, analyzer, clock = _setup(tmp_path)
    with TestClient(app) as client:
        h = _login(client)
        assert client.put("/api/products/TEST-SKU", json=make_spec().model_dump(mode="json"), headers=h).status_code == 200

        first = _scan(client, h)
        assert first.status_code == 201, first.text
        first_item = first.json()["stock_item"]

        clock[0] += timedelta(seconds=45)
        warn = _scan(client, h)
        assert warn.status_code == 409
        body = warn.json()
        assert body["code"] == "duplicate_scan"
        assert body["seconds_ago"] == 45
        assert body["previous"]["id"] == first_item["id"]
        # Cancelling leaves only the first stock row
        assert client.get("/api/stock", headers=h).json()["total"] == 1

        # Confirming adds the second pack rather than silently blocking
        confirmed = _scan(client, h, confirm_duplicate=True)
        assert confirmed.status_code == 201, confirmed.text
        assert client.get("/api/stock", headers=h).json()["total"] == 2


def test_different_batch_or_expired_window_does_not_warn(tmp_path):
    app, analyzer, clock = _setup(tmp_path, window_seconds=300)
    with TestClient(app) as client:
        h = _login(client)
        assert client.put("/api/products/TEST-SKU", json=make_spec().model_dump(mode="json"), headers=h).status_code == 200

        assert _scan(client, h).status_code == 201

        # Different batch within the window -> no warning
        analyzer.evidence = make_evidence(ocr=full_ocr(batch=("CD5678", "CD5678")))
        assert _scan(client, h).status_code == 201

        # Same batch after window expires -> no warning
        clock[0] += timedelta(seconds=301)
        assert _scan(client, h).status_code == 201


def test_missing_batch_does_not_trigger_false_duplicate_warning(tmp_path):
    app, analyzer, _ = _setup(tmp_path)
    with TestClient(app) as client:
        h = _login(client)
        spec = make_spec(text_fields=[])
        assert client.put("/api/products/TEST-SKU", json=spec.model_dump(mode="json"), headers=h).status_code == 200

        analyzer.evidence = make_evidence(ocr=full_ocr(skip=("batch",)), barcode={"decoded": True, "value": GTIN})
        assert _scan(client, h).status_code == 201
        assert _scan(client, h).status_code == 201


def test_stock_in_ui_shows_confirm_and_cancel_on_duplicate_scan():
    html = WEB_PAGE.read_text(encoding="utf-8")
    assert "duplicate_scan" in html
    assert "confirm_duplicate" in html
    assert "Confirm - add anyway" in html
    assert "Cancel" in html
