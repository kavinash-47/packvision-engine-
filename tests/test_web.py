"""The operator screens: served with strict headers, and the page never builds HTML from server text."""

import re
from pathlib import Path

from fastapi.testclient import TestClient

from packvision.api import WEB_PAGE, create_app

PAGE = Path(WEB_PAGE).read_text(encoding="utf-8")


def client(tmp_path):
    app = create_app(database_url=f"sqlite:///{tmp_path / 't.db'}", data_dir=tmp_path / "data", secret="s" * 40, admin_password="admin-pass-123")
    return TestClient(app)


def test_the_page_is_served_at_the_root_with_security_headers(tmp_path):
    r = client(tmp_path).get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "PackVision AI" in r.text
    csp = r.headers["content-security-policy"]
    assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cache-control"] == "no-store"


def test_the_page_is_not_listed_in_the_api_docs(tmp_path):
    assert "/" not in client(tmp_path).get("/openapi.json").json()["paths"]


def test_the_page_loads_nothing_from_other_sites():
    assert not re.search(r"""(src|href)\s*=\s*["']https?://""", PAGE)
    assert "@import" not in PAGE and "//cdn" not in PAGE


def test_the_page_never_turns_server_text_into_markup():
    for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
        assert risky not in PAGE, risky


def test_every_screen_the_nav_links_to_exists():
    for route in ("#/stockin", "#/inventory", "#/stockcheck", "#/inspect", "#/camera", "#/review", "#/history", "#/analytics", "#/products", "#/users", "#/inspection/"):
        assert route in PAGE, route


def test_api_endpoints_the_page_calls_exist(tmp_path):
    paths = set(client(tmp_path).get("/openapi.json").json()["paths"])
    called = set(re.findall(r'["`](/api/[a-z\-\.]+(?:/[a-z\-\.]+)*)', PAGE))
    assert called, "the page should call the API"
    for url in called:
        assert any(p == url or p.startswith(url + "/") for p in paths), url


def test_new_screens_and_status_icons_exist():
    for route in ("#/home", "#/reminders"):
        assert f'"{route}"' in PAGE, route
    # NFR3: status badges carry an icon and a word, never colour alone
    assert "OUTCOME_ICON[outcome] ? icon(OUTCOME_ICON[outcome])" in PAGE
    assert "OUTCOME_WORD[outcome] || outcome" in PAGE
    # icons are drawn with DOM calls, not markup strings
    assert "createElementNS" in PAGE
