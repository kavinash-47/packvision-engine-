"""Step 3 tests for Draw a Box to Read UI: security, controls, and JS/Python coordinate parity."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from packvision.api import WEB_PAGE
from packvision.vision import viewer_box_to_image_box


def test_draw_a_box_ui_controls_messages_and_security():
    page = Path(WEB_PAGE).read_text(encoding="utf-8")

    # Never turn text into markup or load external sites
    for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
        assert risky not in page, risky
    assert not re.search(r"""(src|href)\s*=\s*["']https?://""", page)

    # Large viewer with zoom, rotate, resize, and mouse/touch pointer drag
    for marker in (
        "Draw a box to read (mouse or touch)",
        "Zoom +",
        "Zoom -",
        "Rotate 90 L",
        "Rotate 90 R",
        "Rotate 180",
        "viewerBoxToImageBox",
        "imageBoxToViewerBox",
        'addEventListener("resize"',
        'removeEventListener("resize"',
        "touch-action: none",
        "pointerdown",
        "pointermove",
        "pointerup",
    ):
        assert marker in page, marker

    # Loading message, timeout/error handling, elapsed seconds, conflict choices, typed badge
    for marker in (
        "Reading box... please wait",
        "/api/scan-to-stock/read-box",
        "setBoxBusy(false)",
        "showError(boxMsgHost, e)",
        "elapsed_seconds",
        "Typed by hand (not confirmed - pack stays held)",
        "Chosen from conflicting values (not confirmed - pack stays held)",
        '"Use " + ch',
    ):
        assert marker in page, marker

    # Old screens intact
    for route in ("#/home", "#/inspect", "#/camera", "#/batch", "#/scantostock", "#/stockin", "#/inventory", "#/stockcheck", "#/reminders", "#/review", "#/history", "#/analytics", "#/products", "#/users"):
        assert route in page, route


def test_js_viewer_box_to_image_box_matches_python():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not available")
    page = Path(WEB_PAGE).read_text(encoding="utf-8")
    m = re.search(
        r"(function viewerBoxToImageBox[\s\S]*?\n\}\n\nfunction imageBoxToViewerBox[\s\S]*?\n\})",
        page,
    )
    assert m, "Coordinate helpers missing from index.html"
    js_funcs = m.group(1)

    cases = [
        {"vx1": 60, "vy1": 30, "vx2": 180, "vy2": 90, "vw": 800, "vh": 600, "ow": 1600, "oh": 1200, "rot": 0},
        {"vx1": 40, "vy1": 75, "vx2": 190, "vy2": 225, "vw": 600, "vh": 800, "ow": 1600, "oh": 1200, "rot": 90},
        {"vx1": 100, "vy1": 50, "vx2": 350, "vy2": 150, "vw": 1000, "vh": 750, "ow": 1600, "oh": 1200, "rot": 180},
        {"vx1": 50, "vy1": 120, "vx2": 200, "vy2": 360, "vw": 450, "vh": 600, "ow": 1600, "oh": 1200, "rot": 270},
    ]
    script = (
        js_funcs
        + "\nconst cases = "
        + json.dumps(cases)
        + ";\nconsole.log(JSON.stringify(cases.map(c => {"
        + " const img = viewerBoxToImageBox(c.vx1, c.vy1, c.vx2, c.vy2, c.vw, c.vh, c.ow, c.oh, c.rot);"
        + " const back = imageBoxToViewerBox(img[0], img[1], img[2], img[3], c.vw, c.vh, c.ow, c.oh, c.rot);"
        + " return { img, back };"
        + "})));\n"
    )
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
    out = json.loads(proc.stdout)
    for c, row in zip(cases, out):
        py_img = viewer_box_to_image_box(
            c["vx1"], c["vy1"], c["vx2"], c["vy2"], c["vw"], c["vh"], c["ow"], c["oh"], c["rot"]
        )
        assert row["img"] == pytest.approx(py_img, abs=1e-6)
        assert row["back"] == pytest.approx([c["vx1"], c["vy1"], c["vx2"], c["vy2"]], abs=1e-6)
