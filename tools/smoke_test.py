"""Start the real server on a fresh temporary database and call every API route once.

    python tools/smoke_test.py                  # AI models off (fast, works anywhere)
    python tools/smoke_test.py --vision on      # with the AI models, as the app really runs (slow)

It never touches data/ or packvision.db: everything goes into a temporary folder that is deleted at the end.
Prints one line per call: OK or FAIL, the status code and the route. Exit code 1 if anything failed.
"""

from __future__ import annotations

import argparse
import io
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
ADMIN_PW = "smoke-admin-pass"
GTIN = "8901234567890"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def photo_bytes(seed: int = 0) -> bytes:
    import numpy as np
    from PIL import Image

    arr = np.random.default_rng(seed).integers(0, 255, (360, 480, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG")
    return buf.getvalue()


class Runner:
    def __init__(self, base: str):
        self.c = httpx.Client(base_url=base, timeout=600)
        self.failed: list[str] = []
        self.seen: set[str] = set()

    def call(self, method: str, path: str, expect=(200,), label: str | None = None, **kw) -> httpx.Response:
        r = self.c.request(method, path, **kw)
        ok = r.status_code in expect
        route = label or path
        self.seen.add(f"{method} {route}")
        line = f"{'OK  ' if ok else 'FAIL'} {r.status_code}  {method:6} {route}"
        if not ok:
            line += f"   -> {r.text[:200]}"
            self.failed.append(line)
        print(line, flush=True)
        return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision", choices=["on", "off"], default="off")
    ap.add_argument("--keep", action="store_true", help="keep the temporary folder for inspection")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="packvision-smoke-"))
    port = free_port()
    env = dict(os.environ)
    env.update(
        PACKVISION_DB=f"sqlite:///{(tmp / 'smoke.db').as_posix()}",
        PACKVISION_DATA=str(tmp / "data"),
        PACKVISION_ADMIN_PASSWORD=ADMIN_PW,
        PACKVISION_SECRET="smoke-secret-" + "x" * 40,
    )
    if args.vision == "off":
        env["PACKVISION_VISION"] = "off"
    else:
        env.pop("PACKVISION_VISION", None)
    log = open(tmp / "server.log", "w", encoding="utf-8")
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "packvision.api:app_factory", "--factory", "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(240):
            try:
                if httpx.get(base + "/api/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if server.poll() is not None:
                print("FAIL server stopped while starting; see", tmp / "server.log")
                return 1
            time.sleep(0.5)
        else:
            print("FAIL server did not start in 120 s")
            return 1
        print(f"Server up on {base} (vision {args.vision}). Temporary data: {tmp}\n")
        run(Runner(base))
        return 0 if not RESULT["failed"] else 1
    finally:
        server.terminate()
        try:
            server.wait(10)
        except subprocess.TimeoutExpired:
            server.kill()
        log.close()
        errors = tmp / "data" / "logs" / "errors.log"
        if errors.exists():
            print("\nServer errors were logged:\n" + errors.read_text(encoding="utf-8")[-3000:])
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)


RESULT: dict = {"failed": []}


def run(t: Runner) -> None:
    t.call("GET", "/api/health")
    t.call("GET", "/", label="/ (web page)")
    t.call("GET", "/api/me", expect=(401,), label="/api/me without login")
    tok = t.call("POST", "/api/auth/login", data={"username": "admin", "password": ADMIN_PW}).json()["access_token"]
    t.c.headers["Authorization"] = "Bearer " + tok
    t.call("GET", "/api/me")
    t.call("POST", "/api/users", expect=(201,), json={"username": "operator1", "password": "operator-pass-1", "role": "operator"})
    t.call("GET", "/api/users")

    spec = {
        "sku": "SMOKE-1", "name": "Smoke carton", "gtin": GTIN, "pack_type": "carton", "low_stock_level": 2, "reminder_days": 7,
        "forbidden_labels": ["box_damage"], "active_checks": ["damage", "text", "barcode", "anomaly", "label_geometry"],
        "text_fields": [{"name": "expiry_date", "kind": "expiry_date"}, {"name": "mrp", "kind": "price", "expected": "45.00"}],
    }
    t.call("PUT", "/api/products/SMOKE-1", json=spec, label="/api/products/{sku}")
    t.call("GET", "/api/products")
    t.call("GET", "/api/products/SMOKE-1", label="/api/products/{sku}")
    t.call("PATCH", "/api/products/SMOKE-1/reminder-days", json={"reminder_days": 10}, label="/api/products/{sku}/reminder-days")

    files = {"file": ("pack.jpg", photo_bytes(0), "image/jpeg")}
    insp = t.call("POST", "/api/inspections", expect=(201,), data={"sku": "SMOKE-1"}, files=files).json()
    iid = insp["id"]
    t.call("POST", "/api/inspections", expect=(400,), data={"sku": "SMOKE-1"}, files={"file": ("x.jpg", b"junk", "image/jpeg")},
           label="/api/inspections (bad file -> 400)")
    evidence = {"image_id": "e1", "quality": {"blur_score": 300, "brightness": 120}, "barcode": {"decoded": True, "value": GTIN},
                "damage_score": 0.01}
    t.call("POST", "/api/inspections/evidence", expect=(201,), json={"sku": "SMOKE-1", "evidence": evidence})
    t.call("GET", "/api/inspections")
    t.call("GET", "/api/inspections?outcome=REVIEW&date_from=2020-01-01", label="/api/inspections (filters)")
    t.call("GET", "/api/review-queue")
    t.call("GET", f"/api/inspections/{iid}", label="/api/inspections/{id}")
    t.call("GET", f"/api/inspections/{iid}/image", label="/api/inspections/{id}/image")
    t.call("GET", f"/api/inspections/{iid}/annotated", expect=(200, 404), label="/api/inspections/{id}/annotated")
    t.call("GET", f"/api/inspections/{iid}/crops/0", expect=(200, 404), label="/api/inspections/{id}/crops/{n}")
    t.call("GET", f"/api/inspections/{iid}/report.pdf", label="/api/inspections/{id}/report.pdf")
    outcome = insp["outcome"]
    fb = {"kind": "confirm", "new_outcome": "PASS" if outcome == "REVIEW" else None, "note": "smoke"}
    t.call("POST", f"/api/inspections/{iid}/feedback", expect=(201,), json=fb, label="/api/inspections/{id}/feedback")
    t.call("POST", f"/api/inspections/{iid}/feedback", expect=(201,), json={"kind": "ocr_correction", "note": "MRP 45.00"},
           label="/api/inspections/{id}/feedback (ocr)")
    t.call("GET", "/api/analytics")
    t.call("GET", "/api/reports/inspections.csv")
    t.call("GET", "/api/reports/summary.pdf")

    scan = t.call("POST", "/api/stock/scan", expect=(201, 409, 422, 404), data={"sku": "SMOKE-1"},
                  files={"file": ("pack.jpg", photo_bytes(1), "image/jpeg")}).json()
    t.call("POST", "/api/stock/identify", files={"file": ("pack.jpg", photo_bytes(2), "image/jpeg")})
    t.call("GET", "/api/stock")
    t.call("GET", "/api/stock/summary")
    t.call("GET", "/api/stock/alerts")
    t.call("POST", "/api/stock/sell", expect=(200, 409, 422), json={"sku": "SMOKE-1", "quantity": 1})
    item = (scan or {}).get("stock_item") if isinstance(scan, dict) else None
    if item:
        t.call("PATCH", f"/api/stock/{item['id']}", expect=(200, 422), json={"expiry_date": "2099-12-31"}, label="/api/stock/{id}")
    rem = t.call("GET", "/api/reminders").json()
    if rem.get("items"):
        rid = rem["items"][0]["id"]
        t.call("POST", f"/api/reminders/{rid}/snooze", json={"days": 1}, label="/api/reminders/{id}/snooze")
        t.call("POST", f"/api/reminders/{rid}/done", json={"action": "removed_from_shelf"}, label="/api/reminders/{id}/done")

    photos = [("files", (f"p{i}.jpg", photo_bytes(10 + i), "image/jpeg")) for i in range(3)]
    photos.append(("files", ("broken.jpg", b"not a photo", "image/jpeg")))
    bid = t.call("POST", "/api/batches", expect=(202,), data={"sku": "SMOKE-1"}, files=photos).json()["id"]
    job = {}
    for _ in range(1200):
        job = t.c.get(f"/api/batches/{bid}").json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(0.5)
    t.call("GET", "/api/batches")
    t.call("GET", f"/api/batches/{bid}", label="/api/batches/{id}")
    if job.get("status") == "done":
        t.call("GET", f"/api/batches/{bid}/pdf", label="/api/batches/{id}/pdf")
        t.call("GET", f"/api/batches/{bid}/csv", label="/api/batches/{id}/csv")
    else:
        t.failed.append(f"FAIL batch ended as {job.get('status')}: {job.get('error')}")
        print(t.failed[-1])

    # operator role
    otok = t.c.post("/api/auth/login", data={"username": "operator1", "password": "operator-pass-1"}).json()["access_token"]
    op = {"Authorization": "Bearer " + otok}
    t.call("GET", "/api/users", expect=(403,), headers=op, label="/api/users as operator -> 403")
    t.call("PUT", "/api/products/SMOKE-1", expect=(403,), json=spec, headers=op, label="/api/products/{sku} as operator -> 403")
    t.call("GET", "/api/inspections", headers=op, label="/api/inspections as operator")

    # every route in the app was called?
    paths = t.c.get("/openapi.json").json()["paths"]
    total = sum(len([m for m in v if m in ("get", "post", "put", "patch", "delete")]) for v in paths.values())
    print(f"\n{len(t.seen)} calls made; the API has {total} routes.")
    if t.failed:
        print(f"\n{len(t.failed)} FAILED:")
        for line in t.failed:
            print("  " + line)
    else:
        print("\nAll calls OK.")
    RESULT["failed"] = t.failed


if __name__ == "__main__":
    sys.exit(main())
