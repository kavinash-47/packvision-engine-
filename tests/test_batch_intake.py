"""Tests for FR1 folder/video batch intake, DB/evidence persistence, background API, and no-stock rule."""

from __future__ import annotations

import csv
import time
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import select

from helpers import full_ocr, make_evidence, make_spec
from packvision.api import create_app
from packvision.batch import (
    extract_video_frames,
    inspect_batch_items,
    main as batch_main,
    resolve_spec,
    write_batch_bundle,
)
from packvision.db import Inspection, Product, StockItem, make_session_factory
from packvision.models import Outcome

SECRET = "batch-test-secret-batch-test-secret"
ADMIN_PW = "admin-pass-123"


def _sharp_frame(seed: int, label_offset: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(30, 225, (240, 320, 3), dtype=np.uint8)
    cv2.rectangle(img, (20 + label_offset, 20), (140 + label_offset, 120), (255, 255, 255), 3)
    cv2.putText(img, f"P{seed}", (30 + label_offset, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
    return img


def _encode_jpg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _make_video(path: Path, frames: list[np.ndarray], fps: float = 4.0) -> Path:
    h, w = frames[0].shape[:2]
    for fourcc_str in ("MJPG", "XVID"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc_str), fps, (w, h))
        if writer.isOpened():
            for f in frames:
                writer.write(f)
            writer.release()
            if path.is_file() and path.stat().st_size > 0:
                return path
    raise RuntimeError("Could not open OpenCV VideoWriter for synthetic test video")


class _StubAnalyzer:
    def analyze(self, image_id: str, bgr: np.ndarray):
        return make_evidence(
            image_id=image_id,
            ocr=full_ocr(expiry_date=("12/2099", "12/2099")),
            damage_score=0.75 if "bad_pack" in image_id else 0.01,
        )


def test_resolve_spec_accepts_db_sku_and_barcode(tmp_path):
    db_url = f"sqlite:///{tmp_path / 't.db'}"
    sessions = make_session_factory(db_url)
    spec = make_spec(sku="SKU-MED-1", gtin="8901234567890")
    with sessions() as s:
        s.add(Product(sku=spec.sku, name=spec.name, gtin=spec.gtin, spec_json=spec.model_dump_json()))
        s.commit()

        assert resolve_spec("SKU-MED-1", s).sku == "SKU-MED-1"
        assert resolve_spec("8901234567890", s).sku == "SKU-MED-1"
        assert resolve_spec("carton", s).sku == "DEMO-CARTON"


def test_folder_cli_saves_inspections_evidence_pdf_csv_and_handles_corrupt_file(tmp_path):
    folder = tmp_path / "inbox"
    folder.mkdir()
    (folder / "01_good.jpg").write_bytes(_encode_jpg(_sharp_frame(1)))
    (folder / "02_bad_pack.jpg").write_bytes(_encode_jpg(_sharp_frame(2)))
    (folder / "03_corrupt.jpg").write_bytes(b"this-is-not-a-valid-jpeg")

    out_dir = tmp_path / "batch_out"
    data_dir = tmp_path / "data"
    db_url = f"sqlite:///{tmp_path / 'batch.db'}"

    rc = batch_main(
        [
            str(folder),
            "--spec",
            "carton",
            "--out",
            str(out_dir),
            "--db",
            db_url,
            "--data",
            str(data_dir),
            "--no-vision",
        ]
    )
    assert rc == 0

    assert (out_dir / "report.json").is_file()
    assert (out_dir / "queue.csv").is_file()
    assert (out_dir / "summary.csv").is_file()
    pdf_bytes = (out_dir / "batch_report.pdf").read_bytes()
    assert pdf_bytes.startswith(b"%PDF")

    rows = list(csv.DictReader(open(out_dir / "summary.csv", encoding="utf-8-sig")))
    assert [r["image"] for r in rows] == ["01_good.jpg", "02_bad_pack.jpg", "03_corrupt.jpg"]
    corrupt_row = rows[2]
    assert corrupt_row["outcome"] == "REVIEW"
    assert corrupt_row["top_reason"] == "PROCESSING_ERROR"

    sessions = make_session_factory(db_url)
    with sessions() as s:
        insps = s.scalars(select(Inspection).order_by(Inspection.id)).all()
        assert len(insps) == 3
        assert insps[2].review_status == "open"
        # Batch intake never adds rows to stock
        assert s.scalars(select(StockItem)).all() == []


def test_video_sampling_filters_blur_drops_duplicates_and_inspects_kept_frames(tmp_path):
    f1 = _sharp_frame(10, 0)
    f1_dup = f1.copy()
    blurry = np.full((240, 320, 3), 120, dtype=np.uint8)  # uniform -> zero blur variance
    f2 = _sharp_frame(20, 100)

    # 4 fps, 1 sample per second -> samples indices 0, 4, 8, 12
    frames = [f1] * 4 + [f1_dup] * 4 + [blurry] * 4 + [f2] * 4
    vid = _make_video(tmp_path / "belt.avi", frames, fps=4.0)

    kept, stats = extract_video_frames(vid, sample_fps=1.0)
    assert stats["sampled"] == 4
    assert stats["dropped_duplicate"] == 1
    assert stats["dropped_quality"] == 1
    assert stats["kept"] == 2 and len(kept) == 2

    db_url = f"sqlite:///{tmp_path / 'v.db'}"
    data_dir = tmp_path / "data"
    sessions = make_session_factory(db_url)
    spec = make_spec()
    rep = inspect_batch_items(kept, spec, _StubAnalyzer(), sessions, data_dir, today=date(2026, 12, 10))
    assert rep.total == 2
    assert rep.counts["PASS"] == 2
    bundle = write_batch_bundle(rep, tmp_path / "v_out", source_label="belt.avi", video_stats=stats)
    assert bundle["pdf"].read_bytes().startswith(b"%PDF")
    with sessions() as s:
        assert len(s.scalars(select(Inspection)).all()) == 2
        assert s.scalars(select(StockItem)).all() == []


def _login_headers(client: TestClient, username: str = "admin", password: str = ADMIN_PW) -> dict[str, str]:
    tok = client.post("/api/auth/login", data={"username": username, "password": password}).json()["access_token"]
    return {"Authorization": f"Bearer {tok}"}


def test_api_batches_require_login_run_in_background_and_never_add_stock(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'api.db'}"
    app = create_app(
        database_url=db_url,
        data_dir=tmp_path / "data",
        analyzer=_StubAnalyzer(),
        secret=SECRET,
        admin_password=ADMIN_PW,
        today=lambda: date(2026, 12, 10),
    )
    client = TestClient(app)

    # Unauthenticated requests are blocked
    assert client.get("/api/batches").status_code == 401
    assert client.post("/api/batches", data={"sku": "SKU-1"}, files=[("files", ("a.jpg", b"abc", "image/jpeg"))]).status_code == 401

    headers = _login_headers(client)
    spec = make_spec(sku="SKU-BATCH", gtin="8901234567890")
    assert client.put("/api/products/SKU-BATCH", json=spec.model_dump(), headers=headers).status_code == 200

    # Create an operator and ensure operators can submit and download batch reports
    assert (
        client.post(
            "/api/users",
            json={"username": "op1", "password": "operator-pw-1", "role": "operator"},
            headers=headers,
        ).status_code
        == 201
    )
    op_headers = _login_headers(client, "op1", "operator-pw-1")

    good_bytes = _encode_jpg(_sharp_frame(1))
    fail_bytes = _encode_jpg(_sharp_frame(2))
    corrupt_bytes = b"not-an-image"

    r = client.post(
        "/api/batches",
        data={"sku": "SKU-BATCH"},
        files=[
            ("files", ("good.jpg", good_bytes, "image/jpeg")),
            ("files", ("bad_pack.jpg", fail_bytes, "image/jpeg")),
            ("files", ("corrupt.jpg", corrupt_bytes, "image/jpeg")),
        ],
        headers=op_headers,
    )
    assert r.status_code == 202
    batch_id = r.json()["id"]

    # Wait briefly for background worker
    snap = None
    for _ in range(50):
        snap = client.get(f"/api/batches/{batch_id}", headers=op_headers).json()
        if snap["status"] == "done":
            break
        time.sleep(0.05)

    assert snap is not None and snap["status"] == "done"
    assert snap["processed"] == 3 and snap["total"] == 3
    assert snap["counts"] == {"PASS": 1, "FAIL": 1, "REVIEW": 1, "RECAPTURE": 0}
    # Ranked queue puts FAIL before REVIEW
    assert [q["image"] for q in snap["queue"]] == ["bad_pack.jpg", "corrupt.jpg"]

    # Corrupt file landed in Review queue as open inspection with FR10 evidence saved for valid images
    rq = client.get("/api/review-queue", headers=op_headers).json()
    assert len(rq) == 1 and rq[0]["outcome"] == "REVIEW"

    # Batch PDF and CSV downloads work and require login
    assert client.get(f"/api/batches/{batch_id}/pdf").status_code == 401
    pdf_resp = client.get(f"/api/batches/{batch_id}/pdf", headers=op_headers)
    assert pdf_resp.status_code == 200 and pdf_resp.content.startswith(b"%PDF")
    csv_resp = client.get(f"/api/batches/{batch_id}/csv", headers=op_headers)
    assert csv_resp.status_code == 200 and "corrupt.jpg" in csv_resp.text

    # Zero rows added to stock
    stock = client.get("/api/stock", headers=op_headers).json()
    assert stock["total"] == 0 and stock["items"] == []


def test_api_video_batch_cleans_up_temp_video_and_inspects_kept_frames(tmp_path):
    data_dir = tmp_path / "data"
    app = create_app(
        database_url=f"sqlite:///{tmp_path / 'vapi.db'}",
        data_dir=data_dir,
        analyzer=_StubAnalyzer(),
        secret=SECRET,
        admin_password=ADMIN_PW,
        today=lambda: date(2026, 12, 10),
    )
    client = TestClient(app)
    headers = _login_headers(client)
    spec = make_spec(sku="SKU-VID", gtin="8901234567890")
    assert client.put("/api/products/SKU-VID", json=spec.model_dump(), headers=headers).status_code == 200

    vid = _make_video(tmp_path / "clip.avi", [_sharp_frame(30, 0)] * 4 + [_sharp_frame(40, 90)] * 4, fps=4.0)
    with open(vid, "rb") as fh:
        r = client.post(
            "/api/batches",
            data={"sku": "8901234567890", "sample_fps": "1.0"},  # lookup by barcode
            files=[("files", ("clip.avi", fh, "video/x-msvideo"))],
            headers=headers,
        )
    assert r.status_code == 202
    batch_id = r.json()["id"]

    snap = None
    for _ in range(50):
        snap = client.get(f"/api/batches/{batch_id}", headers=headers).json()
        if snap["status"] == "done":
            break
        time.sleep(0.05)

    assert snap is not None and snap["status"] == "done"
    assert snap["video_stats"]["kept"] == 2
    assert snap["counts"]["PASS"] == 2
    assert list((data_dir / "batches").glob("*")) == []  # temporary video removed
    assert client.get("/api/stock", headers=headers).json()["total"] == 0
