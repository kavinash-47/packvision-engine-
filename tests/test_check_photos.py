"""check_photos.py: safe zip reading, duplicate removal, grading rule, and a full run on synthetic zips."""

import csv
import importlib.util
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from packvision.thresholds import Thresholds

_spec = importlib.util.spec_from_file_location("check_photos", Path(__file__).resolve().parents[1] / "check_photos.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)


def jpg(seed: int) -> bytes:
    img = np.random.default_rng(seed).integers(0, 255, (120, 90, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def make_zip(path: Path, entries: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as z:
        for name, data in entries.items():
            z.writestr(name, data)


def test_safe_name_blocks_escapes_and_junk():
    assert cp.safe_name("a/b.jpg")
    for bad in ("../x.jpg", "/abs.jpg", "a/../../x.jpg", "__MACOSX/a.jpg", "dir/._a.jpg", "C:\\..\\x.jpg"):
        assert not cp.safe_name(bad), bad


def test_damage_status_follows_the_engine_thresholds():
    th = Thresholds()
    det = lambda label, conf: SimpleNamespace(label=label, confidence=conf)  # noqa: E731
    assert cp.damage_status([], th)[0] == "clean"
    assert cp.damage_status([det("box_damage", 0.05)], th)[0] == "clean"
    assert cp.damage_status([det("box_damage", 0.20)], th)[0] == "REVIEW"
    status, top = cp.damage_status([det("box_damage", 0.20), det("missing_cap", 0.9)], th)
    assert status == "FAIL" and top.label == "missing_cap"


def test_ocr_summary_marks_agreement_one_engine_and_disagreement():
    r = lambda e, f, t: SimpleNamespace(engine=e, field=f, text=t)  # noqa: E731
    got = cp.ocr_summary(
        [r("a", "mrp", "45.00"), r("b", "mrp", "45.00"), r("a", "batch", "AB1234"), r("a", "expiry_date", "12/2027"), r("b", "expiry_date", "12/2028")]
    )
    assert got["ocr_mrp"] == "45.00"
    assert got["ocr_batch"] == "AB1234 (one engine)"
    assert got["ocr_expiry_date"].startswith("DISAGREE")
    assert got["ocr_mfg_date"] == ""


def test_full_run_skips_duplicates_junk_and_bad_zips(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    make_zip(src / "attachments.zip", {"one.jpg": jpg(1), "two.jpg": jpg(2), "notes.txt": b"hello", "../evil.jpg": jpg(9)})
    make_zip(src / "attachments (1).zip", {"again.jpg": jpg(1), "three.jpg": jpg(3)})  # one repeat, one new
    (src / "attachments (2).zip").write_bytes(b"this is not a zip")
    (src / "other.zip").write_bytes(b"ignored by the pattern")
    out = tmp_path / "out"

    assert cp.main([str(src), "--out", str(out), "--no-detector"]) == 0

    rows = list(csv.DictReader(open(out / "results.csv", encoding="utf-8-sig")))
    assert [r["photo"] for r in rows] == ["p0001", "p0002", "p0003"]  # 3 unique; the repeat and ../evil.jpg are gone
    assert {r["original_name"] for r in rows} == {"one.jpg", "two.jpg", "three.jpg"}
    assert all(r["detector_result"] == "not run" and r["your_label_good_or_damaged"] == "" for r in rows)
    assert len(list((out / "photos").iterdir())) == 3
    assert len(list((out / "sheets").glob("sheet_*.jpg"))) == 1
    assert "1 duplicate" in (out / "summary.txt").read_text()


def test_no_matching_zip_is_a_clear_message(tmp_path, capsys):
    assert cp.main([str(tmp_path), "--out", str(tmp_path / "o"), "--no-detector"]) == 1
    assert "No zip files" in capsys.readouterr().out


def test_damage_result_prefers_classifier_over_detector():
    from packvision.models import Detection, Evidence, QualityReport
    from packvision.spec import SkuSpec

    th = Thresholds()
    spec = SkuSpec(sku="T", name="Test", forbidden_labels=["box_damage"])
    q = QualityReport(blur_score=100.0, brightness=120.0, framing_ok=True)

    # Even when detector boxes exist, damage_score decides (same rule as server check_damage)
    ev_fail = Evidence(
        image_id="p1",
        quality=q,
        detections=[Detection(label="box_damage", confidence=0.05)],
        detector_ran=True,
        damage_score=0.65,
    )
    assert cp.damage_result(ev_fail, th, spec) == ("FAIL", "damage_model", 0.65)

    ev_clean = Evidence(
        image_id="p2",
        quality=q,
        detections=[Detection(label="box_damage", confidence=0.90)],
        detector_ran=True,
        damage_score=0.01,
    )
    assert cp.damage_result(ev_clean, th, spec) == ("clean", "damage_model", 0.01)

    # Without damage_score, falls back to detector boxes
    ev_det = Evidence(
        image_id="p3",
        quality=q,
        detections=[Detection(label="box_damage", confidence=0.30)],
        detector_ran=True,
        damage_score=None,
    )
    assert cp.damage_result(ev_det, th, spec) == ("REVIEW", "box_damage", 0.30)


def test_main_uses_server_analyzer_from_env(tmp_path, monkeypatch):
    import packvision.vision as vision
    from packvision.service import DefaultAnalyzer

    seen_envs: list[dict[str, str]] = []

    def fake_analyzer_from_env(env=None):
        seen_envs.append(dict(env or {}))
        return DefaultAnalyzer(damage_scorer=lambda _bgr: 0.72, read_barcode=False)

    monkeypatch.setattr(vision, "analyzer_from_env", fake_analyzer_from_env)

    src = tmp_path / "in"
    src.mkdir()
    make_zip(src / "attachments.zip", {"one.jpg": jpg(1)})
    out = tmp_path / "out"

    assert cp.main([str(src), "--out", str(out), "--weights", "custom.pt"]) == 0
    assert seen_envs and seen_envs[0]["PACKVISION_DETECTOR"] == "custom.pt"
    assert seen_envs[0]["PACKVISION_OCR"] == ""

    rows = list(csv.DictReader(open(out / "results.csv", encoding="utf-8-sig")))
    assert len(rows) == 1
    assert rows[0]["detector_result"] == "FAIL"
    assert rows[0]["detector_label"] == "damage_model"
    assert rows[0]["detector_confidence"] == "0.72"
