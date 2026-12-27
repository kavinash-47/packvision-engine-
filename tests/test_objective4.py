"""Objective 4 tools: the comparison script and the manual timer's file handling (no AI models, no window)."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _folder(tmp_path, truth_rows, manual_rows):
    f = tmp_path / "final_test"
    f.mkdir()
    for i, (name, _) in enumerate(truth_rows):
        arr = np.random.default_rng(i).integers(60, 200, (300, 240, 3), dtype=np.uint8)
        Image.fromarray(arr).save(f / name, "JPEG")
    Image.new("RGB", (50, 50)).save(f / "contact_sheet_1.jpg")  # must be ignored
    with open(f / "truth.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["photo", "damaged_or_good", "expiry", "mfg", "batch", "mrp", "barcode"])
        for name, t in truth_rows:
            w.writerow([name, t, "", "", "", "", ""])
    with open(f / "manual.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["photo", "manual_result", "seconds"])
        w.writerows(manual_rows)
    return f


def test_objective4_runs_and_reports_misses_and_time(tmp_path):
    obj = _load("objective4")
    truth = [("t01.jpg", "good"), ("t02.jpg", "damaged"), ("t03.jpg", "good")]
    manual = [("t01.jpg", "good", "20"), ("t02.jpg", "good", "25"), ("t03.jpg", "damaged", "15")]
    folder = _folder(tmp_path, truth, manual)
    out = tmp_path / "res"
    assert obj.main(["--folder", str(folder), "--out", str(out), "--no-vision"]) == 0
    res = json.loads((out / "results.json").read_text())
    assert res["photos"] == 3 and res["damaged"] == 1
    assert res["manual"]["missed_damaged"] == 1 and res["manual"]["false_alarms"] == 1
    assert res["manual"]["seconds_total"] == 60.0
    flagged = res["time"]["packs_needing_a_person_after_system"]
    assert res["time"]["person_seconds_with_system"] == round(flagged * 20.0, 1)
    rows = list(csv.DictReader(open(out / "per_photo.csv")))
    assert [r["photo"] for r in rows] == ["t01.jpg", "t02.jpg", "t03.jpg"]  # contact sheet not inspected
    md = (out / "OBJECTIVE4_RESULTS.md").read_text()
    assert "Missed defects" in md and "tool check" in md


def test_objective4_refuses_incomplete_inputs(tmp_path, capsys):
    obj = _load("objective4")
    folder = _folder(tmp_path, [("t01.jpg", ""), ("t02.jpg", "good")], [("t02.jpg", "good", "10")])
    assert obj.main(["--folder", str(folder), "--check-only"]) == 2
    assert "must be good or damaged" in capsys.readouterr().err
    (folder / "truth.csv").write_text("photo,damaged_or_good\nt01.jpg,good\nt02.jpg,good\n")
    assert obj.main(["--folder", str(folder), "--check-only"]) == 2
    assert "no manual result for: t01.jpg" in capsys.readouterr().err


def test_manual_timer_file_handling(tmp_path):
    pytest.importorskip("tkinter")
    pytest.importorskip("PIL.ImageTk")
    timer = _load("manual_timer")
    folder = _folder(tmp_path, [("t01.jpg", "good"), ("t02.jpg", "damaged")], [])
    assert timer.photo_list(folder) == ["t01.jpg", "t02.jpg"]
    timer.save_manual(folder / "manual.csv", ["t01.jpg", "t02.jpg"], {"t01.jpg": ("good", "3.20")})
    assert timer.load_manual(folder / "manual.csv")["t01.jpg"] == ("good", "3.20")
    assert timer.load_manual(folder / "manual.csv")["t02.jpg"] == ("", "")
