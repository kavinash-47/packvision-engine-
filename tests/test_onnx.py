"""ONNX loading, fallback to .pt/.npz, preprocessing, and model version recording."""

from pathlib import Path

import numpy as np
import pytest

from packvision import damage_model, vision


def test_preprocess_bgr_produces_expected_nchw_float_tensor():
    img = np.full((300, 500, 3), 128, dtype=np.uint8)
    x = damage_model._preprocess_bgr(img)
    assert x.shape == (1, 3, damage_model.INPUT_SIDE, damage_model.INPUT_SIDE)
    assert x.dtype == np.float32
    assert np.isfinite(x).all()


def test_load_onnx_damage_scorer_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        damage_model.load_onnx_damage_scorer(tmp_path / "missing.onnx")


def test_load_damage_scorer_runs_onnx_session(tmp_path, monkeypatch):
    onnx_file = tmp_path / "m.onnx"
    onnx_file.write_bytes(b"fake-onnx")
    seen = {}

    class _In:
        name = "pixel_values"

    class _FakeSession:
        def __init__(self, path, providers):
            seen["path"] = path
            seen["providers"] = providers

        def get_inputs(self):
            return [_In()]

        def run(self, out_names, feeds):
            seen["shape"] = feeds["pixel_values"].shape
            return [np.array([0.37], dtype=np.float32)]

    import onnxruntime as ort

    monkeypatch.setattr(ort, "InferenceSession", _FakeSession)
    scorer = damage_model.load_damage_scorer(onnx_file)
    val = scorer(np.zeros((100, 120, 3), dtype=np.uint8))
    assert val == pytest.approx(0.37)
    assert seen["providers"] == ["CPUExecutionProvider"]
    assert seen["shape"] == (1, 3, damage_model.INPUT_SIDE, damage_model.INPUT_SIDE)


def test_analyzer_prefers_onnx_when_present_and_falls_back_to_pt_npz(tmp_path, monkeypatch):
    det_pt = tmp_path / "detector_v1.pt"
    det_ox = tmp_path / "detector_v1.onnx"
    dmg_npz = tmp_path / "damage_classifier_v1.npz"
    dmg_ox = tmp_path / "damage_classifier_v1.onnx"
    for p in (det_pt, det_ox, dmg_npz, dmg_ox):
        p.write_bytes(b"stub")

    monkeypatch.setattr(vision, "DEFAULT_DETECTOR", det_pt)
    monkeypatch.setattr(vision, "DEFAULT_DETECTOR_ONNX", det_ox)
    monkeypatch.setattr(vision, "DEFAULT_DAMAGE_MODEL", dmg_npz)
    monkeypatch.setattr(vision, "DEFAULT_DAMAGE_ONNX", dmg_ox)

    loaded = {}

    def fake_det(path, conf=0.1):
        loaded["det"] = Path(path).name
        return lambda bgr: None

    def fake_dmg(path):
        loaded["dmg"] = Path(path).name
        return lambda bgr: 0.01

    monkeypatch.setattr(vision, "load_detector", fake_det)
    monkeypatch.setattr(damage_model, "load_damage_scorer", fake_dmg)

    a1 = vision.analyzer_from_env({"PACKVISION_OCR": ""})
    assert loaded == {"det": "detector_v1.onnx", "dmg": "damage_classifier_v1.onnx"}
    assert a1.model_versions["detector"] == "detector_v1.onnx"
    assert a1.model_versions["damage_model"] == "damage_classifier_v1.onnx"

    # When ONNX files are absent, fall back to .pt and .npz
    det_ox.unlink()
    dmg_ox.unlink()
    loaded.clear()
    a2 = vision.analyzer_from_env({"PACKVISION_OCR": ""})
    assert loaded == {"det": "detector_v1.pt", "dmg": "damage_classifier_v1.npz"}
    assert a2.model_versions["detector"] == "detector_v1.pt"
    assert a2.model_versions["damage_model"].startswith("damage_classifier_v1.npz")
