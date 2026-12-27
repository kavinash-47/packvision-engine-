"""Whole-photo damage classifier.

DINOv2-small turns the photo into a 384-number vector; a logistic regression (trained on the team's
own labelled photos, see PackVision_Train_Check.ipynb) turns that into a score 0..1.
The weights are two plain arrays in models/damage_classifier_v1.npz (no pickle is ever loaded).

Measured on 128 photos it never saw (25 damaged): at score >= 0.5 it caught 17 of 25 damaged packs
and wrongly flagged 2 of 103 good ones; at >= 0.05, 22 of 25 and 11 of 103. Bottles were tested well,
wide cartons and blister strips had only one damaged test photo each, so they are NOT validated.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

DEFAULT_WEIGHTS = Path("models") / "damage_classifier_v1.npz"
DEFAULT_ONNX = Path("models") / "damage_classifier_v1.onnx"
BACKBONE = "facebook/dinov2-small"
INPUT_SIDE = 448  # must match training
FEATURES = 384
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def score_from_embedding(coef: Any, intercept: float, embedding: Any) -> float:
    """Logistic regression on one embedding -> probability that the pack is damaged."""
    z = float(intercept) + sum(float(c) * float(e) for c, e in zip(coef, embedding))
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def load_weights(path: Path | str = DEFAULT_WEIGHTS) -> tuple[list[float], float]:
    import numpy as np

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Damage classifier weights not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        coef = [float(x) for x in data["coef"]]
        intercept = float(data["intercept"])
    if len(coef) != FEATURES:
        raise ValueError(f"{path} has {len(coef)} weights; {FEATURES} are needed")
    return coef, intercept


def _preprocess_bgr(bgr: Any) -> Any:
    """BGR photo -> normalized float32 NCHW tensor matching training."""
    import cv2
    import numpy as np
    from PIL import Image

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb).resize((INPUT_SIDE, INPUT_SIDE))
    arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1)[None, ...] / 255.0
    mean = np.array(_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array(_STD, dtype=np.float32).reshape(1, 3, 1, 1)
    return (arr - mean) / std


def make_embedder() -> Callable[[Any], list[float]]:
    """BGR photo -> 384-number DINOv2 vector (the same preprocessing as in training)."""
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(BACKBONE).eval()

    def embed(bgr: Any) -> list[float]:
        x = torch.from_numpy(_preprocess_bgr(bgr))
        with torch.no_grad():
            out = model(pixel_values=x).last_hidden_state[0, 0]
        return out.tolist()

    return embed


def load_onnx_damage_scorer(path: Path | str = DEFAULT_ONNX) -> Callable[[Any], float]:
    """Photo -> damage score 0..1 via ONNX Runtime on CPU."""
    import onnxruntime as ort

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Damage ONNX model not found: {path}")
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    def score(bgr: Any) -> float:
        out = sess.run(None, {input_name: _preprocess_bgr(bgr)})[0]
        return float(out.reshape(-1)[0])

    return score


def load_damage_scorer(path: Path | str = DEFAULT_WEIGHTS, embed: Callable[[Any], Any] | None = None) -> Callable[[Any], float]:
    """Photo -> damage score 0..1. Supports .onnx (CPU ONNX Runtime) or .npz + DINOv2. `embed` can be replaced (tests do)."""
    if str(path).lower().endswith(".onnx") and embed is None:
        return load_onnx_damage_scorer(path)
    coef, intercept = load_weights(path)
    embedder = embed or make_embedder()

    def score(bgr: Any) -> float:
        return score_from_embedding(coef, intercept, embedder(bgr))

    return score
