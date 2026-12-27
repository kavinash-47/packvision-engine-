# Third-Party Packages, Models, and Dataset Licences (NFR7)

Every Python package licence below was checked directly from the installed wheel metadata (`importlib.metadata` -> `License-Expression`, `License`, and `Classifier` fields) in the project Python environment on 2026-12-10. Model licences were checked against package metadata, repository files, and upstream model cards/repositories. Where a source or licence is not recorded or cannot be verified locally, it is marked **not confirmed**.

## 1. Core runtime & API packages (`requirements.txt`)

| Package | Version checked | Licence | How checked |
|---|---|---|---|
| `pydantic` | 2.13.5 | MIT | Python package metadata (`License-Expression: MIT`) |
| `pyyaml` | 6.0.3 | MIT | Python package metadata (`License: MIT`, classifier `MIT License`) |
| `pytest` | 9.1.1 | MIT | Python package metadata (`License-Expression: MIT`) |
| `fastapi` | 0.141.1 | MIT | Python package metadata (`License-Expression: MIT`) |
| `uvicorn` | 0.54.0 | BSD-3-Clause | Python package metadata (`License-Expression: BSD-3-Clause`) |
| `python-multipart` | 0.0.32 | Apache-2.0 | Python package metadata (`License-Expression: Apache-2.0`) |
| `sqlalchemy` | 2.0.52 | MIT | Python package metadata (`License: MIT`) |
| `PyJWT` | 2.15.1 | MIT | Python package metadata (`License-Expression: MIT`) |
| `reportlab` | 5.0.1 | BSD | Python package metadata (`License: BSD license...`, classifier `BSD License`) |
| `pillow` | 12.0.0 | MIT-CMU | Python package metadata (`License-Expression: MIT-CMU`) |
| `httpx` | 0.28.1 | BSD-3-Clause | Python package metadata (`License: BSD-3-Clause`) |
| `numpy` | 2.3.4 | BSD-3-Clause (BSD) | Python package metadata (`License: Copyright... NumPy Developers`, classifier `BSD License`) |
| `opencv-python-headless` | 5.1.0.95 | Apache-2.0 | Python package metadata (`License: Apache 2.0`, classifier `Apache Software License`) |
| `zxing-cpp` | 3.2.1 | Apache-2.0 | Python package metadata (`License-Expression: Apache-2.0`) |

## 2. Vision & OCR packages (`requirements-vision.txt`)

| Package | Version checked | Licence | How checked |
|---|---|---|---|
| `ultralytics` | 8.4.226 | **AGPL-3.0** | Python package metadata (`License: AGPL-3.0`, classifier `AGPLv3+`) |
| `easyocr` | 1.7.2 | Apache-2.0 | Python package metadata (`License: Apache License 2.0`) |
| `rapidocr` | 3.10.0 | Apache-2.0 | Python package metadata (`License-Expression: Apache-2.0`) |
| `transformers` | 5.8.1 | Apache-2.0 | Python package metadata (`License: Apache 2.0 License`) |
| `onnxruntime` | 1.26.0 | MIT | Python package metadata (`License: MIT License`, classifier `MIT License`) |
| `torch` *(installed dependency)* | 2.15.0 | Apache-2.0 + BSD-2/3-Clause + MIT + BSL-1.0 + ISC + Zlib | Python package metadata (`License-Expression`) |
| `torchvision` *(installed dependency)* | 0.29.2 | BSD | Python package metadata (`License: BSD`) |

## 3. Export-only packages (`requirements-export.txt`)

Only needed when re-exporting `.pt` / `.npz` weights to `.onnx`, not required at server runtime:

| Package | Version checked | Licence | How checked |
|---|---|---|---|
| `onnx` | 1.23.2 | Apache-2.0 | Python package metadata (`License-Expression: Apache-2.0`) |
| `onnxscript` | 0.7.2 | MIT | Python package metadata (`License: MIT License`) |

## 4. Pretrained models & datasets

| Asset | Files / Identifier | Licence | How checked / Notes |
|---|---|---|---|
| **YOLO11s** damage detector | `models/detector_v1.pt`, `models/detector_v1.onnx` | **AGPL-3.0** | Ultralytics YOLO11s architecture/runtime via `ultralytics` metadata |
| **DINOv2-small** backbone + linear damage classifier | `facebook/dinov2-small`, `models/damage_classifier_v1.npz`, `models/damage_classifier_v1.onnx` | **Apache-2.0** (backbone); project-owned linear weights | Hugging Face model card for `facebook/dinov2-small` (`license: apache-2.0`); logistic regression weights trained on team's own photos |
| **EasyOCR** models | `craft_mlt_25k.pth` (detector), `english_g2.pth` (recognizer) | **MIT** (`craft_mlt_25k` via `clovaai/CRAFT-pytorch`); **Apache-2.0** (`english_g2` via `JaidedAI/EasyOCR`) | Checked upstream repositories/model hub; local `.pth` files do not embed a licence file |
| **RapidOCR / PaddleOCR** models | `PP-OCRv6_det_small.onnx`, `ch_ppocr_mobile_v2.0_cls_mobile.onnx`, `PP-OCRv6_rec_small.onnx` | **Apache-2.0** | `rapidocr` package metadata and upstream PaddleOCR / RapidOCR repositories |
| **Public datasets** used to train `detector_v1` | Referenced only as `"public photos"` in `packvision/checks/damage.py` and `"old public-data detector"` in `README.md` | **not confirmed** | Exact dataset names and dataset licences are not recorded in the repository |
| **VisA dataset** *(planned future anomaly baseline only)* | Mentioned in `README.md` ("Next steps") | **not confirmed** | Anomaly score (`PatchCore`) is not connected yet and VisA assets are not bundled |

## 5. What AGPL-3.0 means for PackVision AI

- **For this student project (VTU BAI506 / BMSIT&M):** Using `ultralytics` / YOLO11s weights under **AGPL-3.0** is fine for academic work, local evaluation, and open-source student submission (keeping the project source code available under compatible terms).
- **For any commercial product or closed-source deployment:** Because AGPL-3.0 applies even when software is served over a network (such as a hosted FastAPI web app), a commercial or proprietary deployment **cannot** keep the server code closed while bundling `ultralytics` or YOLO11s weights. Before any commercial use, either purchase a commercial licence from Ultralytics or replace `detector_v1` with a permissive-licensed detector (or disable YOLO and rely solely on the Apache-2.0 DINOv2-small damage classifier).
