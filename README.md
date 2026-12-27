# PackVision AI

Source snapshot of a packaging inspection and stock management project. The application checks photos, reads labels and barcodes, and routes uncertain inspections to human review.

This export excludes trained weights, datasets, private configuration, screenshots, inspection records and prior history. Full local inference requires separately supplied model files. See LICENCES.md for third-party notices.

## Local setup on Windows

Use Python 3.11. Copy .env.example to .env and replace the placeholder password and secret. Leave the API key blank for offline use. For the interface without AI models, run in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PACKVISION_VISION = "off"
.\.venv\Scripts\python.exe run.py
```

For local AI, install requirements-vision.txt, supply the model files in models/ and set PACKVISION_VISION to local. Cloud mode can send images to an external provider. Cloud readings do not constitute independent verification by two local OCR engines.
