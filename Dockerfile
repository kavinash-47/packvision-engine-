FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PACKVISION_DB=sqlite:////app/data/packvision.db \
    PACKVISION_DATA=/app/data

WORKDIR /app

# Shared libraries needed by OpenCV and ONNX Runtime on Debian slim.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-vision.txt ./

# Install CPU-only PyTorch wheels first so pip does not download GPU CUDA packages.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir -r requirements.txt -r requirements-vision.txt

COPY packvision/ ./packvision/
COPY examples/ ./examples/
COPY models/ ./models/
COPY check_photos.py README.md LICENCES.md ./

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "packvision.api:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
