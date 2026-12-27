"""Barcode adapter: prefer EAN/UPC retail codes even when a QR code is decoded on the full photo."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
zxingcpp = pytest.importorskip("zxingcpp")

from packvision.adapters import barcode_from_image  # noqa: E402


def _hit(fmt: str, text: str):
    return SimpleNamespace(format=SimpleNamespace(name=fmt), text=text)


def test_qr_on_full_photo_still_searches_tiles_for_ean(monkeypatch):
    photo = np.zeros((800, 800, 3), dtype=np.uint8)
    qr = _hit("QRCode", "https://example.test/01/08901148234277")
    ean = _hit("EAN13", "8901148234277")

    def fake_read(img):
        if img.shape[0] == 800 and img.shape[1] == 800:
            return [qr]
        return [ean] if img.shape[0] <= 400 else []

    monkeypatch.setattr(zxingcpp, "read_barcodes", fake_read)
    got = barcode_from_image(photo)
    assert got.decoded is True
    assert got.value == "8901148234277"
    assert got.symbology == "EAN13"


def test_qr_only_falls_back_to_qr_when_tiles_have_no_retail_code(monkeypatch):
    photo = np.zeros((400, 400, 3), dtype=np.uint8)
    qr = _hit("QRCode", "https://example.test/info")

    monkeypatch.setattr(zxingcpp, "read_barcodes", lambda img: [qr] if img.shape[0] == 400 else [])
    got = barcode_from_image(photo)
    assert got.decoded is True
    assert got.value == "https://example.test/info"
    assert got.symbology == "QRCode"


def test_full_photo_with_qr_and_ean_picks_ean_without_tiling(monkeypatch):
    photo = np.zeros((400, 400, 3), dtype=np.uint8)
    calls = []

    def fake_read(img):
        calls.append(img.shape[:2])
        return [_hit("QRCode", "https://example.test/qr"), _hit("EAN13", "8901117183568")]

    monkeypatch.setattr(zxingcpp, "read_barcodes", fake_read)
    got = barcode_from_image(photo)
    assert got.decoded is True and got.value == "8901117183568" and got.symbology == "EAN13"
    assert calls == [(400, 400)]
