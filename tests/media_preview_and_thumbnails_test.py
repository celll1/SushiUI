"""Unit tests for Phase 2 thumbnail headers/ETag and WebSocket preview capping."""

import asyncio
import base64
from io import BytesIO
import sys
from pathlib import Path

from fastapi import Request
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _make_request(path: str, method: str = "GET", headers=None) -> Request:
    raw_headers = [
        (k.lower().encode("latin-1"), v.encode("latin-1"))
        for k, v in (headers or {}).items()
    ]
    return Request({"type": "http", "method": method, "path": path, "headers": raw_headers})


def test_range_file_response_webp_mime_identity_etag_and_304(tmp_path):
    from api.media_utils import range_file_response

    thumb = tmp_path / "sample.webp"
    Image.new("RGB", (64, 64), (120, 40, 200)).save(thumb, format="WEBP", quality=80)

    resp = asyncio.run(
        range_file_response(
            _make_request("/thumbnails/sample.webp", method="HEAD"),
            str(thumb),
            cache_control="public, max-age=31536000, immutable",
        )
    )
    assert resp.status_code == 200
    assert resp.media_type == "image/webp"
    assert resp.headers["Content-Encoding"] == "identity"
    assert "immutable" in resp.headers["Cache-Control"]
    etag = resp.headers["ETag"]
    assert etag

    resp_304 = asyncio.run(
        range_file_response(
            _make_request("/thumbnails/sample.webp", headers={"If-None-Match": etag}),
            str(thumb),
            cache_control="public, max-age=31536000, immutable",
        )
    )
    assert resp_304.status_code == 304


def test_ws_preview_jpeg_and_taesd_size_cap():
    from api.generation_utils import encode_ws_preview_jpeg
    from core.utils.taesd import TAESDManager

    # 4096x2048 -> capped to 512x256.
    assert TAESDManager._capped_preview_size(4096, 2048) == (512, 256)
    assert TAESDManager._capped_preview_size(256, 384) == (256, 384)

    big = Image.new("RGB", (2048, 1024), (20, 80, 160))
    b64 = encode_ws_preview_jpeg(big)
    decoded = Image.open(BytesIO(base64.b64decode(b64)))
    assert decoded.size == (512, 256)

    small = Image.new("RGB", (320, 480), (200, 100, 50))
    b64_small = encode_ws_preview_jpeg(small)
    decoded_small = Image.open(BytesIO(base64.b64decode(b64_small)))
    assert decoded_small.size == (320, 480)
