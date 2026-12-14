"""Unit tests for selective ZIP image extraction and verification."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from PIL import Image

from src.preprocessing.image_fetcher import (
    coalesce_ranges,
    extract_member_from_buffer,
    match_requested_members,
    verify_image_bytes,
)


def _make_png_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_match_coalesce_and_extract_from_zip(tmp_path: Path) -> None:
    zip_path = tmp_path / "sample.zip"
    img1 = _make_png_bytes((255, 0, 0))
    img2 = _make_png_bytes((0, 255, 0))

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Fashion/ProductImages/p1/p1_1.jpg", img1)
        zf.writestr("Fashion/ReviewImages/p1/r1/r1_1.jpg", img2)
        zf.writestr("Fashion/ReviewImages/unused/u.jpg", b"not-needed")

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()

    matched, missing = match_requested_members(
        ["ProductImages/p1/p1_1.jpg", "ReviewImages/p1/r1/r1_1.jpg", "ReviewImages/missing.jpg"],
        infos,
    )
    assert len(matched) == 2
    assert missing == ["ReviewImages/missing.jpg"]

    batches = coalesce_ranges(matched)
    assert len(batches) == 1
    start, end, group = batches[0]
    raw_zip = zip_path.read_bytes()
    buf = raw_zip[start:end]

    for rel_path, info in group:
        extracted = extract_member_from_buffer(buf, start, info)
        assert verify_image_bytes(extracted)
        assert rel_path.endswith(".jpg")

    assert not verify_image_bytes(b"corrupted-data")
