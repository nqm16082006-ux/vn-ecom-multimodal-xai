"""Unit tests for raw e-commerce ingestion, PII masking, and deduplication."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.preprocessing.ingest import hash_user_id, mask_pii, merge_raw_sources


def test_mask_pii_and_hash() -> None:
    hashed = hash_user_id("nguyen_van_a")
    assert len(hashed) == 32
    assert hashed != "nguyen_van_a"

    cleaned = mask_pii("Liên hệ 0912345678 hoặc test@example.com qua https://spam.vn")
    assert "0912345678" not in cleaned
    assert "test@example.com" not in cleaned
    assert "https://spam.vn" not in cleaned
    assert "[PHONE]" in cleaned
    assert "[EMAIL]" in cleaned
    assert "[URL]" in cleaned


def test_merge_raw_sources_dedup_and_filter(tmp_path: Path) -> None:
    prod_csv = tmp_path / "products.csv"
    with prod_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["product_id", "platform", "category", "title", "description", "price", "seller_images"],
        )
        writer.writeheader()
        writer.writerow({
            "product_id": "p1",
            "platform": "shopee",
            "category": "thoi_trang",
            "title": "Áo khoác",
            "description": "Dày 2 lớp",
            "price": 200000,
            "seller_images": "seller1.jpg",
        })

    rev_jsonl = tmp_path / "reviews.jsonl"
    rows = [
        {
            "product_id": "p1",
            "review_id": "r1",
            "user_id": "u1",
            "comment": "Áo đẹp gọi 0987654321",
            "rating": 5,
            "review_images": ["buyer1.jpg"],
            "ctime": 1760448000,
            "is_fake_review": 0,
            "is_misleading_desc": 0,
        },
        # Duplicate review_id -> should be dropped
        {
            "product_id": "p1",
            "review_id": "r1",
            "user_id": "u1",
            "comment": "Áo đẹp",
            "rating": 5,
            "review_images": ["buyer1.jpg"],
            "ctime": 1760448000,
        },
        # Missing review_images -> should be dropped when require_images=True
        {
            "product_id": "p1",
            "review_id": "r2",
            "user_id": "u2",
            "comment": "Không ảnh",
            "rating": 4,
            "review_images": [],
            "ctime": 1760449000,
        },
    ]
    rev_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    out_jsonl = tmp_path / "out.jsonl"
    stats = merge_raw_sources(
        input_files=[rev_jsonl],
        product_files=[prod_csv],
        output_path=out_jsonl,
        require_images=True,
    )

    assert stats.total_read == 3
    assert stats.kept_samples == 1
    assert stats.dropped_duplicates == 1
    assert stats.dropped_missing_images == 1
    assert stats.unique_products == 1

    output_lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(output_lines) == 1
    item = json.loads(output_lines[0])
    assert item["product_title"] == "Áo khoác"
    assert "0987654321" not in item["review_text"]
    assert "user_id" not in item
    assert len(item["user_hash"]) == 32
