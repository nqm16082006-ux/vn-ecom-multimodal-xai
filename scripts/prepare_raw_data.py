"""CLI tool to generate synthetic raw demo data or merge real raw exports."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.ingest import merge_raw_sources
from src.utils.config import load_config


def _create_placeholder_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 64), color=color)
    img.save(path, format="PNG")


def generate_demo_raw_data(raw_dir: Path) -> tuple[list[Path], list[Path]]:
    """Create tiny synthetic Shopee/TikTok Shop raw files + images for pipeline testing."""
    demo_dir = raw_dir / "demo_sample"
    img_dir = demo_dir / "images"
    demo_dir.mkdir(parents=True, exist_ok=True)

    _create_placeholder_image(img_dir / "seller_p1.png", (30, 120, 200))
    _create_placeholder_image(img_dir / "seller_p2.png", (180, 60, 60))
    _create_placeholder_image(img_dir / "buyer_r1.png", (35, 125, 205))
    _create_placeholder_image(img_dir / "buyer_r2.png", (200, 200, 200))

    products_csv = demo_dir / "products.csv"
    with products_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["product_id", "platform", "category", "title", "description", "price", "seller_images"],
        )
        writer.writeheader()
        writer.writerow({
            "product_id": "sp_001",
            "platform": "shopee",
            "category": "thoi_trang",
            "title": "Áo khoác dạ tweed nữ cao cấp",
            "description": "Chất dạ dày 2 lớp, có lót lụa, nút ngọc trai.",
            "price": 259000,
            "seller_images": "data/raw/demo_sample/images/seller_p1.png",
        })
        writer.writerow({
            "product_id": "tt_002",
            "platform": "tiktok_shop",
            "category": "phu_kien_cong_nghe",
            "title": "Tai nghe chống ồn chủ động ANC Pro",
            "description": "Pin 30 giờ, chống nước IPX5, âm bass sâu.",
            "price": 199000,
            "seller_images": "data/raw/demo_sample/images/seller_p2.png",
        })

    reviews_jsonl = demo_dir / "reviews.jsonl"
    demo_reviews = [
        {
            "product_id": "sp_001",
            "review_id": "rev_101",
            "user_id": "nguyen_van_a",
            "comment": "Áo form đẹp, vải dày giống ảnh shop. SĐT liên hệ 0912345678.",
            "rating": 5,
            "review_images": ["data/raw/demo_sample/images/buyer_r1.png"],
            "ctime": 1760448000,
            "is_fake_review": 0,
            "is_misleading_desc": 0,
        },
        {
            "product_id": "sp_001",
            "review_id": "rev_102",
            "user_id": "tran_thi_b",
            "comment": "Áo mỏng tang không có lót như mô tả, khác xa ảnh quảng cáo.",
            "rating": 2,
            "review_images": ["data/raw/demo_sample/images/buyer_r2.png"],
            "ctime": 1760534400,
            "is_fake_review": 0,
            "is_misleading_desc": 1,
        },
        {
            "product_id": "tt_002",
            "review_id": "rev_201",
            "user_id": "seeding_bot_01",
            "comment": "Sản phẩm tuyệt vời 10 điểm mọi người nên mua nhé!!!",
            "rating": 5,
            "review_images": ["data/raw/demo_sample/images/seller_p2.png"],
            "ctime": 1760620800,
            "is_fake_review": 1,
            "is_misleading_desc": 0,
        },
        {
            "product_id": "tt_002",
            "review_id": "rev_202_no_img",
            "user_id": "no_img_user",
            "comment": "Hàng tạm ổn nhưng không chụp ảnh.",
            "rating": 4,
            "review_images": [],
            "ctime": 1760621800,
        },
    ]
    with reviews_jsonl.open("w", encoding="utf-8") as f:
        for row in demo_reviews:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return [reviews_jsonl], [products_csv]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge and normalize raw e-commerce datasets.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--input", nargs="*", default=[], help="Raw review/merged files (.csv/.json/.jsonl)")
    parser.add_argument("--products", nargs="*", default=[], help="Optional product metadata files")
    parser.add_argument("--output", type=str, default="", help="Output JSONL path")
    parser.add_argument("--no-require-images", action="store_true", help="Keep records without images")
    parser.add_argument("--generate-demo", action="store_true", help="Generate and ingest synthetic demo raw data")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_data"]
    interim_dir = PROJECT_ROOT / cfg["paths"]["interim_data"]

    if args.generate_demo:
        input_files, product_files = generate_demo_raw_data(raw_dir)
        out_path = Path(args.output) if args.output else interim_dir / "demo_samples.jsonl"
    else:
        if not args.input:
            print("Vui lòng truyền --input <files> hoặc dùng --generate-demo để chạy thử.")
            return 1
        input_files = [Path(p) for p in args.input]
        product_files = [Path(p) for p in args.products]
        out_path = Path(args.output) if args.output else interim_dir / "samples.jsonl"

    stats = merge_raw_sources(
        input_files=input_files,
        product_files=product_files,
        output_path=out_path,
        require_images=not args.no_require_images,
    )
    print(f"Đã xuất: {out_path}")
    print(
        f"Tổng đọc: {stats.total_read} | Giữ lại: {stats.kept_samples} | "
        f"Thiếu ID: {stats.dropped_missing_ids} | Thiếu ảnh: {stats.dropped_missing_images} | "
        f"Trùng lặp: {stats.dropped_duplicates} | Số product_id duy nhất: {stats.unique_products}"
    )
    print("Phân bố platform:", stats.platform_counts)
    print("Phân bố category:", stats.category_counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
