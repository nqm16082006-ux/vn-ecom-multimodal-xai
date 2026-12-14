"""Unit tests for fake-review signal detection, image phash deduplication, and zero-leakage split."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from src.preprocessing.fake_review_enricher import (
    annotate_fake_review_signals,
    export_annotation_csv,
    select_multitask_dataset,
)


def _save_pattern_img(path: Path, bg: tuple[int, int, int], rect_box: tuple[int, int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (64, 64), color=bg)
    draw = ImageDraw.Draw(im)
    draw.rectangle(rect_box, fill=(255, 255, 255))
    im.save(path, format="JPEG")


def test_fake_review_signals_and_phash(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    _save_pattern_img(img_dir / "ad1.jpg", (20, 40, 180), (10, 10, 50, 50))
    _save_pattern_img(img_dir / "ad2.jpg", (180, 30, 30), (5, 25, 60, 40))
    # Duplicate review image across 2 reviews
    _save_pattern_img(img_dir / "rev_dup1.jpg", (30, 160, 40), (15, 5, 45, 55))
    _save_pattern_img(img_dir / "rev_dup2.jpg", (30, 160, 40), (15, 5, 45, 55))
    # Review image copying ad1
    _save_pattern_img(img_dir / "rev_copy_ad.jpg", (20, 40, 180), (10, 10, 50, 50))
    # Normal distinct image
    _save_pattern_img(img_dir / "rev_ok.jpg", (200, 180, 50), (0, 0, 20, 63))

    records = [
        {
            "review_id": "r1",
            "product_id": "p1",
            "shop_id": "s1",
            "user_hash": "u1",
            "rating": 5,
            "raw_comment": "Hình ảnh chỉ mang tính chất nhận xu, sản phẩm đẹp lắm mọi người ơi",
            "clean_review_text": "sản phẩm đẹp lắm mọi người ơi",
            "comment_date": "2024-01-01T10:00:00Z",
            "matched_ad_image": "ad1.jpg",
            "primary_review_image": "rev_dup1.jpg",
            "is_inconsistency_candidate": False,
            "candidate_reasons": [],
            "split_by_shop": "train",
        },
        {
            "review_id": "r2",
            "product_id": "p1",
            "shop_id": "s1",
            "user_hash": "u2",
            "rating": 5,
            "raw_comment": "sản phẩm đẹp lắm mọi người ơi",
            "clean_review_text": "sản phẩm đẹp lắm mọi người ơi",
            "comment_date": "2024-01-01T10:05:00Z",
            "matched_ad_image": "ad1.jpg",
            "primary_review_image": "rev_dup2.jpg",
            "is_inconsistency_candidate": False,
            "candidate_reasons": [],
            "split_by_shop": "train",
        },
        {
            "review_id": "r3",
            "product_id": "p1",
            "shop_id": "s1",
            "user_hash": "u3",
            "rating": 5,
            "raw_comment": "Áo mỏng dính khác ảnh nhưng vẫn cho 5 sao",
            "clean_review_text": "Áo mỏng dính khác ảnh nhưng vẫn cho 5 sao",
            "comment_date": "2024-01-01T10:10:00Z",
            "matched_ad_image": "ad1.jpg",
            "primary_review_image": "rev_copy_ad.jpg",
            "is_inconsistency_candidate": True,
            "candidate_reasons": ["negative_text"],
            "split_by_shop": "train",
        },
        {
            "review_id": "r4",
            "product_id": "p2",
            "shop_id": "s2",
            "user_hash": "u4",
            "rating": 4,
            "raw_comment": "Vải mặc ổn trong tầm giá, đường may chắc chắn.",
            "clean_review_text": "Vải mặc ổn trong tầm giá, đường may chắc chắn.",
            "comment_date": "2024-01-02T12:00:00Z",
            "matched_ad_image": "ad2.jpg",
            "primary_review_image": "rev_ok.jpg",
            "is_inconsistency_candidate": False,
            "candidate_reasons": [],
            "split_by_shop": "val",
        },
    ]

    enriched = annotate_fake_review_signals(records, images_dir=img_dir)
    by_id = {r["review_id"]: r for r in enriched}

    assert "coin_or_irrelevant_media" in by_id["r1"]["fake_review_reasons"]
    assert "dup_review_text" in by_id["r1"]["fake_review_reasons"]
    assert "dup_review_image_phash" in by_id["r1"]["fake_review_reasons"]
    assert "burst_5star_30min" in by_id["r1"]["fake_review_reasons"]
    assert "review_copies_ad_image_phash" in by_id["r3"]["fake_review_reasons"]
    assert "rating5_vs_neg_text_or_tag" in by_id["r3"]["fake_review_reasons"]
    assert by_id["r3"]["silver_misleading_desc"] == 1
    assert not by_id["r4"]["is_fake_review_candidate"]
    assert by_id["r4"]["silver_misleading_desc"] == 0

    # Happy 5-star review mentioning "mỏng mát" with tag "đúng mô tả" must NOT trigger silver_misleading_desc
    happy_check = annotate_fake_review_signals(
        [
            {
                "review_id": "r_happy",
                "product_id": "p9",
                "shop_id": "s9",
                "user_hash": "u9",
                "rating": 5,
                "raw_comment": "Áo tuy mỏng mát nhưng chống nắng tốt lắm nha",
                "clean_review_text": "Áo tuy mỏng mát nhưng chống nắng tốt lắm nha",
                "structured_tags": {"dung_voi_mo_ta": "đúng mô tả", "chat_lieu": "vải mỏng mát"},
                "is_inconsistency_candidate": True,
                "candidate_reasons": ["negative_tag"],
                "split_by_shop": "val",
            }
        ],
        images_dir=None,
    )[0]
    assert happy_check["silver_misleading_desc"] == 0

    selected, summary = select_multitask_dataset(enriched, balanced_review_ids={"r1", "r4"}, target_total=4)
    assert len(selected) == 4
    assert summary["shop_leakage_count"] == 0
    assert summary["product_leakage_count"] == 0

    csv_out = tmp_path / "val.csv"
    count = export_annotation_csv([r for r in selected if r["split_by_shop"] == "val"], csv_out)
    assert count == 1
    assert csv_out.exists()


def test_labeling_tool_app_saves_labels(tmp_path: Path) -> None:
    from scripts.labeling_tool import LabelUpdate, create_labeling_app

    img_dir = tmp_path / "images"
    _save_pattern_img(img_dir / "ad.jpg", (10, 20, 30), (10, 10, 40, 40))
    _save_pattern_img(img_dir / "rev.jpg", (50, 60, 70), (20, 20, 50, 50))

    csv_path = tmp_path / "ann.csv"
    export_annotation_csv(
        [
            {
                "split_by_shop": "val",
                "review_id": "rev_999",
                "product_id": "prod_1",
                "shop_id": "shop_1",
                "sub_category": "ThoiTrangNu",
                "product_name": "Váy mẫu",
                "purchased_variant_primary": "M",
                "rating": 5,
                "structured_tags": {},
                "clean_review_text": "Ảnh chỉ mang tính chất nhận xu",
                "matched_ad_image": "ad.jpg",
                "primary_review_image": "rev.jpg",
                "is_fake_review_candidate": True,
                "fake_review_reasons": ["coin_or_irrelevant_media"],
                "is_inconsistency_candidate": False,
                "candidate_reasons": [],
                "review_img_dup_cluster_size": 1,
                "ad_rev_phash_dist": 24,
                "label_source": "pending_gold",
            }
        ],
        csv_path,
    )

    app = create_labeling_app(csv_path, img_dir)
    endpoints = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
    assert "/" in endpoints and "/api/items" in endpoints and "/api/label" in endpoints

    save_res = endpoints["/api/label"](
        LabelUpdate(review_id="rev_999", is_fake_review=1, is_misleading_desc=0, annotator_note="Nhận xu")
    )
    assert save_res["status"] == "saved"
    assert "gold_human" in csv_path.read_text(encoding="utf-8-sig")

