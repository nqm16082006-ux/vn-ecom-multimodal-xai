"""Unit tests for teammate kit packaging, Cohen's Kappa calculation, and Gold label merging."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

from PIL import Image

from src.preprocessing.fake_review_enricher import ANNOTATION_COLUMNS, export_annotation_csv
from src.preprocessing.gold_sync import (
    compute_cohens_kappa,
    merge_gold_labels_into_processed,
    pack_teammate_kit,
)


def _make_img(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color=color).save(path, format="JPEG")


def test_cohens_kappa_computation() -> None:
    perfect = compute_cohens_kappa([0, 1, 0, 1, 0], [0, 1, 0, 1, 0])
    assert perfect["kappa"] == 1.0
    assert perfect["agreement_pct"] == 100.0

    partial = compute_cohens_kappa([0, 0, 0, 1, 1, 1, 0, 1], [0, 0, 0, 1, 1, 0, 0, 1])
    assert 0.70 <= partial["kappa"] <= 0.80
    assert partial["disagree_count"] == 1


def test_pack_teammate_kit_and_merge_gold(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    _make_img(img_dir / "ProductImages/p1/ad1.jpg", (10, 20, 30))
    _make_img(img_dir / "ReviewImages/p1/r1/rev1.jpg", (40, 50, 60))
    _make_img(img_dir / "ProductImages/p2/ad2.jpg", (70, 80, 90))
    _make_img(img_dir / "ReviewImages/p2/r2/rev2.jpg", (100, 110, 120))
    _make_img(img_dir / "ReviewImages/unused/u.jpg", (200, 200, 200))

    val_records = [
        {
            "split_by_shop": "val",
            "review_id": "v1",
            "product_id": "p1",
            "shop_id": "s1",
            "sub_category": "ThoiTrangNu",
            "product_name": "Áo mẫu",
            "purchased_variant_primary": "M",
            "rating": 5,
            "structured_tags": {},
            "clean_review_text": "Ảnh nhận xu",
            "matched_ad_image": "ProductImages/p1/ad1.jpg",
            "primary_review_image": "ReviewImages/p1/r1/rev1.jpg",
            "is_fake_review_candidate": True,
            "fake_review_reasons": ["coin_or_irrelevant_media"],
            "is_inconsistency_candidate": False,
            "candidate_reasons": [],
            "review_img_dup_cluster_size": 1,
            "ad_rev_phash_dist": 20,
            "is_fake_review": 1,
            "is_misleading_desc": 0,
            "annotator_note": "Nhận xu",
            "label_source": "gold_human",
        }
    ]
    test_records = [
        {
            "split_by_shop": "test",
            "review_id": "t1",
            "product_id": "p2",
            "shop_id": "s2",
            "sub_category": "Electronic",
            "product_name": "Tai nghe",
            "purchased_variant_primary": "Đen",
            "rating": 1,
            "structured_tags": {},
            "clean_review_text": "Hỏng không lên nguồn",
            "matched_ad_image": "ProductImages/p2/ad2.jpg",
            "primary_review_image": "ReviewImages/p2/r2/rev2.jpg",
            "is_fake_review_candidate": False,
            "fake_review_reasons": [],
            "is_inconsistency_candidate": True,
            "candidate_reasons": ["low_rating"],
            "review_img_dup_cluster_size": 1,
            "ad_rev_phash_dist": 30,
            "is_fake_review": None,
            "is_misleading_desc": None,
            "label_source": "pending_gold",
        }
    ]

    val_csv = tmp_path / "annotation_val_multitask.csv"
    test_csv = tmp_path / "annotation_test_multitask.csv"
    export_annotation_csv(val_records, val_csv)
    export_annotation_csv(test_records, test_csv)

    zip_path = tmp_path / "teammate_test_kit.zip"
    pack_rep = pack_teammate_kit(
        test_csv=test_csv,
        val_csv=val_csv,
        images_dir=img_dir,
        output_zip=zip_path,
        kappa_samples=1,
    )
    assert pack_rep["missing_images"] == 0
    assert pack_rep["packed_images"] == 4
    assert pack_rep["kappa_shared_rows"] == 1

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "HUONG_DAN_DONG_DOI.txt" in names
        assert "annotation_test_multitask.csv" in names
        assert "annotation_kappa_shared.csv" in names
        assert "images/ReviewImages/unused/u.jpg" not in names

    # Simulate teammate completing test_csv and kappa_csv
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir()
    (proc_dir / "val.jsonl").write_text(json.dumps(val_records[0], ensure_ascii=False) + "\n", encoding="utf-8")
    (proc_dir / "test.jsonl").write_text(json.dumps(test_records[0], ensure_ascii=False) + "\n", encoding="utf-8")

    test_done_csv = tmp_path / "test_done.csv"
    with test_done_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ANNOTATION_COLUMNS)
        w.writeheader()
        row = {col: "" for col in ANNOTATION_COLUMNS}
        row.update({"review_id": "t1", "is_fake_review": "0", "is_misleading_desc": "1", "annotator_note": "Lỗi"})
        w.writerow(row)

    kappa_done_csv = tmp_path / "kappa_done.csv"
    with kappa_done_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ANNOTATION_COLUMNS)
        w.writeheader()
        row = {col: "" for col in ANNOTATION_COLUMNS}
        row.update({"review_id": "v1", "is_fake_review": "1", "is_misleading_desc": "0"})
        w.writerow(row)

    merge_rep = merge_gold_labels_into_processed(
        val_csv=val_csv,
        test_csv=test_done_csv,
        processed_dir=proc_dir,
        kappa_teammate_csv=kappa_done_csv,
        strict_complete=True,
    )
    assert merge_rep["splits"]["test"]["gold_merged"] == 1
    assert merge_rep["inter_annotator_kappa"]["is_fake_review"]["kappa"] == 1.0
    updated_t = json.loads((proc_dir / "test.jsonl").read_text(encoding="utf-8").strip())
    assert updated_t["is_misleading_desc"] == 1
    assert updated_t["label_source"] == "gold_human"
