"""Build 5,000-sample dual-task dataset (fake review + misleading description) with image hashing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.fake_review_enricher import (
    annotate_fake_review_signals,
    export_annotation_csv,
    select_multitask_dataset,
)
from src.preprocessing.image_fetcher import fetch_images_from_remote_zip
from src.utils.config import load_config

DEFAULT_FASHION_ZIP_URL = (
    "https://huggingface.co/datasets/trucmtnguyen/ViMRHP/resolve/main/Fashion.zip"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enrich dataset with fake-review signals, fetch missing images, and export annotation CSVs."
    )
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory containing fashion_*.jsonl & images/")
    parser.add_argument("--target-total", type=int, default=5000, help="Target total samples (default: 5000)")
    parser.add_argument("--fetch-missing-images", action="store_true", help="Download any missing images from Fashion.zip")
    parser.add_argument("--workers", type=int, default=12, help="Download concurrency")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])

    data_dir = Path(args.data_dir)
    images_dir = data_dir / "images"
    all_path = data_dir / "fashion_all_clean.jsonl"
    bal_path = data_dir / "fashion_balanced.jsonl"

    all_rows = [json.loads(line) for line in all_path.open("r", encoding="utf-8") if line.strip()]
    bal_ids = {
        str(json.loads(line)["review_id"])
        for line in bal_path.open("r", encoding="utf-8")
        if line.strip()
    }

    # Pass 1: text & behavioral fake-review signals on full 10,309 pool so global duplicate/burst counts are accurate
    annotated_all = annotate_fake_review_signals(all_rows, images_dir=None)
    selected, pass1_summary = select_multitask_dataset(
        annotated_all,
        balanced_review_ids=bal_ids,
        target_total=args.target_total,
        seed=seed,
    )

    # Check which primary images are missing on disk
    needed_imgs: set[str] = set()
    for rec in selected:
        for key in ("matched_ad_image", "primary_review_image"):
            rel = str(rec.get(key) or "").strip()
            if rel and not (images_dir / rel).exists():
                needed_imgs.add(rel)

    extra_paths_file = data_dir / "needed_extra_image_paths.txt"
    extra_paths_file.write_text("\n".join(sorted(needed_imgs)) + ("\n" if needed_imgs else ""), encoding="utf-8")
    print(f"Selected {len(selected)} samples | Missing primary images to fetch: {len(needed_imgs)}")

    if needed_imgs and args.fetch_missing_images:
        fetch_report = fetch_images_from_remote_zip(
            url=DEFAULT_FASHION_ZIP_URL,
            requested_paths=sorted(needed_imgs),
            output_dir=images_dir,
            max_workers=args.workers,
            verify_images=True,
        )
        print(
            f"Fetched extra images: downloaded={fetch_report.downloaded}, "
            f"failed={fetch_report.failed}, missing_in_zip={fetch_report.missing_in_zip}"
        )

    # Pass 2: recompute full signals INCLUDING md5/phash across all 5,000 downloaded images
    # Note: preserve global text/burst counts from Pass 1 while adding image phash/md5 on selected
    selected_with_img = annotate_fake_review_signals(selected, images_dir=images_dir)

    # Preserve any global text/burst reasons that were detected on the 10,309 pool
    pass1_by_id = {str(r["review_id"]): r for r in selected}
    for rec in selected_with_img:
        prev = pass1_by_id[str(rec["review_id"])]
        merged_reasons = sorted(set(prev.get("fake_review_reasons", [])) | set(rec.get("fake_review_reasons", [])))
        rec["fake_review_reasons"] = merged_reasons
        rec["is_fake_review_candidate"] = len(merged_reasons) > 0
        strong_set = {
            "coin_or_irrelevant_media",
            "incentivized_or_unused",
            "dup_review_text",
            "dup_review_image_phash",
            "review_copies_ad_image_phash",
            "burst_5star_30min",
        }
        rec["is_strong_fake_candidate"] = any(x in strong_set for x in merged_reasons)
        rec["silver_fake_review"] = 1 if rec["is_strong_fake_candidate"] else 0

    # Recompute final summary cleanly while preserving Pass 1 provenance counts
    _, final_summary = select_multitask_dataset(
        selected_with_img,
        balanced_review_ids={str(r["review_id"]) for r in selected_with_img},
        target_total=len(selected_with_img),
        seed=seed,
    )
    final_summary["from_fashion_balanced"] = pass1_summary["from_fashion_balanced"]
    final_summary["added_extra_fake_candidates"] = pass1_summary["added_extra_fake_candidates"]
    final_summary["added_extra_train_clean"] = pass1_summary["added_extra_train_clean"]
    final_summary["missing_primary_images_after_run"] = sum(
        1
        for r in selected_with_img
        if not (images_dir / r["matched_ad_image"]).exists()
        or not (images_dir / r["primary_review_image"]).exists()
    )

    out_jsonl = data_dir / f"multitask_dataset_{len(selected_with_img)}.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in selected_with_img:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    val_rows = [r for r in selected_with_img if r.get("split_by_shop") == "val"]
    test_rows = [r for r in selected_with_img if r.get("split_by_shop") == "test"]
    export_annotation_csv(val_rows, data_dir / "annotation_val_multitask.csv")
    export_annotation_csv(test_rows, data_dir / "annotation_test_multitask.csv")

    summary_path = data_dir / "multitask_summary.json"
    summary_path.write_text(json.dumps(final_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Đã xuất: {out_jsonl.name} ({len(selected_with_img)} mẫu)")
    print(f"Đã xuất CSV gán nhãn 2 vế: annotation_val_multitask.csv ({len(val_rows)}), annotation_test_multitask.csv ({len(test_rows)})")
    print("Thống kê dấu hiệu đánh giá ảo:", final_summary["fake_reason_counts"])
    print("Thống kê theo tập:", json.dumps(final_summary["splits"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
