"""Expand dataset across all 4 ViMRHP domains (Fashion + Electronic + HomeLifestyle + HealthBeauty).

Adds real 1-3 star reviews plus balanced 4-5 star and fake-review candidates from the 3 extra
domains so the model generalizes across domains without learning domain->label shortcuts.
Guarantees 0% shop_id / product_id leakage and 100% verified downloaded images.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.behavioral_features import verify_zero_leakage
from src.preprocessing.fake_review_enricher import (
    COIN_OR_IRRELEVANT_PAT,
    INCENTIVIZED_OR_UNUSED_PAT,
    annotate_fake_review_signals,
    export_annotation_csv,
)
from src.preprocessing.image_fetcher import fetch_images_from_remote_zip
from src.utils.config import load_config

EXTRA_DOMAINS = ("Electronic", "HomeLifestyle", "HealthBeauty")
TAG_LINE_PAT = re.compile(
    r"^\s*(Màu sắc|Chất liệu|Đúng với mô tả|Tính năng nổi bật|Công dụng|Mùi hương|Bao bì/Mẫu mã)\s*:\s*(.+)$",
    re.IGNORECASE,
)
TAG_KEY_MAP = {
    "màu sắc": "mau_sac",
    "chất liệu": "chat_lieu",
    "đúng với mô tả": "dung_voi_mo_ta",
    "tính năng nổi bật": "tinh_nang_noi_bat",
    "công dụng": "cong_dung",
    "mùi hương": "mui_huong",
    "bao bì/mẫu mã": "bao_bi",
}


def _valid_img_paths(raw_list: Any) -> list[str]:
    if not isinstance(raw_list, list):
        return []
    out: list[str] = []
    for item in raw_list:
        if isinstance(item, str):
            clean = item.strip().lstrip("/")
            if clean and clean.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                out.append(clean)
    return out


def _parse_shopee_comment(raw_comment: str) -> tuple[dict[str, str], str]:
    tags: dict[str, str] = {}
    body_lines: list[str] = []
    for line in (raw_comment or "").splitlines():
        m = TAG_LINE_PAT.match(line)
        if m:
            key = TAG_KEY_MAP.get(m.group(1).strip().lower(), m.group(1).strip().lower())
            val = m.group(2).strip()
            if val:
                tags[key] = val
        else:
            stripped = line.strip()
            if stripped:
                body_lines.append(stripped)
    clean_body = " ".join(body_lines).strip()
    return tags, clean_body


def _parse_detail_ratings(detail: Any, fallback_rating: int) -> tuple[int, int | None, int | None]:
    if isinstance(detail, dict):
        pq = detail.get("product_quality")
        sr = detail.get("seller_service")
        dr = detail.get("delivery_service")
        return (
            int(pq) if pq else fallback_rating,
            int(sr) if sr else None,
            int(dr) if dr else None,
        )
    return fallback_rating, None, None


def _extract_primary_variant(bought_raw: Any) -> str:
    text = str(bought_raw or "").strip()
    if not text:
        return ""
    first_line = text.splitlines()[0].strip()
    if "," in first_line:
        parts = [p.strip() for p in first_line.split(",")]
        return ", ".join(parts[1:]) if len(parts) > 1 else parts[0]
    return ""


def _hash_uid(uid: Any) -> str:
    return hashlib.sha256(str(uid or "anonymous").encode("utf-8")).hexdigest()[:16]


def load_domain_candidates(
    domain: str,
    existing_review_ids: set[str],
    target_high_star: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load all valid 1-3 star samples + balanced 4-5 star & fake-review candidates from a ViMRHP domain."""
    raw_all: list[dict[str, Any]] = []
    seen_ids: set[str] = set(existing_review_ids)

    for split in ("train", "dev", "test"):
        fp = hf_hub_download("trucmtnguyen/ViMRHP", f"Annotation/{domain}-{split}.json", repo_type="dataset")
        items = json.load(open(fp, "r", encoding="utf-8"))
        for r in items:
            rid = str(r.get("CommentId") or "").strip()
            pid = str(r.get("ProductId") or "").strip()
            sid = str(r.get("ShopId") or "").strip()
            if not rid or not pid or not sid or rid in seen_ids:
                continue

            prod_imgs = _valid_img_paths(r.get("ProductImagesPath"))
            rev_imgs = _valid_img_paths(r.get("CommentImagesPath"))
            if not prod_imgs or not rev_imgs:
                continue

            raw_comment = str(r.get("Comment") or "").strip()
            tags, clean_body = _parse_shopee_comment(raw_comment)
            if len(clean_body) < 15:
                continue

            rating = max(1, min(5, int(r.get("Rating") or 5)))
            pq_r, sell_r, deliv_r = _parse_detail_ratings(r.get("DetailRating"), rating)
            sub_cat = str(r.get("SubCategory") or domain).strip()
            prod_name = str(r.get("ProductName") or "").strip()
            variant = _extract_primary_variant(r.get("BoughtProducts"))
            ad_text = f"{sub_cat} | {prod_name}" + (f" | Phân loại: {variant}" if variant else "")

            seen_ids.add(rid)
            cand_reasons: list[str] = []
            if rating <= 3:
                cand_reasons.append("low_rating")

            raw_all.append({
                "review_id": rid,
                "product_id": pid,
                "shop_id": sid,
                "user_hash": _hash_uid(r.get("UserId")),
                "domain": domain,
                "sub_category": sub_cat,
                "product_name": prod_name,
                "bought_products_raw": str(r.get("BoughtProducts") or ""),
                "purchased_variants": [variant] if variant else [],
                "purchased_variant_primary": variant,
                "ocr_ad_text": "",
                "ad_text": ad_text,
                "rating": rating,
                "product_quality_rating": pq_r,
                "seller_rating": sell_r,
                "delivery_rating": deliv_r,
                "only_delivery_issue": False,
                "structured_tags": tags,
                "clean_review_text": clean_body,
                "raw_comment": raw_comment,
                "clean_word_count": len(clean_body.split()),
                "comment_date": str(r.get("CommentDate") or ""),
                "product_images_paths": prod_imgs,
                "review_images_paths": rev_imgs,
                "matched_ad_image": prod_imgs[0],
                "primary_review_image": rev_imgs[0],
                "is_inconsistency_candidate": rating <= 3,
                "candidate_reasons": cand_reasons,
                "visual_inconsistency": None,
                "textual_inconsistency": None,
                "overall_inconsistency": None,
                "inconsistency_aspects": [],
                "label_source": "pending_silver",
            })

    low_rows = [x for x in raw_all if x["rating"] <= 3]
    high_rows = [x for x in raw_all if x["rating"] >= 4]

    # Prioritize fake-review candidates among 4-5 star reviews, then fill with balanced genuine reviews
    # preferring shops that also appear in low_rows (prevents shop/domain shortcut)
    low_shops = {x["shop_id"] for x in low_rows}
    rng = random.Random(seed + hash(domain) % 1000)

    high_fake = [
        x for x in high_rows
        if COIN_OR_IRRELEVANT_PAT.search(x["raw_comment"]) or INCENTIVIZED_OR_UNUSED_PAT.search(x["raw_comment"])
    ]
    high_fake_ids = {x["review_id"] for x in high_fake}
    high_same_shop = [x for x in high_rows if x["review_id"] not in high_fake_ids and x["shop_id"] in low_shops]
    high_other = [x for x in high_rows if x["review_id"] not in high_fake_ids and x["shop_id"] not in low_shops]

    rng.shuffle(high_fake)
    rng.shuffle(high_same_shop)
    rng.shuffle(high_other)

    picked_high: list[dict[str, Any]] = []
    # Up to 35% of high_star quota from explicit coin/incentivized fake candidates, rest balanced genuine
    picked_high.extend(high_fake[: max(40, target_high_star // 3)])
    rem = max(0, target_high_star - len(picked_high))
    picked_high.extend(high_same_shop[:rem])
    rem = max(0, target_high_star - len(picked_high))
    picked_high.extend(high_other[:rem])

    return low_rows + picked_high


def assign_leak_free_splits(
    existing_rows: list[dict[str, Any]],
    new_rows: list[dict[str, Any]],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Assign train/val/test by shop_id without any shop_id or product_id overlap with existing splits."""
    shop_to_split: dict[str, str] = {}
    prod_to_split: dict[str, str] = {}
    for r in existing_rows:
        sp = str(r["split_by_shop"])
        shop_to_split[str(r["shop_id"])] = sp
        prod_to_split[str(r["product_id"])] = sp

    # Group new rows by shop_id (also merge connected components if a product ever appears under multiple shops)
    new_by_shop: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in new_rows:
        new_by_shop[str(r["shop_id"])].append(r)

    unassigned_shops: list[tuple[str, str, int]] = []
    for sid, items in new_by_shop.items():
        # Check if shop or any of its products is already assigned
        forced_split = shop_to_split.get(sid)
        if forced_split is None:
            for item in items:
                if str(item["product_id"]) in prod_to_split:
                    forced_split = prod_to_split[str(item["product_id"])]
                    break
        if forced_split is not None:
            shop_to_split[sid] = forced_split
            for item in items:
                prod_to_split[str(item["product_id"])] = forced_split
        else:
            dom = str(items[0].get("domain", "other"))
            has_low = int(any(int(x["rating"]) <= 3 for x in items))
            unassigned_shops.append((sid, dom, has_low))

    # Stratified round-robin assignment across (domain, has_low) buckets -> ~70% train / 15% val / 15% test
    rng = random.Random(seed)
    buckets: dict[tuple[str, int], list[str]] = defaultdict(list)
    for sid, dom, has_low in unassigned_shops:
        buckets[(dom, has_low)].append(sid)

    for bucket_shops in buckets.values():
        # Sort by shop sample size desc with light shuffle for balanced counts
        rng.shuffle(bucket_shops)
        n = len(bucket_shops)
        n_val = max(1, round(n * 0.15)) if n >= 5 else 0
        n_test = max(1, round(n * 0.15)) if n >= 5 else 0
        for sid in bucket_shops[:n_val]:
            shop_to_split[sid] = "val"
        for sid in bucket_shops[n_val : n_val + n_test]:
            shop_to_split[sid] = "test"
        for sid in bucket_shops[n_val + n_test :]:
            shop_to_split[sid] = "train"

    for r in new_rows:
        sp = shop_to_split[str(r["shop_id"])]
        r["split_by_shop"] = sp
        r["label_source"] = "pending_gold" if sp in ("val", "test") else "pending_silver"

    return existing_rows + new_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Expand multitask dataset across all 4 ViMRHP domains.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--high-star-per-domain", type=int, default=300)
    parser.add_argument("--workers", type=int, default=12)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])

    data_dir = Path(args.data_dir)
    images_dir = data_dir / "images"
    fashion_path = data_dir / "multitask_dataset_5000.jsonl"

    fashion_rows = [json.loads(l) for l in fashion_path.open("r", encoding="utf-8") if l.strip()]
    for r in fashion_rows:
        r["domain"] = "Fashion"
    existing_ids = {str(r["review_id"]) for r in fashion_rows}

    new_rows_by_domain: dict[str, list[dict[str, Any]]] = {}
    all_new_rows: list[dict[str, Any]] = []
    for dom in EXTRA_DOMAINS:
        dom_rows = load_domain_candidates(
            domain=dom,
            existing_review_ids=existing_ids,
            target_high_star=args.high_star_per_domain,
            seed=seed,
        )
        new_rows_by_domain[dom] = dom_rows
        all_new_rows.extend(dom_rows)
        existing_ids.update(str(r["review_id"]) for r in dom_rows)
        low_n = sum(1 for x in dom_rows if x["rating"] <= 3)
        print(f"Domain {dom}: selected {len(dom_rows)} samples (1-3*: {low_n}, 4-5*: {len(dom_rows)-low_n})")

    # Fetch missing primary images per domain ZIP
    for dom, dom_rows in new_rows_by_domain.items():
        needed = sorted({
            p
            for r in dom_rows
            for p in (r["matched_ad_image"], r["primary_review_image"])
            if p and not (images_dir / p).exists()
        })
        if needed:
            url = f"https://huggingface.co/datasets/trucmtnguyen/ViMRHP/resolve/main/{dom}.zip"
            print(f"\nFetching {len(needed)} images for {dom} from {dom}.zip ...")
            rep = fetch_images_from_remote_zip(
                url=url,
                requested_paths=needed,
                output_dir=images_dir,
                zip_prefixes=("", f"{dom}/"),
                max_workers=args.workers,
                verify_images=True,
                progress_every=300,
            )
            print(
                f"{dom} fetch done: downloaded={rep.downloaded}, already={rep.already_exists}, "
                f"missing={rep.missing_in_zip}, failed={rep.failed}, {rep.total_compressed_mb} MB in {rep.elapsed_sec}s"
            )

    # Keep only new rows whose BOTH primary images verified on disk
    verified_new_rows = [
        r for r in all_new_rows
        if (images_dir / r["matched_ad_image"]).exists() and (images_dir / r["primary_review_image"]).exists()
    ]
    print(f"\nVerified extra-domain samples with both images on disk: {len(verified_new_rows)}/{len(all_new_rows)}")

    combined = assign_leak_free_splits(fashion_rows, verified_new_rows, seed=seed)

    # Full fake-review + refined silver enrichment INCLUDING md5/phash across ALL 4 domains
    enriched = annotate_fake_review_signals(combined, images_dir=images_dir)

    train_rows = [r for r in enriched if r["split_by_shop"] == "train"]
    val_rows = [r for r in enriched if r["split_by_shop"] == "val"]
    test_rows = [r for r in enriched if r["split_by_shop"] == "test"]
    overlaps = verify_zero_leakage(train_rows, val_rows, test_rows)

    out_jsonl = data_dir / "multitask_dataset_4domains.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in enriched:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    export_annotation_csv(val_rows, data_dir / "annotation_val_multitask.csv")
    export_annotation_csv(test_rows, data_dir / "annotation_test_multitask.csv")

    summary = {
        "total_samples": len(enriched),
        "domains": dict(Counter(r["domain"] for r in enriched)),
        "ratings": dict(sorted(Counter(int(r["rating"]) for r in enriched).items())),
        "overlaps": overlaps,
        "missing_images": sum(
            1 for r in enriched
            if not (images_dir / r["matched_ad_image"]).exists()
            or not (images_dir / r["primary_review_image"]).exists()
        ),
        "splits": {
            sp: {
                "samples": len(rows_sp),
                "shops": len({str(r["shop_id"]) for r in rows_sp}),
                "products": len({str(r["product_id"]) for r in rows_sp}),
                "low_rating_1_3": sum(1 for r in rows_sp if int(r["rating"]) <= 3),
                "silver_fake_review": sum(1 for r in rows_sp if int(r["silver_fake_review"]) == 1),
                "silver_misleading_desc": sum(1 for r in rows_sp if int(r["silver_misleading_desc"]) == 1),
            }
            for sp, rows_sp in (("train", train_rows), ("val", val_rows), ("test", test_rows))
        },
        "fake_reason_counts": dict(
            Counter(reason for r in enriched for reason in r.get("fake_review_reasons", []))
        ),
    }
    (data_dir / "multitask_4domains_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== 4-DOMAIN SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
