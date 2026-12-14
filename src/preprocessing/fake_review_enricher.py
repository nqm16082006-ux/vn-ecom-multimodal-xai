"""Fake-review signal detection, image phash/md5 deduplication, and multitask dataset enrichment."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
from PIL import Image

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

COIN_OR_IRRELEVANT_PAT = re.compile(
    r"nhận xu|nhan xu|lấy xu|lay xu|kiếm xu|kiem xu|mang tính chất|minh họa|minh hoa|"
    r"tính chất nhận|ảnh chỉ mang|video chỉ mang|hình ảnh không liên quan|ảnh không liên quan|"
    r"lời bài hát|copy cho đủ|viết cho đủ",
    re.IGNORECASE,
)

INCENTIVIZED_OR_UNUSED_PAT = re.compile(
    r"xin đánh giá|xin 5 sao|tặng xu|hoàn xu|đánh giá 5 sao để|cho 5 sao để|"
    r"chưa dùng|chưa thử|chưa mở|chưa mặc thử|đánh giá lấy xu",
    re.IGNORECASE,
)

REPEATED_CHAR_PAT = re.compile(r"(.)\1{5,}")

EXPLICIT_MISMATCH_PAT = re.compile(
    r"không giống hình|ko giống hình|k giống hình|không giống ảnh|ko giống ảnh|k giống ảnh|"
    r"khác hình|khác ảnh|khác xa ảnh|khác mô tả|không đúng mô tả|ko đúng mô tả|k đúng mô tả|"
    r"sai với mô tả|sai mô tả|treo đầu dê|lừa đảo|hàng giả|hàng nhái|giao sai|gửi sai|"
    r"gửi nhầm|giao nhầm|bị rách|bung chỉ|bong tróc|mùi nhựa|đứng kim|không hoạt động|"
    r"ko hoạt động|bị hỏng|hư hỏng|bị lỗi|hàng lỗi|không lên nguồn|ko lên nguồn|không sáng|"
    r"sai màu|sai size|thiếu phụ kiện|thiếu hàng|bị vỡ|bị bể",
    re.IGNORECASE,
)

AFFIRM_MATCH_TAG_PAT = re.compile(
    r"^(?:đúng|chuẩn|ok|oke|y hình|giống hình|đúng mô tả|đúng với mô tả|cx đúng|cũng đúng|tốt|rất đúng)$",
    re.IGNORECASE,
)

DELIVERY_ONLY_PAT = re.compile(r"giao hàng chậm|shipper|vận chuyển chậm|đóng gói móp|hộp móp", re.IGNORECASE)


def normalize_review_text(text: str | None) -> str:
    """Lowercase and collapse whitespace for exact/near text duplicate counting."""
    return " ".join((text or "").lower().split())


def compute_image_hashes(image_path: Path) -> tuple[str | None, str | None]:
    """Compute (md5_hex, phash_hex) for an image file; return (None, None) on error."""
    if not image_path.exists() or image_path.stat().st_size == 0:
        return None, None
    try:
        raw = image_path.read_bytes()
        md5_hex = hashlib.md5(raw).hexdigest()
        with Image.open(image_path) as im:
            phash_hex = str(imagehash.phash(im.convert("RGB")))
        return md5_hex, phash_hex
    except Exception:
        return None, None


def phash_distance(hash_a: str | None, hash_b: str | None) -> int | None:
    """Compute Hamming distance between two hex perceptual hashes."""
    if not hash_a or not hash_b:
        return None
    try:
        return imagehash.hex_to_hash(hash_a) - imagehash.hex_to_hash(hash_b)
    except Exception:
        return None


def detect_burst_5star_indices(
    records: list[dict[str, Any]],
    window_seconds: int = 1800,
    min_cluster_size: int = 3,
) -> set[int]:
    """Find indices of 5-star reviews occurring in short time bursts on the same product."""
    by_product: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        if int(rec.get("rating") or 0) != 5:
            continue
        date_str = str(rec.get("comment_date") or rec.get("timestamp") or "").strip()
        if not date_str:
            continue
        try:
            ts = datetime.fromisoformat(date_str.replace("Z", "+00:00")).timestamp()
            by_product[str(rec.get("product_id", ""))].append((ts, idx))
        except ValueError:
            continue

    burst_indices: set[int] = set()
    for items in by_product.values():
        items.sort(key=lambda pair: pair[0])
        left = 0
        for right in range(len(items)):
            while items[right][0] - items[left][0] > window_seconds:
                left += 1
            if right - left + 1 >= min_cluster_size:
                for k in range(left, right + 1):
                    burst_indices.add(items[k][1])
    return burst_indices


def annotate_fake_review_signals(
    records: list[dict[str, Any]],
    images_dir: Path | None = None,
    phash_dup_threshold: int = 4,
    burst_window_seconds: int = 1800,
    burst_min_cluster: int = 3,
    high_freq_user_threshold: int = 4,
) -> list[dict[str, Any]]:
    """Compute textual, behavioral, and image-hash fake-review signals for each record."""
    user_counts = Counter(str(r.get("user_hash") or "") for r in records if r.get("user_hash"))
    norm_texts = [normalize_review_text(r.get("clean_review_text") or r.get("review_text")) for r in records]
    text_counts = Counter(t for t in norm_texts if len(t) >= 12)
    burst_indices = detect_burst_5star_indices(
        records,
        window_seconds=burst_window_seconds,
        min_cluster_size=burst_min_cluster,
    )

    # Optional image hashing when images_dir is provided
    img_cache: dict[str, tuple[str | None, str | None]] = {}
    rev_md5_counts: Counter[str] = Counter()
    rev_phash_groups: dict[str, list[int]] = defaultdict(list)

    if images_dir is not None:
        for idx, rec in enumerate(records):
            for key in ("matched_ad_image", "primary_review_image"):
                rel = str(rec.get(key) or "").strip()
                if rel and rel not in img_cache:
                    img_cache[rel] = compute_image_hashes(images_dir / rel)
            rev_rel = str(rec.get("primary_review_image") or "").strip()
            rev_md5, rev_phash = img_cache.get(rev_rel, (None, None))
            if rev_md5:
                rev_md5_counts[rev_md5] += 1
            if rev_phash:
                rev_phash_groups[rev_phash].append(idx)

    # Fast vectorized perceptual duplicate detection across unique 64-bit phashes
    near_dup_indices: set[int] = set()
    phash_cluster_size: dict[int, int] = {}
    if rev_phash_groups:
        unique_phashes = list(rev_phash_groups.keys())
        if phash_dup_threshold > 0 and len(unique_phashes) > 1:
            byte_rows = np.array(
                [list(bytes.fromhex(h.zfill(16)[:16])) for h in unique_phashes],
                dtype=np.uint8,
            )
            # Chunked matrix XOR to keep RAM tiny (<50 MB even for 10k images)
            chunk_size = 512
            n_u = len(unique_phashes)
            for start in range(0, n_u, chunk_size):
                end = min(start + chunk_size, n_u)
                xor_block = np.bitwise_xor(byte_rows[start:end, None, :], byte_rows[None, :, :])
                dist_block = _POPCOUNT_LUT[xor_block].sum(axis=2)
                for local_i in range(end - start):
                    i = start + local_i
                    matches = np.flatnonzero(dist_block[local_i] <= phash_dup_threshold)
                    unique_members: set[int] = set()
                    for j in matches:
                        unique_members.update(rev_phash_groups[unique_phashes[int(j)]])
                    for m_idx in rev_phash_groups[unique_phashes[i]]:
                        phash_cluster_size[m_idx] = len(unique_members)
                        if len(unique_members) >= 2:
                            near_dup_indices.add(m_idx)
        else:
            for h_i, members in rev_phash_groups.items():
                sz = len(set(members))
                for m_idx in members:
                    phash_cluster_size[m_idx] = sz
                    if sz >= 2:
                        near_dup_indices.add(m_idx)

    enriched: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        item = dict(rec)
        raw_text = str(item.get("raw_comment") or item.get("review_text") or "")
        clean_text = str(item.get("clean_review_text") or item.get("review_text") or "")
        tn = norm_texts[idx]
        rating = int(item.get("rating") or 5)
        mismatch_reasons = list(item.get("candidate_reasons") or [])

        fake_reasons: list[str] = []
        if COIN_OR_IRRELEVANT_PAT.search(raw_text):
            fake_reasons.append("coin_or_irrelevant_media")
        if INCENTIVIZED_OR_UNUSED_PAT.search(raw_text):
            fake_reasons.append("incentivized_or_unused")
        if len(tn) >= 12 and text_counts[tn] >= 2:
            fake_reasons.append("dup_review_text")
        if REPEATED_CHAR_PAT.search(clean_text):
            fake_reasons.append("repeated_chars")
        if idx in burst_indices:
            fake_reasons.append("burst_5star_30min")
        if user_counts.get(str(item.get("user_hash") or ""), 0) >= high_freq_user_threshold:
            fake_reasons.append("high_freq_user")
        if rating == 5 and (
            "negative_text" in mismatch_reasons or "negative_tag" in mismatch_reasons
        ):
            fake_reasons.append("rating5_vs_neg_text_or_tag")

        ad_rel = str(item.get("matched_ad_image") or "").strip()
        rev_rel = str(item.get("primary_review_image") or "").strip()
        ad_md5, ad_phash = img_cache.get(ad_rel, (None, None))
        rev_md5, rev_phash = img_cache.get(rev_rel, (None, None))
        ad_rev_dist = phash_distance(ad_phash, rev_phash)

        if idx in near_dup_indices:
            fake_reasons.append("dup_review_image_phash")
        if ad_rev_dist is not None and ad_rev_dist <= phash_dup_threshold:
            fake_reasons.append("review_copies_ad_image_phash")

        direct_fake_signals = {
            "coin_or_irrelevant_media",
            "incentivized_or_unused",
            "dup_review_text",
            "dup_review_image_phash",
            "review_copies_ad_image_phash",
        }
        has_direct_fake = any(r in direct_fake_signals for r in fake_reasons)
        has_corroborated_burst = "burst_5star_30min" in fake_reasons and len(fake_reasons) >= 2
        has_strong_fake = has_direct_fake or has_corroborated_burst

        # Refined silver_misleading_desc to avoid false positives on happy 5-star reviews
        tags = item.get("structured_tags") or {}
        match_tag_val = str(tags.get("dung_voi_mo_ta", "")).strip() if isinstance(tags, dict) else ""
        tag_affirms_match = bool(match_tag_val and AFFIRM_MATCH_TAG_PAT.match(match_tag_val))
        tag_denies_match = bool(
            match_tag_val
            and any(k in match_tag_val.lower() for k in ("không", "ko", "sai", "khác", "kém", "tệ"))
        )
        explicit_mismatch_text = bool(EXPLICIT_MISMATCH_PAT.search(clean_text))
        only_delivery = bool(item.get("only_delivery_issue")) or (
            bool(DELIVERY_ONLY_PAT.search(clean_text)) and not explicit_mismatch_text and not tag_denies_match
        )
        if rating <= 3 and not only_delivery:
            silver_misleading = 1
        elif tag_denies_match or (explicit_mismatch_text and not tag_affirms_match):
            silver_misleading = 1
        else:
            silver_misleading = 0

        item["fake_review_reasons"] = fake_reasons
        item["is_fake_review_candidate"] = len(fake_reasons) > 0
        item["is_strong_fake_candidate"] = has_strong_fake
        item["review_text_dup_count"] = text_counts[tn] if len(tn) >= 12 else 1
        item["user_review_count"] = user_counts.get(str(item.get("user_hash") or ""), 1)
        item["review_img_md5"] = rev_md5 or ""
        item["review_img_phash"] = rev_phash or ""
        item["ad_img_phash"] = ad_phash or ""
        item["ad_rev_phash_dist"] = ad_rev_dist
        item["review_img_dup_cluster_size"] = phash_cluster_size.get(idx, 1 if rev_phash else 0)

        # Dual-task label placeholders (aligned with data/labeling_guide.md)
        item.setdefault("is_fake_review", None)
        item.setdefault("is_misleading_desc", item.get("overall_inconsistency"))
        item["silver_fake_review"] = 1 if has_strong_fake else 0
        item["silver_misleading_desc"] = silver_misleading

        enriched.append(item)

    return enriched


def select_multitask_dataset(
    all_records: list[dict[str, Any]],
    balanced_review_ids: set[str],
    target_total: int = 5000,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Expand balanced dataset with extra fake-review candidates and clean train fillers.

    Strictly preserves `split_by_shop` so 0% shop/product leakage occurs across splits.
    """
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    # 1. Always keep all existing balanced samples
    for rec in all_records:
        rid = str(rec["review_id"])
        if rid in balanced_review_ids:
            selected.append(rec)
            selected_ids.add(rid)

    # 2. Add all remaining strong fake-review candidates across train/val/test
    extra_fake_count = 0
    for rec in all_records:
        rid = str(rec["review_id"])
        if rid in selected_ids:
            continue
        if rec.get("is_strong_fake_candidate") or "repeated_chars" in (rec.get("fake_review_reasons") or []) or "high_freq_user" in (rec.get("fake_review_reasons") or []):
            # Keep pending_gold for val/test and pending_silver for train
            rec_copy = dict(rec)
            split = rec_copy.get("split_by_shop", "train")
            rec_copy["label_source"] = "pending_gold" if split in ("val", "test") else "pending_silver"
            selected.append(rec_copy)
            selected_ids.add(rid)
            extra_fake_count += 1

    # 3. Fill remaining quota up to target_total ONLY into `train` so val/test stay compact
    remaining_needed = max(0, target_total - len(selected))
    extra_train_clean = 0
    if remaining_needed > 0:
        train_pool = [
            rec
            for rec in all_records
            if str(rec["review_id"]) not in selected_ids and rec.get("split_by_shop") == "train"
        ]
        rng = random.Random(seed)
        rng.shuffle(train_pool)
        for rec in train_pool[:remaining_needed]:
            rec_copy = dict(rec)
            rec_copy["label_source"] = "pending_silver"
            selected.append(rec_copy)
            selected_ids.add(str(rec_copy["review_id"]))
            extra_train_clean += 1

    # Leakage verification across splits (shop_id AND product_id)
    shops_by_split: dict[str, set[str]] = defaultdict(set)
    prods_by_split: dict[str, set[str]] = defaultdict(set)
    split_stats: dict[str, dict[str, int]] = {}

    for rec in selected:
        sp = str(rec.get("split_by_shop", "unknown"))
        shops_by_split[sp].add(str(rec.get("shop_id", "")))
        prods_by_split[sp].add(str(rec.get("product_id", "")))

    for sp in ("train", "val", "test"):
        sp_rows = [r for r in selected if r.get("split_by_shop") == sp]
        split_stats[sp] = {
            "samples": len(sp_rows),
            "shops": len(shops_by_split[sp]),
            "products": len(prods_by_split[sp]),
            "misleading_candidates": sum(1 for r in sp_rows if r.get("is_inconsistency_candidate")),
            "fake_review_candidates": sum(1 for r in sp_rows if r.get("is_fake_review_candidate")),
            "strong_fake_candidates": sum(1 for r in sp_rows if r.get("is_strong_fake_candidate")),
        }

    shop_overlap = (
        len(shops_by_split["train"] & shops_by_split["val"])
        + len(shops_by_split["train"] & shops_by_split["test"])
        + len(shops_by_split["val"] & shops_by_split["test"])
    )
    prod_overlap = (
        len(prods_by_split["train"] & prods_by_split["val"])
        + len(prods_by_split["train"] & prods_by_split["test"])
        + len(prods_by_split["val"] & prods_by_split["test"])
    )
    if shop_overlap != 0 or prod_overlap != 0:
        raise ValueError(
            f"Data leakage detected! shop_overlap={shop_overlap}, product_overlap={prod_overlap}"
        )

    fake_reason_counts = Counter(
        reason
        for rec in selected
        for reason in (rec.get("fake_review_reasons") or [])
    )

    summary = {
        "total_samples": len(selected),
        "from_fashion_balanced": len(balanced_review_ids & selected_ids),
        "added_extra_fake_candidates": extra_fake_count,
        "added_extra_train_clean": extra_train_clean,
        "unique_products": len({str(r["product_id"]) for r in selected}),
        "unique_shops": len({str(r["shop_id"]) for r in selected}),
        "shop_leakage_count": shop_overlap,
        "product_leakage_count": prod_overlap,
        "fake_reason_counts": dict(fake_reason_counts),
        "splits": split_stats,
    }
    return selected, summary


ANNOTATION_COLUMNS = [
    "split_by_shop",
    "review_id",
    "product_id",
    "shop_id",
    "sub_category",
    "product_name",
    "purchased_variant_primary",
    "rating",
    "structured_tags",
    "clean_review_text",
    "matched_ad_image",
    "primary_review_image",
    "is_fake_review_candidate",
    "fake_review_reasons",
    "is_inconsistency_candidate",
    "candidate_reasons",
    "review_img_dup_cluster_size",
    "ad_rev_phash_dist",
    "is_fake_review",
    "is_misleading_desc",
    "visual_inconsistency",
    "textual_inconsistency",
    "annotator_note",
    "label_source",
]


def export_annotation_csv(records: list[dict[str, Any]], output_csv: Path) -> int:
    """Export dual-task annotation CSV for human gold verification."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ANNOTATION_COLUMNS)
        writer.writeheader()
        for rec in records:
            row = {
                "split_by_shop": rec.get("split_by_shop", ""),
                "review_id": rec.get("review_id", ""),
                "product_id": rec.get("product_id", ""),
                "shop_id": rec.get("shop_id", ""),
                "sub_category": rec.get("sub_category", ""),
                "product_name": rec.get("product_name", ""),
                "purchased_variant_primary": rec.get("purchased_variant_primary", ""),
                "rating": rec.get("rating", ""),
                "structured_tags": json.dumps(rec.get("structured_tags", {}), ensure_ascii=False),
                "clean_review_text": rec.get("clean_review_text", ""),
                "matched_ad_image": rec.get("matched_ad_image", ""),
                "primary_review_image": rec.get("primary_review_image", ""),
                "is_fake_review_candidate": str(bool(rec.get("is_fake_review_candidate"))).lower(),
                "fake_review_reasons": json.dumps(rec.get("fake_review_reasons", []), ensure_ascii=False),
                "is_inconsistency_candidate": str(bool(rec.get("is_inconsistency_candidate"))).lower(),
                "candidate_reasons": json.dumps(rec.get("candidate_reasons", []), ensure_ascii=False),
                "review_img_dup_cluster_size": rec.get("review_img_dup_cluster_size", 0),
                "ad_rev_phash_dist": "" if rec.get("ad_rev_phash_dist") is None else rec.get("ad_rev_phash_dist"),
                "is_fake_review": "" if rec.get("is_fake_review") is None else rec.get("is_fake_review"),
                "is_misleading_desc": "" if rec.get("is_misleading_desc") is None else rec.get("is_misleading_desc"),
                "visual_inconsistency": "" if rec.get("visual_inconsistency") is None else rec.get("visual_inconsistency"),
                "textual_inconsistency": "" if rec.get("textual_inconsistency") is None else rec.get("textual_inconsistency"),
                "annotator_note": rec.get("annotator_note", ""),
                "label_source": rec.get("label_source", "pending_gold"),
            }
            writer.writerow(row)
    return len(records)
