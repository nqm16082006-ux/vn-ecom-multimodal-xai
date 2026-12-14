"""Behavioral feature extraction, leak-free train-only scaling, and class imbalance weights."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

EMOJI_PAT = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E0-\U0001F1FF"
    "]+",
    flags=re.UNICODE,
)
REPEATED_CHAR_PAT = re.compile(r"(.)\1{5,}")

POSITIVE_WORDS = {
    "đẹp", "tốt", "ưng", "chắc chắn", "dày dặn", "mát", "chuẩn", "nhanh",
    "cẩn thận", "hài lòng", "tuyệt vời", "xinh", "đáng tiền", "nhiệt tình",
    "đúng mô tả", "giống hình", "êm", "mịn", "rẻ", "xịn",
}

NEGATIVE_WORDS = {
    "xấu", "mỏng", "rách", "lỗi", "bẩn", "hỏng", "kém", "tệ", "thất vọng",
    "khác hình", "không giống", "sai màu", "sai size", "chật", "nhăn", "bung chỉ",
    "chỉ thừa", "lừa đảo", "treo đầu dê", "mùi nhựa", "bong tróc", "không đúng",
    "phí tiền", "nhựa", "nhái", "giả", "mỏng tang", "mỏng dính",
}

BEHAVIORAL_FEATURE_NAMES: list[str] = [
    "rating",
    "product_quality_rating",
    "rating_delivery_gap",
    "review_char_len",
    "review_word_len",
    "ad_word_len",
    "uppercase_ratio",
    "exclamation_count",
    "emoji_count",
    "repeated_char_flag",
    "lexicon_sentiment_score",
    "rating_sentiment_mismatch",
    "review_text_dup_count",
    "user_review_count",
    "burst_5star_count",
    "review_img_count",
    "review_img_dup_cluster_size",
    "ad_rev_phash_dist",
]

BEHAVIORAL_FEATURE_VI_LABELS: dict[str, str] = {
    "rating": "Số sao đánh giá",
    "product_quality_rating": "Điểm chất lượng sản phẩm",
    "rating_delivery_gap": "Chênh lệch điểm giao hàng và chất lượng",
    "review_char_len": "Độ dài ký tự bình luận",
    "review_word_len": "Số từ trong bình luận",
    "ad_word_len": "Độ dài mô tả sản phẩm",
    "uppercase_ratio": "Tỷ lệ chữ viết hoa",
    "exclamation_count": "Số dấu chấm than (!)",
    "emoji_count": "Số biểu tượng cảm xúc (emoji)",
    "repeated_char_flag": "Kéo dài ký tự bất thường",
    "lexicon_sentiment_score": "Điểm sắc thái văn bản",
    "rating_sentiment_mismatch": "Độ lệch giữa số sao và nội dung",
    "review_text_dup_count": "Số lần lặp nguyên văn bình luận",
    "user_review_count": "Tần suất đánh giá của tài khoản",
    "burst_5star_count": "Mật độ đánh giá 5 sao trong 30 phút",
    "review_img_count": "Số ảnh người mua đính kèm",
    "review_img_dup_cluster_size": "Số ảnh trùng lặp (pHash)",
    "ad_rev_phash_dist": "Khoảng cách ảnh quảng cáo và ảnh thực tế",
}


def compute_lexicon_sentiment(text: str) -> float:
    """Compute lightweight Vietnamese e-commerce sentiment score in [-1.0, 1.0]."""
    low = (text or "").lower()
    if not low.strip():
        return 0.0
    pos = sum(1 for w in POSITIVE_WORDS if w in low)
    neg = sum(1 for w in NEGATIVE_WORDS if w in low)
    return float((pos - neg) / (pos + neg + 1.0))


def compute_burst_5star_counts(
    records: list[dict[str, Any]],
    window_seconds: int = 1800,
) -> list[int]:
    """Count how many 5-star reviews occur for the same product within +-window_seconds."""
    by_product: dict[str, list[tuple[float, int]]] = defaultdict(list)
    counts = [0] * len(records)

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

    for items in by_product.values():
        items.sort(key=lambda pair: pair[0])
        left = 0
        right = 0
        n = len(items)
        for i in range(n):
            ts_i, orig_idx = items[i]
            while items[left][0] < ts_i - window_seconds:
                left += 1
            while right < n and items[right][0] <= ts_i + window_seconds:
                right += 1
            counts[orig_idx] = right - left
    return counts


def extract_behavioral_features(
    records: list[dict[str, Any]],
    burst_window_seconds: int = 1800,
) -> list[dict[str, float]]:
    """Extract numeric behavioral feature dictionary for every sample."""
    burst_counts = compute_burst_5star_counts(records, window_seconds=burst_window_seconds)
    features_list: list[dict[str, float]] = []

    for idx, rec in enumerate(records):
        raw_text = str(rec.get("raw_comment") or rec.get("review_text") or "")
        clean_text = str(rec.get("clean_review_text") or rec.get("review_text") or "")
        ad_text = str(rec.get("ad_text") or rec.get("product_title") or "")

        rating = float(rec.get("rating") or 5)
        prod_qual = float(rec.get("product_quality_rating") or rating)
        deliv_rating = float(rec.get("delivery_rating") or rating)
        rating_delivery_gap = deliv_rating - prod_qual

        char_len = float(len(clean_text))
        word_len = float(len(clean_text.split()))
        ad_word_len = float(len(ad_text.split()))

        letters = [ch for ch in clean_text if ch.isalpha()]
        uppercase_ratio = (
            float(sum(1 for ch in letters if ch.isupper()) / len(letters)) if letters else 0.0
        )
        exclamation_count = float(raw_text.count("!"))
        emoji_count = float(sum(len(m.group(0)) for m in EMOJI_PAT.finditer(raw_text)))
        repeated_char_flag = 1.0 if REPEATED_CHAR_PAT.search(clean_text) else 0.0

        # Combine structured_tags + clean_text for sentiment mismatch detection
        tags = rec.get("structured_tags") or {}
        tags_text = " ".join(str(v) for v in tags.values()) if isinstance(tags, dict) else ""
        sentiment = compute_lexicon_sentiment(f"{tags_text} {clean_text}")
        rating_norm = (rating - 3.0) / 2.0  # maps 1..5 -> -1..+1
        rating_sentiment_mismatch = abs(rating_norm - sentiment)

        dup_text_count = float(rec.get("review_text_dup_count") or 1)
        user_rev_count = float(rec.get("user_review_count") or 1)
        rev_imgs = rec.get("review_images_paths") or rec.get("review_image_paths") or []
        rev_img_count = float(len(rev_imgs)) if isinstance(rev_imgs, list) else 1.0
        img_dup_cluster = float(rec.get("review_img_dup_cluster_size") or 1)
        phash_dist_raw = rec.get("ad_rev_phash_dist")
        ad_rev_phash_dist = float(phash_dist_raw) if phash_dist_raw is not None else 32.0

        feat = {
            "rating": rating,
            "product_quality_rating": prod_qual,
            "rating_delivery_gap": rating_delivery_gap,
            "review_char_len": char_len,
            "review_word_len": word_len,
            "ad_word_len": ad_word_len,
            "uppercase_ratio": round(uppercase_ratio, 6),
            "exclamation_count": exclamation_count,
            "emoji_count": emoji_count,
            "repeated_char_flag": repeated_char_flag,
            "lexicon_sentiment_score": round(sentiment, 6),
            "rating_sentiment_mismatch": round(rating_sentiment_mismatch, 6),
            "review_text_dup_count": dup_text_count,
            "user_review_count": user_rev_count,
            "burst_5star_count": float(burst_counts[idx]),
            "review_img_count": rev_img_count,
            "review_img_dup_cluster_size": img_dup_cluster,
            "ad_rev_phash_dist": ad_rev_phash_dist,
        }
        features_list.append(feat)

    return features_list


def dicts_to_matrix(feature_dicts: list[dict[str, float]]) -> np.ndarray:
    """Convert list of behavioral feature dicts to float32 numpy matrix in fixed column order."""
    return np.array(
        [[float(d[col]) for col in BEHAVIORAL_FEATURE_NAMES] for d in feature_dicts],
        dtype=np.float32,
    )


def fit_transform_train_only_scaler(
    train_feats: list[dict[str, float]],
    val_feats: list[dict[str, float]],
    test_feats: list[dict[str, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit StandardScaler (mean/std) STRICTLY on train split and transform val/test without leakage."""
    x_train_raw = dicts_to_matrix(train_feats).astype(np.float64)
    x_val_raw = dicts_to_matrix(val_feats).astype(np.float64)
    x_test_raw = dicts_to_matrix(test_feats).astype(np.float64)

    mean = x_train_raw.mean(axis=0)
    std = x_train_raw.std(axis=0)
    scale = np.where(std == 0.0, 1.0, std)

    x_train = ((x_train_raw - mean) / scale).astype(np.float32)
    x_val = ((x_val_raw - mean) / scale).astype(np.float32) if len(x_val_raw) else x_val_raw.astype(np.float32)
    x_test = ((x_test_raw - mean) / scale).astype(np.float32) if len(x_test_raw) else x_test_raw.astype(np.float32)

    scaler_params = {
        "feature_names": BEHAVIORAL_FEATURE_NAMES,
        "feature_vi_labels": BEHAVIORAL_FEATURE_VI_LABELS,
        "mean": [round(float(m), 6) for m in mean],
        "scale": [round(float(s), 6) for s in scale],
        "fitted_on_n_samples": int(len(x_train_raw)),
    }
    return x_train, x_val, x_test, scaler_params


def verify_zero_leakage(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    group_cols: tuple[str, ...] = ("product_id", "shop_id"),
) -> dict[str, int]:
    """Assert zero overlap of product_id and shop_id across train, val, and test splits."""
    overlaps: dict[str, int] = {}
    for col in group_cols:
        tr = {str(r[col]) for r in train_rows if r.get(col) not in (None, "")}
        va = {str(r[col]) for r in val_rows if r.get(col) not in (None, "")}
        te = {str(r[col]) for r in test_rows if r.get(col) not in (None, "")}
        ov = len(tr & va) + len(tr & te) + len(va & te)
        overlaps[f"{col}_overlap"] = ov
        if ov != 0:
            raise ValueError(f"Data leakage detected on {col}: {ov} overlapping groups!")
    return overlaps


def compute_class_weights_train_only(
    train_rows: list[dict[str, Any]],
) -> dict[str, dict[str, float | int]]:
    """Compute BCE pos_weight and Focal Loss alpha strictly on the train split for both tasks."""
    tasks = [
        ("is_fake_review", "silver_fake_review"),
        ("is_misleading_desc", "silver_misleading_desc"),
    ]
    result: dict[str, dict[str, float | int]] = {}
    for gold_col, silver_col in tasks:
        labels: list[int] = []
        gold_used = 0
        for rec in train_rows:
            val = rec.get(gold_col)
            if val is not None and str(val).strip() != "":
                labels.append(int(val))
                gold_used += 1
            else:
                labels.append(int(rec.get(silver_col) or 0))
        n_total = len(labels)
        n_pos = sum(1 for y in labels if y == 1)
        n_neg = n_total - n_pos
        pos_weight = float(n_neg / max(1, n_pos))
        focal_alpha = float(n_neg / max(1, n_total))
        result[gold_col] = {
            "train_total": n_total,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "pos_ratio_pct": round(100.0 * n_pos / max(1, n_total), 2),
            "gold_label_count": gold_used,
            "bce_pos_weight": round(pos_weight, 4),
            "focal_loss_alpha": round(focal_alpha, 4),
        }
    return result


def save_json(payload: dict[str, Any], path: Path) -> None:
    """Save JSON with UTF-8 encoding and clean indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
