"""Unit tests for Phase 1 Vietnamese PhoBERT segmentation, behavioral features, scaling, and leakage checks."""

from __future__ import annotations

import numpy as np
import pytest

from src.preprocessing.behavioral_features import (
    BEHAVIORAL_FEATURE_NAMES,
    compute_class_weights_train_only,
    extract_behavioral_features,
    fit_transform_train_only_scaler,
    verify_zero_leakage,
)
from src.preprocessing.text_processor import (
    clean_vietnamese_text,
    prepare_phobert_texts,
    segment_vietnamese_text,
)


def test_vietnamese_cleaning_and_phobert_segmentation() -> None:
    raw = "<b>SP</b> ko đẹp như hình, chất liệu mỏnggggg quá mn ơi! LH 0912345678"
    cleaned = clean_vietnamese_text(raw)
    assert "<b>" not in cleaned
    assert "0912345678" not in cleaned
    assert "sản phẩm" in cleaned.lower()
    assert "không" in cleaned.lower()

    seg = segment_vietnamese_text("Áo khoác dạ nữ cao cấp chất liệu dày dặn", method="pyvi")
    assert "_" in seg  # PhoBERT compound word underscore format

    ad_seg, rev_seg = prepare_phobert_texts(
        {
            "ad_text": "Áo khoác dạ nữ | Phân loại: Màu Đỏ, M",
            "structured_tags": {"chat_lieu": "mỏng", "mau_sac": "đen"},
            "clean_review_text": "sp ko giống mô tả, m mặc size M hơi chật, giá 150 k",
        },
        segmenter="pyvi",
    )
    assert "Áo_khoác" in ad_seg
    assert "mình" not in ad_seg.lower()  # Size M must NEVER become "mình"
    assert ", M" in ad_seg or " M" in ad_seg
    assert "Chất_liệu" in rev_seg and "mô_tả" in rev_seg
    assert "mình" not in rev_seg.lower()  # Ambiguous single-char "m" must stay intact


def test_behavioral_features_train_only_scaler_and_weights() -> None:
    train_rows = [
        {
            "product_id": "p1",
            "shop_id": "s1",
            "rating": 5,
            "product_quality_rating": 5,
            "delivery_rating": 5,
            "raw_comment": "RẤT ĐẸP ĐẸPPPPPP!!! 😀",
            "clean_review_text": "RẤT ĐẸP ĐẸPPPPPP!!!",
            "ad_text": "Áo thun cotton",
            "comment_date": "2024-01-01T10:00:00Z",
            "review_images_paths": ["a.jpg", "b.jpg"],
            "ad_rev_phash_dist": 28,
            "review_img_dup_cluster_size": 1,
            "silver_fake_review": 0,
            "silver_misleading_desc": 0,
        },
        {
            "product_id": "p1",
            "shop_id": "s1",
            "rating": 5,
            "product_quality_rating": 5,
            "delivery_rating": 5,
            "raw_comment": "Áo mỏng rách xấu tệ khác hình lừa đảo",
            "clean_review_text": "Áo mỏng rách xấu tệ khác hình lừa đảo",
            "ad_text": "Áo thun cotton",
            "comment_date": "2024-01-01T10:05:00Z",
            "review_images_paths": ["c.jpg"],
            "ad_rev_phash_dist": 2,
            "review_img_dup_cluster_size": 3,
            "silver_fake_review": 1,
            "silver_misleading_desc": 1,
        },
        {
            "product_id": "p2",
            "shop_id": "s2",
            "rating": 2,
            "product_quality_rating": 2,
            "delivery_rating": 5,
            "raw_comment": "Hàng hỏng lỗi không giống hình",
            "clean_review_text": "Hàng hỏng lỗi không giống hình",
            "ad_text": "Túi da bò thật cao cấp",
            "comment_date": "2024-01-02T10:00:00Z",
            "review_images_paths": ["d.jpg"],
            "ad_rev_phash_dist": 30,
            "review_img_dup_cluster_size": 1,
            "silver_fake_review": 0,
            "silver_misleading_desc": 1,
        },
    ]
    val_rows = [
        {
            "product_id": "p3",
            "shop_id": "s3",
            "rating": 4,
            "product_quality_rating": 4,
            "delivery_rating": 4,
            "raw_comment": "Vải mát đẹp chuẩn size",
            "clean_review_text": "Vải mát đẹp chuẩn size",
            "ad_text": "Áo sơ mi",
            "comment_date": "2024-01-03T10:00:00Z",
            "review_images_paths": ["e.jpg"],
            "ad_rev_phash_dist": 20,
            "review_img_dup_cluster_size": 1,
            "silver_fake_review": 0,
            "silver_misleading_desc": 0,
        }
    ]
    test_rows = [
        {
            "product_id": "p4",
            "shop_id": "s4",
            "rating": 1,
            "product_quality_rating": 1,
            "delivery_rating": 4,
            "raw_comment": "Rất tệ",
            "clean_review_text": "Rất tệ",
            "ad_text": "Quần jean",
            "comment_date": "2024-01-04T10:00:00Z",
            "review_images_paths": ["f.jpg"],
            "ad_rev_phash_dist": 25,
            "review_img_dup_cluster_size": 1,
            "silver_fake_review": 0,
            "silver_misleading_desc": 1,
        }
    ]

    overlaps = verify_zero_leakage(train_rows, val_rows, test_rows)
    assert overlaps == {"product_id_overlap": 0, "shop_id_overlap": 0}

    # Confirm leakage raises ValueError
    with pytest.raises(ValueError):
        verify_zero_leakage(train_rows, [train_rows[0]], test_rows)

    tr_f = extract_behavioral_features(train_rows)
    va_f = extract_behavioral_features(val_rows)
    te_f = extract_behavioral_features(test_rows)

    assert len(tr_f[0]) == len(BEHAVIORAL_FEATURE_NAMES) == 18
    assert tr_f[0]["emoji_count"] >= 1.0
    assert tr_f[0]["repeated_char_flag"] == 1.0
    assert tr_f[0]["burst_5star_count"] == 2.0
    assert tr_f[1]["rating_sentiment_mismatch"] > tr_f[0]["rating_sentiment_mismatch"]

    x_tr, x_va, x_te, params = fit_transform_train_only_scaler(tr_f, va_f, te_f)
    assert x_tr.shape == (3, 18)
    assert x_va.shape == (1, 18)
    assert x_te.shape == (1, 18)
    assert params["fitted_on_n_samples"] == 3
    assert np.allclose(x_tr.mean(axis=0), 0.0, atol=1e-5)

    weights = compute_class_weights_train_only(train_rows)
    assert weights["is_fake_review"]["n_pos"] == 1
    assert weights["is_fake_review"]["bce_pos_weight"] == 2.0
    assert weights["is_misleading_desc"]["n_pos"] == 2
    assert weights["is_misleading_desc"]["bce_pos_weight"] == 0.5
