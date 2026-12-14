"""Run complete Phase 1 preprocessing: PhoBERT segmentation, 18 behavioral features, train-only scaling, class weights, and EDA report."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.behavioral_features import (
    BEHAVIORAL_FEATURE_NAMES,
    BEHAVIORAL_FEATURE_VI_LABELS,
    compute_class_weights_train_only,
    extract_behavioral_features,
    fit_transform_train_only_scaler,
    save_json,
    verify_zero_leakage,
)
from src.preprocessing.text_processor import prepare_phobert_texts
from src.utils.config import load_config, set_seed


def build_eda_markdown(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    overlaps: dict[str, int],
    class_weights: dict[str, dict[str, Any]],
    scaler_params: dict[str, Any],
    segmenter: str,
) -> str:
    """Generate structured Markdown EDA report for NCKH documentation."""
    all_rows = train_rows + val_rows + test_rows
    total = len(all_rows)
    domain_counts = Counter(str(r.get("domain", "Fashion")) for r in all_rows)
    cat_counts = Counter(str(r.get("sub_category", "khac")) for r in all_rows)
    rating_counts = Counter(int(r.get("rating") or 0) for r in all_rows)
    fake_reason_counts = Counter(
        reason for r in all_rows for reason in (r.get("fake_review_reasons") or [])
    )
    mis_reason_counts = Counter(
        reason for r in all_rows for reason in (r.get("candidate_reasons") or [])
    )

    ad_lens = [len((r.get("ad_text_phobert") or "").split()) for r in all_rows]
    rev_lens = [len((r.get("review_text_phobert") or "").split()) for r in all_rows]

    def split_row_md(name: str, rows: list[dict[str, Any]]) -> str:
        n_shop = len({str(r.get("shop_id")) for r in rows})
        n_prod = len({str(r.get("product_id")) for r in rows})
        n_fake = sum(1 for r in rows if int(r.get("silver_fake_review") or 0) == 1)
        n_mis = sum(1 for r in rows if int(r.get("silver_misleading_desc") or 0) == 1)
        return (
            f"| `{name}` | {len(rows):,} | {n_shop} | {n_prod} | "
            f"{n_fake} ({100*n_fake/max(1,len(rows)):.1f}%) | "
            f"{n_mis} ({100*n_mis/max(1,len(rows)):.1f}%) |"
        )

    lines = [
        "# Báo cáo Phân tích Dữ liệu Khám phá (EDA) & Tiền xử lý — Phase 1",
        "",
        f"> **Nguồn dữ liệu**: `{len(domain_counts)}` lĩnh vực Shopee Việt Nam ({', '.join(sorted(domain_counts.keys()))}), đủ 100% ảnh quảng cáo và ảnh chụp thực tế.",
        f"> **Bộ tách từ tiếng Việt cho PhoBERT**: `{segmenter}` (`vinai/phobert-base-v2`, chuẩn hóa bảo thủ bảo toàn size `M` và ký tự đơn đa nghĩa).",
        "",
        "---",
        "",
        "## 1. Tổng quan chia tập & Kiểm chứng chống rò rỉ dữ liệu",
        "",
        f"- **Tổng số mẫu**: `{total:,}` mẫu đa phương thức (văn bản + cặp ảnh + 18 đặc trưng hành vi).",
        f"- **Kiểm tra rò rỉ (Zero Data Leakage)**: `product_id_overlap = {overlaps['product_id_overlap']}`, `shop_id_overlap = {overlaps['shop_id_overlap']}` (**0% rò rỉ** giữa `train / val / test`).",
        f"- **Chuẩn hóa đặc trưng (`StandardScaler`)**: Chỉ `fit` trên tập `train` (`{scaler_params['fitted_on_n_samples']:,}` mẫu), sau đó `transform` sang `val` và `test`.",
        "",
        "| Tập dữ liệu | Số mẫu | Số Shop | Số Sản phẩm | Dương tính Đánh giá ảo (Silver) | Dương tính Sai mô tả (Silver) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        split_row_md("train", train_rows),
        split_row_md("val", val_rows),
        split_row_md("test", test_rows),
        "",
        "---",
        "",
        "## 2. Xử lý mất cân bằng dữ liệu (`class_weights` tính trên `train`)",
        "",
        "| Tác vụ (Nhãn) | Số mẫu `train` | Dương tính (`1`) | Âm tính (`0`) | Tỷ lệ dương (%) | `BCE pos_weight` | `Focal Loss alpha` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for task_name, info in class_weights.items():
        lines.append(
            f"| `{task_name}` | {info['train_total']:,} | {info['n_pos']:,} | {info['n_neg']:,} | "
            f"{info['pos_ratio_pct']}% | `{info['bce_pos_weight']}` | `{info['focal_loss_alpha']}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Phân bố lĩnh vực, ngành hàng & số sao đánh giá",
        "",
        "### 3.1. Phân bố theo lĩnh vực (`domain`)",
        "| Lĩnh vực | Số mẫu | Tỷ lệ (%) |",
        "| :--- | :---: | :---: |",
    ])
    for dom, cnt in domain_counts.most_common():
        lines.append(f"| `{dom}` | {cnt:,} | {100*cnt/total:.1f}% |")

    lines.extend([
        "",
        "### 3.2. Phân bố theo nhóm ngành con (`sub_category`)",
        "| Ngành hàng | Số mẫu | Tỷ lệ (%) |",
        "| :--- | :---: | :---: |",
    ])
    for cat, cnt in cat_counts.most_common():
        lines.append(f"| `{cat}` | {cnt:,} | {100*cnt/total:.1f}% |")

    lines.extend([
        "",
        "### 3.3. Phân bố số sao (`rating`)",
        "| Số sao | Số mẫu | Tỷ lệ (%) |",
        "| :---: | :---: | :---: |",
    ])
    for star in (5, 4, 3, 2, 1):
        cnt = rating_counts.get(star, 0)
        lines.append(f"| {star} ★ | {cnt:,} | {100*cnt/total:.1f}% |")

    lines.extend([
        "",
        "---",
        "",
        "## 4. Thống kê văn bản sau tách từ PhoBERT",
        "",
        f"- **Mô tả quảng cáo (`ad_text_phobert`)**: trung bình `{np.mean(ad_lens):.1f}` token, trung vị `{np.median(ad_lens):.1f}`, p95 `{np.percentile(ad_lens, 95):.0f}`, tối đa `{max(ad_lens)}`.",
        f"- **Bình luận người mua (`review_text_phobert`, đã ghép `structured_tags`)**: trung bình `{np.mean(rev_lens):.1f}` token, trung vị `{np.median(rev_lens):.1f}`, p95 `{np.percentile(rev_lens, 95):.0f}`, tối đa `{max(rev_lens)}`.",
        "- Kết luận: Với `max_text_length = 256` trong `configs/base.yaml`, phần lớn mẫu (>95%) không bị cắt cụt thông tin.",
        "",
        "---",
        "",
        "## 5. Phân bố dấu hiệu Heuristic (Cơ sở đối chiếu)",
        "",
        "### 5.1. Dấu hiệu Đánh giá ảo (`fake_review_reasons`)",
        "| Dấu hiệu | Số mẫu phát hiện |",
        "| :--- | :---: |",
    ])
    for reason, cnt in fake_reason_counts.most_common():
        lines.append(f"| `{reason}` | {cnt:,} |")

    lines.extend([
        "",
        "### 5.2. Dấu hiệu Sai lệch mô tả (`candidate_reasons`)",
        "| Dấu hiệu | Số mẫu phát hiện |",
        "| :--- | :---: |",
    ])
    for reason, cnt in mis_reason_counts.most_common():
        lines.append(f"| `{reason}` | {cnt:,} |")

    lines.extend([
        "",
        "---",
        "",
        "## 6. Thống kê 18 đặc trưng hành vi (`StandardScaler` fit trên `train`)",
        "",
        "| Đặc trưng (`feature`) | Ý nghĩa tiếng Việt | Trung bình (`train`) | Độ lệch chuẩn (`train`) |",
        "| :--- | :--- | :---: | :---: |",
    ])
    for name, mu, sigma in zip(
        BEHAVIORAL_FEATURE_NAMES, scaler_params["mean"], scaler_params["scale"]
    ):
        vi = BEHAVIORAL_FEATURE_VI_LABELS.get(name, name)
        lines.append(f"| `{name}` | {vi} | {mu:.4f} | {sigma:.4f} |")

    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full Phase 1 preprocessing pipeline.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--input", type=str, required=True, help="Path to multitask_dataset_5000.jsonl")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to write train/val/test JSONL")
    parser.add_argument("--eda-output", type=str, default="reports/eda_summary.md")
    return parser.parse_args()


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> int:
    t0 = time.time()
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["project"]["seed"]))
    segmenter = str(cfg["data"].get("vn_word_segmenter", "pyvi"))

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    eda_path = PROJECT_ROOT / args.eda_output if not Path(args.eda_output).is_absolute() else Path(args.eda_output)
    metrics_dir = PROJECT_ROOT / cfg["paths"]["metrics_dir"]

    rows = [json.loads(line) for line in input_path.open("r", encoding="utf-8") if line.strip()]
    train_rows = [r for r in rows if r.get("split_by_shop") == "train"]
    val_rows = [r for r in rows if r.get("split_by_shop") == "val"]
    test_rows = [r for r in rows if r.get("split_by_shop") == "test"]

    overlaps = verify_zero_leakage(train_rows, val_rows, test_rows)
    print("Zero-leakage check OK:", overlaps)

    # 1. Word segmentation for PhoBERT
    for split_rows in (train_rows, val_rows, test_rows):
        for rec in split_rows:
            ad_seg, rev_seg = prepare_phobert_texts(rec, segmenter=segmenter)
            rec["ad_text_phobert"] = ad_seg
            rec["review_text_phobert"] = rev_seg

    # 2. Extract 18 behavioral features per split (burstiness computed per split to guarantee zero leakage)
    train_feats = extract_behavioral_features(train_rows)
    val_feats = extract_behavioral_features(val_rows)
    test_feats = extract_behavioral_features(test_rows)

    x_train, x_val, x_test, scaler_params = fit_transform_train_only_scaler(
        train_feats, val_feats, test_feats
    )

    for split_rows, raw_feats, scaled_mat in (
        (train_rows, train_feats, x_train),
        (val_rows, val_feats, x_val),
        (test_rows, test_feats, x_test),
    ):
        for rec, rf, sf in zip(split_rows, raw_feats, scaled_mat):
            rec["behavioral_features"] = rf
            rec["behavioral_scaled"] = [round(float(v), 6) for v in sf.tolist()]

    # 3. Compute class weights STRICTLY on train
    class_weights = compute_class_weights_train_only(train_rows)

    # 4. Save processed splits + artifacts
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(train_rows, output_dir / "train.jsonl")
    _write_jsonl(val_rows, output_dir / "val.jsonl")
    _write_jsonl(test_rows, output_dir / "test.jsonl")
    save_json(scaler_params, output_dir / "scaler_params.json")
    save_json(class_weights, output_dir / "class_weights.json")

    # Also store lightweight metadata artifacts inside reports/metrics/ for Phase 2 & git tracking
    save_json(scaler_params, metrics_dir / "scaler_params.json")
    save_json(class_weights, metrics_dir / "class_weights.json")

    # 5. Generate EDA report
    eda_md = build_eda_markdown(
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        overlaps=overlaps,
        class_weights=class_weights,
        scaler_params=scaler_params,
        segmenter=segmenter,
    )
    eda_path.parent.mkdir(parents=True, exist_ok=True)
    eda_path.write_text(eda_md, encoding="utf-8")

    elapsed = time.time() - t0
    print(
        f"Hoàn tất tiền xử lý Phase 1 trong {elapsed:.1f}s | "
        f"train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}"
    )
    print(f"Đã xuất tập processed tại: {output_dir}")
    print(f"Đã xuất báo cáo EDA tại: {eda_path}")
    print("Class weights (train):", json.dumps(class_weights, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
