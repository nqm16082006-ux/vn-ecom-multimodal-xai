---
name: multimodal-train-eval
description: >-
  Use this skill when implementing, training, tuning, or evaluating unimodal baselines
  (PhoBERT, ViT/CLIP, Tabular) and the Multimodal Cross-Attention Fusion model on
  RTX 4050 (6GB VRAM), or when running ablation studies and computing evaluation metrics.
---

# Multimodal Training & Evaluation Workflow

Quy trình huấn luyện và đánh giá công bằng giữa các mô hình đơn phương thức và mô hình đa phương thức trên GPU 6 GB VRAM.

## 1. Chiến lược phần cứng (RTX 4050 6GB VRAM)
1. Luôn bật `torch.amp.autocast('cuda', dtype=torch.float16)` và `GradScaler`.
2. Khởi chạy huấn luyện theo **2 giai đoạn**:
   - **Stage 1 (Warmup Fusion Head)**: Đóng băng backbone `PhoBERT` và `CLIP/ViT`, chỉ train các lớp Linear Projection, `Cross-Attention`, Behavioral MLP và Classifier Head (`batch_size=16`, `lr=1e-3`).
   - **Stage 2 (Fine-tuning)**: Mở khóa 2–4 transformer blocks cuối của backbone (`batch_size=4..8`, `gradient_accumulation_steps=4`, `lr=2e-5` cho backbone và `1e-4` cho fusion head).
3. Đặt `seed=42`, dùng `EarlyStopping` theo `val_macro_f1` hoặc `val_auc_roc`.

## 2. Ma trận thực nghiệm bắt buộc (So sánh công bằng)
Tất cả các mô hình phải đánh giá trên **cùng tập test cố định** (chia theo `product_id`):
1. **Unimodal Text**: `PhoBERT-base-v2` (chỉ văn bản mô tả + bình luận).
2. **Unimodal Vision**: `ViT` / `CLIP Vision` (so khớp ảnh quảng cáo vs ảnh người mua).
3. **Unimodal Tabular**: `XGBoost` / `LightGBM` / `MLP` trên đặc trưng hành vi.
4. **Multimodal Simple Concat**: PhoBERT + ViT/CLIP + Metadata nối trực tiếp (không Cross-Attention).
5. **Multimodal Cross-Attention (Đề xuất)**: PhoBERT + ViT/CLIP + Cross-Modal Attention + Behavioral Gated Fusion.

## 3. Chỉ số đánh giá & Lưu vết
- Tính đủ **5 chỉ số**: `Accuracy`, `Precision`, `Recall`, `F1-score`, `AUC-ROC` (cho cả từng tác vụ `is_fake_review`, `is_misleading_desc` và trung bình).
- Lưu metrics thành JSON/CSV trong `reports/metrics/` và vẽ Confusion Matrix + đường cong ROC để đưa thẳng vào báo cáo NCKH.

## 4. Kiểm tra hoàn tất (Validation)
- Chạy smoke-test 1 batch (2–4 mẫu) trên GPU trước khi train full epoch để chắc chắn không lỗi OOM (Out-of-Memory) hoặc sai shape tensor.
- Cập nhật bảng kết quả tóm tắt và checkpoint tốt nhất vào `docs/PLAN.md`.
