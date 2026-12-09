---
name: ecom-data-pipeline
description: >-
  Use this skill when collecting, cleaning, labeling, extracting behavioral features,
  segmenting Vietnamese text for PhoBERT, or splitting multimodal e-commerce datasets
  (Shopee, TikTok Shop) into train/val/test without data leakage.

  Hãy vận dụng kỹ năng này khi thu thập, làm sạch, gán nhãn, trích xuất các đặc trưng hành vi, phân tách văn bản tiếng Việt cho mô hình PhoBERT, hoặc phân chia các tập dữ liệu thương mại điện tử đa phương thức (Shopee, TikTok Shop) thành các tập huấn luyện/kiểm chứng/kiểm tra (train/val/test) mà không để xảy ra tình trạng rò rỉ dữ liệu.
---

# E-Commerce Multimodal Data Pipeline

Quy trình chuẩn bị dữ liệu đa phương thức tiếng Việt (văn bản, hình ảnh, siêu dữ liệu hành vi) cho bài toán phát hiện gian lận mô tả sản phẩm và đánh giá ảo.

## 1. Schema dữ liệu chuẩn
Mỗi mẫu trong `data/interim/samples.jsonl` (hoặc `.parquet`) cần bảo đảm các trường cốt lõi:
- **Định danh & Nhóm**: `sample_id`, `product_id`, `review_id`, `platform` (`shopee` | `tiktok_shop`), `category`
- **Seller side (Quảng cáo)**: `product_title`, `product_desc`, `price`, `seller_image_paths` (list)
- **Buyer side (Đánh giá thực tế)**: `review_text`, `rating` (1–5), `review_image_paths` (list), `timestamp`
- **Nhãn (Labels)**: `is_fake_review` (0/1), `is_misleading_desc` (0/1)

## 2. Các bước tiền xử lý bắt buộc
1. **Làm sạch văn bản tiếng Việt**:
   - Chuẩn hóa Unicode NFC, loại bỏ HTML tag/URL thừa, giữ lại dấu câu/emoji dưới dạng thống kê trước khi làm sạch sâu.
   - Tách từ tiếng Việt bằng `pyvi` hoặc `vncorenlp` trước khi đưa vào `vinai/phobert-base-v2`.
2. **Kiểm tra & chuẩn hóa hình ảnh**:
   - Kiểm tra file ảnh hợp lệ bằng `PIL.Image.open(...).verify()`, loại ảnh hỏng, lưu kích thước gốc và hash (`phash`/`md5`) để phát hiện ảnh trùng lặp (dấu hiệu review ảo).
   - Resize/transform về chuẩn `224x224` khi nạp vào `ViT`/`CLIP`.
3. **Trích xuất đặc trưng hành vi (`behavioral_features`)**:
   - Độ dài bình luận (`char_len`, `word_len`), tỷ lệ ký tự viết hoa, tỷ lệ lặp từ/emoji.
   - Độ lệch `rating` và cảm xúc văn bản, mật độ review theo ngày của cùng `product_id` (burstiness), tỷ lệ ảnh trùng lặp giữa các review.
4. **Chia tập dữ liệu chống rò rỉ (Data Leakage Prevention)**:
   - BẮT BUỘC chia theo `product_id` bằng `GroupShuffleSplit` / `StratifiedGroupKFold` (ví dụ 70% train / 15% val / 15% test).
   - Kiểm tra khẳng định tập giao `set(train.product_id) & set(test.product_id) == set()`.
5. **Xử lý mất cân bằng dữ liệu**:
   - Tính phân phối lớp trên tập `train` và xuất `class_weights` hoặc cấu hình `FocalLoss`; chỉ fit `StandardScaler` trên `train`.

## 3. Kiểm tra hoàn tất (Validation)
- Chạy script kiểm tra schema, tỷ lệ giá trị thiếu (missing values), và xác nhận không trùng `product_id` giữa train/val/test.
- Ghi tóm tắt thống kê dataset (số mẫu, tỷ lệ nhãn, phân bố ngành hàng) vào `docs/PLAN.md`.
- Đọc hiểu tiêu đề, mô tả sản phẩm và nội dung bình luận của khách (kể cả tiếng lóng, từ viết tắt trên sàn TMĐT).