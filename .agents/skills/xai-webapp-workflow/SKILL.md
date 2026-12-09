---
name: xai-webapp-workflow
description: >-
  Use this skill when implementing Explainable AI modules (SHAP for text and behavioral
  features, Grad-CAM or Attention heatmaps for images), building the FastAPI inference
  backend, or developing and testing the React Web Demo UI.
---

# XAI Integration & Web Demo Workflow

Quy trình tích hợp mô-đun giải thích AI (XAI) và đóng gói thành ứng dụng Web Demo (FastAPI + React).

## 1. Mô-đun XAI (Backend Inference & Explainability)
1. **Giải thích Văn bản & Hành vi (`SHAP`)**:
   - Dùng `SHAP` tính điểm đóng góp từng token/từ ghép tiếng Việt (sau khi ghép subword PhoBERT về lại từ hoàn chỉnh để người dùng dễ đọc).
   - Trích top lý do hành vi kèm giá trị thực tế (ví dụ: *"Độ lệch sao đánh giá & cảm xúc cao"*, *"Ảnh trùng lặp với mẫu khác"*).
   - Hỗ trợ chế độ `fast` (Attention / Gradient×Input < 1s cho Web Demo) và `deep` (`SHAP` đầy đủ cho phân tích chuyên sâu).
2. **Giải thích Hình ảnh (`Grad-CAM` / `Cross-Attention Heatmap`)**:
   - Dùng `pytorch-grad-cam` (với reshape transform cho ViT) hoặc trích bản đồ Cross-Attention giữa ảnh quảng cáo và ảnh thực tế.
   - Chuyển heatmap thành ảnh PNG overlay (alpha blending) mã hóa Base64 hoặc lưu tạm phục vụ hiển thị song song trên UI.

## 2. Backend FastAPI (`backend/`)
- Endpoint tối thiểu:
  - `GET /health`: kiểm tra trạng thái model & device (`cuda`/`cpu`).
  - `GET /api/presets`: trả danh sách 5–10 sản phẩm mẫu (cả thật, đánh giá ảo, sai lệch mô tả) để demo nhanh và ổn định.
  - `POST /api/analyze`: nhận thông tin sản phẩm + đánh giá + ảnh upload (hoặc JSON), trả về `trust_score` (0–100), xác suất từng loại gian lận, `text_attributions`, `behavioral_factors`, `heatmap_ad_b64`, `heatmap_review_b64`.
- Bọc toàn bộ input/output bằng Pydantic schema và bật CORS phù hợp cho frontend dev server.

## 3. Frontend React (`frontend/`)
- Giao diện trực quan gồm 3 khu vực chính:
  1. **Input Panel**: Nhập thông tin hoặc chọn Sample Preset; upload ảnh quảng cáo & ảnh thực tế.
  2. **Trust Score & Verdict**: Điểm tin cậy (0–100), nhãn cảnh báo (Đáng tin / Nghi ngờ đánh giá ảo / Sai lệch mô tả).
  3. **XAI Visual Inspector**:
     - So sánh ảnh quảng cáo vs ảnh thực tế với thanh trượt bật/tắt **Heatmap**.
     - Văn bản bình luận/mô tả được **highlight màu** theo trọng số SHAP (đỏ: tăng nghi ngờ gian lận, xanh: tăng độ tin cậy).
     - Biểu đồ thanh ngang các dấu hiệu hành vi nổi bật.

## 4. Kiểm tra hoàn tất (Validation)
- Chạy test endpoint `/health` và `/api/analyze` bằng `pytest` / `TestClient` của FastAPI.
- Kiểm tra frontend build thành công (`npm run build`) không lỗi TypeScript/JSX.
