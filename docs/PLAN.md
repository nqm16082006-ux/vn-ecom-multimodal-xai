# Master Plan & Progress Tracker — VN E-Commerce Multimodal XAI

> **Đề tài KH&CN Sinh viên năm 2027**
> **Tên đề tài**: Nghiên cứu phát triển mô hình học sâu đa phương thức kết hợp trí tuệ nhân tạo giải thích (XAI) trong phát hiện gian lận mô tả sản phẩm và đánh giá ảo trên sàn thương mại điện tử tiếng Việt

---

## Trạng thái hiện tại & Handoff Log

- **Giai đoạn hiện tại**: `Phase 1 — Nghiên cứu tổng quan & Xây dựng bộ dữ liệu (Nội dung 1 & 2)`
- **Tiến độ tổng thể**: Đã hoàn tất Phase 0 và **3 nội dung đầu của Phase 1**: tổng quan nghiên cứu (`docs/literature_review.md`), hướng dẫn gán nhãn (`data/labeling_guide.md`), tài liệu hướng dẫn thu thập/hợp nhất dữ liệu (`docs/data_collection_guide.md`) kèm pipeline code `src/preprocessing/ingest.py` + `scripts/prepare_raw_data.py` đã chạy kiểm chứng (`5 passed`).
- **Môi trường phần cứng/phần mềm đã kiểm tra**:
  - Windows | Git `2.53.0` | Node.js `v24.19.0` | `.venv` Python `3.13.14`
  - GPU: `NVIDIA GeForce RTX 4050 Laptop GPU` (6141 MiB VRAM) — `torch.cuda.is_available() == True`
  - GitHub Remote: `https://github.com/nqm16082006-ux/vn-ecom-multimodal-xai.git` (nhánh `main`)
- **Bước tiếp theo ngay (Next Action)**:
  1. **Phase 1 (Các bước tiền xử lý còn lại)**: Làm sạch văn bản & tách từ tiếng Việt cho PhoBERT (`underthesea` / `pyvi`), kiểm tra & hash ảnh (`phash`/`md5`) phát hiện trùng lặp, trích xuất đặc trưng hành vi + cài đặt 4 heuristic rules (`F1`, `F2`, `F3`, `M1`), chia `train/val/test` theo `product_id` và tính `class_weights`.

### Nhật ký phiên làm việc (Session Log)
| Ngày | Nội dung đã hoàn thành | Kiểm chứng | Bước tiếp theo |
| :--- | :--- | :--- | :--- |
| 2026-11-25 | Khởi tạo `.git`, `GEMINI.md`, 4 skills trong `.agents/skills/`, `docs/PLAN.md`, `repomix.config.json`, `.repomixignore`, `scripts/update_repomix.py` | Đã chạy `update_repomix.py` tạo `repomix-output.xml` | Cài đặt venv Python + PyTorch CUDA và dựng khung code `backend/` + `frontend/` |
| 2026-11-25 | Cập nhật `.gitignore` chặn `GEMINI.md`, `SKILL.md`, `PLAN.md`, `repomix-output.xml`; tạo `README.md`; cấu hình Git (`Quang Minh`) và push commit `2db832d` lên `origin/main` | `git push -u origin main` thành công | Thiết lập môi trường Python + PyTorch CUDA trên RTX 4050 |
| 2026-11-25 | Hoàn tất Phase 0: tạo `.venv`, cài đủ 23/23 thư viện (`requirements.txt`), dựng `configs/base.yaml`, `src/`, `backend/`, `frontend/`, `reports/`, `scripts/check_env.py` | `check_env.py` báo 23/23 OK + GPU CUDA True; `pytest` pass 3/3 | Chuyển sang Phase 1: `data/labeling_guide.md` & `src/preprocessing/` |
| 2026-11-25 | Hoàn thành 2 nội dung đầu Phase 1: `docs/literature_review.md` và `data/labeling_guide.md` (định nghĩa 2 nhãn độc lập, QA Cohen's Kappa, 4 heuristic rules) | Đã đối chiếu tài liệu thực (PhoBERT, ViSpamReviews v1/v2, ViT, CLIP, SHAP, Grad-CAM) & cập nhật Repomix | Viết code pipeline tiền xử lý `src/preprocessing/` và smoke-test chống rò rỉ dữ liệu |
| 2026-11-25 | Hoàn thành nội dung 3 Phase 1: `docs/data_collection_guide.md`, `src/preprocessing/ingest.py`, `scripts/prepare_raw_data.py`, `tests/test_ingest.py` | Chạy `--generate-demo` giữ 3/4 mẫu hợp lệ; `pytest` pass 5/5 | Tiếp tục nội dung 4–8 Phase 1 (tách từ PhoBERT, hash ảnh, behavioral features, group split) |
| 2026-12-10 | Gỡ bỏ quy tắc chặn `GEMINI.md`, `SKILL.md`, `PLAN.md`, `repomix-output.xml` khỏi `.gitignore` và `GEMINI.md` để chia sẻ cho đồng đội qua GitHub | `git status` hiển thị đầy đủ các tệp chia sẻ | Commit & push lên `origin/main`, tiếp tục hỗ trợ thu thập/tiền xử lý dữ liệu |

---

## Lộ trình chi tiết theo nội dung đề tài

### Phase 0: Khởi tạo dự án, Quy tắc & Môi trường
- [x] Khởi tạo repository Git và `.gitignore` chuẩn ML/Web (chặn dữ liệu nặng, giữ chia sẻ `GEMINI.md`, `SKILL.md`, `PLAN.md` cho nhóm)
- [x] Kết nối repo GitHub (`origin/main`) và đẩy commit khởi tạo (`README.md`, cấu hình Repomix)
- [x] Thiết lập Rules (`GEMINI.md`) và Skills (`.agents/skills/*`)
- [x] Thiết lập Master Plan (`docs/PLAN.md`) và Repomix (`repomix.config.json`)
- [x] Tạo môi trường ảo Python (`.venv`) + `requirements.txt` (PyTorch CUDA, Transformers, OpenCLIP/timm, SHAP, Grad-CAM, FastAPI)
- [x] Kiểm tra `torch.cuda.is_available() == True` trên RTX 4050 6GB
- [x] Dựng bộ khung thư mục `configs/`, `src/`, `backend/`, `frontend/`, `reports/`

### Phase 1: Nghiên cứu tổng quan & Xây dựng bộ dữ liệu (Nội dung 1 & 2)
- [x] Tổng hợp tài liệu tham khảo (Fake Review Detection, Cross-Modal Consistency, PhoBERT, ViT/CLIP, SHAP & Grad-CAM) -> lưu tóm tắt vào `docs/literature_review.md`
- [x] Viết hướng dẫn chi tiết gán nhãn `data/labeling_guide.md` định nghĩa rõ 2 tác vụ (`is_fake_review`, `is_misleading_desc`)
- [x] Hướng dẫn chi tiết chuẩn hóa pipeline thu thập & hợp nhất dữ liệu thô từ Shopee / TikTok Shop (mục tiêu **5.000–10.000 mẫu** đánh giá kèm ảnh)
- [ ] Làm sạch văn bản & tách từ tiếng Việt cho PhoBERT (`pyvi` / `vncorenlp`)
- [ ] Kiểm tra tính toàn vẹn ảnh + tính hash (`phash`/`md5`) phát hiện ảnh trùng lặp
- [ ] Trích xuất đặc trưng hành vi (`behavioral_features`: độ dài, burstiness, lệch rating–sentiment, lặp mẫu câu, tỷ lệ ảnh trùng)
- [ ] Định nghĩa bộ heuristic rule cho các hành vi gian lận đặc thù của sàn TMĐT Việt Nam để làm cơ sở đối chiếu.
- [ ] Chia `train / val / test` theo `product_id` (`GroupShuffleSplit`, kiểm chứng 0% leakage)
- [ ] Xử lý mất cân bằng dữ liệu (`class_weights` / `FocalLoss` / oversampling trên `train`) và báo cáo EDA vào `reports/eda_summary.md`

### Phase 2: Thiết kế, Huấn luyện & Đánh giá mô hình (Nội dung 3 & phần thực nghiệm Nội dung 4)
- [ ] Cài đặt Dataset & DataLoader đa phương thức (Text Seller + Text Review + Image Ad + Image Review + Behavioral Tabular)
- [ ] Triển khai **Baseline 1 (Text-only)**: `vinai/phobert-base-v2`
- [ ] Triển khai Baseline 2 (Simple Fusion): Concat trực tiếp đặc trưng Text và Vision.
- [ ] Triển khai Mô hình đề xuất (Multi-label): PhoBERT + ViT/CLIP + Cross-Modal Attention + Behavioral Gated Fusion, thiết kế đầu ra dự đoán đồng thời 2 nhãn is_fake_review và is_misleading_desc.
- [ ] Chạy huấn luyện 2 giai đoạn (Stage 1: Freeze backbone -> Stage 2: Unfreeze 2–4 layers cuối với `fp16` + gradient accumulation)
- [ ] Chạy **Ablation Study** và xuất bảng so sánh đủ 5 chỉ số (`Accuracy`, `Precision`, `Recall`, `F1-score`, `AUC-ROC`) vào `reports/metrics/`

### Phase 3: Tích hợp mô-đun XAI (Nội dung 4)
- [ ] Cài đặt src/xai/text_tabular_shap.py: SHAP giải thích từ/cụm từ tiếng Việt (xây dựng logic map ngược điểm SHAP từ subword PhoBERT về từ ghép) và đặc trưng hành vi.
- [ ] Cài đặt `src/xai/vision_gradcam.py`: Grad-CAM / Cross-Attention Heatmap trên ảnh quảng cáo & ảnh người mua
- [ ] Tối ưu tốc độ suy luận XAI cho Web Demo (chế độ `fast` < 1s và chế độ `deep` SHAP)
- [ ] Xuất 5–10 case studies minh họa trực quan (đúng & sai) phục vụ báo cáo NCKH

### Phase 4: Xây dựng Web Demo (FastAPI + React)
- [ ] Backend FastAPI (`backend/main.py`): `/health`, `/api/presets`, `/api/analyze` với Pydantic schemas
- [ ] Tích hợp model checkpoint tốt nhất + pipeline XAI vào FastAPI service
- [ ] Lưu trữ cache kết quả dự đoán (Pre-computed JSON) cho các sản phẩm mẫu (/api/presets) để đảm bảo latency thấp khi demo.
- [ ] Viết unit/integration test cho API bằng `pytest`
- [ ] Hướng dẫn kết nối với con https://stitch.google.com/ để làm UI/UX giao diện đẹp, sau đó quay về đưa cho bạn để bạn triển khai frontend.
- [ ] Frontend React (`frontend/`): Form nhập liệu / chọn sản phẩm mẫu, Trust Score gauge, Heatmap overlay song song ảnh QC vs ảnh thực tế, highlight từ khóa SHAP, biểu đồ dấu hiệu hành vi
- [ ] Kiểm thử end-to-end (Backend + Frontend build & tương tác thực tế)

### Phase 5: Hoàn thiện hồ sơ & Báo cáo NCKH
- [ ] Hoàn thiện `README.md` hướng dẫn cài đặt, tái lập thực nghiệm và chạy Web Demo
- [ ] Tổng hợp toàn bộ bảng số liệu, biểu đồ ROC/Confusion Matrix, ảnh XAI cho báo cáo tổng kết đề tài

---

## Bảng theo dõi kết quả thực nghiệm (Sẽ điền ở Phase 2)
| Mô hình | Task | Accuracy | Precision | Recall | F1-score | AUC-ROC | Ghi chú |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| PhoBERT-only (Text) | - | - | - | - | - | - | Chưa chạy |
| ViT/CLIP-only (Vision) | - | - | - | - | - | - | Chưa chạy |
| LightGBM/MLP (Behavior) | - | - | - | - | - | - | Chưa chạy |
| Multimodal Concat | - | - | - | - | - | - | Chưa chạy |
| **Multimodal Cross-Attention (Đề xuất)** | - | - | - | - | - | - | **Chưa chạy** |
