# Master Plan & Progress Tracker — VN E-Commerce Multimodal XAI

> **Đề tài KH&CN Sinh viên năm 2027**
> **Tên đề tài**: Nghiên cứu phát triển mô hình học sâu đa phương thức kết hợp trí tuệ nhân tạo giải thích (XAI) trong phát hiện gian lận mô tả sản phẩm và đánh giá ảo trên sàn thương mại điện tử tiếng Việt

---

## Trạng thái hiện tại & Handoff Log

- **Giai đoạn hiện tại**: `Phase 2 — Thiết kế, Huấn luyện & Đánh giá mô hình (Nội dung 3 & phần thực nghiệm Nội dung 4)`
- **Tiến độ tổng thể**: Đã hoàn tất **100% Phase 0 và Phase 1** và nâng cấp bộ dữ liệu lên **6.463 mẫu đa phương thức thuộc đủ 4 lĩnh vực** (`Fashion` 5.000, `Electronic` 563, `HomeLifestyle` 436, `HealthBeauty` 464; 833 mẫu 1–3★ thật; 15.661 ảnh kiểm chứng Pillow 0 lỗi). Đã sửa triệt để lỗi chuẩn hóa size `M` (0 lỗi/6.463 mẫu), tinh chỉnh nhãn Silver giảm báo nhầm trên 5★, trích xuất 18 đặc trưng hành vi (`StandardScaler` fit chỉ trên `train`), kiểm chứng 0% rò rỉ (`product_id_overlap=0`, `shop_id_overlap=0`) và cập nhật báo cáo EDA (`reports/eda_summary.md`).
- **Môi trường phần cứng/phần mềm đã kiểm tra**:
  - Windows | Git `2.53.0` | Node.js `v24.19.0` | `.venv` Python `3.13.14`
  - GPU: `NVIDIA GeForce RTX 4050 Laptop GPU` (6141 MiB VRAM) — `torch.cuda.is_available() == True`
  - GitHub Remote: `https://github.com/nqm16082006-ux/vn-ecom-multimodal-xai.git` (nhánh `main`)
  - Dữ liệu đã tiền xử lý tại `F:\DL HocMay\processed\`: `train.jsonl` (4.656), `val.jsonl` (951), `test.jsonl` (856), `scaler_params.json`, `class_weights.json`; ảnh tại `F:\DL HocMay\images\` (15.661 ảnh, 0 ảnh thiếu); CSV gán nhãn Gold: `annotation_val_multitask.csv` (951) & `annotation_test_multitask.csv` (856).
- **Bước tiếp theo ngay (Next Action)**:
  1. **Phase 2 (Nội dung 3)**: Cài đặt PyTorch `Dataset` & `DataLoader` đa phương thức (`src/models/dataset.py`) + **Baseline 1 (PhoBERT-only)**, **Baseline 2 (Tabular LightGBM & Simple Fusion)** và **Mô hình đề xuất (PhoBERT + ViT/CLIP + Cross-Modal Attention + Behavioral Gated Fusion)**, chạy huấn luyện 2 giai đoạn `fp16` + `torch.cuda.empty_cache()` trên RTX 4050 6GB và đối chiếu đủ 5 chỉ số (`Accuracy`, `Precision`, `Recall`, `F1-score`, `AUC-ROC`).
  2. Song song: gán nhãn Gold cho `val` (951) và `test` (856) bằng `scripts/labeling_tool.py` để chốt điểm báo cáo NCKH.

### Nhật ký phiên làm việc (Session Log)
| Ngày | Nội dung đã hoàn thành | Kiểm chứng | Bước tiếp theo |
| :--- | :--- | :--- | :--- |
| 2026-11-25 | Khởi tạo `.git`, `GEMINI.md`, 4 skills trong `.agents/skills/`, `docs/PLAN.md`, `repomix.config.json`, `.repomixignore`, `scripts/update_repomix.py` | Đã chạy `update_repomix.py` tạo `repomix-output.xml` | Cài đặt venv Python + PyTorch CUDA và dựng khung code `backend/` + `frontend/` |
| 2026-11-25 | Cập nhật `.gitignore` chặn `GEMINI.md`, `SKILL.md`, `PLAN.md`, `repomix-output.xml`; tạo `README.md`; cấu hình Git (`Quang Minh`) và push commit `2db832d` lên `origin/main` | `git push -u origin main` thành công | Thiết lập môi trường Python + PyTorch CUDA trên RTX 4050 |
| 2026-11-25 | Hoàn tất Phase 0: tạo `.venv`, cài đủ 23/23 thư viện (`requirements.txt`), dựng `configs/base.yaml`, `src/`, `backend/`, `frontend/`, `reports/`, `scripts/check_env.py` | `check_env.py` báo 23/23 OK + GPU CUDA True; `pytest` pass 3/3 | Chuyển sang Phase 1: `data/labeling_guide.md` & `src/preprocessing/` |
| 2026-11-25 | Hoàn thành 2 nội dung đầu Phase 1: `docs/literature_review.md` và `data/labeling_guide.md` (định nghĩa 2 nhãn độc lập, QA Cohen's Kappa, 4 heuristic rules) | Đã đối chiếu tài liệu thực (PhoBERT, ViSpamReviews v1/v2, ViT, CLIP, SHAP, Grad-CAM) & cập nhật Repomix | Viết code pipeline tiền xử lý `src/preprocessing/` và smoke-test chống rò rỉ dữ liệu |
| 2026-11-25 | Hoàn thành nội dung 3 Phase 1: `docs/data_collection_guide.md`, `src/preprocessing/ingest.py`, `scripts/prepare_raw_data.py`, `tests/test_ingest.py` | Chạy `--generate-demo` giữ 3/4 mẫu hợp lệ; `pytest` pass 5/5 | Tiếp tục nội dung 4–8 Phase 1 (tách từ PhoBERT, hash ảnh, behavioral features, group split) |
| 2026-12-10 | Gỡ bỏ quy tắc chặn `GEMINI.md`, `SKILL.md`, `PLAN.md`, `repomix-output.xml` khỏi `.gitignore` và `GEMINI.md` để chia sẻ cho đồng đội qua GitHub | `git status` hiển thị đầy đủ các tệp chia sẻ | Commit & push lên `origin/main`, tiếp tục hỗ trợ thu thập/tiền xử lý dữ liệu |
| 2026-12-14 | Xây dựng `src/preprocessing/image_fetcher.py`, `scripts/fetch_vimrhp_images.py`, `tests/test_image_fetcher.py` và tải chọn lọc đủ 12.046/12.046 ảnh `ViMRHP Fashion` về `F:\DL HocMay\images` | `Verified: 12046/12046`, `failed=0`, `missing=0` (2.505,19 MB); `pytest` pass 6/6 | Bổ sung vế `is_fake_review`, tính `phash`/`md5`, tách từ PhoBERT và hỗ trợ gán nhãn |
| 2026-12-14 | Bổ sung vế đánh giá ảo (`src/preprocessing/fake_review_enricher.py`, `scripts/build_multitask_dataset.py`, `scripts/labeling_tool.py`), tải thêm 1.490 ảnh tạo `multitask_dataset_5000.jsonl` (5.000 mẫu, 0% leakage, 146 cụm trùng `phash`, 1.826 ứng viên đánh giá ảo & 1.170 ứng viên sai mô tả) | `missing_primary_images=0`, `shop_leakage=0`, `product_leakage=0`; `pytest` pass 8/8 | Gán nhãn Gold `val`/`test`, hoàn tất tách từ PhoBERT + behavioral features + EDA |
| 2026-12-14 | Hoàn tất 100% Phase 1: `src/preprocessing/text_processor.py` (`pyvi` PhoBERT), `src/preprocessing/behavioral_features.py` (18 đặc trưng hành vi, `StandardScaler` fit chỉ trên `train`, `class_weights`), `scripts/run_phase1_preprocessing.py`, `reports/eda_summary.md` | Chạy xong 5.000 mẫu trong 7.9s, `product_id_overlap=0`, `shop_id_overlap=0`; `pytest` pass 10/10 | Chuyển sang Phase 2: Dataset/DataLoader đa phương thức và huấn luyện Baselines + Cross-Attention |
| 2026-12-14 | Sửa chuẩn hóa bảo thủ `text_processor.py` (không làm sai size `M`/ký tự đơn), tinh chỉnh nhãn Silver giảm báo nhầm 5★, mở rộng sang 4 lĩnh vực (`scripts/expand_multidomain_dataset.py`) tải thêm 2.125 ảnh → **6.463 mẫu** (833 mẫu 1–3★, 0 ảnh thiếu, 0% leakage) và chạy lại tiền xử lý + `reports/eda_summary.md` | `size_M_distorted_to_minh=0`, `nan_behavioral=0`, `product_id_overlap=0`, `shop_id_overlap=0`; `pytest` pass 10/10 | Push Phase 1 lên GitHub và triển khai Phase 2 (Baselines + Cross-Attention Fusion) |
| 2026-12-14 | Xây dựng quy trình gán nhãn nhóm 2 người (`src/preprocessing/gold_sync.py`, `scripts/pack_teammate_kit.py`, `scripts/merge_gold_labels.py`, `tests/test_gold_sync.py`), đóng gói `F:\DL HocMay\teammate_test_kit.zip` (245.03 MB, 856 mẫu `test` + 120 mẫu chấm chéo Cohen's Kappa, 1.245 ảnh, 0 ảnh thiếu) | `pytest` pass 12/12; kiểm tra ZIP đủ ảnh và hướng dẫn | Gán nhãn Gold `val` (951) & `test` (856), gộp nhãn bằng `merge_gold_labels.py` rồi chạy Phase 2 |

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
- [x] Làm sạch văn bản & tách từ tiếng Việt cho PhoBERT (`pyvi` / `underthesea`)
- [x] Kiểm tra tính toàn vẹn ảnh + tính hash (`phash`/`md5`) phát hiện ảnh trùng lặp
- [x] Trích xuất đặc trưng hành vi (`behavioral_features`: 18 đặc trưng gồm độ dài, burstiness, lệch rating–sentiment, lặp mẫu câu, tỷ lệ ảnh trùng, chuẩn hóa `StandardScaler` chỉ fit trên `train`)
- [x] Định nghĩa bộ heuristic rule cho các hành vi gian lận đặc thù của sàn TMĐT Việt Nam để làm cơ sở đối chiếu.
- [x] Chia `train / val / test` theo `product_id` (`GroupShuffleSplit` / `split_by_shop`, kiểm chứng 0% leakage)
- [x] Xử lý mất cân bằng dữ liệu (`class_weights` / `FocalLoss` tính chỉ trên `train`) và báo cáo EDA vào `reports/eda_summary.md`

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
