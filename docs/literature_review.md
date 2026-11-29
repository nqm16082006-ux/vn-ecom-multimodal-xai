# Tổng quan nghiên cứu (Literature Review) — Nội dung 1

> **Đề tài**: *Nghiên cứu phát triển mô hình học sâu đa phương thức kết hợp trí tuệ nhân tạo giải thích (XAI) trong phát hiện gian lận mô tả sản phẩm và đánh giá ảo trên sàn thương mại điện tử tiếng Việt*

---

## 1. Tổng quan bài toán phát hiện gian lận trên sàn TMĐT

Hoạt động gian lận thông tin trên các sàn thương mại điện tử (Shopee, TikTok Shop, Lazada) tập trung vào hai hành vi cốt lõi:
1. **Đánh giá ảo (Fake / Spam Reviews)**: Các bình luận được tạo có tổ chức (seeding, review farm, bot hoặc nội dung sinh bởi LLM) nhằm thổi phồng điểm uy tín gian hàng hoặc hạ bệ đối thủ.
2. **Sai lệch mô tả sản phẩm (Misleading Product Description — "Treo đầu dê bán thịt chó")**: Người bán sử dụng hình ảnh quảng cáo trau chuốt hoặc mô tả thổi phồng (ví dụ chất liệu cao cấp, hàng chính hãng, form chuẩn) khác xa với sản phẩm thực tế mà người mua nhận được.

### Nghiên cứu tại Việt Nam & Khoảng trống hiện tại
Đối với tiếng Việt, các nghiên cứu tiêu biểu gần đây xoay quanh bộ dữ liệu **ViSpamReviews** (Dinh et al., 2022) và **ViSpamReviews v2** (Luu et al.):
- **ViSpamReviews v1** thiết lập bài toán phát hiện đánh giá rác trên sàn TMĐT Việt Nam (nhị phân và đa lớp), trong đó **PhoBERT** đạt kết quả tốt nhất trong nhóm mô hình chỉ dùng văn bản (~86.89% macro-F1 nhị phân và ~72.17% đa lớp).
- **ViSpamReviews v2** bổ sung siêu dữ liệu (danh mục sản phẩm, thuộc tính phụ trợ) kết hợp cùng PhoBERT, cải thiện hiệu năng lên ~87.22% macro-F1 nhị phân và ~73.49% độ chính xác đa lớp.

**Hạn chế còn tồn tại**: Các nghiên cứu tiếng Việt hiện nay chủ yếu xử lý **đơn phương thức (chỉ văn bản đánh giá)** hoặc **văn bản + metadata cơ bản**, chưa khai thác:
- Đối chiếu chéo giữa **thông tin người bán (mô tả + ảnh quảng cáo)** và **phản hồi người mua (bình luận + ảnh chụp thực tế)**;
- Tín hiệu **hành vi theo thời gian/trùng lặp ảnh**;
- Cơ chế **AI giải thích (XAI)** để chỉ ra bằng chứng cụ thể cho người tiêu dùng và quản trị viên sàn.

---

## 2. Kiểm chứng tính nhất quán đa phương thức (Cross-Modal Consistency)

Trong thương mại điện tử hiện đại, người mua thường đính kèm ảnh chụp thực tế khi đánh giá. Các khảo sát gần đây về phát hiện đánh giá ảo chỉ ra 3 nhóm đặc trưng bổ trợ lẫn nhau:
- **Ngữ nghĩa văn bản (Textual Modality)**: Phát hiện văn phong sáo rỗng, lặp cấu trúc, cảm xúc thổi phồng hoặc mâu thuẫn giữa nội dung khen/chê và số sao.
- **Thị giác (Visual Modality)**: Nhận diện ảnh mạng/ảnh studio sao chép lại, ảnh mờ không liên quan sản phẩm, hoặc sự khác biệt chất liệu/kiểu dáng so với ảnh quảng cáo.
- **Hành vi & Thời gian (Behavioral Metadata)**: Độ bùng nổ đánh giá trong thời gian ngắn (*burstiness*), độ lệch giữa số sao (`rating`) và sắc thái bình luận, tần suất lặp từ/emoji, tỷ lệ trùng lặp ảnh giữa nhiều tài khoản.

### Các chiến lược hợp nhất đặc trưng (Multimodal Fusion)
1. **Hợp nhất sớm (Early Fusion)**: Nối trực tiếp vector đặc trưng văn bản, ảnh và hành vi thành một vector lớn rồi đưa vào bộ phân loại (MLP/XGBoost). Đơn giản nhưng khó mô hình hóa tương tác chi tiết giữa từng từ khóa mô tả và vùng ảnh tương ứng.
2. **Hợp nhất muộn (Late Fusion)**: Huấn luyện mô hình riêng cho từng nhánh rồi tổng hợp xác suất đầu ra. Dễ cài đặt nhưng bỏ qua tương quan chéo ở tầng đặc trưng.
3. **Hợp nhất trung gian với cơ chế chú ý chéo (Intermediate Fusion + Cross-Attention)**: Sử dụng Cross-Modal Attention để đối chiếu trực tiếp từng cụm từ trong mô tả/bình luận với từng vùng (*patch*) trên ảnh quảng cáo/ảnh người mua. Đây là kiến trúc trọng tâm được lựa chọn cho đề tài.

---

## 3. Các mô hình nền tảng được lựa chọn

### 3.1. Mô hình ngôn ngữ tiếng Việt: PhoBERT (`vinai/phobert-base-v2`)
- **Giới thiệu**: PhoBERT (Nguyen & Nguyen, EMNLP 2020) là mô hình ngôn ngữ đơn ngữ quy mô lớn dành riêng cho tiếng Việt, huấn luyện theo kiến trúc RoBERTa.
- **Ưu điểm**: Nắm bắt tốt ngữ nghĩa tiếng Việt, từ ghép và ngữ cảnh bình luận TMĐT (kể cả tiếng lóng, viết tắt sau khi chuẩn hóa).
- **Yêu cầu kỹ thuật bắt buộc**: PhoBERT dùng từ điển mức từ ghép có dấu gạch dưới (`sản_phẩm`, `chất_lượng`), do đó **bắt buộc phải tách từ tiếng Việt** (`underthesea`, `pyvi` hoặc `vncorenlp`) trước khi tokenize.

### 3.2. Mô hình thị giác & thị giác–ngôn ngữ: ViT & CLIP
- **Vision Transformer — ViT** (Dosovitskiy et al., ICLR 2021): Chia ảnh thành chuỗi các mảnh (*patches* kích thước 16×16 hoặc 32×32) và xử lý bằng Transformer Encoder, giúp giữ lại thông tin không gian (*patch tokens*) phục vụ Cross-Attention và trực quan hóa Heatmap.
- **CLIP** (Radford et al., ICML 2021): Học không gian biểu diễn chung giữa ảnh và văn bản thông qua học tương phản (*Contrastive Learning*) trên 400 triệu cặp ảnh–chú thích. Trong đề tài, bộ mã hóa ảnh của CLIP/ViT cung cấp đặc trưng thị giác giàu ngữ nghĩa để so khớp chéo ảnh quảng cáo – ảnh thực tế và chiếu về cùng không gian ẩn với PhoBERT.

---

## 4. Trí tuệ nhân tạo có khả năng giải thích (Explainable AI — XAI)

Để mô hình không hoạt động như "hộp đen", đề tài kết hợp hai phương pháp XAI bổ trợ theo từng dạng dữ liệu:
1. **SHAP — SHapley Additive exPlanations** (Lundberg & Lee, NeurIPS 2017):
   - Dựa trên lý thuyết trò chơi hợp tác (giá trị Shapley), bảo đảm các tính chất toán học chặt chẽ (*Local Accuracy, Missingness, Consistency*).
   - Ứng dụng trong đề tài: Tính mức độ đóng góp dương/âm của từng **từ/cụm từ tiếng Việt** (sau khi gom trọng số từ subword của PhoBERT về từ hoàn chỉnh) và từng **đặc trưng hành vi** (như độ lệch sao, ảnh trùng, mật độ review).
2. **Grad-CAM & Cross-Attention Heatmap** (Selvaraju et al., ICCV 2017):
   - Dùng gradient chảy vào tầng biểu diễn cuối (hoặc bản đồ chú ý trên patch tokens của ViT/CLIP) để tạo **bản đồ nhiệt trực quan**.
   - Ứng dụng trong đề tài: Khoanh vùng trực tiếp trên ảnh quảng cáo và ảnh người mua những chi tiết gây nghi ngờ sai lệch (ví dụ bề mặt vải, logo, đường may, lỗi sản phẩm).

---

## 5. So sánh tổng hợp & Đóng góp dự kiến của đề tài

| Hướng tiếp cận | Văn bản tiếng Việt | Ảnh QC vs Ảnh thực tế | Hành vi | Giải thích (XAI) |
| :--- | :---: | :---: | :---: | :---: |
| Bộ lọc từ khóa / Heuristic | Cơ bản | Không | Cơ bản | Luật thủ công |
| ViSpamReviews v1 (Dinh et al., 2022) | PhoBERT | Không | Không | Không |
| ViSpamReviews v2 (Luu et al.) | PhoBERT | Không | Metadata cơ bản | Không |
| **Đề xuất của đề tài (2027)** | **PhoBERT-v2** | **ViT/CLIP + Cross-Attention** | **Behavioral Gated Fusion** | **SHAP + Grad-CAM Heatmap** |

**Giá trị đóng góp chính**:
1. Xây dựng bộ dữ liệu đa phương thức tiếng Việt gán nhãn song song cho cả **đánh giá ảo** và **sai lệch mô tả** (quy mô 5.000–10.000 mẫu).
2. Thiết kế kiến trúc hợp nhất chéo `PhoBERT + ViT/CLIP + Cross-Attention + Behavioral MLP` tối ưu được trên GPU tầm trung (RTX 4050 6GB VRAM).
3. Tích hợp giải thích đa phương thức (SHAP + Heatmap) lên Web Demo giúp kiểm chứng trực tiếp từng quyết định cảnh báo.

---

## 6. Tài liệu tham khảo chính

1. Nguyen, D. Q., & Nguyen, A. T. (2020). *PhoBERT: Pre-trained language models for Vietnamese*. Findings of the Association for Computational Linguistics: EMNLP 2020, 1037–1042.
2. Dinh, C. V., Luu, S. T., & Nguyen, A. G. (2022). *Detecting Spam Reviews on Vietnamese E-commerce Websites*. ACIIDS 2022 (`arXiv:2207.14636`).
3. Luu, S. T., et al. *Metadata Integration for Spam Reviews Detection on Vietnamese E-commerce Websites* (ViSpamReviews v2).
4. Dosovitskiy, A., et al. (2021). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR 2021.
5. Radford, A., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision*. ICML 2021.
6. Lundberg, S. M., & Lee, S. I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS 2017.
7. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. ICCV 2017.
