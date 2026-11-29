# Hướng dẫn gán nhãn & Chuẩn hóa bộ dữ liệu (Labeling Guide) — Nội dung 2

> Tài liệu này quy định chuẩn dữ liệu và quy tắc gán nhãn thống nhất cho bài toán **phát hiện đánh giá ảo** và **gian lận mô tả sản phẩm** trên Shopee & TikTok Shop (mục tiêu **5.000–10.000 mẫu** kèm hình ảnh).

---

## 1. Đơn vị mẫu & Định dạng lưu trữ (`samples.jsonl`)

Mỗi dòng trong `data/interim/samples.jsonl` biểu diễn **1 cặp Sản phẩm (Seller) – Đánh giá có ảnh (Buyer)**:
Ví dụ:
```json
{
  "sample_id": "sp_100245_rev_88912",
  "product_id": "sp_100245",
  "review_id": "rev_88912",
  "user_hash": "a94a8fe5ccb19ba61c4c0873d391e987",
  "platform": "shopee",
  "category": "thoi_trang_nu",
  "product_title": "Áo khoác dạ tweed nữ dáng ngắn cao cấp",
  "product_desc": "Chất dạ tweed dày 2 lớp, có lót lụa, nút ngọc trai chắc chắn...",
  "price": 249000,
  "seller_image_paths": ["images/seller/sp_100245_0.jpg"],
  "review_text": "Áo mỏng dính như tờ giấy, chỉ thừa tùm lum, không có lớp lót như shop ghi.",
  "rating": 2,
  "review_image_paths": ["images/buyer/rev_88912_0.jpg"],
  "timestamp": "2026-10-14T20:15:00+07:00",
  "is_fake_review": 0,
  "is_misleading_desc": 1,
  "annotator_note": "Ảnh thực tế vải mỏng, thiếu lớp lót so với mô tả"
}
```

### Quy tắc bảo mật & thu thập hợp lệ
- **Không lưu PII**: Mã hóa `user_id` thành `user_hash` (SHA-256), xóa tên hiển thị, số điện thoại, địa chỉ cá nhân nếu xuất hiện trong văn bản.
- **Không vượt anti-bot**: Tuyệt đối không dùng script vượt CAPTCHA hoặc giả mạo phiên đăng nhập. Chỉ thu thập từ các nguồn hợp lệ, trang sản phẩm công khai hoặc trích xuất dữ liệu phiên duyệt hợp pháp của chính người nghiên cứu.

---

## 2. Định nghĩa 2 nhãn độc lập (Multi-label Binary)

Mỗi mẫu được gán **đồng thời 2 nhãn nhị phân** (`0` hoặc `1`). Hai nhãn này **độc lập nhau** (một mẫu có thể cùng lúc bằng `1` ở cả hai nhãn hoặc chỉ 1 trong 2).

### 2.1. Nhãn 1 — `is_fake_review` (Đánh giá ảo / Seeding / Spam)

Gán **`1`** khi bình luận thuộc ít nhất một trong các dấu hiệu rõ ràng sau:
1. **Bình luận sáo rỗng / Lặp mẫu có hệ thống**: Văn bản chỉ copy lời bài hát, thơ, chuỗi ký tự vô nghĩa để lấy xu, hoặc lặp nguyên văn/khung câu giữa nhiều tài khoản khác nhau (ví dụ: *"Sản phẩm tốt lắm mọi người nên mua nhé"*, *"Giao hàng nhanh đóng gói cẩn thận 10 điểm"* đi kèm ảnh không liên quan).
2. **Ảnh đính kèm giả mạo / Không liên quan / Trùng lặp**:
   - Ảnh chụp màn hình, ảnh đen, ảnh phong cảnh/meme/thú cưng không phải sản phẩm.
   - Ảnh lấy từ ảnh quảng cáo của chính shop hoặc trùng hash với nhiều review khác trên cùng sản phẩm / sản phẩm khác.
3. **Mâu thuẫn nội tại hoặc Seeding bất thường**:
   - Đánh giá 5 sao khen nức nở bằng câu chữ quảng cáo công nghiệp nhưng ảnh chụp lộ rõ hàng lỗi/hàng khác loại (hoặc ngược lại: chấm 5 sao nhưng văn bản chê thậm tệ do đặt nhầm/bot lỗi).
   - Cụm nhiều tài khoản đánh giá cùng khung giờ ngắn (*burstiness*) với văn phong đồng nhất.

Gán **`0`** (Đánh giá thật) khi:
- Bình luận phản ánh trải nghiệm thực tế cụ thể (dù ngắn, ví dụ *"Vải hơi mỏng nhưng mặc mát, giao 3 ngày"*) và ảnh chụp thực tế đúng sản phẩm trên tay người dùng.
- **Lưu ý quan trọng**: Không gán nhãn `1` chỉ vì khách viết ngắn, sai chính tả nhẹ hoặc dùng teencode phổ biến (`"sp ok"`, `"dep lam"`), nếu ảnh thực tế là ảnh thật do người mua tự chụp đúng sản phẩm.

---

### 2.2. Nhãn 2 — `is_misleading_desc` (Gian lận / Sai lệch mô tả & ảnh quảng cáo)

**Điều kiện tiên quyết**: Đánh giá của người mua phải có tính tham khảo thực tế (ảnh chụp sản phẩm thật hoặc mô tả chi tiết thực tế nhận hàng). Nếu review là spam hoàn toàn bằng ảnh đen/meme không thể đối chiếu sản phẩm thật -> đặt `is_misleading_desc = 0` (tránh nhiễu nhãn).

Gán **`1`** khi có bằng chứng sai lệch rõ rệt giữa **Thông tin quảng cáo (Seller)** và **Sản phẩm thực tế (Buyer)**:
1. **Sai lệch thị giác (Ảnh QC vs Ảnh thực tế)**:
   - Khác biệt rõ về kiểu dáng, phom dáng, họa tiết, độ dày chất liệu, phụ kiện đi kèm hoặc màu sắc sai lệch hoàn toàn (không phải chênh sáng nhẹ).
   - Ảnh quảng cáo là hàng thiết kế/chính hãng sắc nét nhưng ảnh thực tế là hàng gia công thô, nhăn nhúm, lệch logo/nhãn mác.
2. **Sai lệch thông số / cam kết trong văn bản mô tả**:
   - Mô tả khẳng định *"da bò thật"*, *"chống nước 100%"*, *"dung lượng 20.000mAh"*, *"có lớp lót"*, *"chính hãng"* nhưng người mua chụp ảnh/phản ánh rõ là giả da bong tróc, không có lót, sai kích thước hoặc sai thông số kỹ thuật.
   - Gửi nhầm/tráo mẫu mã kém chất lượng so với phân loại đã quảng cáo.

Gán **`0`** (Mô tả trung thực / Khớp thực tế) khi:
- Ảnh người mua chụp khớp với kiểu dáng, chất liệu và mô tả chính của người bán (chỉ khác biệt nhỏ về ánh sáng phòng chụp hoặc góc máy).
- Hoặc người mua chỉ phàn nàn về **dịch vụ vận chuyển** (shipper giao chậm, hộp móp nhẹ do vận chuyển) chứ bản thân sản phẩm không sai mô tả.

---

## 3. Bảng tổng hợp 4 trường hợp kết hợp

| `is_fake_review` | `is_misleading_desc` | Ý nghĩa thực tế | Ví dụ điển hình |
| :---: | :---: | :--- | :--- |
| `0` | `0` | **Sản phẩm & Đánh giá đáng tin** | Ảnh người mua đúng áo shop đăng, review nhận xét thật về chất vải và size. |
| `1` | `0` | **Đánh giá ảo / Seeding** | Review 5 sao lặp văn mẫu để kiếm xu, đính kèm ảnh chụp màn hình / ảnh mạng không liên quan. |
| `0` | `1` | **Gian lận mô tả ("Treo đầu dê...")** | Người mua thật chụp ảnh nhận hàng bị mỏng/lệch form/sai chất liệu và phản ánh rõ sự khác biệt. |
| `1` | `1` | **Cả 2 (Seeding che đậy hàng lởm)** | Ảnh thực tế khác mô tả nhưng review vẫn cố tình đánh 5 sao khen giả tạo bằng văn mẫu bot/seeding. |

---

## 4. Quy trình gán nhãn & Kiểm soát chất lượng (QA)

1. **Gợi ý phân bổ ngành hàng (5.000–10.000 mẫu)**:
   - Ưu tiên các ngành hàng có tỷ lệ tranh chấp mô tả – ảnh thực tế cao trên Shopee & TikTok Shop: **Thời trang (quần áo, túi xách, giày dép)** (~40%), **Phụ kiện công nghệ & Gia dụng nhỏ** (~35%), **Mỹ phẩm / Chăm sóc cá nhân** (~25%).
2. **Gán nhãn 2 vòng**:
   - **Vòng 1**: Gán nhãn theo từng nhóm `product_id` (đọc kỹ `product_title`, `product_desc`, `seller_image_paths` trước, sau đó duyệt lần lượt các review của sản phẩm đó để dễ phát hiện trùng ảnh hoặc seeding theo cụm).
   - **Vòng 2 (Kiểm tra chéo)**: Chọn ngẫu nhiên tối thiểu **10%–15% số mẫu** (tối thiểu 500 mẫu) để người thứ 2 (hoặc kiểm tra lại độc lập sau 3–5 ngày) gán nhãn lại không nhìn nhãn cũ.
3. **Ngưỡng độ tin cậy (Inter-Annotator Agreement)**:
   - Tính chỉ số **Cohen's Kappa ($\kappa$)** cho từng nhãn (`is_fake_review` và `is_misleading_desc`).
   - Mục tiêu đạt **$\kappa \ge 0.75$** trước khi đưa bộ dữ liệu vào huấn luyện chính thức; các ca bất đồng phải thảo luận để bổ sung ví dụ vào mục 2 của tài liệu này.

---

## 5. Bộ Heuristic Rule đối chiếu (Baseline luật thủ công)

Phục vụ đối chiếu với mô hình Deep Learning ở Phase 2, các dấu hiệu nghi ngờ mức độ cao được tổng hợp thành luật tham khảo:
- **Rule F1 (Trùng lặp ảnh)**: Ảnh review có khoảng cách perceptual hash (`phash` Hamming distance $\le 4$) với $\ge 2$ review khác hoặc trùng với ảnh quảng cáo của shop.
- **Rule F2 (Lệch sao – nội dung)**: `rating == 5` nhưng văn bản chứa các từ khóa phàn nàn mạnh (*"lừa đảo", "khác ảnh", "rách", "mỏng dính", "hỏng"*) hoặc ngược lại `rating == 1` nhưng văn bản toàn lời khen mẫu.
- **Rule F3 (Seeding cụm thời gian)**: Cùng `product_id` có $\ge 5$ review trong vòng 30 phút có độ dài tương đồng và cùng `rating == 5`.
- **Rule M1 (Từ khóa phản ánh sai mô tả)**: Người mua (đã xác thực không phải spam ảnh mạng) nhắc đến các cụm từ *"khác mô tả", "không giống hình", "treo đầu dê", "hàng giả", "sai chất liệu"*.
