# Hướng dẫn Thu thập & Hợp nhất Dữ liệu Thô (Phase 1 — Nội dung 3)

> Tài liệu này quy định **con số cụ thể cần thu thập ở từng sàn (Shopee & TikTok Shop)**, **cách chọn sản phẩm**, **cách lấy đủ 30 đánh giá kèm ảnh cho mỗi sản phẩm** và **cách gom dữ liệu về định dạng chuẩn** (`data/interim/samples.jsonl`).

---

## 1. Chốt chỉ tiêu số lượng cần thu thập

Mục tiêu đề tài là **5.000–10.000 mẫu** (mỗi mẫu = 1 cặp `Sản phẩm + 1 Đánh giá có kèm ảnh`).
Để vừa đạt chuẩn khoa học, vừa kịp tiến độ và train ổn định trên RTX 4050 6GB VRAM, ta chốt **mốc chuẩn: 6.000 mẫu** (từ **200 sản phẩm**, mỗi sản phẩm lấy **30 đánh giá có ảnh**).

*(Nếu có thêm thời gian làm dày dữ liệu lên 8.000–10.000 mẫu, chỉ cần nâng lên 40–50 đánh giá/sản phẩm hoặc tăng lên 270–330 sản phẩm theo đúng tỷ lệ bên dưới).*

### 1.1. Chia chỉ tiêu theo Sàn (Shopee 60% — TikTok Shop 40%)

| Sàn TMĐT | Tỷ lệ | Số sản phẩm cần lấy | Số đánh giá có ảnh / SP | Tổng số mẫu thu được |
| :--- | :---: | :---: | :---: | :---: |
| **Shopee** | 60% | **120 sản phẩm** | 30 đánh giá / SP | **3.600 mẫu** |
| **TikTok Shop** | 40% | **80 sản phẩm** | 30 đánh giá / SP | **2.400 mẫu** |
| **Tổng cộng** | **100%** | **200 sản phẩm** | **30 đánh giá / SP** | **6.000 mẫu** |

> **Tại sao Shopee 60% – TikTok Shop 40%?**
> Shopee có lượng đánh giá kèm ảnh thực tế dày và ổn định hơn để lấy đủ 30 review/sản phẩm, đồng thời có sẵn nguồn nghiên cứu mở (`ViMRHP`) để đối chiếu/bổ trợ. TikTok Shop đặc trưng bởi video/ảnh livestream và nhiều sản phẩm giá rẻ dễ sai lệch mô tả, giữ tỷ trọng 40% (2.400 mẫu) giúp mô hình học tốt cả hai sàn.

### 1.2. Chia chỉ tiêu theo Ngành hàng (trong 200 sản phẩm)

| Ngành hàng (`category`) | Tỷ lệ | Số SP Shopee | Số SP TikTok Shop | Tổng số SP | Tổng số mẫu (×30) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Thời trang** (`thoi_trang`: áo khoác, váy, túi, giày) | 40% | 48 SP | 32 SP | **80 SP** | **2.400 mẫu** |
| **Phụ kiện công nghệ & Gia dụng** (`phu_kien_cong_nghe`, `gia_dung`) | 35% | 42 SP | 28 SP | **70 SP** | **2.100 mẫu** |
| **Mỹ phẩm / Chăm sóc cá nhân** (`my_pham`) | 25% | 30 SP | 20 SP | **50 SP** | **1.500 mẫu** |
| **Tổng cộng** | **100%** | **120 SP** | **80 SP** | **200 SP** | **6.000 mẫu** |

### 1.3. Chia chỉ tiêu theo Nhóm sản phẩm (để không bị lệch nhãn)

Nếu chỉ lấy ngẫu nhiên các sản phẩm bán chạy nhất, gần như 90% mẫu sẽ là hàng tốt, mô hình sẽ không học được gian lận. Do đó **200 sản phẩm** bắt buộc chia thành **3 nhóm** như sau:

| Nhóm sản phẩm | Tỷ lệ | Shopee | TikTok Shop | Tổng SP | Tổng mẫu | Cách lấy review trong mỗi sản phẩm |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Nhóm A: Shop uy tín / Chuẩn mô tả** | 40% | 48 SP | 32 SP | **80 SP** | **2.400** | 25 review 4–5★ có ảnh + 5 review 1–3★ có ảnh |
| **Nhóm B: Nghi sai lệch mô tả ("Treo đầu dê...")** | 35% | 42 SP | 28 SP | **70 SP** | **2.100** | 18–20 review 1–3★ có ảnh + 10–12 review 4–5★ có ảnh |
| **Nhóm C: Nghi đánh giá ảo / Seeding** | 25% | 30 SP | 20 SP | **50 SP** | **1.500** | 20 review 5★ nghi seeding có ảnh + 10 review khác |

---

## 2. Cách tìm và chọn đúng sản phẩm trên Shopee & TikTok Shop

### 2.1. Điều kiện tối thiểu để chọn 1 sản phẩm đưa vào bộ dữ liệu
Một sản phẩm hợp lệ phải thỏa **đồng thời 3 điều kiện**:
1. Có **tối thiểu 30 đánh giá trong tab "Có hình ảnh / Có media"** (để đủ 30 mẫu/sản phẩm, tránh chọn sản phẩm quá ít review có ảnh).
2. Có **mô tả sản phẩm rõ ràng** (chất liệu, kích thước, dung lượng, công dụng...) và **ít nhất 2 ảnh quảng cáo** của người bán.
3. Không trùng sản phẩm đã lấy trước đó (khác `product_id`, ưu tiên khác shop để dữ liệu đa dạng).

### 2.2. Mẹo tìm nhanh từng nhóm sản phẩm
1. **Tìm Nhóm A (Hàng thật, đánh giá thật — 80 SP)**:
   - Lọc theo **Shopee Mall / Yêu thích+** hoặc **TikTok Shop Mall / Uy tín cao**.
   - Điểm sản phẩm từ **4.8★–5.0★**, lượt bán cao, đọc lướt 3–5 ảnh người mua thấy khớp với ảnh quảng cáo.
2. **Tìm Nhóm B (Sai lệch mô tả — 70 SP)**:
   - Tìm các sản phẩm giá rẻ bất thường so với mặt bằng (ví dụ áo dạ tweet 99k, tai nghe ANC 79k, túi da "cao cấp" 65k), hoặc các sản phẩm có điểm trung bình **3.2★–4.3★**.
   - Vào phần đánh giá -> bấm lọc **1 Sao, 2 Sao, 3 Sao** kết hợp **Có hình ảnh**. Nếu thấy người mua chụp ảnh hàng mỏng/nhăn/khác mẫu kèm phản ánh *"không giống hình", "treo đầu dê", "sai chất liệu"* -> chọn ngay sản phẩm đó.
   - **Lưu ý quan trọng**: Vẫn phải lấy kèm 10–12 review 4–5★ có ảnh của chính sản phẩm đó (vì tập test cần phân biệt review khen/chê trên cùng loại sản phẩm, không để mô hình học mẹo chỉ dựa vào `product_id`).
3. **Tìm Nhóm C (Đánh giá ảo / Seeding — 50 SP)**:
   - Tìm sản phẩm mới đăng nhưng lượt đánh giá 5★ tăng dồn dập cùng 1–2 ngày, hoặc shop bán giá rẻ kèm câu chữ khen lặp đi lặp lại.
   - Dấu hiệu nhận diện nhanh khi lướt tab 5★ có ảnh: nhiều tài khoản đăng ảnh chụp màn hình, ảnh phong cảnh/mờ tối không rõ sản phẩm, ảnh trùng nhau, hoặc ảnh lấy từ chính ảnh quảng cáo của shop.

---

## 3. Cách thu thập thực tế (Không cần copy-paste tay từng dòng)

### Nguyên tắc An toàn & Pháp lý
- Tuyệt đối không viết bot vượt CAPTCHA hay giả mạo đăng nhập.
- Không lưu thông tin cá nhân người mua (`ingest.py` tự băm `user_id` và che SĐT/email).

### Hai cách lấy dữ liệu hợp lệ (có thể kết hợp)

#### Cách A — Xuất từ trình duyệt thật khi bạn lướt xem sản phẩm (Áp dụng cho cả TikTok Shop & Shopee)
1. Mở trình duyệt Chrome/Edge bằng tài khoản bình thường của bạn.
2. Bấm `F12` -> chọn tab **Network** -> bật tích **Preserve log** (nếu cần) -> lọc theo **Fetch/XHR**.
3. Mở từng sản phẩm đã chọn ở Mục 2:
   - Lưu thông tin sản phẩm (tên, mô tả, giá, ảnh quảng cáo) vào file `products.csv` hoặc `products.jsonl`.
   - Kéo xuống phần đánh giá -> bấm bộ lọc **Có hình ảnh** -> bấm qua trang 1, 2, 3... (hoặc cuộn để tải đủ ~30 đánh giá theo tỷ lệ sao ở Bảng 1.3).
4. Chuột phải vào danh sách request trong tab Network -> chọn **Save all as HAR with content**, lưu vào `data/raw/har_exports/shopee/` hoặc `data/raw/har_exports/tiktok_shop/`.
5. Dùng script tách JSON từ file `.har` (có thể viết thêm khi bạn bắt đầu xuất các file `.har` đầu tiên) để gom tự động toàn bộ review và tải ảnh về `data/raw/images/`.

#### Cách B — Tận dụng bộ dữ liệu mở `ViMRHP` cho phần Shopee (Rút ngắn mạnh thời gian thu thập)
- Bộ dữ liệu nghiên cứu mở **`ViMRHP`** (`trucmtnguyen/ViMRHP` trên HuggingFace) có sẵn dữ liệu đánh giá Shopee kèm ảnh thuộc 4 ngành hàng (*Electronic, Fashion, HomeLifestyle, HealthBeauty*).
- Bạn có thể lấy **120 sản phẩm Shopee (3.600 mẫu)** từ `ViMRHP` (hoặc lấy một phần từ `ViMRHP` + phần còn lại tự xuất từ Shopee mới), sau đó tập trung tự xuất **80 sản phẩm TikTok Shop (2.400 mẫu)** qua trình duyệt để bảo đảm tính cập nhật và có đủ cả 2 sàn.

---

## 4. Cấu trúc lưu trữ dữ liệu thô (`data/raw/`)

```text
data/
├── labeling_guide.md
├── raw/
│   ├── shopee/
│   │   ├── products.csv          # Thông tin sản phẩm (product_id, title, desc, price, category, seller_images)
│   │   └── reviews.jsonl         # Đánh giá kèm review_images, rating, timestamp
│   ├── tiktok_shop/
│   │   ├── products.csv
│   │   └── reviews.jsonl
│   ├── har_exports/
│   │   ├── shopee/               # Các file .har xuất từ Shopee
│   │   └── tiktok_shop/          # Các file .har xuất từ TikTok Shop
│   └── images/
│       ├── seller/               # Ảnh quảng cáo của người bán
│       └── buyer/                # Ảnh chụp thực tế của người mua
└── interim/
    └── samples.jsonl             # Dữ liệu hợp nhất chuẩn hóa (đầu ra của pipeline)
```

### Quy ước các cột dữ liệu thô (`ingest.py` tự nhận diện)
- **Sản phẩm**: `product_id` (hoặc `itemid`, `item_id`), `product_title` (hoặc `title`, `name`), `product_desc` (hoặc `description`, `desc`), `price`, `category`, `seller_image_paths` (hoặc `seller_images`, `product_images`).
- **Đánh giá**: `review_id` (hoặc `cmtid`, `comment_id`), `user_id` (hoặc `userid`, `author_id`), `review_text` (hoặc `comment`, `content`), `rating` (hoặc `rating_star`, `stars`), `review_image_paths` (hoặc `review_images`, `images`), `timestamp` (hoặc `ctime`, `created_at`).
- **Nhãn (nếu đã gán)**: `is_fake_review`, `is_misleading_desc` (nếu chưa gán thì để trống/`null` rồi gán theo [labeling_guide.md](file:///e:/Project/vn-ecom-multimodal-xai/data/labeling_guide.md)).

---

## 5. Lịch thu thập chia nhỏ theo từng đợt (tránh quá tải)

Thay vì gom 1 lần 6.000 mẫu dễ nản và dễ sai sót, nên chia thành **4 đợt** (mỗi đợt ~50 sản phẩm = **1.500 mẫu**):
- **Đợt 1 (1.500 mẫu — Thử nghiệm & Kiểm tra pipeline)**: 30 SP Shopee + 20 SP TikTok Shop (đủ cả 3 nhóm A, B, C) -> Chạy `prepare_raw_data.py` hợp nhất và gán nhãn thử 200 mẫu đầu để kiểm tra quy tắc gán nhãn.
- **Đợt 2 (1.500 mẫu — Ngành Thời trang)**: 30 SP Shopee + 20 SP TikTok Shop.
- **Đợt 3 (1.500 mẫu — Ngành Phụ kiện công nghệ & Gia dụng)**: 30 SP Shopee + 20 SP TikTok Shop.
- **Đợt 4 (1.500 mẫu — Ngành Mỹ phẩm & Bù phần thiếu)**: 30 SP Shopee + 20 SP TikTok Shop -> Chốt mốc **6.000 mẫu** (200 sản phẩm).

---

## 6. Lệnh chạy chuẩn hóa & hợp nhất dữ liệu

### Chạy thử với dữ liệu giả lập (kiểm tra pipeline ngay)
```powershell
.\.venv\Scripts\python.exe scripts\prepare_raw_data.py --generate-demo
```

### Hợp nhất dữ liệu thật từ Shopee & TikTok Shop
```powershell
.\.venv\Scripts\python.exe scripts\prepare_raw_data.py `
  --input data\raw\shopee\reviews.jsonl data\raw\tiktok_shop\reviews.jsonl `
  --products data\raw\shopee\products.csv data\raw\tiktok_shop\products.csv `
  --output data\interim\samples.jsonl
```

Kết quả tạo ra `data/interim/samples.jsonl` đã tự động:
- Chuẩn hóa toàn bộ trường về 1 schema thống nhất theo [labeling_guide.md](file:///e:/Project/vn-ecom-multimodal-xai/data/labeling_guide.md).
- Lọc bỏ mẫu thiếu ảnh quảng cáo / ảnh đánh giá và loại bản ghi trùng lặp.
- Băm `user_id` thành `user_hash` và che SĐT / email / link trong văn bản.
