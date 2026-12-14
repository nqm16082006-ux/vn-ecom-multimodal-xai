# Báo cáo Phân tích Dữ liệu Khám phá (EDA) & Tiền xử lý — Phase 1

> **Nguồn dữ liệu**: `4` lĩnh vực Shopee Việt Nam (Electronic, Fashion, HealthBeauty, HomeLifestyle), đủ 100% ảnh quảng cáo và ảnh chụp thực tế.
> **Bộ tách từ tiếng Việt cho PhoBERT**: `pyvi` (`vinai/phobert-base-v2`, chuẩn hóa bảo thủ bảo toàn size `M` và ký tự đơn đa nghĩa).

---

## 1. Tổng quan chia tập & Kiểm chứng chống rò rỉ dữ liệu

- **Tổng số mẫu**: `6,463` mẫu đa phương thức (văn bản + cặp ảnh + 18 đặc trưng hành vi).
- **Kiểm tra rò rỉ (Zero Data Leakage)**: `product_id_overlap = 0`, `shop_id_overlap = 0` (**0% rò rỉ** giữa `train / val / test`).
- **Chuẩn hóa đặc trưng (`StandardScaler`)**: Chỉ `fit` trên tập `train` (`4,656` mẫu), sau đó `transform` sang `val` và `test`.

| Tập dữ liệu | Số mẫu | Số Shop | Số Sản phẩm | Dương tính Đánh giá ảo (Silver) | Dương tính Sai mô tả (Silver) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `train` | 4,656 | 552 | 782 | 698 (15.0%) | 628 (13.5%) |
| `val` | 951 | 116 | 199 | 184 (19.3%) | 157 (16.5%) |
| `test` | 856 | 118 | 183 | 136 (15.9%) | 134 (15.7%) |

---

## 2. Xử lý mất cân bằng dữ liệu (`class_weights` tính trên `train`)

| Tác vụ (Nhãn) | Số mẫu `train` | Dương tính (`1`) | Âm tính (`0`) | Tỷ lệ dương (%) | `BCE pos_weight` | `Focal Loss alpha` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `is_fake_review` | 4,656 | 698 | 3,958 | 14.99% | `5.6705` | `0.8501` |
| `is_misleading_desc` | 4,656 | 628 | 4,028 | 13.49% | `6.414` | `0.8651` |

---

## 3. Phân bố lĩnh vực, ngành hàng & số sao đánh giá

### 3.1. Phân bố theo lĩnh vực (`domain`)
| Lĩnh vực | Số mẫu | Tỷ lệ (%) |
| :--- | :---: | :---: |
| `Fashion` | 5,000 | 77.4% |
| `Electronic` | 563 | 8.7% |
| `HealthBeauty` | 464 | 7.2% |
| `HomeLifestyle` | 436 | 6.7% |

### 3.2. Phân bố theo nhóm ngành con (`sub_category`)
| Ngành hàng | Số mẫu | Tỷ lệ (%) |
| :--- | :---: | :---: |
| `ThoiTrangNam` | 1,033 | 16.0% |
| `ThoiTrangNu` | 928 | 14.4% |
| `GiayDepNu` | 882 | 13.6% |
| `DongHo` | 756 | 11.7% |
| `PhuKienNu` | 713 | 11.0% |
| `GiayDepNam` | 688 | 10.6% |
| `LinhKienMayTinh` | 146 | 2.3% |
| `ChanGaGoiNem` | 140 | 2.2% |
| `MayAnhMayQuayPhim` | 135 | 2.1% |
| `DungCuMassageTriLieu` | 126 | 1.9% |
| `Loa` | 102 | 1.6% |
| `ThietBiDienTu` | 100 | 1.5% |
| `DoGiaDung` | 97 | 1.5% |
| `NuocHoa` | 89 | 1.4% |
| `DoNoiThat` | 88 | 1.4% |
| `VatTuYTe` | 84 | 1.3% |
| `ThietBiSac` | 80 | 1.2% |
| `DoDungNhaBep` | 67 | 1.0% |
| `ChamSocDaMat` | 57 | 0.9% |
| `TrangDiem` | 56 | 0.9% |
| `DungCuPhuKienLamDep` | 52 | 0.8% |
| `DoTrangTri` | 44 | 0.7% |

### 3.3. Phân bố số sao (`rating`)
| Số sao | Số mẫu | Tỷ lệ (%) |
| :---: | :---: | :---: |
| 5 ★ | 5,390 | 83.4% |
| 4 ★ | 240 | 3.7% |
| 3 ★ | 383 | 5.9% |
| 2 ★ | 131 | 2.0% |
| 1 ★ | 319 | 4.9% |

---

## 4. Thống kê văn bản sau tách từ PhoBERT

- **Mô tả quảng cáo (`ad_text_phobert`)**: trung bình `26.2` token, trung vị `25.0`, p95 `39`, tối đa `83`.
- **Bình luận người mua (`review_text_phobert`, đã ghép `structured_tags`)**: trung bình `34.8` token, trung vị `31.0`, p95 `68`, tối đa `396`.
- Kết luận: Với `max_text_length = 256` trong `configs/base.yaml`, phần lớn mẫu (>95%) không bị cắt cụt thông tin.

---

## 5. Phân bố dấu hiệu Heuristic (Cơ sở đối chiếu)

### 5.1. Dấu hiệu Đánh giá ảo (`fake_review_reasons`)
| Dấu hiệu | Số mẫu phát hiện |
| :--- | :---: |
| `rating5_vs_neg_text_or_tag` | 814 |
| `dup_review_text` | 392 |
| `coin_or_irrelevant_media` | 371 |
| `burst_5star_30min` | 369 |
| `incentivized_or_unused` | 190 |
| `repeated_chars` | 189 |
| `dup_review_image_phash` | 146 |
| `high_freq_user` | 113 |

### 5.2. Dấu hiệu Sai lệch mô tả (`candidate_reasons`)
| Dấu hiệu | Số mẫu phát hiện |
| :--- | :---: |
| `low_rating` | 833 |
| `negative_text` | 816 |
| `negative_tag` | 233 |

---

## 6. Thống kê 18 đặc trưng hành vi (`StandardScaler` fit trên `train`)

| Đặc trưng (`feature`) | Ý nghĩa tiếng Việt | Trung bình (`train`) | Độ lệch chuẩn (`train`) |
| :--- | :--- | :---: | :---: |
| `rating` | Số sao đánh giá | 4.6100 | 1.0085 |
| `product_quality_rating` | Điểm chất lượng sản phẩm | 4.6100 | 1.0085 |
| `rating_delivery_gap` | Chênh lệch điểm giao hàng và chất lượng | 0.1289 | 0.6072 |
| `review_char_len` | Độ dài ký tự bình luận | 121.9581 | 93.8195 |
| `review_word_len` | Số từ trong bình luận | 28.1695 | 20.9992 |
| `ad_word_len` | Độ dài mô tả sản phẩm | 26.4373 | 7.4407 |
| `uppercase_ratio` | Tỷ lệ chữ viết hoa | 0.0289 | 0.0365 |
| `exclamation_count` | Số dấu chấm than (!) | 0.0777 | 0.5668 |
| `emoji_count` | Số biểu tượng cảm xúc (emoji) | 0.3778 | 1.7125 |
| `repeated_char_flag` | Kéo dài ký tự bất thường | 0.0281 | 0.1654 |
| `lexicon_sentiment_score` | Điểm sắc thái văn bản | 0.4598 | 0.3427 |
| `rating_sentiment_mismatch` | Độ lệch giữa số sao và nội dung | 0.4887 | 0.3204 |
| `review_text_dup_count` | Số lần lặp nguyên văn bình luận | 1.0784 | 0.3531 |
| `user_review_count` | Tần suất đánh giá của tài khoản | 1.1102 | 0.5346 |
| `burst_5star_count` | Mật độ đánh giá 5 sao trong 30 phút | 1.0941 | 1.4030 |
| `review_img_count` | Số ảnh người mua đính kèm | 2.2032 | 1.4474 |
| `review_img_dup_cluster_size` | Số ảnh trùng lặp (pHash) | 1.0288 | 0.2021 |
| `ad_rev_phash_dist` | Khoảng cách ảnh quảng cáo và ảnh thực tế | 31.2951 | 4.2631 |
