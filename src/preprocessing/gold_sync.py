"""Teammate labeling kit packaging, Cohen's Kappa agreement, and Gold label merging."""

from __future__ import annotations

import csv
import json
import random
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

TEAMMATE_README_TEMPLATE = """========================================================================
HƯỚNG DẪN GÁN NHÃN GOLD — ĐỀ TÀI NCKH VN E-COMMERCE MULTIMODAL XAI
========================================================================

Cảm ơn bạn đã đồng hành gán nhãn tập TEST! Bạn chỉ cần làm đúng 4 bước sau:

BƯỚC 1: Kéo mã nguồn từ GitHub (chỉ cần làm 1 lần)
  git clone https://github.com/nqm16082006-ux/vn-ecom-multimodal-xai.git
  cd vn-ecom-multimodal-xai
  (Nếu đã clone trước đó, chỉ cần chạy: git pull)

BƯỚC 2: Cài 3 thư viện nhẹ để mở web gán nhãn (KHÔNG cần PyTorch / GPU)
  pip install fastapi uvicorn pydantic

BƯỚC 3: Giải nén gói teammate_test_kit.zip này vào 1 thư mục
  Ví dụ giải nén vào: D:\\test_kit\\
  Bên trong có:
    - annotation_test_multitask.csv   ({n_test} mẫu tập test — BẮT BUỘC)
    - annotation_kappa_shared.csv     ({n_kappa} mẫu chấm chéo tính Cohen's Kappa — làm thêm ~8 phút)
    - images\\                         (đúng các ảnh cần hiển thị)

BƯỚC 4: Mở công cụ gán nhãn trên trình duyệt
  1) Gán tập TEST ({n_test} mẫu):
     python scripts\\labeling_tool.py --csv "D:\\test_kit\\annotation_test_multitask.csv" --images-dir "D:\\test_kit\\images" --port 8765

  2) Sau khi xong tập TEST, gán thêm {n_kappa} mẫu chấm chéo:
     python scripts\\labeling_tool.py --csv "D:\\test_kit\\annotation_kappa_shared.csv" --images-dir "D:\\test_kit\\images" --port 8765

  Mở Chrome/Edge vào: http://127.0.0.1:8765

PHÍM TẮT GÁN NHÃN CỰC NHANH (tự lưu sau mỗi lần bấm Enter):
  - Phím 1 : is_fake_review = 0 (Đánh giá thật)
  - Phím 2 : is_fake_review = 1 (Đánh giá ảo / nhận xu / ảnh không liên quan / seeding lặp)
  - Phím Q : is_misleading_desc = 0 (Đúng mô tả / khớp ảnh / chỉ lỗi shipper)
  - Phím W : is_misleading_desc = 1 (Sai lệch mô tả / khác ảnh quảng cáo / hàng lỗi)
  - Enter  : Lưu & chuyển sang mẫu tiếp theo
  - A / D  : Lùi / tiến mẫu để kiểm tra hoặc sửa lại

  LƯU Ý QUAN TRỌNG:
  - Nhớ xem kỹ quy tắc chi tiết trong file data/labeling_guide.md trên repo.
  - Công cụ tô màu gợi ý sẵn theo bộ luật máy, hãy luôn kiểm tra lại bằng mắt
    trước khi nhấn Enter!
  - Bạn có thể nghỉ giữa chừng bất cứ lúc nào; lần sau mở lại để bộ lọc "Chưa gán nhãn".

GỬI KẾT QUẢ LẠI CHO QUANG MINH:
  Chỉ cần gửi lại 2 tệp CSV nhỏ (~500 KB), KHÔNG cần gửi lại thư mục images:
    1) annotation_test_multitask.csv
    2) annotation_kappa_shared.csv
========================================================================
"""


def _read_csv_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


def _write_csv_rows(csv_path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def select_stratified_kappa_rows(
    val_rows: list[dict[str, str]],
    n_samples: int = 120,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Select stratified shared rows from val for independent inter-annotator Kappa check."""
    if n_samples <= 0 or not val_rows:
        return []
    n_target = min(n_samples, len(val_rows))

    rng = random.Random(seed)
    fake_bucket: list[dict[str, str]] = []
    mis_bucket: list[dict[str, str]] = []
    normal_bucket: list[dict[str, str]] = []

    for r in val_rows:
        is_fake_c = str(r.get("is_fake_review_candidate", "")).lower() == "true"
        is_mis_c = str(r.get("is_inconsistency_candidate", "")).lower() == "true"
        if is_fake_c:
            fake_bucket.append(r)
        elif is_mis_c:
            mis_bucket.append(r)
        else:
            normal_bucket.append(r)

    rng.shuffle(fake_bucket)
    rng.shuffle(mis_bucket)
    rng.shuffle(normal_bucket)

    q_fake = n_target // 3
    q_mis = n_target // 3
    q_norm = n_target - q_fake - q_mis

    picked: list[dict[str, str]] = []
    picked.extend(fake_bucket[:q_fake])
    picked.extend(mis_bucket[:q_mis])
    picked.extend(normal_bucket[:q_norm])

    picked_ids = {r["review_id"] for r in picked}
    leftovers = [r for r in (fake_bucket + mis_bucket + normal_bucket) if r["review_id"] not in picked_ids]
    if len(picked) < n_target:
        picked.extend(leftovers[: n_target - len(picked)])

    # Ensure blank labels for independent teammate annotation
    clean_shared: list[dict[str, str]] = []
    for row in picked:
        copy = dict(row)
        copy["is_fake_review"] = ""
        copy["is_misleading_desc"] = ""
        copy["visual_inconsistency"] = ""
        copy["textual_inconsistency"] = ""
        copy["annotator_note"] = ""
        copy["label_source"] = "pending_kappa_teammate"
        clean_shared.append(copy)
    return clean_shared


def pack_teammate_kit(
    test_csv: Path,
    val_csv: Path,
    images_dir: Path,
    output_zip: Path,
    kappa_samples: int = 120,
    seed: int = 42,
) -> dict[str, Any]:
    """Package test CSV, optional Kappa shared CSV, needed images, and instructions into one ZIP."""
    test_fields, test_rows = _read_csv_rows(test_csv)
    val_fields, val_rows = _read_csv_rows(val_csv)

    kappa_rows = select_stratified_kappa_rows(val_rows, n_samples=kappa_samples, seed=seed)

    # Collect unique required images for test + kappa_shared
    needed_images: set[str] = set()
    for row in test_rows + kappa_rows:
        for col in ("matched_ad_image", "primary_review_image"):
            rel = str(row.get(col) or "").strip()
            if rel:
                needed_images.add(rel)

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_zip.parent / "_tmp_teammate_pack"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    kappa_csv_tmp = tmp_dir / "annotation_kappa_shared.csv"
    if kappa_rows:
        _write_csv_rows(kappa_csv_tmp, val_fields, kappa_rows)

    readme_text = TEAMMATE_README_TEMPLATE.format(n_test=len(test_rows), n_kappa=len(kappa_rows))

    packed_images = 0
    missing_images: list[str] = []

    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        zf.writestr("HUONG_DAN_DONG_DOI.txt", readme_text.encode("utf-8"))
        zf.write(test_csv, arcname="annotation_test_multitask.csv")
        if kappa_rows:
            zf.write(kappa_csv_tmp, arcname="annotation_kappa_shared.csv")

        for rel in sorted(needed_images):
            src_img = images_dir / rel
            if src_img.exists():
                # Store already-compressed JPEGs with ZIP_STORED for maximum speed
                zf.write(src_img, arcname=f"images/{rel}", compress_type=zipfile.ZIP_STORED)
                packed_images += 1
            else:
                missing_images.append(rel)

    # Clean temporary CSV
    if kappa_csv_tmp.exists():
        kappa_csv_tmp.unlink()
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    zip_mb = round(output_zip.stat().st_size / (1024 * 1024), 2)
    return {
        "output_zip": str(output_zip),
        "zip_size_mb": zip_mb,
        "test_rows": len(test_rows),
        "kappa_shared_rows": len(kappa_rows),
        "packed_images": packed_images,
        "missing_images": len(missing_images),
    }


def compute_cohens_kappa(labels_a: list[int], labels_b: list[int]) -> dict[str, Any]:
    """Compute binary Cohen's Kappa agreement score between two independent annotators."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Two label lists must have identical length")
    n = len(labels_a)
    if n == 0:
        return {"n_paired": 0, "agreement_pct": 0.0, "kappa": None, "interpretation": "Chưa có dữ liệu"}

    agree = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
    p_o = agree / n

    p_a1 = sum(1 for a in labels_a if a == 1) / n
    p_b1 = sum(1 for b in labels_b if b == 1) / n
    p_e = p_a1 * p_b1 + (1.0 - p_a1) * (1.0 - p_b1)

    if abs(1.0 - p_e) < 1e-12:
        kappa = 1.0 if agree == n else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)

    if kappa >= 0.85:
        interp = "Rất tốt (>= 0.85)"
    elif kappa >= 0.75:
        interp = "Tốt — Đạt chuẩn NCKH (>= 0.75)"
    elif kappa >= 0.60:
        interp = "Khá (0.60–0.75 — nên thảo luận lại ca lệch)"
    else:
        interp = "Chưa đạt (< 0.60 — cần rà soát lại quy tắc gán nhãn)"

    return {
        "n_paired": n,
        "agree_count": agree,
        "disagree_count": n - agree,
        "agreement_pct": round(100.0 * p_o, 2),
        "kappa": round(float(kappa), 4),
        "interpretation": interp,
    }


def _parse_binary_cell(raw: Any) -> int | None:
    s = str(raw or "").strip()
    if s == "":
        return None
    if s in ("0", "1", "0.0", "1.0"):
        return int(float(s))
    raise ValueError(f"Giá trị nhãn không hợp lệ (chỉ chấp nhận 0 hoặc 1): {raw!r}")


def _load_gold_map(csv_path: Path) -> tuple[dict[str, dict[str, Any]], int, int]:
    _, rows = _read_csv_rows(csv_path)
    gold_map: dict[str, dict[str, Any]] = {}
    labeled = 0
    unlabeled = 0
    for r in rows:
        rid = str(r["review_id"]).strip()
        fake_v = _parse_binary_cell(r.get("is_fake_review"))
        mis_v = _parse_binary_cell(r.get("is_misleading_desc"))
        if fake_v is not None and mis_v is not None:
            labeled += 1
            gold_map[rid] = {
                "is_fake_review": fake_v,
                "is_misleading_desc": mis_v,
                "annotator_note": str(r.get("annotator_note") or "").strip(),
            }
        else:
            unlabeled += 1
    return gold_map, labeled, unlabeled


def merge_gold_labels_into_processed(
    val_csv: Path,
    test_csv: Path,
    processed_dir: Path,
    kappa_teammate_csv: Path | None = None,
    strict_complete: bool = False,
) -> dict[str, Any]:
    """Merge human-annotated val and test CSVs into processed/val.jsonl and processed/test.jsonl."""
    val_gold, val_labeled, val_unlabeled = _load_gold_map(val_csv)
    test_gold, test_labeled, test_unlabeled = _load_gold_map(test_csv)

    if strict_complete and (val_unlabeled > 0 or test_unlabeled > 0):
        raise ValueError(
            f"Còn mẫu chưa gán nhãn! val_unlabeled={val_unlabeled}, test_unlabeled={test_unlabeled}"
        )

    split_reports: dict[str, Any] = {}
    for split_name, gold_map, labeled_cnt, unlabeled_cnt in (
        ("val", val_gold, val_labeled, val_unlabeled),
        ("test", test_gold, test_labeled, test_unlabeled),
    ):
        jsonl_path = processed_dir / f"{split_name}.jsonl"
        records = [json.loads(line) for line in jsonl_path.open("r", encoding="utf-8") if line.strip()]
        updated = 0
        pos_fake = 0
        pos_mis = 0
        combo_counts: Counter[str] = Counter()

        for rec in records:
            rid = str(rec["review_id"]).strip()
            if rid in gold_map:
                g = gold_map[rid]
                rec["is_fake_review"] = g["is_fake_review"]
                rec["is_misleading_desc"] = g["is_misleading_desc"]
                rec["annotator_note"] = g["annotator_note"]
                rec["label_source"] = "gold_human"
                updated += 1
                pos_fake += g["is_fake_review"]
                pos_mis += g["is_misleading_desc"]
                combo_counts[f"({g['is_fake_review']},{g['is_misleading_desc']})"] += 1

        tmp_path = jsonl_path.with_suffix(".jsonl.tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp_path.replace(jsonl_path)

        split_reports[split_name] = {
            "total_records": len(records),
            "gold_merged": updated,
            "csv_labeled": labeled_cnt,
            "csv_unlabeled": unlabeled_cnt,
            "gold_fake_pos": pos_fake,
            "gold_misleading_pos": pos_mis,
            "combo_2x2": dict(sorted(combo_counts.items())),
        }

    kappa_report: dict[str, Any] | None = None
    if kappa_teammate_csv is not None and kappa_teammate_csv.exists():
        team_map, team_labeled, team_unlabeled = _load_gold_map(kappa_teammate_csv)
        shared_ids = sorted(set(val_gold.keys()) & set(team_map.keys()))
        fake_a = [val_gold[rid]["is_fake_review"] for rid in shared_ids]
        fake_b = [team_map[rid]["is_fake_review"] for rid in shared_ids]
        mis_a = [val_gold[rid]["is_misleading_desc"] for rid in shared_ids]
        mis_b = [team_map[rid]["is_misleading_desc"] for rid in shared_ids]
        disagreed_ids = [
            rid
            for rid in shared_ids
            if val_gold[rid]["is_fake_review"] != team_map[rid]["is_fake_review"]
            or val_gold[rid]["is_misleading_desc"] != team_map[rid]["is_misleading_desc"]
        ]
        kappa_report = {
            "teammate_labeled": team_labeled,
            "teammate_unlabeled": team_unlabeled,
            "paired_with_val": len(shared_ids),
            "is_fake_review": compute_cohens_kappa(fake_a, fake_b),
            "is_misleading_desc": compute_cohens_kappa(mis_a, mis_b),
            "disagreed_review_ids": disagreed_ids,
        }

    return {
        "splits": split_reports,
        "inter_annotator_kappa": kappa_report,
    }
