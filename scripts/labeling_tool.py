r"""Lightweight local FastAPI labeling tool with side-by-side ad vs. buyer images.

Usage:
    .\.venv\Scripts\python.exe scripts\labeling_tool.py --csv "F:\DL HocMay\annotation_val_multitask.csv" --images-dir "F:\DL HocMay\images" --port 8765
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field


class LabelUpdate(BaseModel):
    review_id: str
    is_fake_review: int = Field(..., ge=0, le=1)
    is_misleading_desc: int = Field(..., ge=0, le=1)
    visual_inconsistency: int | None = Field(default=None, ge=0, le=1)
    textual_inconsistency: int | None = Field(default=None, ge=0, le=1)
    annotator_note: str = ""


HTML_PAGE = """<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Công cụ Gán nhãn 2 vế — VN E-Commerce Multimodal XAI</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; }
    header { display: flex; justify-content: space-between; align-items: center; padding: 12px 20px; background: #1e293b; border-bottom: 1px solid #334155; flex-wrap: wrap; gap: 10px; }
    .badge { display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; margin-right: 6px; }
    .badge-warn { background: #7f1d1d; color: #fecaca; }
    .badge-info { background: #1e3a8a; color: #bfdbfe; }
    .badge-ok { background: #14532d; color: #bbf7d0; }
    .container { max-width: 1320px; margin: 16px auto; padding: 0 16px; display: grid; grid-template-columns: 1.2fr 1fr; gap: 16px; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }
    .images { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    .img-box { background: #0f172a; border-radius: 8px; padding: 8px; text-align: center; }
    .img-box img { max-width: 100%; max-height: 360px; object-fit: contain; border-radius: 6px; }
    .img-label { font-size: 13px; font-weight: 700; margin-bottom: 6px; color: #94a3b8; }
    .field { margin-bottom: 10px; }
    .field-title { font-size: 12px; text-transform: uppercase; color: #94a3b8; margin-bottom: 4px; }
    .review-box { background: #0f172a; padding: 10px; border-radius: 8px; line-height: 1.5; white-space: pre-wrap; }
    .btn-row { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 8px; }
    button { border: none; border-radius: 8px; padding: 9px 14px; font-size: 14px; font-weight: 600; cursor: pointer; background: #334155; color: #f8fafc; }
    button:hover { background: #475569; }
    button.active-0 { background: #16a34a; color: #fff; }
    button.active-1 { background: #dc2626; color: #fff; }
    button.primary { background: #2563eb; color: #fff; }
    button.primary:hover { background: #1d4ed8; }
    select, input[type="text"] { background: #0f172a; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 7px 10px; }
    .shortcuts { font-size: 12px; color: #94a3b8; margin-top: 10px; }
    @media (max-width: 900px) { .container { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header>
    <div>
      <strong>Gán nhãn Gold (2 vế: Đánh giá ảo & Sai lệch mô tả)</strong>
      <span id="stats" class="badge badge-ok" style="margin-left:10px;">Đang tải...</span>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <select id="filterMode">
        <option value="unlabeled">Chưa gán nhãn</option>
        <option value="fake_cand">Ứng viên Đánh giá ảo</option>
        <option value="mismatch_cand">Ứng viên Sai lệch mô tả</option>
        <option value="all">Tất cả mẫu</option>
      </select>
      <button onclick="prevItem()">← Trước (A)</button>
      <span id="counter">0 / 0</span>
      <button onclick="nextItem()">Sau (D) →</button>
    </div>
  </header>

  <div class="container">
    <div class="card">
      <div class="images">
        <div class="img-box">
          <div class="img-label">Ảnh Quảng Cáo (Người bán)</div>
          <img id="adImg" alt="Ảnh quảng cáo" />
        </div>
        <div class="img-box">
          <div class="img-label">Ảnh Thực Tế (Người mua)</div>
          <img id="revImg" alt="Ảnh người mua" />
        </div>
      </div>
      <div class="field" style="margin-top:12px;">
        <div class="field-title">Sản phẩm & Phân loại</div>
        <div id="prodInfo" style="font-weight:600;"></div>
      </div>
      <div class="field">
        <div class="field-title">Tag cấu trúc Shopee & Dấu hiệu tự động phát hiện</div>
        <div id="signals"></div>
      </div>
    </div>

    <div class="card">
      <div class="field">
        <div class="field-title">Đánh giá của người mua (<span id="ratingInfo"></span>)</div>
        <div id="reviewText" class="review-box"></div>
      </div>

      <div class="field">
        <div class="field-title">Nhãn 1 — is_fake_review (Đánh giá ảo / Nhận xu / Seeding)</div>
        <div class="btn-row">
          <button id="fake0" onclick="setFake(0)">0 - Đánh giá thật (Phím 1)</button>
          <button id="fake1" onclick="setFake(1)">1 - Đánh giá ảo / Spam (Phím 2)</button>
        </div>
      </div>

      <div class="field">
        <div class="field-title">Nhãn 2 — is_misleading_desc (Sai lệch mô tả / Treo đầu dê)</div>
        <div class="btn-row">
          <button id="mis0" onclick="setMis(0)">0 - Đúng mô tả / Ảnh khớp (Phím Q)</button>
          <button id="mis1" onclick="setMis(1)">1 - Sai lệch mô tả / Ảnh khác (Phím W)</button>
        </div>
      </div>

      <div class="field">
        <div class="field-title">Ghi chú ngắn (tùy chọn)</div>
        <input id="noteInput" type="text" style="width:100%;" placeholder="VD: Ảnh mạng nhận xu / Vải mỏng khác hình..." />
      </div>

      <div class="btn-row">
        <button class="primary" onclick="saveAndNext()">Lưu & Mẫu kế tiếp (Enter)</button>
      </div>
      <div class="shortcuts">
        Phím tắt: <b>1/2</b> chọn Đánh giá ảo (0/1) · <b>Q/W</b> chọn Sai lệch mô tả (0/1) · <b>Enter</b> Lưu &amp; tiếp · <b>A/D</b> lùi/tiến.
      </div>
    </div>
  </div>

  <script>
    let allItems = [];
    let viewItems = [];
    let idx = 0;
    let curFake = 0;
    let curMis = 0;

    async function loadData() {
      const res = await fetch('/api/items');
      allItems = await res.json();
      applyFilter();
    }

    function applyFilter() {
      const mode = document.getElementById('filterMode').value;
      if (mode === 'unlabeled') {
        viewItems = allItems.filter(x => x.is_fake_review === '' || x.is_misleading_desc === '');
      } else if (mode === 'fake_cand') {
        viewItems = allItems.filter(x => x.is_fake_review_candidate === 'true');
      } else if (mode === 'mismatch_cand') {
        viewItems = allItems.filter(x => x.is_inconsistency_candidate === 'true');
      } else {
        viewItems = [...allItems];
      }
      idx = 0;
      render();
    }

    function updateButtons() {
      document.getElementById('fake0').className = curFake === 0 ? 'active-0' : '';
      document.getElementById('fake1').className = curFake === 1 ? 'active-1' : '';
      document.getElementById('mis0').className = curMis === 0 ? 'active-0' : '';
      document.getElementById('mis1').className = curMis === 1 ? 'active-1' : '';
    }

    function setFake(v) { curFake = v; updateButtons(); }
    function setMis(v) { curMis = v; updateButtons(); }

    function render() {
      const done = allItems.filter(x => x.is_fake_review !== '' && x.is_misleading_desc !== '').length;
      document.getElementById('stats').textContent = `Đã gán: ${done} / ${allItems.length}`;
      if (viewItems.length === 0) {
        document.getElementById('counter').textContent = '0 / 0';
        document.getElementById('reviewText').textContent = 'Không còn mẫu nào trong bộ lọc này!';
        return;
      }
      if (idx >= viewItems.length) idx = viewItems.length - 1;
      if (idx < 0) idx = 0;
      const item = viewItems[idx];
      document.getElementById('counter').textContent = `${idx + 1} / ${viewItems.length}`;
      document.getElementById('adImg').src = `/image?path=${encodeURIComponent(item.matched_ad_image)}`;
      document.getElementById('revImg').src = `/image?path=${encodeURIComponent(item.primary_review_image)}`;
      document.getElementById('prodInfo').textContent =
        `[${item.sub_category}] ${item.product_name} — Phân loại: ${item.purchased_variant_primary || 'N/A'}`;
      document.getElementById('ratingInfo').textContent = `${item.rating} sao · review_id=${item.review_id}`;
      document.getElementById('reviewText').textContent = item.clean_review_text || '(Trống)';

      const sigDiv = document.getElementById('signals');
      sigDiv.innerHTML = '';
      const addBadge = (txt, cls) => {
        const s = document.createElement('span');
        s.className = 'badge ' + cls;
        s.textContent = txt;
        sigDiv.appendChild(s);
      };
      if (item.structured_tags && item.structured_tags !== '{}') {
        addBadge('Tags: ' + item.structured_tags, 'badge-info');
      }
      const fakeR = JSON.parse(item.fake_review_reasons || '[]');
      fakeR.forEach(r => addBadge('Ảo: ' + r, 'badge-warn'));
      const misR = JSON.parse(item.candidate_reasons || '[]');
      misR.forEach(r => addBadge('Lệch: ' + r, 'badge-warn'));
      if (Number(item.review_img_dup_cluster_size) >= 2) {
        addBadge(`Ảnh trùng cụm ${item.review_img_dup_cluster_size}`, 'badge-warn');
      }
      if (item.ad_rev_phash_dist !== '' && Number(item.ad_rev_phash_dist) <= 8) {
        addBadge(`pHash cách ảnh QC: ${item.ad_rev_phash_dist}`, 'badge-warn');
      }

      curFake = item.is_fake_review !== '' ? Number(item.is_fake_review) : (fakeR.length > 0 ? 1 : 0);
      curMis = item.is_misleading_desc !== '' ? Number(item.is_misleading_desc) : (misR.length > 0 ? 1 : 0);
      document.getElementById('noteInput').value = item.annotator_note || '';
      updateButtons();
    }

    async function saveAndNext() {
      if (viewItems.length === 0) return;
      const item = viewItems[idx];
      const payload = {
        review_id: item.review_id,
        is_fake_review: curFake,
        is_misleading_desc: curMis,
        annotator_note: document.getElementById('noteInput').value || ''
      };
      const res = await fetch('/api/label', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      if (!res.ok) { alert('Lỗi lưu nhãn!'); return; }
      item.is_fake_review = String(curFake);
      item.is_misleading_desc = String(curMis);
      item.annotator_note = payload.annotator_note;
      item.label_source = 'gold_human';
      if (document.getElementById('filterMode').value === 'unlabeled') {
        viewItems.splice(idx, 1);
      } else {
        idx = Math.min(idx + 1, viewItems.length - 1);
      }
      render();
    }

    function nextItem() { idx = Math.min(idx + 1, viewItems.length - 1); render(); }
    function prevItem() { idx = Math.max(idx - 1, 0); render(); }

    document.getElementById('filterMode').addEventListener('change', applyFilter);
    document.addEventListener('keydown', (e) => {
      if (document.activeElement.tagName === 'INPUT') {
        if (e.key === 'Enter') saveAndNext();
        return;
      }
      if (e.key === '1') setFake(0);
      else if (e.key === '2') setFake(1);
      else if (e.key.toLowerCase() === 'q') setMis(0);
      else if (e.key.toLowerCase() === 'w') setMis(1);
      else if (e.key === 'Enter') saveAndNext();
      else if (e.key.toLowerCase() === 'd') nextItem();
      else if (e.key.toLowerCase() === 'a') prevItem();
    });

    loadData();
  </script>
</body>
</html>
"""


def create_labeling_app(csv_path: Path, images_dir: Path) -> FastAPI:
    """Create a FastAPI app bound to a specific dual-task annotation CSV and images directory."""
    app = FastAPI(title="Dual-Task Gold Labeling Tool")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows: list[dict[str, Any]] = list(reader)

    row_by_id = {str(r["review_id"]): r for r in rows}

    def persist_csv() -> None:
        tmp = csv_path.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(csv_path)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return HTML_PAGE

    @app.get("/api/items")
    def get_items() -> list[dict[str, Any]]:
        return rows

    @app.get("/image")
    def get_image(path: str) -> FileResponse:
        resolved_root = images_dir.resolve()
        target = (images_dir / path).resolve()
        if not str(target).startswith(str(resolved_root)) or not target.exists():
            raise HTTPException(status_code=404, detail="Image not found")
        return FileResponse(target)

    @app.post("/api/label")
    def save_label(update: LabelUpdate) -> dict[str, str]:
        row = row_by_id.get(update.review_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Review ID not found")
        row["is_fake_review"] = str(update.is_fake_review)
        row["is_misleading_desc"] = str(update.is_misleading_desc)
        if update.visual_inconsistency is not None and "visual_inconsistency" in row:
            row["visual_inconsistency"] = str(update.visual_inconsistency)
        if update.textual_inconsistency is not None and "textual_inconsistency" in row:
            row["textual_inconsistency"] = str(update.textual_inconsistency)
        row["annotator_note"] = update.annotator_note
        row["label_source"] = "gold_human"
        persist_csv()
        return {"status": "saved", "review_id": update.review_id}

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local dual-task image+text labeling tool.")
    parser.add_argument("--csv", type=str, required=True, help="Path to annotation_*_multitask.csv")
    parser.add_argument("--images-dir", type=str, required=True, help="Path to images directory")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    app = create_labeling_app(Path(args.csv), Path(args.images_dir))
    print(f"Mở trình duyệt tại: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
