---
name: project-sync-repomix
description: >-
  Use this skill at the start or end of a work session, after completing a phase/task,
  or before handoff to update docs/PLAN.md progress tracking and regenerate the Repomix
  context bundle (repomix-output.xml).
---

# Project Progress & Repomix Sync

Quy trình đồng bộ trạng thái tiến độ và đóng gói ngữ cảnh codebase giúp agent và người dùng nắm chính xác dự án đã làm đến đâu.

## 1. Khi bắt đầu hoặc kết thúc một nhiệm vụ
1. Đọc `docs/PLAN.md`, tập trung vào:
   - Mục **Trạng thái hiện tại & Handoff Log**
   - Danh sách task trong giai đoạn đang triển khai.
2. Cập nhật trạng thái từng hạng mục trong `docs/PLAN.md`:
   - `[ ]`: Chưa làm
   - `[/]`: Đang làm dở
   - `[x]`: Đã hoàn thành và đã kiểm chứng
3. Ghi lại 1 dòng ngắn vào **Nhật ký phiên làm việc (Session Log)** gồm: Ngày, việc đã xong, kết quả kiểm chứng, và bước tiếp theo đề xuất. Lưu ý: Chỉ cập nhật 3 nhật ký gần nhất, xóa các nhật ký cũ hơn.

## 2. Cập nhật gói ngữ cảnh Repomix
1. Kiểm tra `repomix.config.json` và `.repomixignore` để bảo đảm không đóng gói nhầm dữ liệu thô (`data/raw/`), ảnh, checkpoint nặng, hoặc `node_modules/`.
2. Chạy lệnh tạo lại snapshot:
   ```powershell
   python scripts/update_repomix.py
   ```
   *(Script sẽ ưu tiên gọi `npx --no-install repomix` nếu đã cài, hoặc tự động đóng gói theo cấu hình `repomix.config.json` ra file `repomix-output.xml` khi offline).*
3. Xác nhận file `repomix-output.xml` được cập nhật thành công và dung lượng hợp lý (thường < 500 KB khi chưa có dữ liệu nặng).
