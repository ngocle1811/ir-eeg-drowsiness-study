---
name: ir-generation-batch
description: Chuẩn bị hoặc thực hiện lô sinh video IR qua CLI của synthetic_video_workbench, theo ngân sách và nhóm đối chứng A/B đã cấu hình.
---

Dùng `ir_eeg_poc/.venv/Scripts/python.exe ir_eeg_poc/tools/synthetic_video_workbench/cli.py --run <lượt> ...` từ gốc repo. Đọc [README](../../../ir_eeg_poc/tools/synthetic_video_workbench/README.md) để tra đường kết nối. Skill không tự là dịch vụ nền.

`state` cho hàng đợi và nguồn; `providers` cho khả năng khai báo và mức kiểm thực tế. Mục tiêu `all_available` qua trang chính tạo 72 ô (8 A, 12 B, 52 mở rộng), vẫn giữ cổng duyệt A/B và trần tiền. Gọi `action prompt --input <JSON>` với `task_id,profile_id,reference_ids,method=text_only|image_reference`. Giữ các ô phương pháp của A và cùng hồ sơ/ảnh trong một vị trí tham chiếu. `action revise_prompt` nhận `task_id,version,prompt,reason,author_type`, lưu diff riêng ô; không sửa prompt đã gửi.

`action package` nhận `task_id`, tạo ZIP prompt + từng ảnh có vai trò và mapping. Ảnh thiếu quyền upload/bằng chứng hoặc chưa duyệt bị chặn. Không lách cổng bằng cách tự ghi approved. Có thể tiếp tục mọi bước cục bộ chưa cần upload.

`action reference_permission` ghi quyền người dùng cho đúng PNG/hash. `action select_scene_reference` chỉ dùng khi trợ lý đã quan sát ảnh và có quyền dùng; lưu `codex_assisted` cho mẫu cảnh riêng, không đổi `human_approved` hoặc duyệt khung đầu. Ảnh thêm viền giữ nguyên cảnh có thể kế thừa lựa chọn mẫu cảnh, không kế thừa người đã duyệt.

Trước lần gửi, dùng `action quote` để gắn báo giá thực với hash đúng yêu cầu, `outputs`, `model`, chi phí mỗi đầu ra và bằng chứng. Chỉ `verified=true` khi đã kiểm thật hoặc đang chạy fixture được ghi rõ. Đọc ngân sách lô hiện hành, dùng lại phạm vi đã được người dùng cho phép; không suy việc xây tool là được tiêu credit. Không đổi model khỏi `gemini-omni-1.2-flash`.

`action run_one` nhận `task_id,provider,quote`; chương trình giữ chỗ ngân sách và ghi attempt trước gửi. `manual_import` dùng `action reserve` trước khi gửi thủ công. `gemini_api` lấy khóa từ biến môi trường. `flow_managed` chạy bằng tiến trình tự động trong máy chủ trang chính và tiện ích tab Chrome đã nối, không qua `action run_one` hay worker CLI cũ. `flow_browser` là cầu CDP cũ chưa xác minh. Mức kiểm 11/11: đã tạo mới bằng chữ và ảnh được người dùng cho phép; nối mã tài sản, tải và giải mã 720p/8 giây. API chỉ kiểm hợp đồng/fixture, chưa gọi tính phí. Không coi create=true là đã kiểm mọi vai trò/cấu hình.

Worker `worker --queue <JSON> --once` hoặc bỏ `--once` để theo dõi dài; chỉ gửi ô ready của lô đã cho phép. Lỗi giữa gửi phải `recover`/`reconcile`, không tự gửi lần hai. Mỗi ô tối đa hai lần; replicate A khác retry. Lô B chờ `decide_A` có người quyết định và bằng chứng đủ A. Không mở rộng sau B khi `expansion_gate` còn thiếu đối chứng. Dừng khi hết trần hoặc model/capability không khớp. Báo fixture là dữ liệu thử, không phải video mới sinh.
