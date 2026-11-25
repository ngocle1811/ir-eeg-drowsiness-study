---
name: ir-review-route
description: Nhận xét video và đề xuất khoảng dùng được theo mắt, miệng, đầu, chất lượng trong xưởng video IR; giữ riêng đề xuất máy và quyết định người thật.
---

Dùng CLI `ir_eeg_poc/tools/synthetic_video_workbench/cli.py` với Python `.venv` của repo. Đọc [README](../../../ir_eeg_poc/tools/synthetic_video_workbench/README.md) khi cần schema đầy đủ. Không đọc kho nhãn chưa được bàn giao.

`action create_review_pack` nhận `{"clip_id":"clip_..."}`. Đọc `01_OBSERVE_FIRST.json` trước để quan sát mù, sau đó mới đọc `02_COMPARE_AFTER_OBSERVATION.json`. Gói có video_path, ảnh/bằng chứng, tiêu chí và schema; không mặc định API chấm có ngữ cảnh chat. Không upload gói khi chưa có quyền tương ứng. Mặc định đường nhận xét là manual hoặc Codex-assisted, độc lập đường sinh.

Ảnh thưa chỉ cho bố cục. Muốn nói có chớp 0,2 giây phải rà đủ chuỗi nguồn quanh sự kiện, ghi frame_index/pts_ticks, độ phân giải thời gian và bất định. Không rõ bên mắt giữ unknown; không nhân nhãn cặp mắt thành hai bên. Không suy O2, KSS, nguyên nhân buồn ngủ hay góc vật lý từ vài ảnh.

`action import_proposal` nhận `clip_id,clip_sha256,reviewer_id,proposal` theo schema trong gói. Lưu vào bảng proposal riêng, không ghi đè người đã duyệt. Báo `proposed_observed_action` trước, so `requested_action` sau; E05 tạo ra E02 thì ô E05 vẫn thiếu. Dùng `action review` chỉ khi đã có nội dung và quyết định người thật; giữ note nguyên văn, version, viewed, confirmed riêng.

`valid_intervals` là các khoảng giây phát riêng cho eyes/mouth/head/quality; không nối qua mất ảnh. `crop` cấu hình đúng quy trình định học trước khi người xác nhận ảnh đầu vào. Không mặc định YuNet 32×16 là hợp đồng E4A. Không tự tạo reviewer_type=human hoặc accepted_by_human. Video sinh luôn observer_O=null và self_reported_KSS=null.

`export` xuất lịch sử và danh mục liên kết tệp có hash; chỉ nhãn synthetic_reviewed đủ điều kiện mới vào danh mục học. Phần kiểm tra cuối người thật luôn loại dữ liệu sinh và nguồn dẫn xuất của người giữ lại. Không chạy huấn luyện trong skill này. Báo rõ phần cần người xem lại thay vì tự lấp ô unknown.
