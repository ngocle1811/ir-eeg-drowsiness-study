---
name: ir-reference-pack
description: Trích ảnh có ánh xạ thời gian và đo hồ sơ camera cho xưởng video IR trong repo test_cam; không tự tải dữ liệu lên dịch vụ.
---

Dùng CLI đang hoạt động tại `ir_eeg_poc/tools/synthetic_video_workbench/cli.py` từ thư mục gốc repo. Python hiện có: `ir_eeg_poc/.venv/Scripts/python.exe`. Đọc [README của công cụ](../../../ir_eeg_poc/tools/synthetic_video_workbench/README.md) khi cần cấu hình hoặc giải thích trường dữ liệu.

Đọc `latest_run.txt` cạnh CLI để chọn lượt hiện tại, hoặc dùng `--run <thư_mục>` rõ ràng. `state` đọc danh mục mà không đọc kho chấm của người khác. Gọi cùng quy tắc như UI:

```powershell
& ir_eeg_poc/.venv/Scripts/python.exe ir_eeg_poc/tools/synthetic_video_workbench/cli.py --run <thư_mục> action extract --input <tệp_JSON>
```

Đầu vào `extract`: `{"source_id":"src_...","index":3143,"role":"scene_style"}`. Dùng `candidates` với `source_id,start,end,step,limit` để tìm bố cục; step mặc định 1 giây, không dùng ảnh thưa để gán chớp. `image_reference` nhận `source_id` của ảnh tĩnh. `profile` nhận `name,reference_ids,appearance_mode,channel_policy,description` và tùy chọn `boxes` đo bằng pixel. `adapt_reference` dùng `reference_id,size,mode=pad|crop`, giữ bản gốc và tọa độ biến đổi.

Không sửa tệp nguồn, bản đồ thời gian hay kho nhãn. Với DROZY, CLI tự kiểm SHA-256, PTS và chỉ số theo bản đồ nhiệm vụ 01; giây nguồn có thể khác giây phát. Không lấy số khung chia fps để thay. OV5647 NoIR chưa có video đích trong lượt bàn giao; không gán target-camera-matched cho DROZY. Chưa biết lens/đèn thì giữ unknown. Ảnh tĩnh không được bịa PTS.

Đọc nhóm người giữ lại trước khi chọn nguồn. Nguồn giữ lại bị chặn cả khi chỉ dùng hồ sơ để viết prompt chữ. Báo đường dẫn gói và nguồn, phần đã đo và phần chưa biết. Việc tạo gói cục bộ không cấp quyền upload, không có nghĩa ảnh đã được người thật duyệt. Chỉ gọi `approve_reference` khi đã có quyết định của người thật; không tự dùng tên người duyệt.
