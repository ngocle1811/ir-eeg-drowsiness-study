# Bàn giao hướng dự báo từ camera 120 giây — 09/12/2026

Việc cần làm tiếp là **chọn một đáp án tương lai có thể chấm được**, rồi kiểm camera dùng 10 số đo trong 120 giây có dự báo được đáp án đó và có học thêm được từ từng loại thầy hay không. Lượt bàn giao này đã xem mã, đếm lại dữ liệu và chuẩn bị bằng chứng; **chưa học mô hình dự báo 120 giây mới**.

Đọc theo thứ tự:

1. [Hiện trạng, bằng chứng và việc cần quyết định](AUDIT_VA_CAU_HOI.md).
2. [Prompt đầy đủ để giao agent đề xuất phương hướng](PROMPT_AGENT.md).
3. [Bản đồ mã nguồn](CODE_MAP.md), rồi các báo cáo trong `evidence/`.
4. [Số đếm đọc lại ngày 09/12](AUDIT_COUNTS.json), [phạm vi kiểm tra](VALIDATION.md) và `SNAPSHOT_MANIFEST.json` để đối chiếu tệp.

## Điều cần giữ đúng

- Bản giữ lại là `enrolled10`, học ở mốc 120 giây, được gọi `frozen120` trong phần chạy thử. Kết quả hiện có nhận ra 14/20 phiên KSS cao; phát báo ở 3/15 phiên KSS thấp đủ dữ liệu; một phiên thấp không đủ dữ liệu. KSS là thang tự báo buồn ngủ, không phải mốc bắt đầu ngủ.
- Dùng lại bộ trích 10 số đo không có nghĩa dùng lại nguyên trọng số KSS để dự báo tương lai. Muốn đổi đáp án sang PVT hoặc sự kiện cần phép học/chấm riêng.
- Có nhãn nhắm mắt cũ: 38 mốc được người chấp nhận từ gợi ý máy, tập trung ở một người. Không phải 38 sự kiện được hai người đặt mốc độc lập trên nhiều người tham gia.
- Khi ghép tập PVT cũ với đầu vào 10 số đo đã qua kiểm chất lượng, tại giây 120 còn 27 mẫu: 4 chậm, 23 không chậm, chỉ 2 mẫu mới chuyển chậm. Qua các mốc có sẵn, phần giao có 217 mẫu; đây là kiểm khả thi, chưa phải kết quả mô hình.
- Cần kiểm công bằng việc thầy có giúp; không đặt kết luận trước rằng mọi thầy phải giúp. Thầy nhận EEG khi dự đoán và trò chỉ nhận camera khi dự đoán là hai hệ thống khác nhau.

## Phạm vi bản GitHub

Nhánh: `codex/forecast120-teacher-handoff-20261209`, nối từ nhánh bàn giao `codex/report-handoff-20261207` (commit nền `8bb7b8b190ceb8bb780916fab391f13c0f20dd13`). Mã phục vụ 120 giây, PVT, các thầy và duyệt sự kiện được chép từ workspace vào đúng đường dẫn của dự án. Báo cáo nhẹ được chép vào `evidence/`; từng tệp có mã kiểm nội dung SHA-256 trong manifest.

Đây là gói **đọc mã và lập hướng nghiên cứu**, không phải bộ dữ liệu huấn luyện hoàn chỉnh. Video khuôn mặt, tín hiệu điện sinh lý gốc, dữ liệu có giấy phép, trọng số lớn, mảng cache và cơ sở nhãn riêng không được đưa lên. Một số script còn đường dẫn tuyệt đối, phụ thuộc dữ liệu cục bộ và ghi vào tên lượt chạy cố định. Đọc [CODE_MAP.md](CODE_MAP.md) trước khi chạy; không chạy lại vào thư mục kết quả lịch sử.

`audit_available_evidence.py` là mã mới duy nhất phục vụ kiểm kê. Chạy trên máy có dữ liệu:

```powershell
python -X utf8 handoff/2026-12-09-forecast120/audit_available_evidence.py --root D:/test_cam --output D:/test_cam/handoff/2026-12-09-forecast120/AUDIT_COUNTS.json
```

Mã chỉ đọc nguồn và xuất số đếm tổng hợp, không huấn luyện hoặc sửa nhãn. Không cần chạy để đọc bản JSON đã kèm theo. `prepare_snapshot.py` tạo bản chép theo danh sách cho phép, không tải dữ liệu lên mạng; việc đẩy Git được thực hiện riêng.

## Nguồn hội thoại và giới hạn

Đã đọc trực tiếp các lượt gần nhất trong chat **“Đánh giá hướng tiếp theo”**, gồm quyết định giữ mốc 120 giây và câu hỏi ghép PVT. Bằng chứng công khai nằm ở mã/báo cáo đi kèm; không đưa toàn bộ lịch sử chat lên GitHub. Không tạo agent khác trong lượt này.

Tra cứu web mới gặp lỗi `route_not_found`. Tài liệu này là kiểm kê mã và kết quả cục bộ, không tự nhận là tổng quan khoa học mới. Agent lập hướng cần kiểm lại tài liệu gốc và dẫn nguồn cho đề xuất mới.
