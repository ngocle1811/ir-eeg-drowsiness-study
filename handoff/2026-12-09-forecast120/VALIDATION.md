# Phạm vi kiểm tra ngày 09/12/2026

Đã đọc mã, so kết quả đã lưu và chạy lại các bộ kiểm tình huống sẵn có. Chưa huấn luyện lại hoặc đo độ chính xác mô hình dự báo 10 số/120 giây mới. Không mở webcam, không sửa nhãn người, không tạo nhãn mới.

| Bộ kiểm sẵn có | Kết quả | Ý nghĩa |
|---|---:|---|
| `kss_causal_prefix/test_semantics.py` | 6 đạt | Mốc 720 mẫu hợp lệ, thiếu dữ liệu, dữ liệu tương lai không đổi đầu vào |
| `kss_future_combination/test_semantics.py` | 6 đạt | Quy tắc kết hợp và thời gian trong phạm vi kiểm của bộ cũ |
| `machine_event_forecast/test_forecast.py` | 8 đạt | Ranh giới sự kiện, quá khứ/tương lai, gộp báo và chia người |
| `machine_event_forecast_followup/test_followup.py` | 10 đạt | Các tình huống đặc trưng, đồng hồ và nhãn sửa trong bộ thử tiếp |
| `event_label_audit/test_audit.py` | 26 đạt | Phiếu, ánh xạ thời gian và vùng chưa rõ không tự thành nhãn âm |

Tổng **56 kiểm thử đạt**, chạy từng bộ trong tiến trình riêng tại workspace có dữ liệu. Đây không phải 56 người hoặc 56 phép xác nhận độ chính xác thực tế.

Python hệ thống thiếu `cv2` và `pyedflib` khi thử hai bộ tương ứng lần đầu; đã chạy lại thành công bằng `ir_eeg_poc/.venv/Scripts/python.exe`. Ba bộ còn lại chạy được bằng Python hệ thống. Không sửa thuật toán để bỏ qua lỗi kiểm.

Ví dụ lệnh tại máy đang có dữ liệu:

```powershell
ir_eeg_poc/.venv/Scripts/python.exe -X utf8 -B -m unittest discover -s ir_eeg_poc/tools/kss_causal_prefix -p test_semantics.py
ir_eeg_poc/.venv/Scripts/python.exe -X utf8 -B -m unittest discover -s ir_eeg_poc/tools/machine_event_forecast_followup -p test_followup.py
python -X utf8 -m unittest discover -s ir_eeg_poc/tools/kss_future_combination -p test_semantics.py
python -X utf8 -m unittest discover -s ir_eeg_poc/tools/machine_event_forecast -p test_forecast.py
python -X utf8 -m unittest discover -s ir_eeg_poc/tools/event_label_audit -p test_audit.py
```

Kiểm kê mới chạy `audit_available_evidence.py` ở chế độ đọc dữ liệu. Đã đối chiếu 60/60 tệp nguồn của hồ sơ nhãn cũ, không có thay đổi; đọc SQLite bằng `mode=ro`, chỉ xuất tổng số thao tác và trạng thái. Ghép mẫu theo mã phiên và thời điểm, kiểm không trùng khóa ở bảng camera. Số đếm không đánh giá khả năng dự báo.

Trên bản chép GitHub không có dữ liệu gốc: 8 kiểm thử `machine_event_forecast`, 10 kiểm thử `machine_event_forecast_followup` và 26 kiểm thử `event_label_audit` đã chạy đạt. Bộ kiểm phiếu ban đầu thiếu tệp cấu trúc `schema_nhan.json`; đã bổ sung cấu trúc công khai này và chạy lại đạt, không kèm phiếu người dùng hay bảng mở khóa. Một kiểm thử của `kss_future_combination` cần `paired_dataset.npz` nên không chạy trọn bộ từ bản chỉ có mã; 5 kiểm còn lại chạy đạt. Bộ 6 kiểm của `kss_causal_prefix` cần cache đầu vào cục bộ. Không chép dữ liệu nghiên cứu để làm mất giới hạn này; khi chỉ có GitHub, dùng báo cáo kiểm tại máy có dữ liệu với đúng phạm vi đã nêu.

Mã/manifest bản chép được kiểm riêng trước khi commit; xem `SNAPSHOT_VALIDATION.json` về số tệp, cú pháp và mã kiểm nội dung. Kiểm từ bản chép không thay thế chạy thí nghiệm trên dữ liệu đầy đủ. Các báo cáo `verification.json` trong `evidence/` là kết quả kiểm của lượt nghiên cứu trước, không được trình bày như toàn bộ đã chạy lại ngày 09/12.
