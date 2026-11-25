# Đợt sàng lọc camera ngày 28/10/2026

Đã chạy E0, E1, E2; đọc [báo cáo kết quả tiếng Việt](../../reports/15_ket_qua_dot_1_so_sanh_cong_bang_20261028.md) trước khi đọc mã. Cấu hình `camera_screening_v1.0.0`; nghiên cứu thăm dò trên DROZY đã dùng, không phải kiểm tra độc lập mới.

Đầu ra chính: [số liệu tổng hợp](artifacts/summary.json), [dự đoán từng đoạn](artifacts/predictions.csv), [kiểm tra cuối](artifacts/verification.json), [tệp được tạo](artifacts/created_files.json). Không có tệp cũ nào cần sửa để chạy đợt này. Thư mục `artifacts` đã chứa kết quả bàn giao; không xóa hoặc dùng nó cho đợt mới.

## Chạy lại an toàn

Mở PowerShell, dùng thư mục đầu ra mới chưa tồn tại. Lệnh này chạy thật tất cả bước; cần Python/thư viện trong môi trường hiện có. Tệp ảnh cache mới khoảng 346 MiB, chưa kể đầu ra khác.

```powershell
Set-Location 'D:\test_cam\ir_eeg_poc'
& '.\experiments\20261028_camera_screening_v1\run_experiment.ps1' -OutputName 'artifacts_rerun_01'
```

Runner kiểm tra mã trả về và dừng ngay khi một bước lỗi. Không chạy `run.py all` hoặc `sequence_run.py all` ở gốc dự án vì chúng có thể ghi đè đầu ra cũ. Báo cáo của lần chạy lại được tạo trong thư mục đầu ra mới.

Muốn chạy từng bước, xem khối lệnh ở báo cáo. `prepare`, `pilot`, E0 từ chối ghi đè bước đã hoàn tất. `select` từ chối chạy khi đã bắt đầu chấm ngoài. `evaluate` có thể tiếp tục từ các bản `.done.json`; chỉ chạy những bản còn thiếu, giữ lựa chọn đã khóa.

## Tệp mã và cấu hình mới

| Tệp | Công dụng |
|---|---|
| [protocol.json](protocol.json) | Cấu trúc, chất lượng đầu vào, ngân sách, cách chọn ngưỡng và lấy mẫu lại theo người |
| [run.py](run.py) | Chạy từng giai đoạn, mặc định xuất vào `artifacts` cạnh mã |
| [run_experiment.ps1](run_experiment.ps1) | Chạy lại toàn bộ trong thư mục mới, dừng khi lỗi |
| [utils.py](utils.py) | Lưu tệp, đo bộ nhớ tiến trình Windows, tính chỉ số, chụp danh mục bảo toàn |
| [data.py](data.py) | Kiểm kê nhãn/video, tạo bảng chung và ảnh/EAR cùng khung, chia người |
| [checks.py](checks.py) | Kiểm tra khớp khung, không đọc tương lai, đủ lớp, không trùng người và đầu vào |
| [audit_old.py](audit_old.py) | Đối chiếu quy tắc/mã/cấu hình/trọng số cũ |
| [networks.py](networks.py) | Bốn mạng mới, không phải TinyCamera cũ |
| [training.py](training.py) | Chạy thử nhỏ, chọn bằng ba nhóm trong, học lại và chấm ngoài |
| [historical.py](historical.py) | E0: ghép đúng sáu khối cũ, chạy lại trọng số cũ và kiểm dự đoán |
| [analysis.py](analysis.py) | Chấm từng người/lượt, lấy mẫu lại 2.000 lần theo người, biểu đồ và truy vết lỗi |
| [reporting.py](reporting.py) | Viết báo cáo từ các số đã lưu |
| [verify.py](verify.py) | Tính lại độc lập chỉ số, chạy lại dự đoán checkpoint, kiểm số/liên kết và bảo toàn |

[Phiên bản môi trường đã dùng](artifacts/environment.json). Không cài thêm hoặc tải bộ dữ liệu mới trong đợt này. Không có mã commit vì thư mục dự án hiện không phải kho Git; dùng SHA-256 cấu hình/mã để truy vết.

## Nhật ký và những sửa lỗi kỹ thuật

Các nhật ký `*_console.log` cạnh README ghi lần chạy bàn giao. Lần đầu bước `evaluate` hoàn thành đủ 42 bản chấm, rồi gặp lỗi ở phần ghi phiên bản `opencv-python`: bản cài có module `cv2` nhưng không có metadata dưới đúng tên đó. Đã sửa riêng đoạn ghi phiên bản thành `cv2.__version__`, rồi tiếp tục; [nhật ký tiếp tục](evaluation_environment_resume.log). Không thay mô hình/ngưỡng/seed hoặc học lại dựa vào điểm ngoài. Bộ kiểm tra cuối tái dựng chuỗi mã trước sửa và đối chiếu SHA-256 để xác nhận thay đổi trong mã học chỉ nằm ở ghi phiên bản môi trường.

Sau khi chạy, bổ sung tham số `--out` cho hai lệnh kiểm tra để lệnh tái tạo dùng đúng thư mục mới. Rà soát cũng sửa mô tả kiểm định cũ: dấu hợp lệ dùng hiển thị của chuỗi cũ xét cả EAR và MAR, nhưng bước tạo đầu vào huấn luyện thực sự chỉ xét hai EAR. Không có thay đổi dữ liệu hoặc huấn luyện vì sửa mô tả này.

Tệp [đã khóa lựa chọn](artifacts/selection_complete.json) được tạo trước [bắt đầu chấm ngoài](artifacts/evaluation_started.json). Các thay đổi về phân tích/trình bày sau đó có dấu vân tay riêng trong [kiểm tra cuối](artifacts/verification.json), không làm lại lựa chọn.
