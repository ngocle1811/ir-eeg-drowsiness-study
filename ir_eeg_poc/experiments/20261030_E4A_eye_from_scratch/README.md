# E4A: ảnh hai mắt học từ đầu, ngày 30/10/2026

Đọc [báo cáo tiếng Việt](../../reports/16_ket_qua_E4A_anh_vung_mat_20261030.md). Đây là nghiên cứu thăm dò KSS theo phiên trên DROZY đã dùng; không phải đánh giá từng sự kiện ngủ gật hoặc kiểm tra độc lập mới.

E30 nhận 150 thời điểm trong 30 giây, mỗi thời điểm hai ảnh mắt xám 16×32 và hai dấu thiếu. Cắt từ điểm tự động cùng khung với EAR; học hoàn toàn từ nhãn KSS. Giữ đủ 558 đoạn, 14 người, 31 phiên và các nhóm chia E0–E2. G30/logistic/I30 tái sử dụng sau kiểm nguồn, người học, dự đoán và chạy lại trọng số.

Mã và đầu ra đợt cũ được giữ nguyên. Không chạy `run.py all` hoặc `sequence_run.py all` ở gốc. `artifacts/` cạnh mã là kết quả đã bàn giao; dùng đầu ra mới khi chạy lại.

Các tệp chính:

| Tệp | Việc thực hiện |
|---|---|
| [protocol.json](protocol.json) | Một cấu hình, chất lượng, nhãn, quy tắc lấy ảnh và ngân sách |
| [data.py](data.py) | Ảnh xem trước; khóa hộp cắt; cache hai mắt và bảng truy vết |
| [checks.py](checks.py) | Ghép khung/EAR, không đọc tương lai, chia người, hai lớp, pixel và đối chứng |
| [networks.py](networks.py) | Bộ ảnh hai mắt dùng chung và bộ thời gian |
| [training.py](training.py) | Vòng học giữ từ E0–E2; thử nhỏ, chọn trong, học lại/chấm ngoài |
| [analysis.py](analysis.py) | Ghép cặp, từng người/seed, khoảng theo người, ảnh lỗi |
| [reporting.py](reporting.py) | Báo cáo sinh từ số liệu đã lưu |
| [verify.py](verify.py) | Kiểm độc lập bằng sklearn, chạy lại trọng số và bảo toàn |
| [build_review.py](build_review.py) | Trang xem ảnh lần chạy lại; ghi rõ chưa duyệt, không tạo nhận xét giả |
| [utils.py](utils.py) | Đo bộ nhớ Windows, lưu tệp, dấu vân tay và danh mục bảo toàn |
| [run.py](run.py) | Chạy từng bước; không nhập hoặc gọi runner tổng cũ |

Điểm vào kết quả: [summary.json](artifacts/summary.json), [dự đoán từng đoạn](artifacts/predictions.csv), [dự đoán ghép cặp](artifacts/paired_predictions.csv), [kiểm cuối](artifacts/verification.json), [tệp tạo mới](artifacts/created_files.json). [93 ảnh chờ con người duyệt](artifacts/review_index.html); chưa có nhãn mở/đóng được con người xác nhận trong gói bàn giao.

Chạy lại an toàn trong PowerShell:

```powershell
Set-Location 'D:\test_cam\ir_eeg_poc'
& '.\experiments\20261030_E4A_eye_from_scratch\run_experiment.ps1' -OutputName 'artifacts_rerun_01'
```

Runner tạo đầu ra mới, tạo ảnh preview rồi dừng. Người chạy phải thật sự xem ảnh và ghi `development_visual_review.json` của lần mới; không sao nhận xét cũ thành một lần duyệt mới. Tiếp tục cùng tên đầu ra:

```powershell
& '.\experiments\20261030_E4A_eye_from_scratch\run_experiment.ps1' -OutputName 'artifacts_rerun_01' -ContinueAfterReview
```

Nếu muốn kiểm ảnh thủ công trước khi học: chạy `run.py lock`, `prepare`, `check`, xem bảng ảnh trong `review/`, rồi `pilot`, `select`, `evaluate`, `analyze`, `verify` với cùng `--out`. Các bước có kết quả hoàn tất từ chối ghi đè; select từ chối chạy sau khi bắt đầu chấm ngoài. Evaluate tiếp tục các bản chưa có `.done.json`; không đổi cấu hình để tiếp tục. Lệnh `analyze` ghi lại đầu ra phân tích của chính lần đó, chỉ sửa báo cáo nếu dấu vân tay khớp bản nó tự tạo, nếu tên báo cáo đã có từ trước thì tạo tên mới.

`build_review.py --unreviewed` tạo trang xem ảnh và ghi rõ 0 ảnh được duyệt trong lần chạy lại; không sao nhận xét AI cũ. Runner tự gọi bước này sau kiểm đầu vào. Nhật ký 93 ảnh đã xem của lần bàn giao nằm riêng trong `artifacts/coverage_visual_review.json`, được bảo toàn. Nhãn trống/chưa duyệt không dùng cho huấn luyện; ghi nhận xét thực tế mới riêng nếu có.

Không cài thêm gói, không dùng mạng hoặc tải dữ liệu ngoài trong lần E4A này. Dùng Python/thư viện sẵn trong `.venv`; môi trường ở [environment.json](artifacts/environment.json). Thiết bị học là CPU, 4 luồng; chưa đo tìm mặt/điểm hoặc ESP32-P4.
