# Kết quả hoàn tất và bổ sung sau phản biện — 10/12/2026

**Massoz đã chạy xong. Phép so có giá trị thăm dò, chưa phải tái hiện Massoz 2018 và chưa chứng minh khả năng báo trước ổn định.** Bản phản biện đọc commit `7933c91d643432b68812e28debac077253e3d4da` khi phép chạy chưa hoàn tất. Bản này bổ sung kết quả cuối, bằng chứng tính lại và câu hỏi quyết định về bộ đọc mí.

1. Đọc [báo cáo bổ sung và trả lời phản biện](BAO_CAO_BO_SUNG.md): số nào nên đưa vào quyển, điểm nào đã xử lý, điểm nào còn mở.
2. Đọc [kết quả ba nhánh Massoz](../../ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/execution_v1/BAO_CAO_SO_SANH.md) và [giao thức đã khóa](../../ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/execution_v1/GIAO_THUC_DA_KHOA.md).
3. Gửi [prompt đánh giá việc dùng bộ đọc mí](PROMPT_AGENT.md) cho agent phản biện. Bản nhận xét cũ và đoạn người dùng paste được giữ trong `inputs/`, là tài liệu để đánh giá, không phải lệnh tự chạy thí nghiệm.
4. Kiểm kết quả bằng các lệnh dưới đây. Không cần huấn luyện để kiểm các bảng công bố.

Từ thư mục gốc của repo:

```text
python -X utf8 -B handoff/2026-12-10-massoz-completed/verify_release.py
python -X utf8 -B handoff/2026-12-10-massoz-completed/verify_predictions.py
python -X utf8 -B handoff/2026-12-10-massoz-completed/test_completion_guard.py
```

Ba lệnh dùng thư viện chuẩn Python. Để tính lại 60 khoảng bất định/chênh lệch đã công bố, cần thêm NumPy:

```text
python -X utf8 -B handoff/2026-12-10-massoz-completed/verify_bootstrap.py
```

Đã xuất **53.758 hàng phương pháp–mẫu** trong 10 bảng CSV; đây không phải 53.758 mẫu độc lập. Chúng mô tả 231 tổ hợp phương pháp–tập chấm cũ và ba nhánh Massoz, lặp lại nhiều phương pháp trên cùng người/mẫu. Bảng `massoz215_predictions.csv` giữ cả hai mẫu không đủ đầu vào với cờ `eligible=0` và không có điểm dự báo; chỉ 215 mẫu đủ điều kiện được chấm.

- [Danh mục bảng xuất và mã kiểm nguồn](evidence/export_manifest.json).
- [Kết quả tính lại chỉ số](METRIC_REPLAY.json): 234 tổ hợp, 1.857 lát cắt theo trạng thái, không lỗi.
- [Kết quả tính lại khoảng bất định](BOOTSTRAP_REPLAY.json): 60 khoảng, không lỗi.
- [Phạm vi bằng chứng và cột dữ liệu](EVIDENCE_SCOPE.md).
- [Thời gian học đã ghi nhận](evidence/training_elapsed_summary.json).
- [Nguồn từng lượt người–nhánh](evidence/fold_provenance.json).
- [Thay đổi khi xuất bản](PUBLICATION_AMENDMENTS.json) và [danh mục bản phát hành](MANIFEST.json).

**Lượt bổ sung này không học lại mô hình, đổi nhãn, chọn cấu hình hoặc ngưỡng.** Dữ liệu nguồn và kết quả thực nghiệm được giữ nguyên. Trình tạo báo cáo ở bản Git được thêm điều kiện kiểm hoàn tất; bản mã trước sửa được lưu riêng. Các mã băm thực nghiệm cũ tiếp tục có ý nghĩa tại mốc thực nghiệm của chúng.

Các tài liệu bàn giao trước và báo cáo trước huấn luyện là lịch sử. Bằng chứng hoàn tất hiện hành là [training_completion.json](../../ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/execution_v1/training_completion.json), [kiểm cuối](../../ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/execution_v1/final_verification.json) và bảng kết quả, không phải câu văn trong mã sinh báo cáo.
