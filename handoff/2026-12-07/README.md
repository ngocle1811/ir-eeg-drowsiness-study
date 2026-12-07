# Bàn giao làm báo cáo và slides — 07/12/2026

Gói này dành cho người/agent đọc bằng chứng, nhận xét sườn, tạo Word và PowerPoint. Đọc đúng thư mục này trên nhánh `codex/report-handoff-20261207`, hoặc dùng link gắn mã commit được gửi kèm. Đây là bản chụp phục vụ viết tài liệu, không phải toàn bộ mã nghiên cứu mới nhất hay gói chạy lại huấn luyện.

## Bắt đầu ở đây

1. Đọc [sườn Astra](SUON_BAO_CAO_ASTRA.txt): mạch 7 mục nguyên bản, cách triển khai 4 chương và 14 slides.
2. Thực hiện [prompt đầy đủ](PROMPT_AGENT_TAI_LIEU.txt). Agent chỉ đọc repo, tạo tài liệu ở thư mục đầu ra bên ngoài repo.
3. Dùng [danh mục nguồn](NGUON_VA_GIOI_HAN.txt) để đọc các báo cáo và bảng điểm trong `evidence/`.
4. Tra [manifest](MANIFEST.json) để biết tệp gốc, mã kiểm tra nội dung và phạm vi bản chụp. Không đổi số liệu theo câu chuyện muốn kể.

## Nội dung đã bàn giao

| Phần | Điểm vào |
| --- | --- |
| Đề cương hiện có | [Khung 4 chương](evidence/ir_eeg_poc/reports/07_de_cuong_chi_tiet.md), cùng ba bản DOCX trong thư mục reports |
| Sườn từng được Astra gợi ý | [Mạch 7 mục và triển khai](SUON_BAO_CAO_ASTRA.txt); nguyên bản ở [mục 10 kế hoạch](evidence/ir_eeg_poc/plans/20261206_recall_and_early_warning_review/PLAN_TONG_HOP.txt) |
| Lịch sử mô hình/cách học | [Camera](evidence/ir_eeg_poc/plans/20261206_recall_and_early_warning_review/SOL1_CAMERA_HISTORY.txt), [thầy–trò](evidence/ir_eeg_poc/plans/20261206_recall_and_early_warning_review/SOL2_TEACHER_HISTORY.txt) |
| Phong/KSS theo phiên | [Tổng hợp phép so](evidence/ir_eeg_poc/outputs/phong_fair_comparison_v3_20261205/TONG_HOP_ASTRA.txt) |
| UTA | [Kết quả trên nguồn bên ngoài](evidence/ir_eeg_poc/outputs/new_people_validation_20261205/uta_gpu_results_review_20261206/KET_QUA_VA_BUOC_TIEP_THEO.txt) |
| Camera và dự báo PVT | [Vòng 02](evidence/ir_eeg_poc/outputs/recall_ba_20261206_run02/KET_QUA_VA_HUONG_TIEP.txt), [vòng 03](evidence/ir_eeg_poc/outputs/early_warning_recall_20261206_run03/report/BAO_CAO_CANH_BAO_SOM.txt) |
| EEG và EEG + PVT | [Vòng 04](evidence/ir_eeg_poc/outputs/eeg_teacher_external_20261206_run04/report/BAO_CAO_THAY_EEG_RUN04.txt) |
| Ba lượt webcam P001 | [Kết quả và giới hạn](evidence/ir_eeg_poc/outputs/webcam_review_20261207_run01/DOC_KET_QUA.txt) |

Gói có 61 tệp bằng chứng được chọn, gồm đề cương, báo cáo, bảng điểm, quy tắc và biểu đồ. Không có video/ảnh mặt, tín hiệu sinh lý thô, trọng số mô hình hay khóa truy cập. Những nguồn khác chỉ được tài liệu nhắc tới nhưng chưa kèm phải ghi là thiếu nếu không truy cập được.

## Đầu ra cần tạo

- Nhận xét sườn và bản đề xuất sửa, không ghi đè sườn gốc.
- Bản Word ngắn, dễ hiểu cho phương pháp/kết quả, có hình/bảng và nguồn.
- Khoảng 12–16 slides; mỗi slide một thông điệp, ưu tiên sơ đồ và biểu đồ thực tế.
- PDF xem nhanh, hình gốc, bảng truy nguồn các kết luận và tối đa 2–3 hướng thử tiếp.

Các yêu cầu chi tiết và tiêu chí kiểm hình, số liệu, tiếng Việt nằm trong prompt. Không huấn luyện, chạy lại thí nghiệm, sửa nhãn, sửa mã, commit, push hoặc mở PR. Tạo mọi đầu ra bên ngoài checkout.

## Những phân biệt bắt buộc

KSS là mức buồn ngủ tự báo theo phiên. PVT là bài bấm phím đo phản ứng; dự báo phản ứng chậm không đồng nghĩa đã dự báo thời điểm ngủ. Hành vi nhắm mắt/ngáp cũng cần nhãn riêng. Không xếp hạng chung các điểm số khác bài toán hoặc khác cách tính BA (độ chính xác cân bằng).

P001 là dữ liệu kỹ thuật/phát triển, chưa phải nhóm kiểm độc lập. EEG có dấu hiệu thăm dò ở một số phép thử nhưng chưa được xác nhận có lợi ổn định ở chất lượng mong muốn. Phải trình bày cả đối chứng và kết quả chưa đạt. Thông số phần cứng chưa đo phải ghi là dự kiến.

## Phạm vi phiên bản

Gói dựa trên bản bàn giao V2 đã kiểm ngày 07/12/2026. Các bằng chứng được giữ nguyên nội dung; chỉ hướng dẫn truy cập được chuyển sang đường dẫn dùng được trên máy khác. Kết quả cũ ở các vị trí khác trong repo có thể chưa cập nhật: dùng `evidence/` của gói này và phân biệt kế hoạch cũ với việc đã chạy.

Nhánh bàn giao và thư mục `handoff/2026-12-07/` được dùng riêng cho việc này; không cần chuyển nhánh làm việc chính của người đang code. Khi chia sẻ, nên gửi link đúng thư mục có mã commit để nội dung không thay đổi theo các lần code sau.
