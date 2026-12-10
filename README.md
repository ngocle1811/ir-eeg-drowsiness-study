# IR–EEG: mã nguồn và hồ sơ review nghiên cứu ngày 10/12/2026

Đây là nhánh tổng hợp để **đánh giá phương pháp, đối chiếu kết quả và chọn cải thiện thực sự hữu ích**. Đọc [hướng dẫn review](handoff/2026-12-10-research-review/README.md), rồi dùng [prompt đầy đủ](handoff/2026-12-10-research-review/PROMPT_AGENT.md).

- [Phương pháp, kết quả và những điều chưa chứng minh](handoff/2026-12-10-research-review/METHODS_RESULTS.md).
- [Bản đồ code và bằng chứng](handoff/2026-12-10-research-review/CODE_EVIDENCE_MAP.md).
- [Khả năng chạy lại, phạm vi công khai và kiểm tra bản chép](handoff/2026-12-10-research-review/REPRODUCIBILITY.md).
- [Mốc trạng thái chính xác của bản chép](handoff/2026-12-10-research-review/SNAPSHOT_STATUS.json).

Kết quả dự báo PVT (bài đo thời gian phản ứng) hiện thuộc dữ liệu DROZY đã dùng phát triển nhiều lần. Chưa được coi là kiểm chứng độc lập trên người mới hoặc dự báo ngủ sinh lý. KSS (thang tự báo buồn ngủ), nhãn người quan sát và sự kiện mắt là các đích khác nhau.

Code và báo cáo mới nằm ở đúng đường dẫn `ir_eeg_poc/tools/`, `plans/`, `outputs/`. Nhánh giữ lịch sử bàn giao 07/12 và 09/12; lời khẳng định cũ phải đọc theo ngày, không mặc định còn đúng. Đặc biệt bản 09/12 nói “chưa học dự báo 120 giây” và “nhãn mắt chỉ ở một người” đã có kết quả/cập nhật sau đó.

Video, ảnh khuôn mặt, tín hiệu gốc, trọng số lớn và hồ sơ nhãn riêng không nằm trong phần xuất mới. Bản này phục vụ đọc code và phản biện; không phải gói tái chạy toàn bộ thí nghiệm chỉ bằng một lệnh.
