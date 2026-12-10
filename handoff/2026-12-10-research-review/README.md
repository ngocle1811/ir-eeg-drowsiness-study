> **Tài liệu lịch sử:** nội dung bên dưới phản ánh mốc trước. [Trạng thái và kết quả hiện hành](../2026-12-10-massoz-completed/README.md). Không dùng câu “chưa chạy” hoặc kết luận cũ thay kết quả hoàn tất.

# Đọc trước khi review

Mục tiêu của gói này là để một agent khác trả lời có căn cứ: **những gì đã làm đủ ổn ở mức nào, còn điểm yếu nào ảnh hưởng kết luận, và việc gì đáng làm tiếp nhất?** Lượt đóng gói chỉ đọc kết quả đã lưu, bổ sung chỉ dẫn, kiểm code/bản chép và đẩy Git; không huấn luyện, sửa nhãn hay thực hiện một cuộc review khoa học độc lập thay agent nhận bàn giao.

## Việc cần làm trước

1. Đọc [phương pháp và kết quả](METHODS_RESULTS.md); phân biệt các bài toán và kết quả âm.
2. Theo [bản đồ code/bằng chứng](CODE_EVIDENCE_MAP.md), kiểm các con số quan trọng bằng bảng JSON/CSV và phần code tạo ra chúng.
3. Đọc [trạng thái bản chép](SNAPSHOT_STATUS.json) trước khi dùng tài liệu Massoz. Phép chạy ở chat khác có thể vẫn đang tiếp tục; bản chép này không tự cập nhật.
4. Dùng [prompt review đầy đủ](PROMPT_AGENT.md). Đề xuất ít việc nhưng giải quyết được điểm nghẽn đã có bằng chứng.
5. Đọc [phạm vi chạy lại và kiểm tra](REPRODUCIBILITY.md) để biết điều gì kiểm được từ GitHub, điều gì còn cần dữ liệu cục bộ.

## Những cập nhật dễ đọc nhầm

| Hồ sơ cũ | Bằng chứng mới hơn cần ưu tiên |
|---|---|
| Bàn giao 09/12 nói chưa có học dự báo 120 giây | `forecast120_research_20261209_run01` đã có kết quả; `forecast36_diagnosis_20261210_run01` đã kiểm chẩn đoán rộng hơn |
| Nhãn mắt cũ chỉ tìm thấy 38 sự kiện ở một người | Lượt cứu nhãn tìm 44 sự kiện ở ba người, nhưng 26/30 sự kiện dài vẫn ở một người |
| Camera 43 số bắt 10/28 sự kiện mắt | Nối ngắt cảnh báo tối đa 3 giây còn 7/28; gộp đợt cách nhau tối đa 10 giây còn 6/28 |
| `massoz_forecast120.../TRANG_THAI_SO_SANH.md` nói chưa chạy | `execution_v1/GIAO_THUC_DA_KHOA.md` và `EXECUTION_NOTE.md` mô tả bước thực thi mới hơn; xem mốc chép, không dùng kết quả chưa hoàn tất |
| Kế hoạch UL-DD còn nói thiết kế Massoz đang chuẩn bị | Đó là mốc của bản kế hoạch; không phủ nhận tiến độ thực thi mới hơn, cũng không có nghĩa UL-DD đã được chấm |

Giữ nguyên các báo cáo lịch sử để truy nguồn. Bản tóm tắt hiện tại không sửa ngầm số liệu hoặc biến một kết quả thăm dò thành kết quả xác nhận.

## Nhánh và lịch sử

Nhánh review: `codex/research-review-20261210`, nền `b81b244431e19bcab7d873d021897e9fcfd9ea3d` từ nhánh bàn giao 09/12. Đây là nhánh mới, không gộp vào `main`.

Các nhánh thí nghiệm v2 đã tồn tại trên GitHub được chỉ đến bằng commit cố định trong [bản đồ](CODE_EVIDENCE_MAP.md). Không tuyên bố tất cả lịch sử của các nhánh đó đã được merge vào nhánh review.

`MANIFEST.json` ghi danh sách tệp được chép, nguồn, vai trò và SHA-256 (mã kiểm nội dung giúp phát hiện tệp bị thay đổi). Các manifest trong bàn giao cũ mô tả commit cũ của chúng; dùng manifest ngày 10/12 cho bản chép mới.
