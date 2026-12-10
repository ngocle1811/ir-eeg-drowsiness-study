> **Tài liệu lịch sử:** nội dung bên dưới phản ánh mốc trước. [Trạng thái và kết quả hiện hành](execution_v1/BAO_CAO_SO_SANH.md). Không dùng câu “chưa chạy” hoặc kết luận cũ thay kết quả hoàn tất.

# Những phần có thể viết vào quyển ngay

Trạng thái khi lập tài liệu: đã có kết quả camera và học từ thầy; đã đọc và đối chiếu cách làm của Massoz; **chưa có kết quả so sánh thực nghiệm Massoz–camera36**. Không ghi số dự kiến vào bảng kết quả.

## 1. Viết ngay các phần này

| Phần trong quyển | Nội dung đã có căn cứ |
|---|---|
| Bài toán và phạm vi | Dùng camera trong 120 giây trước thời điểm t để dự báo phản ứng chậm trong [t+30,t+60). Phản ứng chậm là dấu hiệu về hiệu suất phản ứng, chưa xác nhận ngủ sinh lý. |
| Dữ liệu và tạo nhãn | 13 người, 29 phiên, 217 thời điểm; 47 khoảng chậm, 170 không chậm. Nhãn chậm khi trung bình các phản ứng hợp lệ ≥450 mili giây; ít nhất 3 phản ứng ≥100 mili giây, kích thích từ t+30 và phản ứng hoàn tất trước t+60. |
| Phương pháp camera | 36 đặc trưng: 30 số mặt/đầu từ lịch sử 120 giây và 6 số mắt từ 60 giây cuối. Có mốc hiệu chỉnh cá nhân lấy từ quá khứ. |
| Học từ mô hình thầy | Mô hình camera được học thêm từ đầu ra của mô hình dùng điện não (EEG), điện mắt (EOG), phản ứng trong bài kiểm tra cảnh giác (PVT), hoặc điểm tự báo buồn ngủ (KSS). Chỉ đưa camera vào lúc sử dụng nếu đánh giá camera riêng. |
| Đánh giá | Lần lượt giữ riêng từng người để chấm; người đó không tham gia học mô hình và chọn ngưỡng. Chọn ngưỡng trên người vòng trong với tỷ lệ báo nhầm tối đa 20%; tỷ lệ trên người chấm có thể khác. |
| Kết quả và bàn luận đã có | Dùng bảng dưới; báo riêng khoảng mới chuyển chậm, tránh gộp với khoảng đã chậm từ trước. |
| Tổng quan Massoz | So sánh đầu vào, đích dự báo và cách đánh giá. Ghi rõ phép so mô hình trên cùng dữ liệu còn đang chuẩn bị. |

## 2. Bảng kết quả chính ngắn gọn

| Cách làm | Phát hiện khoảng chậm | Báo nhầm trên khoảng không chậm | Phát hiện mới chuyển chậm |
|---|---:|---:|---:|
| Camera 36 số, không thầy | 24/47 (51,1%) | 30/170 (17,6%) | 5/18 (27,8%) |
| Camera học thêm từ thầy EEG, cấu hình chính | 26/47 (55,3%) | 34/170 (20,0%) | 5/18 (27,8%) |
| Biến thể dự báo dựa trên Massoz | Chưa có kết quả | Chưa có kết quả | Chưa có kết quả |

“Thêm 2 phát hiện” đi cùng “thêm 4 báo nhầm”; số khoảng mới chuyển chậm không tăng. Phân tích độ bất định theo người chưa loại trừ khả năng lợi ích bằng 0. Vì vậy có thể báo sự thay đổi quan sát được, nhưng chưa kết luận EEG làm khả năng dự báo tốt lên ổn định.

Bảng đầy đủ về bốn thầy, camera 10 số/6 số mắt/36 số, thầy tự dự báo và các kiểm chứng lấy từ [báo cáo căn cứ](../forecast36_diagnosis_20261210_run01/BAO_CAO_CAN_CU.md). Các biến thể bổ sung có thể để phụ lục.

## 3. Điểm đáng chú ý và đoạn kết luận có thể dùng

**Điểm đáng chú ý nhất:** trong 24 khoảng chậm camera phát hiện, 19 khoảng đã chậm trong quá khứ. Camera chỉ phát hiện 5/18 khoảng mới chuyển chậm. Điều này cho thấy nhận ra tình trạng chậm đang kéo dài dễ hơn báo trước sự chuyển trạng thái trong dữ liệu hiện có.

Đoạn dùng được trong phần kết quả/bàn luận:

> Trên tập phát triển DROZY gồm 13 người, 29 phiên và 217 thời điểm, mô hình camera 36 đặc trưng phát hiện 24/47 khoảng phản ứng chậm trong khoảng 30–60 giây tiếp theo, đồng thời báo nhầm 30/170 khoảng không chậm. Khi chỉ xét các khoảng mới chuyển sang phản ứng chậm, mô hình phát hiện 5/18 trường hợp. Việc học thêm từ thầy EEG tăng số phát hiện lên 26/47 nhưng cũng tăng báo nhầm lên 34/170 và không tăng số phát hiện mới chuyển chậm. Các phân tích hiện có chưa chứng minh lợi ích ổn định của học từ thầy đối với cấu hình camera chính. Đóng góp của đồ án là quy trình dự báo từ dữ liệu quá khứ được kiểm tra, cùng các đối chứng làm rõ sự khác nhau giữa dự báo tình trạng chậm tiếp diễn và dự báo chuyển trạng thái.

13 người này đã được dùng nhiều lần trong quá trình phát triển. Giữ riêng người trong từng lượt đánh giá không biến toàn bộ nghiên cứu thành xác nhận độc lập trên người mới. Không kết luận mọi thầy đều vô ích, dữ liệu chắc chắn sai, hoặc hệ thống đã sẵn sàng cảnh báo khi lái xe.

## 4. Viết Massoz đến đâu?

[Massoz, Verly và Van Droogenbroeck (2018)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6165048/) dùng chuỗi khoảng cách mí mắt và các thang 5/15/30/60 giây để đặc trưng tình trạng buồn ngủ quanh hiện tại. Đây không phải bốn mốc dự báo tương lai. Đồ án hiện tại dùng đích phản ứng chậm 30–60 giây phía trước, nên cần điều chỉnh phương pháp khi so trên cùng dữ liệu.

Có thể viết: “Đồ án lựa chọn phương pháp nhiều thang thời gian của Massoz làm cơ sở xây dựng một đối chứng dùng chuỗi mắt cho bài toán dự báo phản ứng chậm.” Chưa viết “đã tái hiện Massoz”, “vượt Massoz” hoặc “thua Massoz”.

Không lấy 94,22% của bài đặt cạnh 51,1% của camera để kết luận hơn/kém: hai số đo khác đại lượng, trên quy tắc nhãn và tập đánh giá khác nhau.

Xem [phần đã đọc](../massoz_precomparison_audit_20261210_run01/MASSOZ_DA_DOC.md) và [phương án so sánh](../massoz_precomparison_audit_20261210_run01/PHUONG_AN_SO_SANH.md). Hai tài liệu này là căn cứ phương pháp, chưa phải bảng kết quả so mô hình.

