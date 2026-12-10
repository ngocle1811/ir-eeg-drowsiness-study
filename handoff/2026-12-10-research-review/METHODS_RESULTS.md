> **Tài liệu lịch sử:** nội dung bên dưới phản ánh mốc trước. [Trạng thái và kết quả hiện hành](../2026-12-10-massoz-completed/README.md). Không dùng câu “chưa chạy” hoặc kết luận cũ thay kết quả hoàn tất.

# Phương pháp, kết quả và giới hạn tại bản chép 10/12/2026

Việc cần quyết định là **chọn một đóng góp chính có đối chứng đủ rõ**, rồi mới kiểm chứng độc lập. Nghiên cứu đã có code và một hệ thống phép so đáng kể; điều đó chưa tự chứng minh lợi ích ổn định của học từ thầy, hoặc hiệu quả cảnh báo ở người mới.

## 1. Các đích cần tách riêng

| Đích | Đáp án đo gì | Không được thay thế bằng |
|---|---|---|
| KSS hiện tại | Điểm tự báo buồn ngủ ở cấp phiên; nhánh hiện tại chia thấp ≤5, cao ≥6 | Nhãn thật mỗi 30 giây, khởi phát ngủ, PVT tương lai |
| PVT tương lai | Bài kiểm phản ứng chú ý (Psychomotor Vigilance Task); trung bình thời gian phản ứng của một khoảng tương lai | Ngủ sinh lý, chớp mắt, điểm KSS |
| O/nhận xét người quan sát | Biểu hiện nhìn thấy hoặc diễn giải nhận xét theo giao thức | Điện não xác nhận ngủ, thời điểm khởi phát chính xác |
| Sự kiện mắt | Mốc khép mắt theo nhãn máy hoặc nguồn người chấp nhận, có ngưỡng thời lượng | Ngủ vi thể đã được xác nhận bằng điện sinh lý |

Trong PVT, tại thời điểm t, chỉ đọc camera trước t. Đích chậm là phản ứng trung bình ≥450 mili giây trong `[t+30,t+60)`, tối thiểu ba phản ứng; kích thích từ t+30, phản ứng hoàn tất trước t+60, thời gian phản ứng ≥100 mili giây. Ví dụ xuất điểm ở giây 120 thì đáp án ở giây 150 đến trước 180. Đây là quy tắc của dự án, không đại diện mọi định nghĩa phản ứng chậm trong tài liệu.

## 2. Phương pháp camera và học từ thầy

Camera 10 số tóm tắt miệng, đầu, lông mày: lấy trung bình ba cửa sổ 60 giây chồng nhau trong 120 giây gần nhất. Camera 36 số giữ thứ tự ba bộ 10 số, cộng sáu số về mắt trong 60 giây gần nhất. Camera 43 số của phép thử sự kiện khác nữa: thêm 13 số mắt trong 10 giây. Không gọi ba đầu vào này là cùng một mô hình.

Có mốc tham chiếu cá nhân từ dữ liệu đã quan sát; chưa xác nhận đó là lúc tỉnh. Các kiểm xóa tương lai chứng minh những thuộc tính được thử của phép tính trên dữ liệu đầu vào đã có, không tự chứng minh mọi khâu trích video hoặc đo sinh lý đều chính xác.

Mô hình chính là hồi quy logistic, tức học cách kết hợp các số đầu vào thành điểm phân loại. Code dùng C=0,3. Mỗi lượt giữ toàn bộ một người ngoài học và chọn ngưỡng. Trong những người còn lại tiếp tục chia theo người để chọn ngưỡng và tạo điểm thầy không học chính người nhận lời dạy. Chuẩn hóa/điền thiếu phải chỉ học từ nhóm học. Ngân sách báo nhầm 20% áp dụng ở nhóm chọn ngưỡng, không bảo đảm đúng 20% ở người được giữ ngoài.

EEG là điện não; EOG là điện mắt. Thầy EEG/EOG/PVT/KSS tạo điểm hướng dẫn lúc học; công thức chính trộn 75% nhãn thật và 25% điểm thầy. Học trò khi chạy chỉ nhận camera. Phương pháp cho phép dùng PVT thật khi dự báo là hệ thống có đầu vào khác, chỉ dùng làm đối chứng về lượng thông tin.

## 3. Kết quả chính đã lưu

Nguồn: [báo cáo chẩn đoán](../../ir_eeg_poc/outputs/forecast36_diagnosis_20261210_run01/BAO_CAO_CAN_CU.md), [bảng JSON](../../ir_eeg_poc/outputs/forecast36_diagnosis_20261210_run01/main/results.json), [bảng căn cứ](../../ir_eeg_poc/outputs/forecast36_diagnosis_20261210_run01/BANG_CAN_CU.csv).

Tập chính: **217 thời điểm, 29 phiên, 13 người; 47 khoảng chậm và 170 khoảng không chậm; 18 khoảng mới chuyển chậm ở 9 người**. “Mới chuyển chậm” nghĩa là khoảng quá khứ chưa đạt ngưỡng 450 mili giây nhưng khoảng tương lai đạt; không phải biết chính xác giây khởi phát buồn ngủ.

| Phương pháp | Phát hiện chậm /47 | Báo nhầm /170 | Mới chuyển chậm /18 | BA gộp | AUC gộp |
|---|---:|---:|---:|---:|---:|
| Camera 36 số | 24 | 30 | 5 | 66,71% | 0,673 |
| Camera học EEG | 26 | 34 | 5 | 67,66% | 0,660 |
| Camera học EOG | 23 | 37 | 4 | 63,59% | 0,651 |
| Camera học PVT | 24 | 33 | 5 | 65,83% | 0,675 |
| Camera học KSS | 24 | 31 | 5 | 66,41% | 0,683 |

BA (balanced accuracy) là trung bình tỷ lệ phát hiện chậm và tỷ lệ nhận đúng không chậm. AUC đo khả năng xếp hạng điểm giữa hai lớp; 0,673 không có nghĩa phát hiện 67,3% sự kiện. Đây là chỉ số gộp theo thời điểm; BA cân theo người của camera 36 là khoảng 63,74%, cần đọc cùng định nghĩa và độ phủ.

Khoảng bất định 95% chênh BA của cả bốn học trò so với camera đều chứa 0. Riêng EEG: +0,95 điểm phần trăm, khoảng [-2,98; +4,07]; chưa chứng minh cải thiện ổn định. Khoảng này lấy lại nguyên người trên dự báo đã lưu, không học lại trong mỗi lượt lấy mẫu và không bao hết bất định do lựa chọn phương pháp.

Các đối chứng đáng đọc:

- Camera 10 số: 19/47 phát hiện, 42/170 báo nhầm. Camera 36 tốt hơn trên tập phát triển, nhưng đã được chọn sau nhiều phép thử. Sáu số mắt riêng cũng đạt 24/47 với 31/170 báo nhầm; chưa đủ chứng minh cần toàn bộ 36 số.
- Thầy EEG gốc: AUC 0,489, phát hiện 6/47. Không suy ra điện não nói chung vô ích.
- Thầy PVT: 35/47; camera được dùng PVT thật lúc chạy: 31/47 với 29/170 báo nhầm. Học từ điểm thầy chưa truyền được lợi ích tương ứng sang camera.
- Camera 36 tại đúng t=120: chỉ 27 khoảng đủ điều kiện, bốn khoảng chậm; phát hiện 1/4, báo nhầm 3/23. Không dùng kết quả gộp mọi thời điểm thay cho khả năng ở phút thứ hai.
- 28/217 nhãn nhạy khi bỏ một phản ứng, gồm 23/47 khoảng chậm. Đây là độ nhạy thống kê, không chứng minh các phản ứng gốc sai.
- Đã thử thay đặc trưng EEG, lịch sử EEG 120 giây, mô hình cây, ánh xạ phi tuyến RBF, tỷ trọng thầy, hướng dẫn xáo và dịch trong phiên. Có điểm tăng cục bộ, chưa đủ kết luận chung. Đọc toàn bộ bảng thay vì đề xuất lại như chưa thử.
- Kiểm chẩn đoán lưu 231 tổ hợp phương pháp–tập chấm và bảy cấu hình số người học. Chúng tái dùng 13 người, không phải 231 xác nhận độc lập.

## 4. Kết quả khác và chỗ đã cập nhật

KSS 120 giây `frozen120` có 14/20 phiên cao được báo, 3/15 phiên thấp hợp lệ bị báo ở mốc đầu; một phiên thấp thiếu dữ liệu. Trượt suốt phiên làm 14/16 phiên thấp có ít nhất một lần báo. Đây là giới hạn vận hành, không chuyển thành số báo nhầm thật mỗi giờ hoặc kết quả dự báo PVT. Xem [báo cáo chạy trượt](../../ir_eeg_poc/outputs/kss_rolling_runtime_20261209_run01/KET_QUA_VA_CACH_DUNG.md).

Lượt cứu nhãn tìm 44 sự kiện mắt ở ba người, 30 sự kiện dài ít nhất một giây, trong đó 26 thuộc người 4. Camera 43 số bắt 10/28 sự kiện đủ điều kiện trong một quy tắc cảnh báo; nối ngắt tối đa ba giây còn 7/28, gộp các đợt cách nhau tối đa mười giây còn 6/28. Cần giữ cả phân tích này. Nhãn chấp nhận gợi ý máy không tương đương hai người đặt biên độc lập; vùng chưa xem không tự thành âm. Xem [báo cáo cứu nhãn](../../ir_eeg_poc/outputs/forecast120_label_rescue_20261209_run02/BAO_CAO_KET_QUA.md).

Nhánh Phong quan sát dài là phép thử KSS với thời gian quan sát khác. Kết quả cả phiên hoặc tám phút không thay cho dự báo PVT 30–60 giây, cũng không thay cho hiệu quả tại giây 120. Xem [kết luận nhánh riêng](../../ir_eeg_poc/outputs/phong_long_context_20261209_side01/KET_LUAN_DE_XUAT.md).

## 5. Massoz, UL-DD và triển khai

Massoz có tài liệu chuẩn bị cũ và thư mục thực thi mới. [Giao thức mới](../../ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/execution_v1/GIAO_THUC_DA_KHOA.md) so camera với hai biến thể: hình học mí từ điểm mặt và chuỗi tác giả phát hành. Cùng 215 thời điểm đủ chất lượng; không phải tái lập nguyên bài Massoz. Chuỗi tác giả chưa truy đầy đủ về từng khung và chưa loại trừ trùng người ở bộ đọc mắt; không dùng nó khẳng định toàn hệ thống chỉ biết quá khứ. Đọc [SNAPSHOT_STATUS.json](SNAPSHOT_STATUS.json) để biết tiến độ đã chép; không kết luận thắng/thua từ các lượt người còn thiếu.

[UL-DD](../../ir_eeg_poc/plans/20261210_ul_dd_evaluation_update/KE_HOACH_DANH_GIA_UL_DD.md) hiện là kế hoạch. Chưa khóa phương án chính và chưa có kết quả đánh giá độc lập. Nếu gói được cấp không có PVT phù hợp thì không kiểm trực tiếp được đích PVT hiện tại; không đổi sang KSS chỉ để có điểm số.

Bản dự báo 36 số chưa được xác nhận tích hợp và đo toàn bộ đường trích trên ESP32-P4. Kiểm cú pháp, kiểm logic hay thời gian chạy mô hình logistic không thay cho tốc độ và độ tin cậy của toàn hệ thống trên phần cứng.
