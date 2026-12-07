# Hệ thống IoT cảnh báo buồn ngủ người lái bằng camera với hỗ trợ huấn luyện từ tín hiệu điện não

## 2/ Lý do chọn đề tài

Buồn ngủ khi điều khiển ô tô có thể làm giảm khả năng quan sát và phản ứng của người lái, ảnh hưởng đến an toàn giao thông. Theo dõi biểu hiện khuôn mặt bằng camera để nhận diện và cảnh báo buồn ngủ là một hướng ứng dụng của thị giác máy tính trong hệ thống hỗ trợ người lái.

Đề tài sử dụng camera hồng ngoại, ESP32-P4, khối kết nối mạng và thiết bị cảnh báo. Dự đoán mềm từ mô hình điện não đồ (EEG) được dùng để hỗ trợ huấn luyện mô hình nhận diện từ ảnh; hiệu quả được đánh giá bằng so sánh với mô hình chỉ học từ ảnh. Khi vận hành, hệ thống chỉ dùng camera, không yêu cầu người lái đeo thiết bị đo EEG.

Hệ thống cảnh báo bằng âm thanh hoặc ánh sáng và gửi trạng thái, sự kiện lên máy chủ để lưu trữ, theo dõi. Nhóm thực hiện huấn luyện mô hình, tích hợp phần cứng và phần mềm, đánh giá chất lượng nhận diện, truyền dữ liệu và hiệu năng trong thử nghiệm có kiểm soát.

## 3/ Nội dung, nhiệm vụ nghiên cứu

## Chương 1: Tổng quan và cơ sở lý thuyết

Khảo sát bài toán buồn ngủ người lái và các phương pháp nhận diện. Trình bày cơ sở về xử lý ảnh, mạng nơ-ron tích chập (CNN), Edge AI, camera hồng ngoại và điện não đồ (EEG). Tìm hiểu dữ liệu DROZY, thang KSS [1], phương pháp truyền kiến thức từ EEG sang mô hình camera [2], [3], nền tảng ESP32-P4, ESP-DL và IoT.

## Chương 2: Thiết kế hệ thống

Xác định yêu cầu, điều kiện sử dụng và tiêu chí đánh giá. Thiết kế sơ đồ khối, nguyên lý hoạt động, luồng dữ liệu và cảnh báo. Lựa chọn, thiết kế kết nối ESP32-P4, camera hồng ngoại, khối mạng và thiết bị cảnh báo. Phân biệt huấn luyện có hỗ trợ EEG với vận hành bằng camera. Thiết kế trao đổi dữ liệu qua HTTP, lưu sự kiện, giao diện và cảnh báo khi mất mạng.

## Chương 3: Xây dựng mô hình nhận diện và triển khai hệ thống

Chuẩn bị dữ liệu DROZY, đồng bộ ảnh với EEG, cắt khuôn mặt và trích xuất năng lượng dải tần EEG. Chia dữ liệu theo người để huấn luyện và đánh giá. Xây dựng CNN camera, mô hình EEG dùng hồi quy logistic và CNN học thêm dự đoán mềm từ mô hình EEG; giữ CNN không có hỗ trợ EEG làm đối chứng. Lượng tử hóa, chuyển đổi sang ESP-DL [4] và tích hợp thu nhận ảnh, suy luận, cảnh báo trên ESP32-P4. Xây dựng máy chủ, giao diện và chức năng gửi, lưu sự kiện qua HTTP.

## Chương 4: Thực nghiệm và đánh giá

Thử các điều kiện ánh sáng, góc mặt và kết nối mạng. So sánh mô hình có và không có hỗ trợ EEG trên cùng cách chia dữ liệu theo người. Đánh giá độ chính xác, Macro-F1, khả năng phát hiện buồn ngủ cao và tỷ lệ báo nhầm. Đo bộ nhớ, thời gian xử lý, truyền dữ liệu và phản hồi cảnh báo. Kiểm tra lưu sự kiện, giao diện và cảnh báo khi mất mạng. Phân biệt đánh giá theo nhãn DROZY với thử nghiệm mô phỏng; phân tích hạn chế và hướng phát triển.

## 4/ Tài liệu tham khảo

[1] Q. Massoz, T. Langohr, C. François and J. G. Verly, “The ULg Multimodality Drowsiness Database (called DROZY) and Examples of Use,” IEEE WACV, 2016, doi: 10.1109/WACV.2016.7477715.

[2] D. Lopez-Paz, L. Bottou, B. Schölkopf and V. Vapnik, “Unifying Distillation and Privileged Information,” ICLR, 2016. https://arxiv.org/abs/1511.03643.

[3] SPIresearch, SACD, mã nguồn nghiên cứu “Seeing your sleep stage: cross-modal distillation from EEG to infrared video.” https://github.com/SPIresearch/SACD.

[4] Espressif Systems, ESP-DL User Guide, tài liệu hướng dẫn lượng tử hóa và triển khai mô hình trên thiết bị. https://docs.espressif.com/projects/esp-dl/en/latest/. Truy cập ngày 12/10/2026.

## PHỤ LỤC 1

## BẢNG PHÂN CÔNG CÔNG VIỆC

## Họ và tên nhóm sinh viên, nhóm số: 48

| STT | Nội dung chi tiết | SV thực hiện | Ghi chú |
| --- | --- | --- | --- |
| 1 | Chương 1. Tổng quan và cơ sở lý thuyết<br>Lê Minh Ngọc nghiên cứu bài toán buồn ngủ, CNN, EEG, DROZY và phương pháp hỗ trợ huấn luyện.<br>Bùi Nguyên Phong tìm hiểu camera hồng ngoại, ESP32-P4, ESP-DL và IoT. | Lê Minh Ngọc<br>Bùi Nguyên Phong | Cả nhóm rà soát |
| 2 | Chương 2. Thiết kế hệ thống<br>Bùi Nguyên Phong thiết kế phần cứng, kết nối mạng và cảnh báo.<br>Lê Minh Ngọc thiết kế luồng dữ liệu, quy trình huấn luyện và suy luận.<br>Cả nhóm thống nhất yêu cầu, sơ đồ khối và phương án máy chủ. | Lê Minh Ngọc<br>Bùi Nguyên Phong | Cả nhóm thống nhất |
| 3 | Chương 3. Xây dựng mô hình nhận diện và triển khai hệ thống<br>Lê Minh Ngọc phụ trách đồng bộ dữ liệu, mô hình EEG và hỗ trợ huấn luyện camera.<br>Bùi Nguyên Phong phụ trách ảnh khuôn mặt, CNN camera, chuyển đổi ESP-DL và phần mềm trên ESP32-P4.<br>Cả nhóm xây dựng máy chủ, giao diện và tích hợp hệ thống. | Lê Minh Ngọc<br>Bùi Nguyên Phong | Cả nhóm tích hợp |
| 4 | Chương 4. Thực nghiệm và đánh giá<br>Lê Minh Ngọc đánh giá chất lượng nhận diện và tác động của hỗ trợ EEG.<br>Bùi Nguyên Phong thử phần cứng, cảnh báo, kết nối mạng và đo hiệu năng.<br>Cả nhóm thử toàn hệ thống, phân tích số liệu và hoàn thiện báo cáo. | Lê Minh Ngọc<br>Bùi Nguyên Phong | Cả nhóm thử nghiệm |


## PHỤ LỤC 2

## KẾ HOẠCH THỰC HIỆN DỰ KIẾN

Thời gian thực hiện dự kiến 12 tuần, tính từ ngày giao đề tài và điều chỉnh theo lịch của khoa.

| Tuần | Nội dung thực hiện | Kết quả dự kiến |
| --- | --- | --- |
| 1–2 | Nghiên cứu cơ sở lý thuyết, xác định yêu cầu và sơ đồ khối; kiểm tra camera, ESP32-P4 và kết nối mạng. | Yêu cầu hệ thống, sơ đồ khối và kết quả kiểm tra phần cứng. |
| 3–4 | Chuẩn bị dữ liệu DROZY, đồng bộ ảnh với EEG, xây dựng đặc trưng và cách chia dữ liệu theo người. | Bộ dữ liệu đã xử lý và quy trình huấn luyện. |
| 5–6 | Huấn luyện, so sánh mô hình camera và mô hình có hỗ trợ EEG; lựa chọn cấu hình triển khai. | Các mô hình đã huấn luyện và bảng so sánh. |
| 7–8 | Chuyển đổi mô hình, tích hợp xử lý ảnh và cảnh báo trên ESP32-P4; xây dựng máy chủ và giao diện theo dõi. | Hệ thống xử lý, cảnh báo và lưu sự kiện. |
| 9–10 | Thử nghiệm các điều kiện ánh sáng, góc mặt và kết nối mạng; đo chất lượng nhận diện và hiệu năng. | Số liệu thực nghiệm và kết quả đánh giá. |
| 11–12 | Hoàn thiện hệ thống, viết báo cáo, tài liệu sử dụng và chuẩn bị bảo vệ. | Hệ thống và bộ tài liệu đồ án. |


Hệ thống được thử nghiệm trên bàn thử hoặc mô phỏng khoang lái. Dữ liệu EEG phục vụ huấn luyện được lấy từ bộ dữ liệu có sẵn. Phần nhận diện tập trung vào ảnh khuôn mặt theo cửa sổ thời gian; việc lựa chọn mô hình triển khai căn cứ vào kết quả đánh giá và tài nguyên thiết bị.
