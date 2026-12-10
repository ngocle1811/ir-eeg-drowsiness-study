> **Tài liệu lịch sử:** nội dung bên dưới phản ánh mốc trước. [Trạng thái và kết quả hiện hành](../massoz_forecast120_20261210_run01/execution_v1/BAO_CAO_SO_SANH.md). Không dùng câu “chưa chạy” hoặc kết luận cũ thay kết quả hoàn tất.

# Phương án so Massoz với camera 36 số — chưa huấn luyện

**Đề xuất:** dùng một biến thể dự báo lấy cảm hứng từ Massoz, cùng 120 giây quan sát và cùng đích phản ứng chậm với camera 36 số. Không gọi đây là tái hiện nguyên bản, không dùng độ đúng công bố của bài làm điểm đối thủ trên dữ liệu của mình.

## 1. Điều kiện trước khi học

1. Chốt lại cách kiểm mốc kích thích khi tín hiệu nền tăng chậm, độc lập với kết quả dự báo. Giữ nguyên nhật ký và nhãn gốc; nếu cần phiên bản dữ liệu mới thì lưu riêng. Kiểm chứng A chưa tách được nguyên nhân; C hiện chưa có thiết kế cân bằng đầy đủ, nên không dùng C để quyết định “sửa dữ liệu cho đúng”.
2. Trích thử khoảng cách mí liên tục trên lô đã xem; người duyệt kiểm vùng mắt và sự tương ứng giữa khoảng cách với ảnh. Lô này phục vụ phát triển bộ trích, không còn là tập xác nhận độc lập.
3. Chỉ đi tiếp khi có chuỗi khoảng cách mí, ánh xạ khung–thời gian và quy tắc mất mẫu rõ ràng. Nếu chỉ có điểm nhắm hiện tại, gọi mô hình là “chuỗi điểm nhắm”, không gọi là đầu vào Massoz.

## 2. Dữ liệu, đầu vào và đích cố định

- Bắt đầu bằng đúng 217 mã thời điểm của nghiên cứu, 13 người phát triển. Tập 189 đạt tiêu chí đồng bộ hiện tại là phân tích độ nhạy riêng, không tự chọn làm tập chính vì điểm đẹp. Nếu rà thời gian làm thay đổi tiêu chí, khóa phiên bản và danh sách trước khi học cả hai cách.
- Mỗi mô hình chỉ nhận thông tin có trước t. Giữ cùng mốc cá nhân sẵn có trước cảnh báo; chuẩn hóa số và điền giá trị thiếu chỉ học từ người trong nhóm học.
- Nhãn chung: trung bình phản ứng thô ≥450 mili giây trong [t+30,t+60), ít nhất 3 phản ứng ≥100 mili giây, kích thích từ t+30 và hoàn tất trước t+60. Không dùng chuẩn hóa nhãn theo toàn PVT1 hoặc bỏ vùng 400–500 của Massoz.
- Bộ đo mí cố định trả hai chuỗi khoảng cách. Ghép theo mốc nguồn thật; nếu đưa lên lưới 30 mẫu/giây, chỉ nội suy trong quá khứ, không bắc qua khoảng mất ảnh vượt quy tắc đã khóa. Báo riêng nguồn khoảng 15 và 30 khung/giây; không mô tả dữ liệu nội suy là đo thật 30 lần/giây.
- Khóa điều kiện đủ chất lượng trước khi chấm. So chỉ số trên đúng giao các mã thời điểm đủ đầu vào của cả hai; đồng thời báo số bị thiếu trên toàn bộ 217 và tính lại camera 36 trên cùng giao. Không chỉ loại những hàng Massoz dự báo sai.

## 3. Một phép so chính, ghi rõ phần điều chỉnh

| Nhánh | Đầu vào tại t | Cách xử lý dự kiến | Đầu ra |
|---|---|---|---|
| Camera 36 số | Đúng 36 số đã khóa, lịch sử đến 120 giây | Hồi quy logistic hiện tại, C=0,3; cân bằng lớp/người như mã gốc | Một điểm nguy cơ cho nhãn chung |
| Massoz-inspired Forecast120 | Hai mắt, mỗi mắt 120 giây khoảng cách mí | Chia thành hai đoạn 60 giây theo thứ tự; dùng chung bộ trích nhiều thang của Massoz cho hai đoạn, nối hai biểu diễn, thêm một đầu phân loại tương lai | Cùng một điểm nguy cơ cho nhãn chung |

Cách chia hai đoạn giữ bộ trích 60 giây của bài làm thành phần, nhưng thay lịch sử toàn hệ thống, đầu ra và cách học nhãn. Nhãn phụ quanh hiện tại và phần nhãn t+3 của bài **không** được đưa vào như đầu vào hoặc đích cần thiết của phép so này. Đây là thiết kế cần triển khai/kiểm mã ở lượt sau, chưa có mô hình đã chạy.

Hai hệ thống có cùng ngân sách thời gian quan sát, nhưng camera 36 có miệng/đầu/lông mày còn nhánh kia có chuỗi mắt chi tiết. Vì vậy kết luận chỉ là “hệ thống nào dự báo tốt hơn dưới các điều kiện đã nêu”, chưa quy lợi ích riêng cho kiến trúc mạng.

Nếu sau này cần tách tác dụng biểu diễn chuỗi, làm một phép phụ đã đăng ký: cùng 60 giây mắt, so 6 số mắt với một bộ trích Massoz 60 giây đổi sang cùng nhãn tương lai. Không trộn phép này vào phép 120 giây. Đối chứng 24 đặc trưng mắt + SVM của bài là lựa chọn nhẹ để cân nhắc thay thế nếu dữ liệu quá ít; không mặc định chạy thêm tất cả.

## 4. Học, chọn ngưỡng và chấm

- Cùng 13 lượt giữ một người ngoài. Trong 12 người còn lại, dùng đúng ba nhóm người như mã hiện tại. Người chấm ngoài không tham gia chuẩn hóa, chọn thời điểm dừng học, chọn cấu hình hay ngưỡng.
- Chỉ đăng ký một cấu hình mạng cho phép so chính. Số vòng học và lựa chọn cần thiết lấy từ nhóm người học bên trong; không thử hàng loạt cấu hình rồi giữ cấu hình tốt nhất trên 13 người ngoài. Nếu lặp khởi tạo ngẫu nhiên để đo dao động, chốt trước số lần và báo mọi lần.
- Với so sánh trên dữ liệu nguyên bản, cả hai dùng cùng tập chọn ngưỡng ban đầu. Với phân tích đồng bộ nghiêm, cả hai dùng cùng các hàng đạt đồng bộ ở vòng chọn ngưỡng. Quy tắc chung: tối đa hóa phát hiện với báo nhầm ≤20% trên người vòng trong; hòa thì ưu tiên ít báo nhầm rồi ngưỡng cao hơn. Không ép hai hệ thống có đúng cùng báo nhầm trên người chấm.
- Báo phát hiện chậm, báo nhầm, mới chuyển chậm, AUC (khả năng xếp hạng), độ đúng cân bằng và thiếu dự đoán; kèm bảng từng người. Tính chênh lệch theo cặp trên cùng hàng và khoảng bất định bằng lấy lại nguyên người, không coi các cửa sổ là người độc lập.
- Không đổi số báo nhầm theo cửa sổ thành “báo nhầm mỗi giờ” khi chưa có quy tắc gộp cảnh báo và thời gian đủ nhãn.
- Bộ đo mắt dùng trọng số cố định phải nêu nguồn. Chưa xác minh trùng người giữa dữ liệu tác giả và DROZY thì không dùng trọng số mô hình buồn ngủ công khai để tuyên bố đánh giá người chưa từng được học.

## 5. Giới hạn và điều kiện kết luận

217 thời điểm không phải 217 người; 47 khoảng chậm và 18 khoảng mới chuyển chậm là ít cho một mạng nhiều tham số. Mất mẫu, khác tốc độ camera, chất lượng bộ đo mí và hiệu chỉnh cá nhân đều phải được ghi lại. Báo kết quả thăm dò trên 13 người đã dùng phát triển; xác nhận độc lập cần người mới hoặc bộ dữ liệu chưa dùng để chọn phương pháp.

**Chưa thực hiện vì cần huấn luyện:** C; biến thể Massoz dự báo; phép phụ chuỗi–6 số; mọi lượt học lại nếu đổi danh sách đủ điều kiện. Bản kế hoạch này không phải kết quả thực nghiệm.
