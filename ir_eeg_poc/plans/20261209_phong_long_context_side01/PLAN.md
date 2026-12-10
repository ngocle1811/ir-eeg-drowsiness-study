# Thử thời gian quan sát dài hơn theo cách Phong

Ngày 09/12/2026. Lượt nghiên cứu riêng trong chat phụ; không thay mã, mô hình hoặc kết quả cũ.

## Việc sẽ thực hiện

1. Kiểm kê độ dài video gốc. Đã đọc bảng thời gian của 36 phiên / 14 người: mọi phiên kết thúc không muộn hơn 600 giây; không có dữ liệu ở 630 giây. Vì vậy chỉ chấm được cửa sổ 10 phút lần đầu, chưa chấm được cập nhật sau khi đủ 10 phút. Không nối các phiên hoặc lặp video để giả làm bản ghi dài.
2. Giữ 10 đặc trưng miệng, đầu, lông mày của Phong. Mỗi cửa sổ con dài 60 giây, dịch 30 giây. Giữ chuẩn cá nhân từ ba cửa sổ đầu của phiên sớm nhất đã có, và mốc miệng từ 720 mẫu hợp lệ đầu tiên. Đây là hệ thống có chuẩn cá nhân, chưa phải dùng ngay không hiệu chỉnh.
3. Dựng sáu cách quan sát: 120, 180, 300, 480, 600 giây gần nhất; và tích lũy từ đầu phiên, bắt đầu xuất điểm ở giây 120. Tất cả cập nhật mỗi 30 giây khi còn dữ liệu. Chỉ dùng ảnh trước thời điểm xuất điểm.
4. So ba cách học trên cùng dữ liệu phát triển: (A) học theo đoạn K=4 của Phong, không thầy; (B) cùng cách học đoạn, thầy ghép camera+PVT và camera+EEG, kss_split với 50% nhãn gốc; (C) học trực tiếp trên cửa sổ cập nhật, không thầy. A/B tái sử dụng đúng công thức thầy/trò từ nguồn Phong đã được kiểm dấu vân tay. Đây là hai cấu hình kiểm soát, không phải toàn bộ lưới tự chọn tạo ra con số 89,375% lịch sử.
5. A/B chọn C trong 0,1 / 0,3 / 1 bằng điểm cả phiên trên ba nhóm người bên trong, rồi áp mô hình đó lên camera nhân quả mới. C giữ C=0,3 và cách cân trọng số của nhánh 120 giây đang có. Thầy chỉ dùng người học; không dùng người đang được chấm. Thầy A/B được phép xem cả phiên người học như quy trình Phong; vì vậy không gọi thầy là mô hình dự báo tương lai theo từng thời điểm.
6. Mỗi lượt giữ toàn bộ một người ngoài học và chọn ngưỡng. Ngưỡng chính được chọn trên điểm cao nhất mỗi phiên của các nhóm bên trong, với tối đa 20% phiên KSS thấp bị xuất mức cao. Báo thêm ngưỡng 0,5 để thấy ảnh hưởng chọn ngưỡng; không chọn ngưỡng bằng đáp án người giữ ngoài.
7. Chấm kết quả lần đầu đủ lịch sử, tại giây 600, tại từng mốc 30 giây, có từng xuất mức cao trong phiên, tỷ lệ thời điểm xuất cao, số lần đổi mức, độ sẵn sàng dữ liệu. So với 120 giây trên đúng các thời điểm/các phiên mà cả hai có đầu vào. Thiếu dữ liệu là chưa biết, không gán thành tỉnh.

## Đáp án và giới hạn

KSS là điểm buồn ngủ tự đánh giá trước phiên: từ 6 trở lên là nhóm cao, đến 5 là nhóm thấp. Đáp án này không thay đổi theo thời gian trong dữ liệu hiện có. Do đó “xuất cao ở phiên KSS thấp” là bất đồng với nhãn phiên, chưa phải báo nhầm sinh lý tại đúng giây đó. Không kết luận thời điểm bắt đầu buồn ngủ hoặc báo trước một sự kiện từ phép chấm này. Đây cũng không phải đích PVT tương lai ở chat chính.

Dùng đặc trưng camera được trích lại trong nhánh 120 giây, có kiểm cắt bỏ/đổi ảnh tương lai. A/B học từ các đặc trưng lịch sử gốc và được chấm thêm trên trung bình cả phiên lịch sử để làm mốc. Mức chênh giữa mốc lịch sử và ảnh trích lại phải được công bố; không giả định hai lần trích ảnh giống hệt.

Giữ điều kiện chất lượng của nhánh 120 giây: mọi cửa sổ con cần đủ phủ thời gian, ít nhất 360 mẫu quan sát, ít nhất 50% mốc mặt hợp lệ, khoảng mất mẫu tối đa 1 giây và dung sai mép 0,25 giây. Với cửa sổ dài, điều kiện này có thể làm giảm độ sẵn sàng. Không nới quy tắc sau khi xem kết quả.

## Tiêu chí quyết định trước khi chạy

“Cải thiện rõ” trong lượt thăm dò này yêu cầu đồng thời: độ đúng cân bằng tăng ít nhất 5 điểm phần trăm trên cùng thời điểm/phiên; số phiên cao được bắt không giảm; số phiên thấp xuất cao không tăng; độ sẵn sàng ít nhất 95%; khoảng bất định lấy lại mẫu theo toàn người nằm trên 0; kiểm so sánh ghép theo người sau hiệu chỉnh Holm đạt 0,05. Đây là cổng nghiên cứu, chưa là chứng nhận dùng trên đường.

Độ đúng cân bằng là trung bình tỷ lệ nhận đúng nhóm cao và nhóm thấp. Khoảng bất định dùng 3.000 lần lấy lại mẫu toàn người trên dự đoán cố định, không học lại. Kiểm đổi dấu chênh lệch theo người và hiệu chỉnh Holm chỉ hỗ trợ phân tích thăm dò; không xóa được việc nhóm 14 người đã được nghiên cứu nhiều lần.

Không chọn riêng dòng điểm cao nhất rồi gọi là xác nhận. Nếu không đạt, giữ kết quả âm và chỉ rõ nút thắt. Nếu có ứng viên tốt, chỉ đề xuất để xác nhận độc lập. Không thay ứng dụng webcam hoặc cam kết chất lượng sau khởi động 10 phút.

## Kiểm tra bắt buộc và đầu ra

- Tái tạo nhánh 120 giây cũ trên cùng dữ liệu; so đặc trưng, điểm, ngưỡng và quyết định.
- Cắt ảnh tương lai/đổi ảnh tương lai không làm đổi đặc trưng trước thời điểm dự báo.
- Người chấm không tham gia học mô hình, tạo điểm thầy hoặc chọn ngưỡng; kiểm thêm sửa nhãn người giữ ngoài không làm đổi dự đoán.
- Tính lại số đếm từ tệp dự đoán, kiểm dấu vân tay dữ liệu nguồn trước và sau.
- Lưu giao thức trước khi học, dữ liệu đã ghép, từng dự đoán, cấu hình từng lượt, bảng mốc thời gian, bảng phiên, so sánh ghép, báo cáo và lệnh chạy lại trong thư mục riêng.

Mã: `ir_eeg_poc/plans/20261209_phong_long_context_side01/run.py`.
Đầu ra: `ir_eeg_poc/outputs/phong_long_context_20261209_side01/`.
