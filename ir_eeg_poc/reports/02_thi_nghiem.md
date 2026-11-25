# Bước 2 — Chuẩn bị thí nghiệm

Đầu vào: các phiên có video/EEG/timestamp/landmarks nhất quán và Cam-Sync đạt ngưỡng bước 1.

Nhãn cố định: KSS 1–5 → 0 (thấp), 7–9 → 1 (cao); KSS 6 hoặc ngoài 1–9 bị loại. Đây là nhãn cho cả phiên: ví dụ người 1 phiên 3 có KSS 7 thì mọi cửa sổ hợp lệ đều mang nhãn cao, dù một số giây người đó vẫn mở mắt. Không phải nhãn ngủ vi thể.

Mỗi cửa sổ dài 5 giây, bước trượt 5 giây, lấy 5 ảnh ở giữa các khoảng đều nhau, mỗi ảnh 32×32 mức xám. Không dùng thời gian phát MP4 để ghép EEG. Không nội suy ảnh thiếu; loại cửa sổ có ảnh gần nhất lệch >0.1 giây.

Cắt mặt từ landmarks có sẵn, hộp vuông nới 25%. Đây là thông tin ngoại tuyến thuận lợi: tác giả đã khớp mặt trên dataset. `crop_face` có giao diện detector thay thế, nhưng chưa chứng minh chất lượng tìm mặt IR trên P4. Crop fixed_center có thể chạy mà không cần annotations nhưng không bảo đảm chứa mặt và cần huấn luyện lại.

EEG dùng 5 kênh, phổ Welch theo cửa sổ; log năng lượng tương đối delta/theta/alpha/beta và log tổng năng lượng 0,5–30 Hz, tổng 25 số/cửa sổ. Ví dụ năng lượng theta lớn nghĩa là nhiều dao động 4–8 lần/giây; chưa tự động có nghĩa đang ngủ. Chưa lọc nhiễu sinh lý/chớp mắt chuyên sâu.

Kết quả thật: {"windows": 3211, "subjects": 14, "low_windows": 1836, "high_windows": 1375, "rejected": 123, "seconds": 24.650326800001494, "images_shape": [3211, 5, 32, 32], "eeg_shape": [3211, 25], "smoke": false}. Đã chạy smoke trên tối đa 2 cửa sổ/phiên trước bộ đầy đủ; smoke chỉ kiểm tra luồng, không đưa vào báo cáo hiệu năng.

Bước huấn luyện tạo 3 lượt chia theo người. Toàn bộ phiên/cửa sổ của một người chỉ ở một nhóm train/validation/test trong mỗi lượt. Validation chọn C cho hồi quy logistic, ngưỡng phân loại và checkpoint CNN; test chỉ dùng đánh giá cuối. Mean/std ảnh và StandardScaler EEG chỉ fit train, lưu cùng checkpoint. Đổi cấu hình cửa sổ/crop cần chạy lại chuẩn bị và huấn luyện, không trộn cache.

<!-- beginner-explanation -->
Giải thích dễ hiểu: Cửa sổ là một đoạn ngắn của phiên; stride là khoảng cách giữa điểm bắt đầu hai đoạn. Ví dụ cửa sổ 5 giây, stride 5 giây tạo [0,5), [5,10), không chồng nhau. Chuẩn hóa là đưa các số về thang dễ học; mean là trung bình, std là độ phân tán. Chỉ dùng train để tính chúng, tránh vô tình biết trước người test. Năng lượng dải tần là mức độ mạnh của dao động trong một khoảng tần số, khác nhãn buồn ngủ.
