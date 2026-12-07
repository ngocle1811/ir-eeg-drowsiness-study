# Bước 3 — Ba mô hình

Đầu vào: cache ảnh và EEG thực đã ghép ở bước 2. Tất cả mô hình sử dụng đúng cùng cửa sổ và cùng chia theo người.

A: CNN nhỏ, 3 Conv2D + ReLU, GlobalAveragePool, Linear ra 2 logit. 5 ảnh là 5 kênh đầu vào nên có thứ tự thời gian thô; không phải video encoder 3D đầy đủ. Học nhãn KSS bằng cross-entropy. Ảnh /255 là phép đổi đơn vị cố định; mean/std học trên train và lưu trong mô hình.

B: StandardScaler + LogisticRegression với 25 đặc trưng năng lượng EEG. C (độ điều chuẩn) và ngưỡng phân loại được chọn bằng validation. B cuối mỗi fold fit toàn bộ train. Để tạo xác suất mềm cho C, dùng dự đoán out-of-fold theo người trong train: một người train được B dự đoán sau khi B học những người train còn lại. Lưu danh sách người fit/heldout để kiểm tra. Đây là biện pháp tránh teacher chỉ lặp lại nhãn đã học trên chính cửa sổ đó.

C: cùng CNN, khởi tạo, thứ tự batch, optimizer, số epoch và tiền xử lý như A. Target = 0,7 × nhãn KSS + 0,3 × xác suất EEG out-of-fold. Ví dụ KSS cao (1), B cho 0,6 thì target là 0,88. EEG chỉ cung cấp lời gợi ý mềm trong train; C khi đánh giá/xuất/triển khai chỉ nhận ảnh. C không nhận EEG validation/test. Cùng trọng số class tính từ train áp dụng cho A/C.

Đơn giản hóa từ SACD: chỉ giữ nguyên lý truyền kiến thức EEG→IR qua xác suất; không tái hiện các loss/attention/biểu diễn và pipeline sleep staging của SACD, không dùng S³VE hoặc trọng số của họ. KSS hai nhóm khác nhãn giai đoạn giấc ngủ. InterpretableCNN là hướng mạng EEG tham khảo; bản này chưa chạy mạng đó vì baseline năng lượng + logistic đã phù hợp CPU và dễ giải thích. Không báo là tái lập hai bài báo.

Mỗi CNN chạy đủ ngân sách epoch cấu hình; chọn checkpoint/ngưỡng bằng Macro-F1 validation. Không chọn model theo điểm test. Kiến trúc chưa có cơ chế xác định chính xác nhắm mắt/chớp mắt, có thể học các khác biệt giữa điều kiện ghi hoặc người.

<!-- beginner-explanation -->
Giải thích dễ hiểu: CNN là mạng học từ ảnh; Conv là bộ lọc nhỏ tìm hoa văn, ReLU giữ tín hiệu dương, pooling gom thông tin. Epoch là một lượt học hết train; batch là nhóm mẫu xử lý cùng lúc (tối đa 64 cửa sổ ở cấu hình này). Loss là mức phạt dự đoán sai; optimizer đổi trọng số để giảm loss. Logistic regression là bộ phân loại đơn giản biến 25 số EEG thành xác suất. Truyền kiến thức (knowledge distillation) là cho camera học thêm lời gợi ý xác suất từ EEG: thay vì chỉ “cao”, lời gợi ý có thể là “60% cao”. Ngưỡng quyết định tách xác suất thành hai nhóm; thay ngưỡng thường đổi cả khả năng phát hiện lẫn báo nhầm.
