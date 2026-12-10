# Đoạn kết luận dựa trên thí nghiệm đã hoàn thành

Đề tài xây dựng quy trình dự báo phản ứng chậm trong khoảng 30–60 giây tiếp theo từ các đặc trưng camera quá khứ, đồng thời đánh giá việc học từ mô hình thầy. Trên tập phát triển DROZY gồm 13 người, 29 phiên và 217 thời điểm, mô hình camera 36 đặc trưng phát hiện 24/47 khoảng phản ứng chậm, báo nhầm 30/170 khoảng không chậm và phát hiện 5/18 khoảng mới chuyển chậm. Người đánh giá được giữ riêng khỏi quá trình huấn luyện và lựa chọn ngưỡng.

Các đối chứng chưa chứng minh lợi ích ổn định của bốn thầy EEG, EOG, PVT và KSS đối với cấu hình camera chính. Thầy EEG gốc có khả năng phân biệt thấp đối với nhãn dự báo đang xét. Thầy PVT có khả năng dự báo tốt hơn, và việc bổ sung trực tiếp PVT quá khứ cải thiện kết quả, nhưng truyền điểm hướng dẫn từ PVT chưa tạo lợi ích tương ứng cho camera. Kết quả hỗ trợ nhận định rằng chất lượng thầy và khả năng chuyển thông tin sang biểu diễn camera hiện tại đều cần được xem xét; chưa thể quy về một nguyên nhân duy nhất.

Phân tích dữ liệu cho thấy nhãn phản ứng trung bình nhạy với từng lần đo và kết quả phụ thuộc vào tiêu chí lựa chọn phiên. Cụ thể, 28/217 khoảng nhạy với phép bỏ từng phản ứng; lọc đồng bộ nghiêm hơn đồng thời loại nhiều mẫu chậm và làm kết quả suy giảm. Vì vậy không quy toàn bộ hạn chế cho chất lượng dữ liệu, không coi phản ứng chậm là ngủ sinh lý, và chưa khẳng định khả năng tổng quát trên người mới độc lập. Đóng góp hiện có là quy trình dự báo dùng dữ liệu quá khứ đã được kiểm tra và hệ thống đối chứng làm rõ giới hạn của học từ thầy trong bài toán này.

Xem [báo cáo căn cứ](BAO_CAO_CAN_CU.md) để lấy định nghĩa nhãn, điều kiện và bảng số đối chứng.
