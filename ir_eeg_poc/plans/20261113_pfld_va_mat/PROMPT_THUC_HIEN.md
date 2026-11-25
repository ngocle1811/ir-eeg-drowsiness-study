Làm việc tại D:\test_cam. Đọc AGENTS.md áp dụng và thực hiện toàn bộ kế hoạch:
D:\test_cam\ir_eeg_poc\plans\20261113_pfld_va_mat\KE_HOACH_GIAO_CODEX.md

Đây là yêu cầu triển khai, không chỉ lập kế hoạch lại. Hoàn tất các giai đoạn A–F, kiểm tra, cập nhật tiến độ và bàn giao trong phạm vi kế hoạch.

PFLD đã có tại D:\pfld.onnx. Repo Phong gửi là https://github.com/github-luffy/PFLD_68points_Pytorch. Dùng tệp này cùng cấu hình chuẩn bị ảnh tham khảo đã kiểm để bắt đầu trên video đang có. Không đợi thêm ảnh/mã của Phong hoặc phần cứng mới làm. Ghi rõ bản tham khảo trên máy tính chưa xác nhận tương đương hệ thống ESP của Phong.

Áp dụng phạm vi mới trong plans/20261110_canh_bao_som/12_PHAM_VI_MAT_VA_GOC_NHIN.md: ưu tiên mắt, đổi góc để kiểm độ nhìn rõ và báo nhầm, bỏ gật/rũ khỏi đầu vào trực tiếp cảnh báo. Dùng lại dữ liệu, mô hình, nhận xét và xác nhận vùng cắt đúng phạm vi. Không yêu cầu duyệt lại phần đã đủ bằng chứng.

Kiểm hiện trạng và mã trước sửa. Chốt danh mục nguồn/khung, nhóm người, cấu hình và cách chấm trước khi xem điểm mới. Chạy hai nhánh trên cùng khung và kết quả tìm mặt YuNet. Kiểm điểm trên ảnh thật trước khi diễn giải mắt. Thiếu nhãn thì vẫn hoàn tất trích xuất, trang đối chiếu và hàng chờ duyệt; không tự gán nhãn thật từ prompt hoặc dự đoán.

Kiểm và sửa ràng buộc phong_equivalence_evidence trong comparison.py nếu nó vẫn chặn cấu hình tham khảo. Tách tình trạng chạy kỹ thuật, hiểu thứ tự điểm, đủ nhãn và khớp ESP. Không điền bằng chứng giả hoặc nới lỏng các kiểm đồng bộ, tọa độ, lịch sử và phạm vi duyệt.

Ưu tiên mở rộng công cụ comparison hiện có. Thử trên bản sao nhất quán, sao lưu trước áp dụng, giữ dữ liệu và hàng đợi đang chạy, không ghi đè sửa đổi đồng thời. Tạo thư mục kết quả mới và giữ nguyên hợp đồng/kết quả lịch sử.

Lượt này không gửi yêu cầu sinh trả phí, không học lại PFLD, không triển khai firmware. Chỉ đề xuất tối đa ba nhóm dữ liệu bổ sung dựa trên lỗi đo được hoặc thiếu độ phủ đã kiểm. Chưa cần huấn luyện mới để hoàn thành lượt khảo sát.

Chạy các kiểm phù hợp với thay đổi và kiểm giao diện. Cập nhật bảng tiến độ để phản ánh đã nhận PFLD, đồng bộ phạm vi ưu tiên mắt; ghi rõ chờ Phong chỉ ở đối chiếu hệ thống và đo thiết bị. Hoàn tất các phần làm được ngay, không dừng cả lượt vì một phần thiếu.

Cuối cùng trả lời bằng tiếng Việt dễ hiểu: việc đã làm, đường dẫn mở kết quả, số đo và giới hạn, phần người dùng cần duyệt, phần còn chờ Phong, và nên làm gì tiếp bên công cụ tạo video. Không tự gửi tin nhắn cho Phong hoặc chat khác.
