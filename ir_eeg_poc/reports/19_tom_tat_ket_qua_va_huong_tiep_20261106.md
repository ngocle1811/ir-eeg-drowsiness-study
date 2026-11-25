# Kết quả từ 05–06/11/2026 và hướng tiếp theo

**Đã chạy các phép thử thật và đã có đường trích ảnh/học thử DMD. Tuy nhiên, chưa có bằng chứng chọn được mô hình cảnh báo buồn ngủ tốt hơn để đưa vào sử dụng.** Không coi việc chương trình chạy được là mô hình đã nhận đúng.

## 1. Những việc đã làm và kết quả dễ hiểu

| Việc | Đã thực hiện | Kết quả có ý nghĩa gì? |
|---|---|---|
| Thêm thông tin miệng | So mô hình chỉ dùng mắt với mô hình dùng mắt + độ mở miệng trên cùng 558 đoạn lịch sử, bằng hai kiểu mô hình | **Chưa thấy lợi ích rõ.** Một kiểu kém hơn; kiểu còn lại giảm báo nhầm nhưng bỏ sót mức buồn ngủ cao nhiều hơn. Chất lượng đo miệng chưa được người xác nhận, nên chưa thể kết luận miệng không có ích. |
| Đổi cách chọn phiên bản mô hình mắt sau khi học | Chạy và so hai quy tắc chọn trên cùng dữ liệu/diễn biến học | **Chưa có cơ sở đổi quy tắc hiện tại.** Cách mới tìm được nhiều đoạn mang nhãn buồn ngủ cao hơn nhưng cũng báo nhầm nhiều hơn. |
| Chuẩn bị và học thử DMD — bộ video nguồn dùng để học nhận trạng thái mắt | Hôm qua có bộ trích trên 30 ảnh/2 người. Hôm nay kiểm thêm 4 người, lấy 464 ảnh nguồn; 442 ảnh tạo được đủ hai vùng mắt. Đã học nhận mở/nhắm bằng dữ liệu DMD thật | **Có thêm dữ liệu trích, mã và mô hình học thử thật.** Chưa chứng minh học DMD giúp phân loại buồn ngủ tốt hơn. |
| Công cụ chấm | Kiểm chức năng lưu/xuất/khôi phục trên dữ liệu giả riêng; có bản sửa lỗi xuất khi đường dẫn dài | **Đã kiểm phần xử lý dữ liệu.** Bản sửa chưa áp dụng vào gói A/B đang dùng; giao diện thật chưa nghiệm thu đầy đủ. |
| Video AI, camera mục tiêu và bo ESP32-P4 | Chuẩn bị thiết kế, biểu mẫu và phần điều kiện sử dụng/ngân sách | **Mới ở bước chuẩn bị.** Chưa sinh video AI, chưa thu người/camera mới, chưa có số đo tốc độ trên bo. |
| Nhãn A/B mới | Giữ lượt hai người chấm độc lập; không tiếp nhận nhãn đang làm trong các đợt nghiên cứu này | **Chưa có phân tích nhãn A/B mới trong các kết quả trên.** Không suy từ đó rằng người chấm chưa làm hoặc chưa có bản lưu. |

Hai phép thử đầu đều dùng dữ liệu lịch sử đã được dùng phát triển nhiều lần. Kết quả là bằng chứng thăm dò, chưa xác nhận hiệu quả trên người/camera mới. “Nhãn buồn ngủ cao/thấp” ở đây dựa vào mức người tham gia tự báo theo phiên; không phải đáp án buồn ngủ tại từng giây.

## 2. Riêng DMD: đã làm được gì, còn vướng ở đâu?

Đường xử lý đã chạy được:

**Video DMD → lấy ảnh nguồn → tìm/cắt hai vùng mắt → học nhận trạng thái mở/nhắm → lưu mô hình → kiểm chuyển phần nhận ảnh sang mô hình đích.**

- 464 ảnh được chọn trước khi chạy bộ tìm mặt; 442 ảnh có đủ hai vùng mắt, 22 ảnh không có mặt duy nhất vẫn được giữ trong thống kê thất bại.
- Từ đó chọn **192 cặp mắt của 3 người để học** và **64 cặp của người thứ tư để chọn mô hình**. Một cặp có hai ảnh mắt nhưng chỉ dùng một nhãn trạng thái chung của nguồn, không coi là hai nhãn riêng đã xác nhận.
- Nhóm chọn mô hình tách người khỏi nhóm học. Đây vẫn là nhóm phát triển dùng chọn mô hình, không phải kiểm tra cuối trên người mới.
- Đã kiểm chương trình thực sự cập nhật mô hình, lưu/nạp đúng và chuyển đúng phần nhận ảnh mắt. Các phép tính dự đoán được kiểm lại bằng mã riêng.

**Kết quả nhận trạng thái mắt hiện còn yếu:** trong 32 cặp mang nhãn nguồn “nhắm” của nhóm chọn mô hình, ở ngưỡng dự đoán 0,5 đã định, mô hình chỉ nhận đúng **4 cặp**, bỏ sót **28 cặp**. Trong 32 cặp mang nhãn “mở”, nhận đúng 29 và gọi nhầm 3 thành nhắm. Đây là kết quả trên một người dùng chọn mô hình, chưa có xác nhận chất lượng dữ liệu bởi người; không đủ để kết luận mô hình tổng quát tốt hoặc DMD vô ích.

Hai câu hỏi phải giữ riêng:

1. **DMD có giúp học nhận mắt mở/nhắm không?** Đã học thử và có kết quả ban đầu như trên; chất lượng ảnh/nhãn còn cần người kiểm.
2. **Học DMD trước có giúp nhận buồn ngủ tốt hơn không?** **Chưa thử phép so này.** Cần chạy hai mô hình cùng điều kiện: một học từ đầu, một học DMD trước rồi học nhiệm vụ buồn ngủ. Mã và cách so đã chuẩn bị.

Việc trích được 442/464 cặp chỉ nói chương trình tạo được ảnh. Nó không có nghĩa 95% ảnh cắt đúng, cũng không có nghĩa mô hình chính xác 95%.

## 3. Thứ tự nên làm tiếp

**Việc 1 — Giữ lượt A/B độc lập đang làm.** Tiếp tục chấm bằng gói hiện tại; lưu/xuất sao lưu. Khi muốn bàn giao để phân tích, xác nhận rõ bản tiến độ hay bản hoàn tất. Việc nhận bản xuất là nhiệm vụ riêng, chưa được thực hiện trong các đợt trên. Không đưa gợi ý diễn biến hoặc gói duyệt miệng vào lượt đang chấm.

**Việc 2 — Ưu tiên kiểm chất lượng DMD bằng một người duyệt riêng.** Người duyệt cần kiểm: hộp có chứa đúng mắt không; ảnh nghiêng/che/mờ có đủ thông tin không; nhãn mở/nhắm chung có phù hợp với cặp mắt và diễn biến quanh khung không. AI đã xem một phần ảnh để nhận xét kỹ thuật, chưa thay được xác nhận này. Không chuyển hai người đang chấm A/B sang duyệt DMD giữa lượt.

**Việc 3 — Quyết định theo kết quả kiểm DMD.** Nếu phát hiện lỗi ảnh/nhãn làm thay tập học, sửa và khóa tập mới rồi học nguồn lại. Nếu đủ điều kiện chất lượng, chạy cặp “học từ đầu” với “học DMD trước” theo thiết kế đã có để đo lợi ích thật. Điểm nguồn còn yếu phải được báo đầy đủ, không chọn lại ngưỡng/cấu hình chỉ để làm đẹp kết quả.

**Việc 4 — Chưa ưu tiên mở thêm nhánh học.** Hiện chưa có cơ sở chọn thêm miệng hoặc đổi quy tắc chọn mô hình. Chất lượng phép đo miệng được xử lý ở công việc riêng, bảo vệ lượt A/B. Video AI và đo trên bo tiếp tục phụ thuộc điều kiện/quyền/ngân sách hoặc thiết bị tương ứng; chưa dùng chúng để tuyên bố mô hình đã tốt hơn.

**Đầu vào mới quan trọng nhất để đi tiếp DMD là người kiểm chất lượng dữ liệu DMD, không phải nhãn A/B.** Sau đó mới có thể làm phép so học trước một cách có căn cứ. Để biết hệ thống dùng được ngoài thực tế hay chưa, về sau vẫn cần đánh giá trên người và camera mới.

Nguồn đối chiếu: [kết quả 05/11](../outputs/research_execution_20261105/BAO_CAO_THUC_HIEN.md), [kết quả DMD 06/11](../outputs/dmd_continuation_20261106_run01/BAO_CAO_THUC_HIEN.md), [điều kiện DMD đi tiếp](../outputs/dmd_continuation_20261106_run01/READINESS.md). Bản tóm tắt này không sửa kết quả hoặc hồ sơ đã khóa của hai đợt.
