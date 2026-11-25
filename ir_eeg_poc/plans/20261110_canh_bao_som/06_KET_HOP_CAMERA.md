# Kế hoạch 06 — Học diễn biến mắt và kiểm lợi ích bổ sung của miệng

<!-- project-status-20261115 -->
**Cập nhật hiện tại 15/11/2026.** Đã hoàn tất các lượt thử cải thiện tìm mặt, cắt mắt và bộ đọc từng khung. Phần cắt có tiến bộ đo được; bộ đọc còn cần kiểm người/camera khác. Đang ở nhiệm vụ 05, trước kiểm chuỗi mới của nhiệm vụ 06. Xem [Tổng quan và ảnh camera ngày 15/11](../../outputs/project_status_20261115_run01/XEM_TONG_QUAN.html). Các mục có ngày cũ bên dưới là bằng chứng lịch sử.

Đã có bộ cắt mới và các bộ đọc đã thử trên từng khung. Cần xuất lại chuỗi, kiểm thời lượng và ngắt khi mất quan sát. Hiệu quả cảnh báo với chuỗi mới chưa đo.


**Phạm vi chốt ngày 13/11/2026.** Mắt là tín hiệu chính. Tư thế đầu chỉ phục vụ kiểm khả năng nhìn rõ mắt khi đổi góc. Bản hiện tại bỏ nhánh hành vi gật/rũ và đầu vào trực tiếp góc/tốc độ đầu cho cảnh báo. Thực hiện ma trận đối chứng và phép so ở [phạm vi mắt và góc nhìn](12_PHAM_VI_MAT_VA_GOC_NHIN.md).

Ngày soạn ban đầu 10/11/2026. Cập nhật 13/11/2026. Trạng thái **eye_first_inputs_exported_temporal_training_pending**. Đã xuất chuỗi mắt, độ mở và dấu thiếu. Ưu tiên mắt, tư thế chỉ kiểm độ nhìn rõ. Học theo thời gian và thật so với thật+sinh chờ nhãn/nhóm người phù hợp. PFLD tham khảo đã chạy, chưa xác nhận tương đương ESP. Xem [báo cáo PFLD đã chạy](../../outputs/pfld_eye_20261113_run01/KET_QUA.md). Các số đo ngày 11–12/11 giữ nhãn lịch sử.

## Làm việc này để làm gì?

Đo xem thêm từng thành phần có ích thật không trước khi đưa tất cả vào hệ thống cảnh báo.

**Phụ thuộc:** 01 và 05; 03 bổ sung dữ liệu, 04 là thử nghiệm nguồn bổ trợ.

**Đầu vào:** Chuỗi thông tin mắt/miệng kèm chất lượng quan sát, nhãn O 5 giây, chia người đã khóa, cấu hình mô hình mắt cũ chỉ để đối chiếu đúng nhiệm vụ.

## Các việc thực hiện

1. Dựng mốc so đơn giản: luôn đoán lớp thường gặp, chỉ dùng thông tin mắt, và quy tắc mắt có ngưỡng được chọn trên phần phát triển. Không so điểm từ nhiệm vụ mắt mở/nhắm với điểm O hoặc KSS như thể cùng một bài toán.
2. So mắt với mắt+ngữ cảnh độ nhìn rõ khi đổi góc để quyết định phần bổ trợ mắt. So thêm miệng thành phép thử riêng. Bỏ nhánh học hành vi đầu và đặc trưng góc/tốc độ đầu trực tiếp dự đoán buồn ngủ. Các bản dùng cùng người/đoạn kiểm, ngân sách và các số khởi tạo ngẫu nhiên (seed) 11, 29, 47. Dùng cùng cách xử lý lớp hiếm.
3. Bước đầu dùng mô hình chuỗi nhỏ có thể chạy trong môi trường hiện có. Chỉ nhận hình ảnh/thông tin đến thời điểm dự đoán. Không dùng bộ lọc làm mượt nhìn cả tương lai, KSS thật, nhãn O thật hoặc nhận xét của người dùng làm đầu vào camera khi kiểm vận hành.
4. Ghép thông tin kèm dấu thiếu/chất lượng từng bộ phận. Thử tình huống chỉ còn một mắt thấy rõ, miệng bị che, đầu ngoài khung. Nếu không đủ bằng chứng, xuất “không đủ quan sát”; vẫn báo thời gian hệ thống mất khả năng đánh giá.
5. Đích của nhiệm vụ này là O hiện tại; nhiệm vụ 07 dùng phần biểu diễn hoặc đặc trưng đã chọn để học đích tương lai. Không lấy mô hình phân loại hiện tại và tự gọi thành dự báo sớm.
6. So nguồn thật và thật+sinh như một thí nghiệm riêng trên cùng bản mạng. Không đồng thời đổi nguồn, kiểu mạng và ngưỡng rồi gán toàn bộ lợi ích cho nhãn mới.
7. Báo tỷ lệ bắt O2, bỏ sót O2 đơn lẻ, nhầm O0/O1 thành O2, ma trận các lớp và sai số theo người. Ước lượng biến động bằng lấy mẫu lại theo người, không lấy các khung cùng người như mẫu độc lập.
8. Chọn bản đơn giản nhất có lợi ích trên phần phát triển. Ngữ cảnh tư thế cần giảm lỗi mắt khi đổi góc, đồng thời báo đánh đổi bỏ sót, độ phủ và chi phí chạy theo kế hoạch 12. Miệng được quyết định bằng phép so riêng. Lưu cả kết quả chưa cải thiện.

## Kết quả phải bàn giao

Các mô hình đối chứng, cấu hình khóa, dự đoán từng đoạn, báo đóng góp từng thành phần, ảnh/video lỗi, bản camera làm mốc.

**Khi nào hoàn tất/đi tiếp:** Chạy lại trọng số cho kết quả khớp, không trùng người hai phía; có so sánh từng thành phần và các ca thiếu quan sát. Hoàn tất được cả khi kết luận chưa có bản tốt hơn.

**Nếu chưa đạt:** Không cải thiện: điều tra đầu vào và nhãn theo tình huống. Không chọn riêng một seed tốt hoặc loại người khó để báo tăng điểm.

**Phần cần người dùng:** Đọc bảng “thêm gì thì tốt/xấu ở đâu”; duyệt một số sai khác cần giải thích.

## Những điều đã chốt, áp dụng cho nhiệm vụ này

- Một đoạn **5 giây O2 đơn lẻ vẫn là mục tiêu cần phát hiện/dự báo**. Không yêu cầu hai đoạn liên tiếp để công nhận O2. Ưu tiên giảm bỏ sót nhưng luôn báo cả báo nhầm.
- Giữ riêng nhãn biểu hiện, O0/O1/O2 của người quan sát, KSS tự báo và tín hiệu EEG. Ô trống là chưa biết; không tự đổi thành O0/mắt mở. Không dùng KSS thấp để bác bỏ O2.
- Người dùng viết nhận xét và duyệt đoạn; máy đề xuất thời gian. Không bắt người dùng dừng đúng từng khung. Mốc chưa chắc có thể lưu khoảng thời gian/bất định.
- Mọi biến thể cùng người thật, nhân vật sinh, video nguồn và ảnh tham chiếu phải cùng phía học/kiểm tra. Tất cả chuẩn hóa, ngưỡng và chọn mô hình chỉ dùng phần học/phát triển.
- Giữ nguyên nhãn và kết quả lịch sử; mỗi lần chạy tạo thư mục mới, lưu nguồn và phiên bản. Kế hoạch này không biến kết quả thăm dò cũ thành kiểm tra cuối độc lập.


## Prompt giao cho AI thực hiện riêng nhiệm vụ này

```text
Làm việc tại D:\test_cam. Đọc AGENTS.md và bộ kế hoạch trong
ir_eeg_poc/plans/20261110_canh_bao_som/.
Thực hiện nhiệm vụ 06 theo 06_KET_HOP_CAMERA.md, đọc 00_DOC_TRUOC.md và 11_HOP_DONG_NHAN_VA_DANH_GIA.md trước.
Kiểm đầu vào và điều kiện phụ thuộc thực tế; báo việc đã làm, đề xuất và phần thiếu riêng biệt.
Không sửa nhãn/kết quả lịch sử; tạo thư mục đầu ra mới có dấu thời gian và lưu nguồn.
Mục tiêu vẫn là một đoạn O2 đơn lẻ; không tự đổi thành phải O2 liên tiếp.
Không biến ô trống, lời nhận xét, prompt sinh hoặc KSS theo phiên thành nhãn thật từng khung.
Không bắt người dùng đặt mốc thủ công chính xác; máy tìm mốc và chỉ đưa ca khó cần duyệt.
Bàn giao đủ tệp, phép kiểm, mẫu số và giới hạn nêu trong kế hoạch. Nếu thiếu đầu vào, hoàn tất phần độc lập và chỉ rõ dữ liệu còn thiếu; không bịa kết quả hoặc tự đổi chia người để có điểm đẹp.
```


## Phép so hai luồng — cập nhật 12/11/2026

Dựng cùng mốc mắt, phần miệng và chất lượng quan sát để đo riêng đóng góp mắt; áp dụng phạm vi ngày 13/11 ở kế hoạch 12. Chọn ngưỡng trên phần phát triển, cùng cơ hội chọn cấu hình, dùng số khởi tạo 11, 29, 47 khi học. Dữ liệu DROZY đã dùng thiết kế là khảo sát phát triển. Thiếu PFLD chỉ để nhánh PFLD chờ; nhánh ảnh và nhãn chung vẫn đi tiếp.

Xem [báo cáo thực hiện](../../outputs/two_stream_20261112_run01/KET_QUA.md), [trạng thái từng giai đoạn](../../outputs/two_stream_20261112_run01/stage_status.csv) và [thông tin cần Phong](../../outputs/two_stream_20261112_run01/CAN_PHONG_CUNG_CAP.md).


## PFLD tham khảo đã chạy ngày 13/11/2026

Đã xuất chuỗi mắt, độ mở và dấu thiếu. Ưu tiên mắt, tư thế chỉ kiểm độ nhìn rõ. Học theo thời gian và thật so với thật+sinh chờ nhãn/nhóm người phù hợp. PFLD tham khảo đã chạy, chưa xác nhận tương đương ESP. Xem [báo cáo PFLD đã chạy](../../outputs/pfld_eye_20261113_run01/KET_QUA.md), [trạng thái A–F](../../outputs/pfld_eye_20261113_run01/stage_status.json) và [phần cần Phong đối chiếu](../../outputs/pfld_eye_20261113_run01/CAN_PHONG_DOI_CHIEU.md).


## Bằng chứng chốt lượt mắt 15/11/2026

Đã chạy12đoạn đầy đủ khung, xuất thời gian nguồn, điểm thô, ngắt khi thiếu và kiểm nối lại. Độ nhìn rõ và cảnh báo O2 chưa được xác nhận. Xem [kết quả chạy lại được](../../outputs/eye_closeout_20261115_run01/XEM_KET_QUA.html) và KET_LUAN.md cùng thư mục. Hoàn tất lượt kỹ thuật không đồng nghĩa hoàn tất nhiệm vụ hoặc toàn dự án.
