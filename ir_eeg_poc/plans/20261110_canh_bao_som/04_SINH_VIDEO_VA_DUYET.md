# Kế hoạch 04 — Sinh video có đối chứng và duyệt trước khi học

<!-- project-status-20261115 -->
**Cập nhật hiện tại 15/11/2026.** Đã hoàn tất các lượt thử cải thiện tìm mặt, cắt mắt và bộ đọc từng khung. Phần cắt có tiến bộ đo được; bộ đọc còn cần kiểm người/camera khác. Đang ở nhiệm vụ 05, trước kiểm chuỗi mới của nhiệm vụ 06. Xem [Tổng quan và ảnh camera ngày 15/11](../../outputs/project_status_20261115_run01/XEM_TONG_QUAN.html). Các mục có ngày cũ bên dưới là bằng chứng lịch sử.

Đã thử thêm 321 cặp ảnh sinh từ 8 video với nhãn do trợ lý quan sát. Lợi ích khác nhau theo người. Giữ nguồn nhãn rõ, ưu tiên kiểm ảnh thật mới và chuỗi video.


**Phạm vi chốt ngày 13/11/2026.** Mắt là tín hiệu chính. Tư thế đầu chỉ phục vụ kiểm khả năng nhìn rõ mắt khi đổi góc. Bản hiện tại bỏ nhánh hành vi gật/rũ và đầu vào trực tiếp góc/tốc độ đầu cho cảnh báo. Thực hiện ma trận đối chứng và phép so ở [phạm vi mắt và góc nhìn](12_PHAM_VI_MAT_VA_GOC_NHIN.md).

Ngày soạn ban đầu 10/11/2026. Cập nhật 13/11/2026. Trạng thái **pfld_survey_completed_review_pending**. Giữ lô sẵn có, duyệt 9 đoạn chọn trong next_review_queue.csv. Ưu tiên sửa/kiểm vùng cắt trước khi sinh thêm. Ba nhóm bổ sung đã có bằng chứng và điều kiện dừng. Xem [báo cáo PFLD đã chạy](../../outputs/pfld_eye_20261113_run01/KET_QUA.md). Các số đo ngày 11–12/11 giữ nhãn lịch sử.

## Làm việc này để làm gì?

Bù các tình huống khó như quay đầu nhưng mắt mở, nói nhưng không ngáp, che mắt và thay đổi góc camera; tránh sinh nhiều clip chỉ khác hình thức.

**Phụ thuộc:** Có thể chuẩn bị ngay; chọn mục tiêu bù từ 01/03, dữ liệu vào học sau kiểm của 05.

**Đầu vào:** `PROMPT_SINH_VIDEO.md`, `PROMPT_TONG_HOP_CHO_AI.txt`, thư mục `prompts/`, 40 tình huống × 6 cấu hình = 240 yêu cầu đã soạn, chưa gửi.

## Các việc thực hiện

1. Đọc hướng dẫn prompt. Nếu gửi một AI lập danh sách dùng prompt tổng hợp; nếu gửi Flow/Veo sinh video, dán một prompt hoàn chỉnh cho một clip. Không dán cả 40 tình huống để tạo một video có nhiều cảnh cắt.
2. Bắt đầu 12 yêu cầu ở `LO_THU_12.md`: 6 tình huống có cặp đối chứng × 2 cấu hình. Đây là kiểm mức tuân thủ và chất lượng, không phải 12 mẫu đủ huấn luyện. Duyệt trước khi mở lô lớn.
3. Yêu cầu clip khoảng 8 giây hoặc thời lượng được công cụ hỗ trợ; ghi thời lượng thực, phiên bản mô hình, câu lệnh, cấu hình, ảnh tham chiếu và lần sinh lại. Không hứa công cụ giữ đúng góc, số giây hay danh tính chỉ bằng text.
4. Nếu cần giữ nhân vật qua clip, tạo tham chiếu hư cấu rồi dùng tính năng ảnh tham chiếu nếu dịch vụ hỗ trợ. Mọi clip dùng cùng nhân vật/tham chiếu và biến thể phải cùng nhóm dữ liệu. Không lấy người của tập kiểm tra cuối để làm nguồn sinh.
5. Duyệt clip thật: khuôn mặt không biến dạng; động tác đúng; mí/miệng nhìn được; không nhảy cảnh hoặc làm chậm giả. So cả ảnh gốc và vùng ảnh đưa vào mô hình. Máy đề xuất các mốc quan sát, người chỉ duyệt/sửa ở mức đoạn.
6. Lưu `requested_action` là yêu cầu ban đầu, `observed_action` là điều thật thấy, `label_origin=synthetic_reviewed` sau duyệt, KSS thật luôn để trống. Chưa duyệt thì `not_reviewed`, không tự gán O2, nhắm mắt hoặc ngáp từ prompt.
7. Bỏ các yêu cầu sinh thêm gật/rũ và cúi kèm nhắm H06–H08 trong lượt tiếp theo. Clip đã có có thể kiểm mắt ở khoảng nhìn rõ theo nhãn đã duyệt. Cảnh diễn biến tăng dần chỉ dùng thử kỹ thuật/biểu hiện; đáp án dự báo O2/KSS thật cần nguồn thật.
8. Kiểm mắt mở, nhắm và mất quan sát ở các góc liên quan bằng clip đã có trước. H01–H05 và C03 chỉ phục vụ độ bền nhận dạng mắt khi đổi góc. Miệng giữ cặp ngáp và nói/há bình thường. Giữ clip lỗi trong thống kê tỷ lệ sinh đạt.
9. So học bằng dữ liệu thật với thật + sinh trên cùng bộ người thật giữ lại. Kiểm riêng tình huống khó. Nếu không giảm lỗi hoặc tăng bỏ sót, chưa đưa nguồn sinh đó vào bản chính.

## Kết quả phải bàn giao

Video gốc, `generation_ledger.csv`, `clip_review.csv`, mốc quan sát được, nhóm nguồn để chia dữ liệu, báo tỷ lệ sinh đạt và chi phí thực; so sánh thật/thật+sinh.

**Khi nào hoàn tất/đi tiếp:** Clip đưa vào học có nguồn và nhãn quan sát đã kiểm; nhóm đối chứng đầy đủ; mọi ảnh/video sinh tách khỏi bộ kiểm tra cuối người thật. Chỉ mở rộng sau khi lô nhỏ cho nội dung hữu ích.

**Nếu chưa đạt:** Sai mí/mồm/mốc: sửa câu lệnh hoặc loại/giữ riêng đoạn hợp lệ. Không dùng làm nét để gọi là có chi tiết thật. Không sinh hàng loạt cùng lỗi. Ảnh “phong cách hồng ngoại” không chứng minh đúng camera hồng ngoại.

**Phần cần người dùng:** Chọn dịch vụ sinh đang có, dán prompt và tải file; duyệt clip bằng nhận xét. Bộ tài liệu chưa chạy dịch vụ hoặc tiêu tiền.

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
Thực hiện nhiệm vụ 04 theo 04_SINH_VIDEO_VA_DUYET.md, đọc 00_DOC_TRUOC.md và 11_HOP_DONG_NHAN_VA_DANH_GIA.md trước.
Kiểm đầu vào và điều kiện phụ thuộc thực tế; báo việc đã làm, đề xuất và phần thiếu riêng biệt.
Không sửa nhãn/kết quả lịch sử; tạo thư mục đầu ra mới có dấu thời gian và lưu nguồn.
Mục tiêu vẫn là một đoạn O2 đơn lẻ; không tự đổi thành phải O2 liên tiếp.
Không biến ô trống, lời nhận xét, prompt sinh hoặc KSS theo phiên thành nhãn thật từng khung.
Không bắt người dùng đặt mốc thủ công chính xác; máy tìm mốc và chỉ đưa ca khó cần duyệt.
Bàn giao đủ tệp, phép kiểm, mẫu số và giới hạn nêu trong kế hoạch. Nếu thiếu đầu vào, hoàn tất phần độc lập và chỉ rõ dữ liệu còn thiếu; không bịa kết quả hoặc tự đổi chia người để có điểm đẹp.
```


## Phép so hai luồng — cập nhật 12/11/2026

Dùng lô sẵn có trước. Nhãn nội dung dùng chung; xác nhận đầu vào theo clip/hash/luồng/cách cắt/khung. So thật với thật+sinh riêng trong mỗi luồng trên cùng người thật giữ lại. Mỗi yêu cầu mới ghi tình huống thiếu, chứng cứ/câu hỏi, đối chứng, nguồn, mục đích và quy tắc dừng.

Xem [báo cáo thực hiện](../../outputs/two_stream_20261112_run01/KET_QUA.md), [trạng thái từng giai đoạn](../../outputs/two_stream_20261112_run01/stage_status.csv) và [thông tin cần Phong](../../outputs/two_stream_20261112_run01/CAN_PHONG_CUNG_CAP.md).


## PFLD tham khảo đã chạy ngày 13/11/2026

Giữ lô sẵn có, duyệt 9 đoạn chọn trong next_review_queue.csv. Ưu tiên sửa/kiểm vùng cắt trước khi sinh thêm. Ba nhóm bổ sung đã có bằng chứng và điều kiện dừng. Xem [báo cáo PFLD đã chạy](../../outputs/pfld_eye_20261113_run01/KET_QUA.md), [trạng thái A–F](../../outputs/pfld_eye_20261113_run01/stage_status.json) và [phần cần Phong đối chiếu](../../outputs/pfld_eye_20261113_run01/CAN_PHONG_DOI_CHIEU.md).


## Bằng chứng chốt lượt mắt 15/11/2026

Đã học so thêm nhãn thật kế thừa sự kiện với ảnh sinh cũ; 6 lượt học nhỏ. Không sinh mới, không đổi nhãn máy thành nhãn người từng khung. Xem [kết quả chạy lại được](../../outputs/eye_closeout_20261115_run01/XEM_KET_QUA.html) và KET_LUAN.md cùng thư mục. Hoàn tất lượt kỹ thuật không đồng nghĩa hoàn tất nhiệm vụ hoặc toàn dự án.
