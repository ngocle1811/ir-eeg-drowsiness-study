# Kế hoạch 05 — Đo mắt, miệng và độ nhìn rõ khi đổi góc

<!-- project-status-20261115 -->
**Cập nhật hiện tại 15/11/2026.** Đã hoàn tất các lượt thử cải thiện tìm mặt, cắt mắt và bộ đọc từng khung. Phần cắt có tiến bộ đo được; bộ đọc còn cần kiểm người/camera khác. Đang ở nhiệm vụ 05, trước kiểm chuỗi mới của nhiệm vụ 06. Xem [Tổng quan và ảnh camera ngày 15/11](../../outputs/project_status_20261115_run01/XEM_TONG_QUAN.html). Các mục có ngày cũ bên dưới là bằng chứng lịch sử.

YuNet 0,85 + EyeCropNet cho 159/159 ảnh tọa độ, sai số bốn khóe 0,823 px; 86/87 ảnh trạng thái có đầu vào. Bộ đọc còn đánh đổi nhắm đúng/báo nhầm. Cần kiểm bộ thật mới và độ nhìn rõ theo thời gian.


**Phạm vi chốt ngày 13/11/2026.** Mắt là tín hiệu chính. Tư thế đầu chỉ phục vụ kiểm khả năng nhìn rõ mắt khi đổi góc. Bản hiện tại bỏ nhánh hành vi gật/rũ và đầu vào trực tiếp góc/tốc độ đầu cho cảnh báo. Thực hiện ma trận đối chứng và phép so ở [phạm vi mắt và góc nhìn](12_PHAM_VI_MAT_VA_GOC_NHIN.md).

Ngày soạn ban đầu 10/11/2026. Cập nhật 13/11/2026. Trạng thái **pfld_desktop_survey_completed_labels_pending**. PFLD đã nhận và chạy tham khảo, cùng YuNet trên 1.466 khung. Có 1.460 khung trích được mỗi nhánh. Chờ nhãn độ nhìn rõ, ngưỡng PFLD và đối chiếu ESP. Nhánh ảnh YuNet đúng 1/5 nhắm, nhầm 4/43 mở trên 48 cặp phát triển, thiếu 6 cặp mở. Đã kiểm độ nhạy vùng cắt. Xem [báo cáo PFLD đã chạy](../../outputs/pfld_eye_20261113_run01/KET_QUA.md). Các số đo ngày 11–12/11 giữ nhãn lịch sử.

## Làm việc này để làm gì?

Mô hình kết hợp chỉ hữu ích khi biết mỗi thông tin có đo đúng không. Cần xử lý quay đầu làm mắt khó nhìn trước khi coi đó là nhắm mắt.

**Phụ thuộc:** 01–03; có thể thêm nguồn 04 sau duyệt.

**Đầu vào:** Video gốc/thời gian, nhãn biểu hiện đã duyệt, bộ mắt cũ 93 cặp, 38 đoạn mới, 18 gợi ý gật đầu bị bác bỏ; nguồn thêm từ 03/04.

## Các việc thực hiện

1. Kiểm ánh xạ khung nguồn với thời gian thực, vùng cắt và mặt trái/phải. Không dùng tốc độ khung danh nghĩa để thay thời gian khi có ảnh mất. Giữ phiên bản cách cắt và kích thước ảnh.
2. Mắt: dự đoán mở/nhắm/không rõ và độ nhìn được từng mắt nếu nhãn có đủ. Nhãn chung cặp mắt không tự nhân thành hai nhãn riêng. Tính các lần nhắm và thời lượng bằng thời gian nguồn, không nối xuyên khoảng mất ảnh.
3. Miệng: giữ độ mở và diễn biến mở–giữ–khép; thử phân biệt giống ngáp với nói/cười/nhai/há đơn thuần. Kiểm thêm tay che miệng. Độ mở một ảnh không đủ xác nhận ngáp.
4. Tư thế đầu chỉ phục vụ kiểm vùng mắt còn nhìn rõ. Ưu tiên điểm mắt/vùng mặt sẵn có; kiểm lỗi vùng cắt khi quay trái/phải, nhìn xuống/ngẩng/nghiêng. Phép đo góc vật lý hiện chưa được xác minh. Bỏ nhánh nhận dạng gật/rũ và đầu vào trực tiếp góc/tốc độ đầu khỏi bản cảnh báo hiện tại.
5. 18 trường hợp bị bác bỏ chỉ xác nhận phủ định gật buồn ngủ; trạng thái mắt vẫn cần nhãn riêng. Khi mắt khuất, xuất chưa biết và ngắt tích lũy thời lượng xuyên khoảng mất quan sát. Ngữ cảnh tư thế chỉ được chọn sau phép so giảm lỗi mắt kèm độ phủ và chi phí chạy.
6. Mỗi phần xuất kèm chất lượng: thấy rõ, che, mờ, phản xạ, ngoài khung. Khi thiếu một phần, dùng phần còn lại nếu đã được kiểm khả năng đó; không thay giá trị thiếu bằng bằng chứng bình thường.
7. Đánh giá số nhắm bị bỏ sót, mở bị nhận nhầm, nhắm dài giả khi đổi góc, ngáp bị bỏ sót và nói bị nhận thành ngáp. Báo theo người/góc/độ nhìn rõ, kèm phần thời gian chưa biết và thời gian xử lý mỗi khung. Dùng ma trận đối chứng ở kế hoạch 12.
8. So cách hình học hiện có với mô hình ảnh, dữ liệu thật và thật+sinh bằng các lần khởi tạo tương ứng. Chỉ chọn cách giảm lỗi trên phần phát triển; giữ nguyên bộ cuối.

## Kết quả phải bàn giao

`feature_contract.json`, `features_with_quality.parquet` hoặc CSV, bộ phát hiện có phiên bản, gallery lỗi theo tình huống, bảng đối chiếu từng biểu hiện.

**Khi nào hoàn tất/đi tiếp:** Mỗi đầu ra có định nghĩa và dữ liệu kiểm; mất quan sát được tách khỏi trạng thái; không mặc định góc đầu là buồn ngủ. Bộ phận chưa đủ nhãn vẫn xuất chất lượng/đặc trưng nhưng không được gọi là hành vi đã xác nhận.

**Nếu chưa đạt:** Nếu đầu vào sai thì sửa trích ảnh/đo trước khi tăng độ phức tạp mô hình. Nếu ảnh quá nhỏ không phân biệt được, báo không đủ thông tin; không ép người chấm đoán.

**Phần cần người dùng:** Duyệt những lỗi tiêu biểu và ca chưa chắc; không nhập thủ công tất cả thời điểm.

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
Thực hiện nhiệm vụ 05 theo 05_MAT_MIENG_DAU_CHAT_LUONG.md, đọc 00_DOC_TRUOC.md và 11_HOP_DONG_NHAN_VA_DANH_GIA.md trước.
Kiểm đầu vào và điều kiện phụ thuộc thực tế; báo việc đã làm, đề xuất và phần thiếu riêng biệt.
Không sửa nhãn/kết quả lịch sử; tạo thư mục đầu ra mới có dấu thời gian và lưu nguồn.
Mục tiêu vẫn là một đoạn O2 đơn lẻ; không tự đổi thành phải O2 liên tiếp.
Không biến ô trống, lời nhận xét, prompt sinh hoặc KSS theo phiên thành nhãn thật từng khung.
Không bắt người dùng đặt mốc thủ công chính xác; máy tìm mốc và chỉ đưa ca khó cần duyệt.
Bàn giao đủ tệp, phép kiểm, mẫu số và giới hạn nêu trong kế hoạch. Nếu thiếu đầu vào, hoàn tất phần độc lập và chỉ rõ dữ liệu còn thiếu; không bịa kết quả hoặc tự đổi chia người để có điểm đẹp.
```


## Phép so hai luồng — cập nhật 12/11/2026

So luồng tọa độ đúng PFLD của Phong với luồng ảnh YuNet; cùng danh mục, nhãn và nhóm nguồn, giữ hàng mất quan sát. DROZY annotations-auto/*-s2.txt là điểm tự động do bộ dữ liệu cấp, không phải PFLD. E4A_68_linear_v1 và YuNet5_area_v1 là hai cách cắt khác nhau. Hai quyết định 12/11 chỉ áp dụng đúng hai clip và sáu khung mẫu đã xác nhận.

Xem [báo cáo thực hiện](../../outputs/two_stream_20261112_run01/KET_QUA.md), [trạng thái từng giai đoạn](../../outputs/two_stream_20261112_run01/stage_status.csv) và [thông tin cần Phong](../../outputs/two_stream_20261112_run01/CAN_PHONG_CUNG_CAP.md).


## PFLD tham khảo đã chạy ngày 13/11/2026

PFLD đã nhận và chạy tham khảo, cùng YuNet trên 1.466 khung. Có 1.460 khung trích được mỗi nhánh. Chờ nhãn độ nhìn rõ, ngưỡng PFLD và đối chiếu ESP. Nhánh ảnh YuNet đúng 1/5 nhắm, nhầm 4/43 mở trên 48 cặp phát triển, thiếu 6 cặp mở. Đã kiểm độ nhạy vùng cắt. Xem [báo cáo PFLD đã chạy](../../outputs/pfld_eye_20261113_run01/KET_QUA.md), [trạng thái A–F](../../outputs/pfld_eye_20261113_run01/stage_status.json) và [phần cần Phong đối chiếu](../../outputs/pfld_eye_20261113_run01/CAN_PHONG_DOI_CHIEU.md).


## Bằng chứng chốt lượt mắt 15/11/2026

Đã có lệnh ảnh/video, so hai bộ đọc và một phép học bổ sung; giữ bộ cắt và cơ bản làm mốc. Đường mí chưa giải quyết; còn thiếu nhãn nhìn rõ/người giữ riêng. Xem [kết quả chạy lại được](../../outputs/eye_closeout_20261115_run01/XEM_KET_QUA.html) và KET_LUAN.md cùng thư mục. Hoàn tất lượt kỹ thuật không đồng nghĩa hoàn tất nhiệm vụ hoặc toàn dự án.
