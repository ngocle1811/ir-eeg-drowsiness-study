# Kế hoạch 07 — Dự báo O2 đơn lẻ và đánh giá cảnh báo sớm

**Phạm vi chốt ngày 13/11/2026.** Mắt là tín hiệu chính. Tư thế đầu chỉ phục vụ kiểm khả năng nhìn rõ mắt khi đổi góc. Bản hiện tại bỏ nhánh hành vi gật/rũ và đầu vào trực tiếp góc/tốc độ đầu cho cảnh báo. Thực hiện ma trận đối chứng và phép so ở [phạm vi mắt và góc nhìn](12_PHAM_VI_MAT_VA_GOC_NHIN.md).

Ngày soạn: 10/11/2026. **Trạng thái: đã soạn kế hoạch, chưa triển khai nhiệm vụ này.** Các thí nghiệm cũ được tham chiếu riêng, không coi toàn nhiệm vụ đã hoàn thành.

## Làm việc này để làm gì?

Chuyển từ “đang thấy biểu hiện” sang “báo trước khi xuất hiện O2”, giữ đúng yêu cầu không bỏ qua một đoạn O2 đơn lẻ.

**Phụ thuộc:** 01 định nghĩa đích, 05/06 cung cấp camera; bắt đầu mốc đơn giản trước khi mô hình phức tạp.

**Đầu vào:** Video liên tục, nhãn O đúng thứ tự thời gian, dấu thiếu, chia theo người và camera chỉ dùng quá khứ.

Theo phạm vi ngày 13/11, đầu vào chính là diễn biến mắt; miệng chỉ bổ sung sau phép so. Ngữ cảnh tư thế phục vụ đánh giá mắt còn nhìn rõ. Bỏ góc/tốc độ đầu và bộ phát hiện gật/rũ khỏi đầu vào trực tiếp dự đoán buồn ngủ. Cảnh báo được đánh giá theo mốc O2 đã xác nhận, với mọi khoảng mất quan sát được ghi rõ. Thứ tự mắt–gật trong dữ liệu thật còn cần xác minh.

## Các việc thực hiện

1. Cấu hình thăm dò mặc định: tại thời điểm t lấy 60 giây vừa qua, cập nhật mỗi 5 giây, hỏi có O2 trong 30 giây tiếp theo không. H=10 và 60 giây là báo cáo phụ nếu dữ liệu đủ; không chọn lại H theo bộ cuối để lấy điểm đẹp. Cấu hình này cần được ghi vào `target_contract.json` trước học.
2. Nhãn tương lai dương nếu có ít nhất một đoạn O2 đã xác nhận trong khoảng tương lai; nhãn âm chỉ khi toàn khoảng được quan sát/chấm O0/O1. Nếu chưa thấy O2 nhưng có ô trống, nháp hoặc video kết thúc trước đủ H thì để chưa biết. Giữ O2 đã có bằng chứng ngay cả khi phần tương lai khác chưa chấm; đánh dấu độ đầy đủ riêng.
3. Để đo “chuyển sang O2”, t phải ở trạng thái hiện tại đã biết chưa O2. Nếu đang O2 thì đánh giá phát hiện hiện tại ở nhánh riêng. Đầu phiên đã O2 hoặc thiếu lịch sử phải được báo là lạnh khởi động/không đủ cơ hội dự báo, không âm thầm bỏ khỏi thống kê hệ thống.
4. Ví dụ: tại giây 100 chỉ dùng ảnh đến 100; nếu đoạn 115–120 là O2 thì đáp án tương lai dương. Cảnh báo ở giây 105 cho độ sớm danh nghĩa 10 giây so với đầu đoạn 115. Đó là mốc theo nhãn 5 giây, không phải biết giây sinh lý chính xác. Báo ở đúng mốc đầu O2 có độ sớm 0, không tính là báo trước.
5. Một đoạn O2 là mục tiêu hợp lệ. Gộp các đoạn O2 liền nhau thành một đợt để không đếm cùng diễn biến nhiều lần, nhưng đồng thời báo khả năng bắt từng đoạn O2 và kết quả riêng O2 đơn lẻ. Không đặt quy tắc phải có hai O2 mới phát cảnh báo.
6. Khi chọn ngưỡng trên phần phát triển, đưa ra bảng đánh đổi bắt O2 và báo nhầm/giờ. Mốc khảo sát ban đầu là tìm ngưỡng đạt bắt ít nhất 95% đợt O2 có thể dự báo nếu có; 95% là mục tiêu thử, không lời hứa và không chứng nhận an toàn. Nếu chỉ đạt bằng cách báo gần như liên tục thì báo thất bại tính hữu dụng, không gọi thành công.
7. Quy tắc đánh giá mặc định: một cảnh báo ghép tối đa một đợt O2 tiếp theo trong H, một đợt được ghi nhận bởi cảnh báo sớm hợp lệ đầu tiên. Báo động khi đang O2 được ghi riêng. Trên vùng tương lai đã có nhãn đầy đủ, cảnh báo không có O2 trong H là báo nhầm. Vùng chưa chấm không được tự tính là báo nhầm hoặc đúng.
8. Đếm lần cảnh báo mới tại chuyển trạng thái không báo→báo; nếu áp dụng thời gian nghỉ âm thanh, không che trạng thái rủi ro và phải đánh giá riêng các O2 có thể bị lỡ trong lúc nghỉ. Báo thêm tỷ lệ thời gian đang báo để hệ thống luôn bật không vượt qua bài kiểm tra nhờ chỉ tính một lần.
9. Báo: số O2 tổng cộng, O2 đơn lẻ, đợt liên tục, số có cơ hội dự báo, số bắt/bỏ sót, báo nhầm mỗi giờ có nhãn đủ, độ sớm theo phân bố, thời gian không quan sát, và độ phủ nhãn. Ghi cả mẫu số bị loại/censored (chưa đủ tương lai để biết đáp án).
10. Lưu nhánh hiện tại và nhánh tương lai tách nhau. KSS ước lượng có thể hiển thị nhưng không được chặn cảnh báo O2 chỉ vì KSS thấp. Không dùng cảnh sinh có diễn biến do prompt viết sẵn làm bộ đánh giá hiệu quả dự báo thật.

## Kết quả phải bàn giao

`forecast_targets.csv`, `forecast_predictions.csv`, `alarm_events.csv`, bảng đánh đổi ngưỡng, biểu đồ dòng thời gian, báo sớm/bỏ sót/báo nhầm/không quan sát.

**Khi nào hoàn tất/đi tiếp:** Có phép chạy liên tục không nhìn tương lai, nhãn thiếu xử lý đúng, O2 đơn lẻ giữ nguyên và báo đủ các mẫu số. Chỉ gọi “đã có bằng chứng cảnh báo sớm” khi có độ sớm dương trên người giữ lại kèm báo nhầm chấp nhận được; nếu chưa đạt ghi rõ chưa đạt.

**Nếu chưa đạt:** Nhãn quá thưa hoặc thiếu người O2: quay lại 01/03 đúng chỗ thiếu. Không đổi mục tiêu sang O2 kéo dài để làm đẹp tỷ lệ bỏ sót. Chưa dự báo được thì giữ kết quả nhận hiện tại, không gọi đó là cảnh báo sớm.

**Phần cần người dùng:** Xem ví dụ trên dòng thời gian và bảng báo nhầm/giờ; lựa chọn mức đánh đổi vận hành sau khi có kết quả thật.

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
Thực hiện nhiệm vụ 07 theo 07_DU_BAO_O2_VA_CANH_BAO.md, đọc 00_DOC_TRUOC.md và 11_HOP_DONG_NHAN_VA_DANH_GIA.md trước.
Kiểm đầu vào và điều kiện phụ thuộc thực tế; báo việc đã làm, đề xuất và phần thiếu riêng biệt.
Không sửa nhãn/kết quả lịch sử; tạo thư mục đầu ra mới có dấu thời gian và lưu nguồn.
Mục tiêu vẫn là một đoạn O2 đơn lẻ; không tự đổi thành phải O2 liên tiếp.
Không biến ô trống, lời nhận xét, prompt sinh hoặc KSS theo phiên thành nhãn thật từng khung.
Không bắt người dùng đặt mốc thủ công chính xác; máy tìm mốc và chỉ đưa ca khó cần duyệt.
Bàn giao đủ tệp, phép kiểm, mẫu số và giới hạn nêu trong kế hoạch. Nếu thiếu đầu vào, hoàn tất phần độc lập và chỉ rõ dữ liệu còn thiếu; không bịa kết quả hoặc tự đổi chia người để có điểm đẹp.
```
