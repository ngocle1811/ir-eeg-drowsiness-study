# Kế hoạch 10 — Kiểm trên camera thật và chuẩn bị vận hành

<!-- project-status-20261115 -->
**Cập nhật hiện tại 15/11/2026.** Đã hoàn tất các lượt thử cải thiện tìm mặt, cắt mắt và bộ đọc từng khung. Phần cắt có tiến bộ đo được; bộ đọc còn cần kiểm người/camera khác. Đang ở nhiệm vụ 05, trước kiểm chuỗi mới của nhiệm vụ 06. Xem [Tổng quan và ảnh camera ngày 15/11](../../outputs/project_status_20261115_run01/XEM_TONG_QUAN.html). Các mục có ngày cũ bên dưới là bằng chứng lịch sử.

Đã chạy 4/4 ảnh quay màn hình qua chuỗi mới, lưu vùng cắt và điểm bộ đọc. Chưa có nhãn camera để chấm. Cần clip gốc, đối chiếu bản ESP và đo thiết bị.


Ngày soạn ban đầu 10/11/2026. Cập nhật 13/11/2026. Trạng thái **desktop_reference_measured_esp_equivalence_pending**. Đã đo thời gian từng bước trên máy tính, có trung vị và p95. Đối chiếu Phong chờ mã/ảnh/điểm cùng khung và bản ESP. Đo bo/camera và kiểm cuối người độc lập là phần tiếp theo. Xem [báo cáo PFLD đã chạy](../../outputs/pfld_eye_20261113_run01/KET_QUA.md). Các số đo ngày 11–12/11 giữ nhãn lịch sử.

## Làm việc này để làm gì?

Kết quả trên video cũ hoặc video sinh không cho biết độ trễ, báo nhầm và độ nhìn rõ trên camera thực tế.

**Phụ thuộc:** 01/05/06/07; 08 tùy đầu ra. Kiểm bản camera trước, rồi so thêm 09 nếu có.

**Đầu vào:** Bản camera/ngưỡng đã khóa, dữ liệu người và camera độc lập, cấu hình thiết bị mục tiêu, nguồn video chưa dùng phát triển.

## Các việc thực hiện

1. Khóa trọng số, tiền xử lý, ngưỡng, cửa sổ và quy tắc cảnh báo trước khi mở bộ cuối. Nếu sửa sau khi xem lỗi, bộ đó trở thành dữ liệu phát triển; cần lượt kiểm độc lập khác.
2. Kiểm cả phiên liên tục, gồm thời gian bình thường và tình huống khó; không chỉ cắt các đoạn O2. Giữ báo cáo riêng theo người, góc camera, kính, thiếu sáng và nguồn thật/sinh; điểm tổng chỉ trên nguồn thật phù hợp mục tiêu.
3. Đo từ khung camera tới quyết định/âm thanh cảnh báo, bao gồm giải mã, phát hiện mặt, cắt ảnh, mô hình, bộ đệm, nhịp cập nhật. Không dùng tốc độ mạng trên ảnh đã cắt sẵn làm độ trễ toàn hệ thống.
4. Kiểm khi khởi động chưa đủ 60 giây lịch sử, mất camera, thiếu mặt, quay ngang, rơi khung, tải cao. Hiển thị mất khả năng quan sát riêng; không gọi đó là trạng thái tỉnh táo. Báo số O2 đi qua thời gian hệ thống không đủ dữ liệu.
5. Đo chỉ số nhiệm vụ 07 và KSS ở đúng độ phân giải nếu dùng. Tỷ lệ báo nhầm/giờ phải có đủ thời lượng bình thường; nếu chỉ vài phút hoặc ít O2 thì báo khoảng bất định rộng và thu thêm, không chứng nhận theo điểm đẹp.
6. Ban đầu chạy ghi nhận im lặng trên video hoặc môi trường kiểm soát để đo hành vi hệ thống. Thu động tác bình thường trong xe đứng yên; nghiên cứu buồn ngủ thực dùng dữ liệu có sẵn hoặc môi trường nghiên cứu phù hợp, không yêu cầu tự lái khi buồn ngủ.
7. Nếu đích là ESP32-P4/thiết bị hạn chế, đo bộ nhớ, tốc độ và phiên bản mô hình sau chuyển đổi trên thiết bị thật. So sai khác dự đoán trước/sau nén; không giả định từ laptop suy ra chạy được trên bo.
8. Chỉ tiến tới dùng thử khi người phụ trách chốt yêu cầu vận hành về bỏ sót/báo nhầm/độ sớm, có dữ liệu chứng minh phù hợp và quy trình xử lý mất quan sát. Tài liệu này chưa đặt một ngưỡng an toàn hay tuyên bố thiết bị đạt chuẩn.

## Kết quả phải bàn giao

Báo kiểm độc lập, nhật ký đầy đủ, số đo độ trễ/bộ nhớ, bảng lỗi ngoài thực tế, mô hình và cấu hình đóng gói có phiên bản.

**Khi nào hoàn tất/đi tiếp:** Các chỉ số được đo đúng trên thiết bị/người độc lập với mẫu số đủ rõ; biết phần đã đạt và chưa đạt. Nếu chưa đủ dữ liệu chỉ bàn giao bản nghiên cứu, chưa tuyên bố cảnh báo an toàn ngoài đường.

**Nếu chưa đạt:** Không đạt tốc độ hoặc tăng báo nhầm trên camera mới: sửa ở phần phát triển, khóa bản mới rồi kiểm lại độc lập. Không giấu thời gian không quan sát hoặc O2 đơn lẻ bị lỡ.

**Phần cần người dùng:** Xem báo cáo trường hợp cụ thể và quyết định mức đánh đổi trước khi dùng thử; chưa cần mua thêm thiết bị ở bước soạn kế hoạch.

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
Thực hiện nhiệm vụ 10 theo 10_KIEM_THUC_TE_VA_TRIEN_KHAI.md, đọc 00_DOC_TRUOC.md và 11_HOP_DONG_NHAN_VA_DANH_GIA.md trước.
Kiểm đầu vào và điều kiện phụ thuộc thực tế; báo việc đã làm, đề xuất và phần thiếu riêng biệt.
Không sửa nhãn/kết quả lịch sử; tạo thư mục đầu ra mới có dấu thời gian và lưu nguồn.
Mục tiêu vẫn là một đoạn O2 đơn lẻ; không tự đổi thành phải O2 liên tiếp.
Không biến ô trống, lời nhận xét, prompt sinh hoặc KSS theo phiên thành nhãn thật từng khung.
Không bắt người dùng đặt mốc thủ công chính xác; máy tìm mốc và chỉ đưa ca khó cần duyệt.
Bàn giao đủ tệp, phép kiểm, mẫu số và giới hạn nêu trong kế hoạch. Nếu thiếu đầu vào, hoàn tất phần độc lập và chỉ rõ dữ liệu còn thiếu; không bịa kết quả hoặc tự đổi chia người để có điểm đẹp.
```


## Phép so hai luồng — cập nhật 12/11/2026

Khóa phiên bản trước đánh giá cuối trên người/camera thật độc lập. Đo riêng chất lượng ở nhịp chung và vận hành với lịch thật. Cần Phong bàn giao detector/PFLD, thứ tự/hệ điểm, khung gốc cùng đầu ra và log bo. Báo trung vị, p95, tuổi kết quả, khung mất và bộ nhớ; không cộng các thời gian cũ khác điều kiện.

Xem [báo cáo thực hiện](../../outputs/two_stream_20261112_run01/KET_QUA.md), [trạng thái từng giai đoạn](../../outputs/two_stream_20261112_run01/stage_status.csv) và [thông tin cần Phong](../../outputs/two_stream_20261112_run01/CAN_PHONG_CUNG_CAP.md).


## PFLD tham khảo đã chạy ngày 13/11/2026

Đã đo thời gian từng bước trên máy tính, có trung vị và p95. Đối chiếu Phong chờ mã/ảnh/điểm cùng khung và bản ESP. Đo bo/camera và kiểm cuối người độc lập là phần tiếp theo. Xem [báo cáo PFLD đã chạy](../../outputs/pfld_eye_20261113_run01/KET_QUA.md), [trạng thái A–F](../../outputs/pfld_eye_20261113_run01/stage_status.json) và [phần cần Phong đối chiếu](../../outputs/pfld_eye_20261113_run01/CAN_PHONG_DOI_CHIEU.md).


## Bằng chứng chốt lượt mắt 15/11/2026

Đã đo từng công đoạn/bộ nhớ trên máy tính và nạp lại trọng số; tận dụng4ảnh camera cũ. Cần video camera gốc, nhãn và đối chiếu thiết bị. Xem [kết quả chạy lại được](../../outputs/eye_closeout_20261115_run01/XEM_KET_QUA.html) và KET_LUAN.md cùng thư mục. Hoàn tất lượt kỹ thuật không đồng nghĩa hoàn tất nhiệm vụ hoặc toàn dự án.
