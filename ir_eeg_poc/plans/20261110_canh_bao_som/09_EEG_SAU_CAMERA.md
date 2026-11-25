# Kế hoạch 09 — Đo EEG giúp thêm được gì sau bản camera

Ngày soạn: 10/11/2026. **Trạng thái: đã soạn kế hoạch, chưa triển khai nhiệm vụ này.** Các thí nghiệm cũ được tham chiếu riêng, không coi toàn nhiệm vụ đã hoàn thành.

## Làm việc này để làm gì?

Đo riêng lợi ích điện não đồ (EEG), tránh che lỗi camera hoặc phụ thuộc vào thiết bị không có khi sử dụng.

**Phụ thuộc:** Có bản camera và phép cảnh báo 06–07 đã lưu; đồng bộ/nguồn EEG đủ kiểm.

**Đầu vào:** EEG nguồn có đồng bộ với video, nhãn O/KSS đúng loại, bản camera làm mốc, chia theo người đã khóa.

## Các việc thực hiện

1. Chọn rõ mục tiêu: sản phẩm chỉ camera, hay sản phẩm có người đeo EEG. Nếu chưa có lựa chọn phần cứng, mặc định thử hướng camera khi vận hành; EEG chỉ hỗ trợ nghiên cứu/học.
2. Kiểm đồng bộ, đơn vị, kênh, nhiễu và dữ liệu mất. Chuẩn hóa/tạo đặc trưng chỉ bằng người phần học; không chuẩn hóa trên toàn bộ phiên tương lai của người kiểm.
3. Nếu dùng EEG để hỗ trợ học camera: mô hình EEG đóng vai trò “giáo viên”, đưa tín hiệu hướng dẫn cho camera trong phần học. Giáo viên phải học riêng trong từng nhóm, không chứa người kiểm tra. Khi đánh giá triển khai, bỏ EEG hoàn toàn.
4. Nếu thử camera+EEG khi vận hành: báo đây là nhánh thiết bị khác, có yêu cầu đeo cảm biến và kiểm rớt kênh. Không so nó như thể camera đơn thuần cũng có cùng thông tin.
5. Đối với dự báo sớm, đầu vào camera và EEG đều chỉ đến t. Không dùng EEG sau t để tạo dự báo tại t; nếu dùng thông tin tương lai chỉ làm nhãn nghiên cứu thì phải ghi rõ vai trò đáp án và tách khỏi đầu vào.
6. EEG không tự là KSS thật hoặc đáp án hoàn hảo. Nhãn sinh từ mô hình EEG phải được ghi là nhãn do mô hình, giữ bất định và kiểm riêng.
7. So camera, camera được EEG hỗ trợ khi học, và camera+EEG nếu có mục tiêu ấy; cùng người kiểm, định nghĩa O2 và phép báo nhầm/độ sớm. Báo cả chi phí xử lý và thông tin nào được dùng khi vận hành.

## Kết quả phải bàn giao

Báo đồng bộ/chất lượng EEG, các mô hình riêng, phép so thêm EEG và sơ đồ đầu vào lúc học/lúc chạy bằng văn bản rõ ràng.

**Khi nào hoàn tất/đi tiếp:** Xác định được lợi ích EEG trên cùng nhiệm vụ, không trùng người hoặc dùng tương lai, bản camera cuối thực sự không cần EEG nếu đó là mục tiêu.

**Nếu chưa đạt:** EEG nhiễu/không đồng bộ: sửa hoặc loại có ghi mẫu số. Không cải thiện: giữ bản camera; không thêm EEG chỉ vì sẵn nguồn.

**Phần cần người dùng:** Quyết định sau về việc tài xế có đeo EEG hay không; không phải làm ngay trong đợt camera.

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
Thực hiện nhiệm vụ 09 theo 09_EEG_SAU_CAMERA.md, đọc 00_DOC_TRUOC.md và 11_HOP_DONG_NHAN_VA_DANH_GIA.md trước.
Kiểm đầu vào và điều kiện phụ thuộc thực tế; báo việc đã làm, đề xuất và phần thiếu riêng biệt.
Không sửa nhãn/kết quả lịch sử; tạo thư mục đầu ra mới có dấu thời gian và lưu nguồn.
Mục tiêu vẫn là một đoạn O2 đơn lẻ; không tự đổi thành phải O2 liên tiếp.
Không biến ô trống, lời nhận xét, prompt sinh hoặc KSS theo phiên thành nhãn thật từng khung.
Không bắt người dùng đặt mốc thủ công chính xác; máy tìm mốc và chỉ đưa ca khó cần duyệt.
Bàn giao đủ tệp, phép kiểm, mẫu số và giới hạn nêu trong kế hoạch. Nếu thiếu đầu vào, hoàn tất phần độc lập và chỉ rõ dữ liệu còn thiếu; không bịa kết quả hoặc tự đổi chia người để có điểm đẹp.
```
