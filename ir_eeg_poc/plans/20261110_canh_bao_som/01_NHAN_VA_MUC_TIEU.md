# Kế hoạch 01 — Kiểm kê nhãn và định nghĩa mục tiêu O2

Ngày soạn: 10/11/2026. **Trạng thái: đã soạn kế hoạch, chưa triển khai nhiệm vụ này.** Các thí nghiệm cũ được tham chiếu riêng, không coi toàn nhiệm vụ đã hoàn thành.

## Làm việc này để làm gì?

Biết dữ liệu thực sự trả lời được câu hỏi nào, tìm đoạn thiếu quanh O2 và tránh học sai từ nhãn trống.

**Phụ thuộc:** Không; làm trước các nhiệm vụ học mô hình.

**Đầu vào:** Bản chấm A người dùng đã bàn giao; bản duyệt biểu hiện 09/11; video/bảng thời gian; KSS theo phiên. Không đọc bản của người chấm khác chưa bàn giao.

## Các việc thực hiện

1. Chụp bản sao nhất quán của dữ liệu đã bàn giao; ghi thời điểm, mã người/phiên, nguồn video, loại nhãn và dấu băm SHA-256 (mã kiểm tra tệp có đổi hay không). Không dùng bản SQLite trống trong gói phát hành thay bản làm việc thật.
2. Lập bảng từng đoạn 5 giây: nhãn O, trạng thái hoàn tất/nháp/chưa chấm, người chấm, nguồn thời gian. Liên kết riêng các biểu hiện đã duyệt, nhận xét và KSS; không ép thành một cột nhãn.
3. Đếm O2 theo **người, phiên, đoạn và đợt liên tục**. Đợt liên tục chỉ để đếm báo động: một đoạn O2 vẫn là một đợt hợp lệ. Không đặt độ dài tối thiểu, không nối qua ô thiếu hoặc O0/O1.
4. Đánh dấu các đoạn quanh O2 còn trống hoặc nhãn mâu thuẫn để nhiệm vụ 02 tạo hàng đợi ngắn. Không yêu cầu chấm lại cả video. Xem cả một mẫu O0/O1 ngẫu nhiên để tìm bỏ sót O2 ngoài vùng đã chọn.
5. Chốt hai tập mục tiêu riêng: phân loại O hiện tại và dự báo xuất hiện O2. Dùng mặc định thăm dò của nhiệm vụ 07: lịch sử 60 giây, dự báo 30 giây, cập nhật 5 giây. Đây là thông số thiết kế, không phải thời gian cảnh báo đã đạt.
6. Chia nhóm theo người trước khi chọn mẫu. Kiểm có người mang O2 ở cả phần học và phần đánh giá. Nếu khi giữ một người để kiểm tra thì phần học không còn O2, báo thiếu dữ liệu và bổ sung người; không đổi sang chia ngẫu nhiên khung hình để vượt lỗi.
7. Phân biệt phát triển trên dữ liệu đã xem với bộ kiểm tra cuối tương lai. Không mở bộ cuối để chọn prompt, ngưỡng hoặc loại lỗi.

## Kết quả phải bàn giao

`label_inventory.csv`, `label_provenance.json`, `o2_runs.csv`, `missing_review_queue.csv`, `subject_split.json`, `target_contract.json`, bản sao dữ liệu có nguồn.

**Khi nào hoàn tất/đi tiếp:** Mọi đoạn được phân biệt rõ có nhãn/không có nhãn; tất cả O2 kể cả đơn lẻ được giữ; số người/sự kiện đủ cho phép so dự kiến hoặc có báo cáo cụ thể phần thiếu. Không buộc phải đủ dữ liệu để xác nhận sản phẩm mới được hoàn tất kiểm kê.

**Nếu chưa đạt:** Thiếu nhãn quanh một O2: đưa đúng vùng đó đi duyệt. Chỉ một hoặc hai người có O2: chỉ báo thử nghiệm thăm dò, ưu tiên thêm người trước khi tuyên bố tổng quát. Khác nguồn thời gian: dừng ghép nhãn cho đến khi sửa ánh xạ.

**Phần cần người dùng:** Chỉ trả lời một số đoạn chưa rõ do máy chọn; không chấm lại mọi cái chớp mắt.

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
Thực hiện nhiệm vụ 01 theo 01_NHAN_VA_MUC_TIEU.md, đọc 00_DOC_TRUOC.md và 11_HOP_DONG_NHAN_VA_DANH_GIA.md trước.
Kiểm đầu vào và điều kiện phụ thuộc thực tế; báo việc đã làm, đề xuất và phần thiếu riêng biệt.
Không sửa nhãn/kết quả lịch sử; tạo thư mục đầu ra mới có dấu thời gian và lưu nguồn.
Mục tiêu vẫn là một đoạn O2 đơn lẻ; không tự đổi thành phải O2 liên tiếp.
Không biến ô trống, lời nhận xét, prompt sinh hoặc KSS theo phiên thành nhãn thật từng khung.
Không bắt người dùng đặt mốc thủ công chính xác; máy tìm mốc và chỉ đưa ca khó cần duyệt.
Bàn giao đủ tệp, phép kiểm, mẫu số và giới hạn nêu trong kế hoạch. Nếu thiếu đầu vào, hoàn tất phần độc lập và chỉ rõ dữ liệu còn thiếu; không bịa kết quả hoặc tự đổi chia người để có điểm đẹp.
```
