# Kế hoạch 02 — Hoàn thiện công cụ nhận xét và duyệt nhẹ

Ngày soạn: 10/11/2026. **Trạng thái: đã soạn kế hoạch, chưa triển khai nhiệm vụ này.** Các thí nghiệm cũ được tham chiếu riêng, không coi toàn nhiệm vụ đã hoàn thành.

## Làm việc này để làm gì?

Để người dùng mô tả điều nhìn thấy, máy tìm mốc và giữ đầy đủ lịch sử; không lặp lỗi đã lưu nhưng vẫn bị nhắc chưa lưu.

**Phụ thuộc:** 01 cung cấp nguồn nhãn và hàng đợi; có thể làm song song 03–04.

**Đầu vào:** Ứng dụng `tools/temporal_annotation/assisted_review.py`, giao diện `assisted_web`, bản nhận xét/duyệt hiện tại và các vùng cần xem từ 01.

## Các việc thực hiện

1. Giữ nguyên nhận xét gốc; thêm bản diễn giải theo mẫu: biểu hiện, xác nhận/phủ nhận/chưa chắc, phạm vi đoạn, mốc nếu người dùng có nói. Tách “không gật, có nhắm mắt” thành hai nhận định riêng. Không có thời gian thì để trống.
2. Bước đầu trợ lý xử lý nhận xét theo lô; nếu tự động hóa lâu dài thì thử mô hình đọc văn bản có đầu ra theo mẫu. Jev là tùy chọn, không là phụ thuộc bắt buộc. Đo hiểu đúng phủ định, câu nhiều biểu hiện và câu chưa chắc trên nhận xét thật trước khi tích hợp.
3. Máy rà ảnh chỉ trong phạm vi liên quan và vùng lân cận cần thiết, đề xuất mốc kèm bằng chứng. Nhận xét gợi ý không tự trở thành nhãn đã xác nhận. Không phục hồi gợi ý gật đầu mà người dùng đã bác bỏ.
4. Cho lưu nhận xét ngay cả khi chưa đặt mốc; có nút duyệt khoảng đề xuất, sửa nhận xét, chưa chắc và bỏ gợi ý. Phần đặt khung chính xác là tùy chọn nâng cao.
5. Tách ba trạng thái: nhận xét đã lưu; phạm vi đã xem; biểu hiện đã xác nhận. Sau lưu thành công cập nhật bản gốc so sánh; đổi video, tua phát và bấm lại cùng mục không tự tạo “thay đổi chưa lưu”. Thông báo khi yêu cầu lưu thực sự thất bại.
6. Tạo kiểm tra chức năng trên bản sao: lưu/tải lại/đổi mục, lỗi mạng, xung đột phiên bản, Unicode tiếng Việt, lưu chỉ nhận xét, xuất lịch sử, phục hồi. Giữ bản đang dùng cho đến khi bản sửa được kiểm tra.
7. Xuất hàng đợi ưu tiên và phần lấy mẫu ngẫu nhiên; không chỉ duyệt những chỗ thuật toán vốn đã đoán dương, vì như vậy không tìm được lỗi bỏ sót.

## Kết quả phải bàn giao

Bản công cụ có phiên bản, bộ kiểm tra lưu trạng thái, `normalized_notes.json` với nguồn câu gốc, hàng đợi duyệt và tệp xuất có lịch sử.

**Khi nào hoàn tất/đi tiếp:** Người dùng lưu được bằng nhận xét; không cần hai mốc để lưu gợi ý; các ca phủ định đúng hoặc được để chưa chắc; kết quả sau tải lại khớp bản đã lưu.

**Nếu chưa đạt:** Mô hình hiểu sai: giữ câu gốc và gợi ý chưa duyệt, sửa quy tắc/hướng dẫn hoặc xử lý lô thủ công. Không ghi đè nhãn do người dùng đã duyệt.

**Phần cần người dùng:** Xem đoạn và viết câu bình thường; chỉ xem lại ca xung đột, không cần thao tác từng ảnh.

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
Thực hiện nhiệm vụ 02 theo 02_CONG_CU_NHAN_XET_VA_DUYET.md, đọc 00_DOC_TRUOC.md và 11_HOP_DONG_NHAN_VA_DANH_GIA.md trước.
Kiểm đầu vào và điều kiện phụ thuộc thực tế; báo việc đã làm, đề xuất và phần thiếu riêng biệt.
Không sửa nhãn/kết quả lịch sử; tạo thư mục đầu ra mới có dấu thời gian và lưu nguồn.
Mục tiêu vẫn là một đoạn O2 đơn lẻ; không tự đổi thành phải O2 liên tiếp.
Không biến ô trống, lời nhận xét, prompt sinh hoặc KSS theo phiên thành nhãn thật từng khung.
Không bắt người dùng đặt mốc thủ công chính xác; máy tìm mốc và chỉ đưa ca khó cần duyệt.
Bàn giao đủ tệp, phép kiểm, mẫu số và giới hạn nêu trong kế hoạch. Nếu thiếu đầu vào, hoàn tất phần độc lập và chỉ rõ dữ liệu còn thiếu; không bịa kết quả hoặc tự đổi chia người để có điểm đẹp.
```
