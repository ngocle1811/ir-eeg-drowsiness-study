# Kế hoạch 08 — Ước lượng KSS và kiểm lợi ích bổ sung

Ngày soạn: 10/11/2026. **Trạng thái: đã soạn kế hoạch, chưa triển khai nhiệm vụ này.** Các thí nghiệm cũ được tham chiếu riêng, không coi toàn nhiệm vụ đã hoàn thành.

## Làm việc này để làm gì?

Giữ mục tiêu đầu ra KSS nhưng không nhầm KSS theo phiên với trạng thái tại từng giây hoặc nhãn O2.

**Phụ thuộc:** 01; thử sau khi có bản camera 06. Không phải điều kiện bắt buộc để bắt đầu 07.

**Đầu vào:** KSS tự báo có nguồn/thời điểm đo, nhãn O độc lập, chuỗi camera, chia người giống phép đối chiếu.

## Các việc thực hiện

1. Kiểm KSS nào là tự báo thật, cái nào là điểm do người xem/AI ước lượng; các nguồn sau không được gọi là KSS tự báo. Giữ điểm 0 hoặc giá trị thiếu của nguồn như thiếu, không đưa vào thang 1–9.
2. Với một KSS mỗi phiên như DROZY: thử dự đoán KSS ở mức phiên hoặc đoạn dài có ngữ nghĩa phù hợp phép đo; không sao chép điểm thành nhãn thật từng 5 giây. Thời điểm đo có trước phiên/sau phiên phải được ghi rõ khi diễn giải.
3. Bản khởi đầu có thể học mức thấp/cao theo cấu hình lịch sử để so công bằng; đó là phân loại nhóm KSS, chưa phải dự đoán đủ 1–9. Muốn đầu ra 1–9 cần kiểm phủ các mức và mốc luôn đoán trung vị phần học; mô hình theo thứ tự mức chỉ chạy khi dữ liệu đủ đa mức.
4. Thử camera chỉ học O so với camera học O và thêm mục tiêu KSS chung ở mức phiên. Giữ cùng dữ liệu và ngân sách; nhánh KSS tổng hợp theo phiên, phần học O/biểu hiện vẫn đúng mốc. Không biến KSS thành đặc trưng nhập lúc chạy camera.
5. Báo sai lệch tuyệt đối trung bình theo điểm KSS, nhầm thấp/cao, kết quả từng người và lợi ích/hại trên bắt O2. Với dữ liệu phân nhóm, báo đúng tên nhiệm vụ, không đổi xác suất lớp thành KSS chính xác.
6. Nếu có KSS lặp theo thời gian, tách phép thử dự đoán lần đo sau. Mốc tăng giữa hai lần tự báo là khoảng chưa biết; không tuyến tính nội suy rồi coi là đáp án thật ở từng giây. Không dùng lần đo tương lai làm đầu vào.
7. Đầu ra sản phẩm nghiên cứu gồm KSS ước lượng hoặc nhóm mức, nguy cơ O2, chất lượng quan sát. Không hiển thị độ chính xác giả như KSS 6.37 nếu chưa chứng minh độ phân giải ấy; không hạ rủi ro O2 bằng điểm KSS thấp.

## Kết quả phải bàn giao

`kss_measurements.csv`, mô hình/đích KSS có định nghĩa, báo sai lệch theo người, phép so có/không nhiệm vụ KSS và tác động lên cảnh báo.

**Khi nào hoàn tất/đi tiếp:** KSS được gọi đúng loại; không có nhãn KSS thật giả tạo từng 5 giây; biết thêm KSS giúp hay gây hại cho mục tiêu chính. Ước lượng KSS tốt không tự chứng minh báo trước O2 tốt.

**Nếu chưa đạt:** Thiếu mức/thiếu mốc: giữ kết quả nhóm mức hoặc chỉ tham chiếu theo phiên. Tiếp tục 07 nếu nhãn O đủ; không dừng cả dự án vì thiếu chuỗi KSS.

**Phần cần người dùng:** Chỉ cần hiểu rõ đầu ra đang là KSS ước lượng hay nhóm KSS; không phải gán lại KSS cho người khác từ video.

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
Thực hiện nhiệm vụ 08 theo 08_KSS_UOC_LUONG.md, đọc 00_DOC_TRUOC.md và 11_HOP_DONG_NHAN_VA_DANH_GIA.md trước.
Kiểm đầu vào và điều kiện phụ thuộc thực tế; báo việc đã làm, đề xuất và phần thiếu riêng biệt.
Không sửa nhãn/kết quả lịch sử; tạo thư mục đầu ra mới có dấu thời gian và lưu nguồn.
Mục tiêu vẫn là một đoạn O2 đơn lẻ; không tự đổi thành phải O2 liên tiếp.
Không biến ô trống, lời nhận xét, prompt sinh hoặc KSS theo phiên thành nhãn thật từng khung.
Không bắt người dùng đặt mốc thủ công chính xác; máy tìm mốc và chỉ đưa ca khó cần duyệt.
Bàn giao đủ tệp, phép kiểm, mẫu số và giới hạn nêu trong kế hoạch. Nếu thiếu đầu vào, hoàn tất phần độc lập và chỉ rõ dữ liệu còn thiếu; không bịa kết quả hoặc tự đổi chia người để có điểm đẹp.
```
