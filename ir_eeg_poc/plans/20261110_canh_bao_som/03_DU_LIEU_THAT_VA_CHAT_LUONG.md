# Kế hoạch 03 — Bổ sung người thật và kiểm chất lượng nguồn

Ngày soạn: 10/11/2026. **Trạng thái: đã soạn kế hoạch, chưa triển khai nhiệm vụ này.** Các thí nghiệm cũ được tham chiếu riêng, không coi toàn nhiệm vụ đã hoàn thành.

## Làm việc này để làm gì?

38 đoạn nhắm mới đều thuộc người số 4. Cần mẫu khác người và tình huống khó thật để biết mô hình có học được ngoài người này không.

**Phụ thuộc:** 01 chỉ ra thiếu người, lớp và tình huống; dùng 02 để duyệt.

**Đầu vào:** DROZY đã được bàn giao, bộ DMD đã trích, video camera mục tiêu nếu có, bảng lỗi và bảng thiếu từ 01/05.

## Các việc thực hiện

1. Lập ma trận người × biểu hiện × hướng đầu × ánh sáng × kính/che khuất, chỉ từ phần phát triển. Đếm người và sự kiện độc lập, không lấy số khung gần nhau thay số mẫu đa dạng.
2. Tìm trước các đoạn mở/nhắm/ngáp/cử động đầu của người khác trong nguồn được phép dùng; lấy cả đối chứng dễ nhầm. Tách khó nhìn/mờ/che khỏi nhãn trạng thái.
3. Với DMD, kế thừa hồ sơ kiểm trước: nhãn chung cặp mắt không phải nhãn riêng từng mắt. Chất lượng vùng cắt và ngữ nghĩa nhãn vẫn cần xác nhận thật; không đánh dấu đã đạt chỉ vì đường trích chạy được. Không chạy lại thí nghiệm chuyển học DMD cũ bằng cách bỏ cổng kiểm chất lượng của nó.
4. Giai đoạn khảo sát nhỏ: ưu tiên ít nhất 3 người bổ sung có các trường hợp liên quan nếu nguồn cho phép. Đây là mục tiêu bắt đầu thu, không là cỡ mẫu đủ để chứng minh cảnh báo đáng tin. Số cần thêm sau đó dựa vào số O2 và sai số ước lượng theo người.
5. Với camera thực dự kiến: thu các động tác thông thường khi ngồi an toàn/xe đứng yên để kiểm góc quay và vùng cắt. Các cảnh diễn chỉ cấp nhãn chuyển động nhìn thấy, không tạo KSS buồn ngủ thật. Không yêu cầu người dùng cố buồn ngủ khi lái xe trên đường.
6. Nếu cần học diễn biến KSS, tìm nguồn liên tục có lần tự báo KSS lặp lại và thời điểm hỏi/trả lời rõ. Ví dụ đo mỗi vài phút chỉ cho độ phân giải vài phút; không suy ra mốc KSS tăng chính xác từng giây. Ghi giao thức đo, không trộn KSS người xem với KSS tự báo.
7. Giữ toàn video/bảng thời gian, phần mất ảnh, khuôn mặt quá nhỏ và lỗi phát hiện trong mẫu số. Tạo bảng xem ảnh nguồn, vùng cắt và ảnh thực đưa vào mô hình cạnh nhau.

## Kết quả phải bàn giao

`real_data_inventory.csv`, `coverage_matrix.csv`, danh sách nguồn/quyền dùng, dữ liệu kiểm vùng cắt, `quality_review.json`, kho người độc lập dự trữ.

**Khi nào hoàn tất/đi tiếp:** Có nhãn rõ nguồn ở người ngoài số 4; cả ví dụ đúng và dễ nhầm; nhận biết được nguồn nào dùng cho mắt, O, KSS hay chỉ kiểm chất lượng. Chỉ nguồn đủ kiểm mới vào học.

**Nếu chưa đạt:** Không tìm được người O2 mới: vẫn phát triển phần đo biểu hiện, báo giới hạn dự báo O2. Chưa đủ nhãn KSS theo thời gian: chưa kiểm chứng dự báo KSS, không cản thử dự báo O2.

**Phần cần người dùng:** Duyệt các cụm ngắn ở người mới; nếu thu camera thì chỉ cần cảnh cử động bình thường ban đầu.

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
Thực hiện nhiệm vụ 03 theo 03_DU_LIEU_THAT_VA_CHAT_LUONG.md, đọc 00_DOC_TRUOC.md và 11_HOP_DONG_NHAN_VA_DANH_GIA.md trước.
Kiểm đầu vào và điều kiện phụ thuộc thực tế; báo việc đã làm, đề xuất và phần thiếu riêng biệt.
Không sửa nhãn/kết quả lịch sử; tạo thư mục đầu ra mới có dấu thời gian và lưu nguồn.
Mục tiêu vẫn là một đoạn O2 đơn lẻ; không tự đổi thành phải O2 liên tiếp.
Không biến ô trống, lời nhận xét, prompt sinh hoặc KSS theo phiên thành nhãn thật từng khung.
Không bắt người dùng đặt mốc thủ công chính xác; máy tìm mốc và chỉ đưa ca khó cần duyệt.
Bàn giao đủ tệp, phép kiểm, mẫu số và giới hạn nêu trong kế hoạch. Nếu thiếu đầu vào, hoàn tất phần độc lập và chỉ rõ dữ liệu còn thiếu; không bịa kết quả hoặc tự đổi chia người để có điểm đẹp.
```
