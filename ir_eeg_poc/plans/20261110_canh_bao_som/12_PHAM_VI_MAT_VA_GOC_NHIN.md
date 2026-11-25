# Phạm vi hiện tại — Mắt và khả năng nhìn rõ khi đổi góc

<!-- project-status-20261115 -->
**Cập nhật hiện tại 15/11/2026.** Đã hoàn tất các lượt thử cải thiện tìm mặt, cắt mắt và bộ đọc từng khung. Phần cắt có tiến bộ đo được; bộ đọc còn cần kiểm người/camera khác. Đang ở nhiệm vụ 05, trước kiểm chuỗi mới của nhiệm vụ 06. Xem [Tổng quan và ảnh camera ngày 15/11](../../outputs/project_status_20261115_run01/XEM_TONG_QUAN.html). Các mục có ngày cũ bên dưới là bằng chứng lịch sử.


Cập nhật theo quyết định của người dùng ngày 13/11/2026. Áp dụng cho bước sinh dữ liệu tiếp theo và thiết kế nhiệm vụ 04–07. Các kết quả đo, nhận xét và hợp đồng thí nghiệm đã lưu tiếp tục là bằng chứng của phiên bản trước.

## Việc thực hiện trước mắt

1. Lấy diễn biến mắt làm đầu vào chính. Bỏ nhánh nhận dạng gật/rũ và góc/tốc độ đầu khỏi đầu vào trực tiếp dự đoán buồn ngủ hoặc kích hoạt cảnh báo của bản hiện tại.
2. Chỉ giữ ngữ cảnh tư thế để kiểm vùng mắt có còn dùng được. Ưu tiên vùng mặt, điểm mắt và độ nhìn rõ đã có. Chỉ bổ sung phép đo tư thế khi phép so bên dưới chứng minh giảm lỗi với chi phí chạy phù hợp.
3. Dùng video thật và clip đã có để kiểm lỗi trước. Dừng mua thêm các cảnh gật/rũ và cảnh nhắm mắt gắn với cúi đầu trong thư viện cũ. Các cảnh đổi góc được giữ cho mục đích kiểm mắt.
4. Với video đã sinh, chọn khoảng mắt thực sự nhìn được nếu có xác nhận nội dung và vùng cắt phù hợp. Nhận xét “diễn” chỉ cần dẫn tới sửa khi sai mí mắt, mất quan sát, sai thời lượng hoặc sai diễn biến ảnh hưởng bài toán đang kiểm.

## Trạng thái cần xuất

- Mỗi mắt có trạng thái mở, nhắm hoặc chưa biết và độ nhìn rõ. Nhãn chung cặp mắt chỉ áp dụng ở mức cặp khi nguồn chỉ có nhãn chung.
- Ví dụ người quay đầu 1 giây làm mắt bên xa bị khuất. Khoảng đó được ghi mất quan sát ở mắt bị khuất. Mắt còn rõ tiếp tục được đánh giá theo bằng chứng của chính mắt đó và khả năng đã kiểm của mô hình.
- Theo dõi mất mặt, vùng cắt lệch, mờ và phản xạ riêng. Khi đủ quan sát trở lại, bắt đầu đoạn đo mới. Một lần nhắm có khoảng khuất ở giữa có thời lượng chưa xác định xuyên khoảng đó.
- Chỉ số phần trăm thời gian nhắm mắt phải báo mẫu số thời gian quan sát hợp lệ và phần thời gian thiếu. Kéo dài khoảng “chưa biết” sẽ làm giảm độ phủ và phải xuất hiện trong báo cáo.

## Các tình huống còn thiếu trong kế hoạch cũ

| Tình huống | Cần kiểm | Xử lý khi chưa đạt |
|---|---|---|
| Chính diện và quay trái/phải, mắt thực sự mở | Có bị nhận thành nhắm hoặc tích lũy thành nhắm dài không | Kiểm vùng cắt, nhãn mắt và độ nhìn rõ trước khi thêm thông tin tư thế |
| Nhìn xuống/ngẩng/nghiêng vừa phải, mắt mở còn thấy rõ | Có còn phân biệt khe mắt với mí khép không | Giới hạn khoảng dùng được theo mức nhìn rõ thực tế |
| Nhắm mắt có xác nhận ở cùng các góc còn quan sát được | Cách giảm báo nhầm có làm bỏ sót nhắm thật không | Báo số bỏ sót cùng với mức giảm báo nhầm |
| Chớp ngắn rồi mở lại trong lúc đổi góc | Có giữ đúng lần mở lại và thời lượng theo thời gian nguồn không | Rà chuỗi ảnh dày quanh sự kiện, ghi độ bất định |
| Một mắt khuất, cả hai mắt khuất, mất mặt hoặc ra khỏi khung | Có ghi đúng mất quan sát theo từng phần không | Kiểm đầu ra chưa biết và thời gian mất khả năng đánh giá |
| Đổi góc rồi trở lại, kèm khung mất hoặc vùng cắt nhảy | Có nối nhầm hai đoạn thành một lần nhắm dài không | Ngắt tích lũy tại khoảng thiếu và kiểm lúc tìm lại mắt |
| Kính, phản xạ hoặc mờ kết hợp đổi góc | Lỗi đến từ khe mắt hay chất lượng ảnh | Báo riêng từng nhóm lỗi và độ phủ |

Quay đầu tự nó chưa xác định mắt mở hay nhắm. Cần xác nhận từ chuỗi ảnh đủ rõ. Với clip nhìn xuống `clip_2f66fa5e07d7`, phần khe mắt trong chuyển động còn khó thấy nên đối chứng mắt mở vẫn chưa được xác nhận. Tình huống yêu cầu trong prompt chỉ mô tả ý định sinh.

## Phép so quyết định có giữ thông tin tư thế

So A dùng mắt và chất lượng vùng mắt cơ bản với B thêm ngữ cảnh tư thế/độ nhìn rõ rẻ từ các phép đo sẵn có. Hai bản dùng cùng người, đoạn, cách cắt, nhãn và cơ hội chọn ngưỡng trên phần phát triển. Nếu học mô hình, dùng các lần khởi tạo tương ứng 11, 29, 47. Giữ phép so thêm miệng thành câu hỏi riêng.

Báo đầy đủ các đại lượng sau trên người thật, theo từng người và nhóm tư thế.

- Tỷ lệ khung mắt mở bị nhận nhầm nhắm, trên số khung mở đã xác nhận và quan sát được.
- Số sự kiện nhắm dài giả do đổi góc, trên mỗi giờ video có nhãn đủ. Ngưỡng thời lượng được chọn và ghi trước phép đánh giá cuối.
- Tỷ lệ bắt nhắm thật, trên số khung hoặc sự kiện nhắm đã xác nhận, ghi rõ đơn vị của từng bảng.
- Phần thời gian xuất được trạng thái mắt và phần thời gian chưa biết, trên tổng thời gian đánh giá. Báo cả đáp án của A/B trên cùng tập và số trường hợp một bản từ chối đánh giá.
- Thời gian xử lý mỗi khung, độ trễ đầu ra và bộ nhớ trong cùng điều kiện máy/nhịp ảnh. Báo phần chi phí tăng thêm của B.

Chỉ đưa B vào bản chính khi kết quả trên phần phát triển giảm lỗi đổi góc với mức đánh đổi bỏ sót, độ phủ và tốc độ được ghi rõ. Chưa có kết quả phép so này. Hiện chưa chốt ngưỡng chấp nhận bằng số cho vận hành.

## Sinh dữ liệu tiếp theo

- H01–H05 và C03 chỉ phục vụ kiểm mắt khi đổi góc. Chọn tình huống thiếu từ bảng lỗi thật và tận dụng clip đã có trước.
- H06, H07 và H08 trong thư viện cũ được loại khỏi lượt sinh tiếp theo. Đây là các cảnh gật, cúi kèm nhắm hoặc rũ đầu. Nếu cần kiểm nhắm thật ở góc lệch, thiết kế đối chứng mắt riêng theo lỗi đã thấy.
- Cặp đối chứng nên có mắt mở và nhắm ở cùng bố cục/góc còn nhìn rõ, kèm trường hợp mất quan sát. Trạng thái thực thấy sau sinh quyết định nhãn.
- Giữ nguồn người và các dẫn xuất cùng nhóm chia dữ liệu. Video sinh giữ trống O của người quan sát và KSS tự báo. Nhãn mắt và O2 là hai loại đáp án riêng.

## Cảnh báo sớm

Nhiệm vụ 07 tiếp tục kiểm khả năng dự báo một đoạn O2 dài 5 giây từ dữ liệu đến thời điểm hiện tại. Bản hiện tại dùng mắt làm tín hiệu chính, miệng tùy kết quả phép so. Tư thế chỉ giúp đánh giá mắt còn quan sát được. Thời điểm gật/rũ được bỏ khỏi điều kiện phát cảnh báo và mục tiêu cần chờ xảy ra.

Ý kiến về biểu hiện mắt trước khi gật là định hướng ưu tiên kiểm dữ liệu. Thứ tự này còn cần nhãn sự kiện thật theo thời gian để xác nhận. Hiệu quả cảnh báo sớm vẫn cần đo trên người thật giữ lại.


## Lượt kiểm đã thực hiện ngày 13/11/2026

Đã chạy PFLD nhận được và nhánh ảnh trên cùng khung/kết quả YuNet trong [lượt khảo sát](../../outputs/pfld_eye_20261113_run01/KET_QUA.md). Đã giao chuỗi độ mở, dấu thiếu và trang đối chiếu. Các clip quay đầu và nhìn xuống đã có đầu ra kỹ thuật, nhãn trạng thái/độ nhìn rõ theo thời gian còn cần duyệt. Phép so A/B thêm ngữ cảnh tư thế trong tài liệu này tiếp tục chờ nhãn phù hợp. PFLD tham khảo trên máy tính chưa xác nhận tương đương ESP. Gật/rũ và góc/tốc độ đầu tiếp tục được bỏ khỏi đầu vào trực tiếp cảnh báo.
