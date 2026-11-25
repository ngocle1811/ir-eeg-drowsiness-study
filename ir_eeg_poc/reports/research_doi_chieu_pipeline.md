# Đối chiếu kế hoạch dữ liệu với code PoC

Ngày đối chiếu: 21/10/2026, Asia/Bangkok. Đây là ghi chú kỹ thuật cho bước phản biện Astra, chưa phải kết quả của thí nghiệm mới.

## Những điều đã xác nhận trong repo và phiên trao đổi

- Người dùng có camera IR, chưa có thiết bị EEG. Chưa xác nhận camera model, giao tiếp, fps thực hay board P4 đang kết nối.
- `outputs/windows.csv`: 3.211 cửa sổ, 14 người; chỉ 9 người có cả hai lớp sau lọc. Người 3, 6, 12, 13 chỉ lớp thấp; người 9 chỉ lớp cao. Không thể khắc phục số người độc lập bằng việc tăng overlap cửa sổ.
- `outputs/training/summary.json`: Macro-F1 A=0,5265; B=0,5709; C=0,5129. C hơn A 2/6 cặp. Đây là baseline đã xem, không phải holdout mới để tối ưu tiếp.
- `prepare.py:43` luôn mở EDF; `train.py:50` luôn đọc EEG và các lượt đều fit teacher. Pipeline hiện tại chưa tiếp nhận nguồn chỉ có video.
- `prepare.py:6` có giao diện detector nhưng hiện crop dựa vào landmarks dataset. Camera ngoài đời cần kiểm tra detector và timestamp trước khi có dữ liệu học đáng tin.
- `models.py:5` CNN nhận 5 ảnh qua 5 kênh, ảnh 32×32. Năm ảnh rải trong 5 giây không đủ để coi pipeline hiện tại là bộ đo chớp mắt/PERCLOS đã kiểm chứng.
- `train.py:25` fit mean/std từ train; `train.py:95` trộn nhãn với xác suất OOF EEG. Các quy tắc chống lẫn người này cần giữ khi mở rộng.

Đối chiếu bổ sung trên `sessions.csv` và `windows.csv` (chỉ thống kê, chưa huấn luyện đối chứng mới):

| Lớp | Video gốc 15 fps | Video gốc 30 fps |
| --- | ---: | ---: |
| Thấp | 434 cửa sổ / 4 phiên | 1.402 cửa sổ / 12 phiên |
| Cao | 677 cửa sổ / 6 phiên | 698 cửa sổ / 6 phiên |

Nhịp ghi có phân bố khác nhau giữa lớp trong bản dữ liệu hiện dùng. CNN không nhận trực tiếp metadata fps và đang lấy frame theo timestamp; bảng này không chứng minh CNN đã sử dụng fps. Nó là lý do để kiểm tra điều kiện ghi và ghi metadata khi thu mới, thay vì mặc định mọi khác biệt hiệu năng đều do dấu hiệu buồn ngủ.

## Các điều kiện cần có trước khi huấn luyện bằng dữ liệu mới

1. Định danh nguồn và người bằng cặp `(dataset_id, subject_id)`; một người tham gia nhiều phiên vẫn thuộc cùng nhóm chia. Nếu biết một người xuất hiện ở nhiều nguồn thì gộp cùng định danh toàn cục. Không dùng riêng số người 1, 2... giữa nhiều dataset.
2. Manifest tối thiểu: dataset_id, subject_id, session_id, video_path, modality, timestamps_path, label_type, label_value, label_start_s, label_end_s, scripted, has_eeg, eeg_path nullable, sync_status, crop_method, split, qc_status. Thiếu nhãn không điền 0; thiếu EEG không tạo EEG giả.
3. Nhãn KSS, hành vi nhắm mắt, ngáp, diễn buồn ngủ và sleep stage là các bài toán khác nhau. Nguồn nhãn khác dùng cho tác vụ phụ hoặc tiền huấn luyện trước khi fine-tune KSS; không tự đổi tất cả thành chung một nhãn rồi báo là KSS.
4. Nếu C được train chung cả dữ liệu có/không EEG: loss hướng dẫn EEG chỉ áp dụng tại mẫu có cặp EEG-video thật và đồng bộ. Trên video có nhãn nhưng không EEG, A và C cùng học loss nhãn. Đây là phương án cần viết code, không phải tính năng sẵn có.
5. Phép so sánh tách thành hai câu hỏi: (a) dữ liệu mới/tiền huấn luyện có giúp camera không; (b) với cùng dữ liệu, khởi tạo và ngân sách, EEG có thêm lợi ích không. A/C phải cùng được hưởng tiền huấn luyện và dữ liệu camera mới nếu dùng chúng trong phép so sánh (b).
6. Chia người trước khi trích frame, tăng cường dữ liệu hoặc tạo cửa sổ. Mean/std, calibration 8-bit và ngưỡng đều chỉ lấy phần development phù hợp. Không dùng video của người test kể cả tiền huấn luyện không nhãn trong thiết kế holdout thông thường này.
7. Giữ video gốc và timestamp ở fps thực đã kiểm tra, không chỉ lưu năm frame hiện tại; nhãn mắt theo frame có thể cần độ phân giải thời gian cao hơn. Ảnh RGB chuyển xám không biến thành ảnh IR.

## Những giới hạn phải ghi trong quyết định

- Video IR mới có nhãn và không có EEG vẫn đánh giá được camera A/C trên người mới. Nó không cho phép đo B trên nhóm mới hay chứng minh teacher EEG mới tốt hơn.
- Thêm người công khai và tự thu đều có giá trị, nhưng cần bảng kết quả theo nguồn và miền IR mục tiêu; một điểm gộp có thể che domain shift.
- Pilot nhỏ trước để kiểm tra camera/crop/nhãn. Mục tiêu 20–30 người nếu được chọn là ngân sách thực dụng, không phải cỡ mẫu đủ lực thống kê đã được tính toán.
- Không chọn cấu hình bằng test cũ rồi mô tả nó là đánh giá độc lập. Có thể dùng dữ liệu cũ làm development minh bạch, còn test cuối khóa trên người mới và mở sau khi đã chốt cấu hình.
- Tham số về tỷ lệ crop hợp lệ, độ đồng thuận gán nhãn và mức cải thiện là tiêu chí dự kiến phải chốt trước; không phải tiêu chuẩn phổ quát hay hiệu năng đã đạt.

## Cơ sở phương pháp đã đọc

- [Lopez-Paz và cộng sự, Unifying distillation and privileged information](https://arxiv.org/abs/1511.03643): cơ sở cho huấn luyện với thông tin phụ; không phải bằng chứng teacher yếu trong PoC này sẽ cải thiện camera.
- [Varoquaux, Cross-validation failure: small sample sizes lead to large error bars](https://arxiv.org/abs/1706.07581): kết quả trên neuroimaging cảnh báo về bất định với mẫu nhỏ. Không chuyển các con số minh họa trong bài thành công thức power/cỡ mẫu cho dữ liệu video này.
- [Geirhos và cộng sự, Shortcut Learning in Deep Neural Networks](https://arxiv.org/abs/2004.07780): cơ sở phương pháp cho kiểm tra đường tắt khi chuyển điều kiện ghi; không phải bằng chứng model hiện tại đã dùng đường tắt cụ thể nào.

Các kiểm tra rẻ nên thực hiện trên development trước khi thu lớn: đối chứng chỉ dùng độ sáng/fps hoặc metadata điều kiện; xem montage crop theo người/lớp; kiểm tra mất mặt/kính/góc nghiêng; phân bố KSS theo ánh sáng và phiên. Nếu chỉ có lớp thấp ở sáng và lớp cao ở tối thì phải thu chéo điều kiện trước khi tin phép phân loại. Các đối chứng này chưa được chạy trong lượt nghiên cứu này.

Khi có đủ người test, ước lượng bất định bằng bootstrap theo người, giữ cặp dự đoán A/C và toàn bộ phiên/cửa sổ của mỗi người trong cùng cụm. Với test chỉ vài người hoặc thiếu một lớp, phải mô tả bất định và độ phủ nhãn; không dùng SD giữa các seed làm khoảng tin cậy tổng quát hóa.
