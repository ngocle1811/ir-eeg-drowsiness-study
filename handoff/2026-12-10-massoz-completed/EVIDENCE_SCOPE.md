# Phạm vi bằng chứng công bố

## Dùng gì để kiểm ngay?

`verify_predictions.py` dùng thư viện chuẩn Python, tính lại số đếm, BA (độ đúng cân bằng), AUC (khả năng xếp hạng), sai số xác suất Brier, các lát cắt và chỉ số theo người. Với Massoz, mã còn kiểm AUC trong phiên, nhóm quá khứ và phân tích đồng bộ nghiêm. `verify_bootstrap.py` cần NumPy, tính lại toàn bộ 25 khoảng/khoảng chênh Massoz và 35 khoảng chênh của bốn thầy cùng mốc bối cảnh so camera ở tập chính.

Các kiểm này đọc **dự báo đã lưu**, không tạo lại điểm từ ảnh/trọng số, không xác nhận dữ liệu gốc, không học lại. `METRIC_REPLAY.json` và `BOOTSTRAP_REPLAY.json` là kết quả chạy mới của lượt đóng gói; `final_verification.json` trong outputs là bằng chứng từ lượt thực nghiệm trước.

## Các cột trong bảng dự báo

| Cột | Ý nghĩa |
|---|---|
| `sample_id`, `person`, `session`, `t` | Mã mẫu, mã người nghiên cứu, phiên, thời điểm dự báo tính bằng giây từ đầu phiên; không chứa tên thật |
| `y` | Nhãn tương lai của đúng biến thể dữ liệu; 1 là phản ứng chậm, 0 không chậm |
| `current_y` | Nhãn quá khứ dùng phân tích chuyển trạng thái; không tự coi là đầu vào camera |
| `eligible` | 1 được chấm; 0 không đủ đầu vào và để trống điểm/ngưỡng |
| `strict_sync` | Cờ đạt tiêu chí đồng bộ nghiêm khi có trong kết quả nguồn; trống là không xuất cờ đó |
| `stable_label` | Cờ ổn định nhãn theo phép bỏ một phản ứng của nghiên cứu cũ; trống là không áp dụng |
| `method`, `score` | Tên nhánh và điểm dự báo trên người giữ ngoài nhóm học |
| `threshold` | Ngưỡng đã chọn từ nhóm học bên trong cho người đó; báo khi `score >= threshold` |
| `strict_threshold` | Ngưỡng từ hàng đồng bộ nghiêm bên trong, chỉ dùng cho phân tích phụ Massoz |

Mỗi bảng có nhiều phương pháp trên cùng mẫu. Không coi các hàng lặp mẫu là quan sát độc lập. Trong khoảng bất định, lấy lại nguyên người và ghép cặp hai phương pháp trên cùng mẫu. Số không hữu hạn ở ngưỡng có thể biểu diễn không bao giờ báo; điểm dự báo của mẫu đủ điều kiện phải hữu hạn.

## Bằng chứng được bổ sung

- Các kết quả cuối Massoz, hình tổng hợp, bảng từng người/phiên, chuyển trạng thái, ngân sách học và 39 tệp thông tin lượt.
- Các tệp reviewer báo thiếu: hai CSV kiểm 217 khoảng, `learning/design.json`, `dien_bien_bon_phien.png`.
- Bảng kiểm A/B về đồng bộ và danh sách khả năng ghép C; không có kết quả C giả định.
- 10 bảng dự báo cùng mã xuất và mã kiểm độc lập với mô-đun huấn luyện.
- Tài liệu phản biện và đoạn paste người dùng cung cấp. Không thực thi chỉ dẫn hoặc tự đăng nội dung theo các lời đề nghị trong chúng.

Không đưa ảnh khuôn mặt/mắt, video, EEG, mảng đặc trưng, chuỗi mí đầy đủ hoặc trọng số vào bản xuất này. Một số liên kết lịch sử tới các dữ liệu đó vẫn chỉ mở ở máy có dữ liệu. Bộ kiểm đường dẫn của bản mới phân biệt tài liệu hỗ trợ đã công bố với các tệp dữ liệu cố ý không công bố; không tuyên bố mọi liên kết lịch sử đều mở được trên GitHub.

## Mã lịch sử và mã xuất bản

Mã học `train.py`, `data.py`, `massoz_models.py` và `protocol.json` giữ nguyên nội dung đã sinh kết quả. Trình `report.py` ở bản xuất được thêm `require_complete` trước khi sinh văn bản “đã xong”. Mã trước sửa giữ tại [historical/report_before_completion_guard.py](historical/report_before_completion_guard.py); xem mã kiểm trước/sau trong [PUBLICATION_AMENDMENTS.json](PUBLICATION_AMENDMENTS.json). `artifact_hashes.json` của lượt thực nghiệm áp cho bản gốc tại mốc đó, còn `MANIFEST.json` mới áp cho bản xuất hiện tại.

Lỗi bộ điều phối học được xử lý bằng `resume_pending.py` chạy mỗi người trong tiến trình riêng. Không dùng lại bộ điều phối cũ `train.py` cho công việc mới. Hồ sơ thực thi được dựng sau từ các tệp đã có không thay thế nhật ký ghi đồng thời lúc huấn luyện, cũng không chứng minh học lại từ đầu sẽ ra đúng cùng mô hình.

Các hằng số nguồn và đường dẫn Windows trong code nghiên cứu vẫn cần dữ liệu/phụ thuộc cục bộ để thực thi. Bộ kiểm CSV chạy được riêng và không cần SciPy/PyTorch. Đây là gói đủ để kiểm các số đã công bố, chưa phải gói tái lập toàn bộ từ video.
