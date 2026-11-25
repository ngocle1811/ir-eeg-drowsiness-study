# Bước 1 — Kiểm chứng dữ liệu thực

Đầu vào: ZIP DROZY người dùng cung cấp. Giải nén có kiểm tra CRC từng tệp; SHA-256 trong `archive_check.json` dùng nhận diện bản dữ liệu, không phải checksum do tác giả công bố. Chưa có checksum nguồn để khẳng định giống từng byte bản trên máy chủ.

Đầu ra: `outputs/sessions.csv` có đủ 42 ô người × phiên; video, EEG, timestamp, KSS, số hình giải mã và trạng thái.

Kết quả chạy: {"sessions_present": 36, "usable_sessions": 28, "missing": ["7-1", "9-1", "10-2", "12-2", "12-3", "13-3"], "uncertain_sync": ["4-2", "5-3", "6-3", "8-2"], "excluded_kss": ["1-2", "2-3", "8-2", "9-2", "13-1"], "seconds": 20.61280359999364}. Đọc/giải mã toàn bộ video bằng OpenCV grab, đối chiếu số hình với timestamp và landmarks. Khoảng trống timestamp >1,5 lần chu kỳ trung vị được ghi; `interpIndices` đo số vị trí phải nội suy trên lưới 30 Hz, bao gồm cả phiên vốn 15 Hz nên không gọi tất cả là hình bị mất do lỗi.

Ghép thời gian: dùng cột elapsedtime (mili giây kể từ đầu PVT), so với cạnh đổi dấu Cam-Sync trong EDF, ghép cạnh gần nhất. Offset = trung vị(cạnh EEG − timestamp video). Cửa sổ EEG được dịch theo offset này. Ngưỡng chấp nhận trong config; đây là kiểm tra định lượng sự nhất quán, chưa chứng minh đồng bộ tuyệt đối hoặc độ trôi nhỏ ở mọi thời điểm. EDF chỉ có giờ bắt đầu độ phân giải giây; không tự cộng phần mili giây PVT vào tín hiệu khi Cam-Sync đã xác nhận trục tương đối.

Ví dụ: cửa sổ video [10,15) giây ghép EEG [10+offset,15+offset). Khi offset âm, EEG được lấy sớm hơn một chút. `sync_*.npz` lưu sai lệch từng hình để kiểm tra lại. Phiên đồng bộ không chắc chắn được loại khỏi A/B/C cùng nhau, tránh so sánh trên các tập khác nhau.

Xem `outputs/preview.html`: video nguyên bản phiên 1-1, clip 5 giây và biểu đồ 5 kênh EEG cùng khoảng thời gian. Đường EEG lên xuống là điện thế đo ở da đầu, không phải xác suất buồn ngủ.

README gốc ghi 5 phiên mất do sự cố sao lưu, 7-1 không được thực hiện; bản 2018 bỏ ảnh IR/depth thô nhưng giữ video IR 8-bit. Đây là giới hạn của bản phát hành, không phải code tải thiếu. Nhãn KSS chỉ theo phiên.

<!-- additional-sync -->
Biểu đồ [chẩn đoán đồng bộ](../outputs/sync_diagnostics.png) và `sync_30s_bins.csv` hiển thị trung vị/sai lệch 5–95% trong từng 30 giây, để xem độ thay đổi theo thời gian. Ghép cạnh gần nhất có thể bị alias khi sai lệch lớn hơn nửa chu kỳ camera; kiểm tra này chưa chứng minh đồng bộ tuyệt đối từng hình hoặc sửa được phiên hỏng. `status=sync_uncertain` bị loại, không tự suy timestamp đáng tin từ nội suy.

Kiểm tra nguồn trực tuyến: Content-Length nguồn = None, local = 2463610084, same_size = None. Thiếu checksum SHA của tác giả nên chưa xác nhận giống từng byte nguồn.

<!-- beginner-explanation -->
Giải thích dễ hiểu: Timestamp là dấu thời gian của từng ảnh; 1 ms = 1/1.000 giây. EDF là tệp chứa nhiều tín hiệu sinh lý. Cam-Sync là tín hiệu trong EDF đổi mức khi camera ghi ảnh, dùng như dấu mốc nối hai loại dữ liệu. CRC phát hiện tệp ZIP hỏng khi đọc; SHA-256 nhận diện bản tệp. Ví dụ video ở 10 giây có offset −4 ms thì EEG tương ứng gần 9,996 giây. Phiên thiếu do bản phát hành và phiên bị loại do kiểm tra đồng bộ là hai lý do khác nhau.
