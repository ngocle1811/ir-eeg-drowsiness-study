# Kế hoạch thực hiện: kiểm giá trị EEG, rồi mới chưng cất sang mắt

Có thể giao nguyên file này cho Codex. Đây là kế hoạch được Astra lập; chưa phải kết quả mới hoặc báo cáo đã được Sol/Terra thực hiện.

## 1. Mục tiêu và phạm vi

Làm việc tại D:\test_cam, đọc AGENTS.md. Python của dự án: ir_eeg_poc/.venv/Scripts/python.exe. Mục tiêu là kiểm một câu hỏi: EEG đồng bộ có giúp giảm lỗi của mô hình mắt trên người chưa tham gia học, và nếu có thì chuyển được lợi ích đó sang mô hình chỉ dùng mắt hay không?

Ưu tiên ba hướng theo thứ tự: (1) kiểm đúng dữ liệu và nhãn, tái sử dụng nhánh thầy–trò cũ; (2) đo lợi ích bổ sung thật của EEG; (3) chưng cất có đối chứng và chuẩn bị triển khai nếu đạt. KSS chỉ là tham chiếu theo phiên trong vòng đầu. Không gộp cả nghiên cứu nhãn mới, mô hình lớn, sinh video và phần cứng vào một thí nghiệm.

Thực hiện đến khi có kết quả của bước được duyệt và quyết định đi tiếp/dừng. Không tự xin người dùng xác nhận lại từng bước nội bộ. Khi chưa đạt điều kiện đi tiếp, lưu kết luận và báo lý do; không tự mở vòng thử khác.

## 2. Phân công agent

- **Astra chính:** giữ mục tiêu, đọc bằng chứng của Sol, duyệt cấu hình trước học; kiểm lại kết quả cuối. Quyết định chỉ gồm chạy / sửa một điểm cụ thể / dừng với lý do.
- **Một Sol điều phối và tổng hợp:** nhận kết quả Terra, phát hiện lỗ hổng, đề xuất duy nhất một phương án khả thi mỗi bước. Không viết lại toàn bộ báo cáo Terra, không tự thêm ứng viên để tìm điểm đẹp.
- **Một Terra thực hiện:** kiểm nguồn, viết phần mã nhỏ cần thiết, chạy thí nghiệm được duyệt, lưu mô hình và số đo. Tái sử dụng Terra qua các bước. Chỉ thêm Terra thứ hai nếu có việc độc lập cụ thể; mặc định không thêm.

Thứ tự: Astra giao phạm vi → Terra kiểm/mã/chạy theo bước → Sol tổng hợp → Astra kiểm và chốt bước tiếp. Dùng model đúng tên khả dụng của Terra/Sol/Astra; nếu thiếu model được yêu cầu thì báo, không giả danh. Agent có phạm vi ghi tệp riêng: terra/, sol/, astra/ trong một thư mục đầu ra mới. Không giao ba agent cùng sửa một script. Không tạo chuỗi agent con không cần thiết.

## 3. Bằng chứng cần đọc trước, tránh lặp lại

Đọc các file tương đối với ir_eeg_poc:

- outputs/eye_alarm_20261117_run01/BAO_CAO_ASTRA.md
- outputs/eye_new_directions_20261117_run01/astra/ASTRA_KET_LUAN.md
- outputs/eye_fullrate_20261118_run02/KET_QUA.md
- outputs/eye_person_calibration_20261117_run01/ASTRA_KET_LUAN.md
- outputs/eye_fullrate_20261118_run02/DE_XUAT_MUC_TIEU_VA_DANH_GIA.md (đề xuất, không phải hợp đồng mới đã triển khai)
- README.md, reports/03_mo_hinh.md, reports/06_ket_luan.md; train.py, models.py, prepare.py, sequence_train.py, sequence_features.py, config.json, sequence_config.json.

Repo đã có thầy–trò theo KSS. Phải chỉ ra mục tiêu cũ, loại đầu vào, phép chia, lợi ích/âm tính cũ và phần có thể dùng lại. Không gọi việc chạy lại nhánh KSS cũ là phương pháp mới cho O. Không dùng run.py all vì có thể ghi đè kết quả lịch sử.

Mốc trên 247 cửa sổ: ba lớp raw16 có ma trận [[71,25,4],[26,27,12],[0,20,62]], các lỗi cảnh báo O1/O2/O0 lần lượt26/0/29. Mốc nhị phân riêng là26/0/25. Toàn bộ26 bỏ sót O1 thuộc người6. Không trộn hai mốc. SVM, tăng nhịp lấy mẫu và các đặc trưng thời gian vừa thử chưa sửa được lỗi này. Học từ video sinh chưa cải thiện ổn định.

## 4. Bước A — kiểm khả thi, chưa huấn luyện

Terra lập một bảng ngắn gồm:

1. Nguồn mắt, nhãn O, EEG, KSS; đơn vị thời gian và cách đồng bộ. Bộ mắt hiện tại: outputs/eye_learning_20261117_run02/current_O_final/{data.npz,windows.json}.
2. EEG có đủ và hợp lệ cho cùng lịch sử [t−30,t) của từng đoạn không? Kiểm gốc thời gian PSG/video, dấu bắt đầu, độ trễ, mất mẫu và bộ lọc có nhìn tương lai không. Không mặc định cùng số giây là đồng bộ. Tái sử dụng bằng chứng đồng bộ cũ nếu cùng nguồn và còn đúng.
3. Đặc trưng EEG lưu sẵn có khớp nguồn/khoảng thời gian/tiền xử lý không? Không dùng cache đã chuẩn hóa theo toàn bộ người hoặc dùng nhãn trong lựa chọn đặc trưng. Không dùng điện mắt EOG/điện cơ thay EEG mà vẫn gọi là EEG.
4. Liệt kê phạm vi và giới hạn thầy–trò cũ. Nhãn KSS cũ không được chuyển thành O thật.

KSS là điểm tự báo cáo theo phiên; O là nhãn quan sát mỗi5s. KSS6-1=2 còn O có26 đoạnO1 là bất đồng để phân tích, chưa chứng minh nhãn sai. Không sửa nhãn, không bắt chấm lại24đoạn; chỉ lập danh sách tối đa5 trường hợp thực sự cần người dùng sửa nếu thiếu thông tin bắt buộc.

**Đi tiếp khi:** nguồn hợp lệ, đồng bộ có bằng chứng, không rò thông tin người giữ riêng, đủ hai lớp cảnh báo trong các tập học. Nếu EEG chỉ đủ một tập con, báo độ phủ trước; mốc mắt và thầy phải chấm lại trên đúng cùng tập con. Không so điểm tập con với điểm247 để tuyên bố tăng. Nếu thiếu nguồn/đồng bộ chưa xác minh, dừng hướng thầy và báo chính xác phần thiếu.

Sol nộp một trang: vấn đề → dữ liệu hỗ trợ → cấu hình cụ thể → chi phí → điều kiện đi tiếp. Astra duyệt trước khi Terra học.

## 5. Bước B — kiểm thầy có thông tin bổ sung không

Nhiệm vụ chính vòng này: nhị phân O0 so với O1/O2. Giữ O ba lớp gốc để báo bỏ sót riêng O1 và O2. Tạm giữ lịch sử30s, cập nhật5s. Chưa thêm giữ/tắt chuông vì sẽ thay nhiều thứ cùng lúc.

Chỉ ba bộ cố định:

- Mắt raw16 với bộ logistic cân bằng người/lớp đã có — đối chứng.
- EEG với đặc trưng dải tần nhỏ đã xác minh — kiểm giá trị EEG riêng.
- Mắt raw16 + EEG — ứng viên thầy có thêm thông tin.

Ưu tiên bộ logistic C=1, chuẩn hóa chỉ trên tập học, cùng cách cân bằng người/lớp, không quét tham số. Đặc trưng EEG cụ thể/channels/bands/filter phải được khóa trong protocol trước chạy; ưu tiên tái sử dụng bộ có sẵn phù hợp. Không CNN/Transformer mới trong bước này. Tối đa18 lượt học cho6 người và3 bộ, ngoài việc tái sử dụng mô hình cũ nếu chính xác cùng hợp đồng.

Mỗi lượt giữ trọn một người ngoài học; người đó không được dùng để chuẩn hóa, chọn kênh, chọn ngưỡng hay chọn mô hình. Các cửa sổ chồng nhau của cùng người không chia sang hai phía. Chỉ dùng dữ liệu trước thời điểm quyết định. Với thầy hướng dẫn đầu ra hiện tại, tránh đặc trưng EEG lọc toàn phiên rồi dùng tương lai mà không công bố.

**Gate đi tiếp mặc định:** thầy mắt+EEG giảm ít nhất3 lỗi O1→O0 so với mốc mắt trên cùng tập, không tăng lỗi O2→O0 hoặc O0 báo nhầm. Đây là mức lợi ích thực dụng chốt trước, không phải kiểm định ý nghĩa thống kê. Báo thêm Brier score (sai số xác suất) và từng người; nếu xác suất thầy không đáng tin hoặc lợi ích chỉ đến từ người rất ít mẫu, Astra có thể bác bỏ và phải giải thích. Nếu có đánh đổi khác, báo đầy đủ nhưng không tự chạy chưng cất trong vòng này. Nếu không đạt, dừng, không dò thêm thầy để vượt gate.

Các phép giữ riêng đã dùng nhiều lần vẫn là đánh giá phát triển, không gọi là kiểm cuối độc lập. Không mở người1 dành riêng.

## 6. Bước C — một phép chưng cất nhỏ, chỉ khi B đạt

Chưng cất là cho trò học phân bố dự đoán của thầy cùng nhãn quan sát. Trò vẫn chỉ nhận mắt. Để cô lập tác dụng hướng dẫn, dùng cùng raw16 và cùng bộ trò tuyến tính ở hai nhánh:

- Trò học nhãn cảnh báo gốc.
- Cùng trò, nhãn huấn luyện mềm q = 0,7*y + 0,3*p_thầy; y=0/1, p_thầy là xác suất cảnh báo. Trọng số0,3 cố định, không dò; nhiệt độ1.

Có thể dùng logistic với nhãn phân số bằng tối ưu cross-entropy hoặc nhân mỗi mẫu thành hai nhãn0/1 với trọng số tương ứng. Tái tạo được nhánh q=y và mốc đối chứng trước khi so. Giữ regularization/scale trọng số nhất quán; không tráo kiến trúc hoặc thời gian học giữa hai nhánh.

**Chống học thuộc từ thầy:** trong mỗi lượt ngoài giữ riêng ngườiX, dự đoán thầy cho mẫu huấn luyện ngườiY phải do thầy chỉ học những người còn lại, loại cảX vàY. Đây là tạo hướng dẫn ngoài mẫu, không dùng dự đoán trên chính dữ liệu thầy đã học làm bằng chứng tổng quát hóa. Kiểm các tập học con còn đủ lớp; thiếu thì ghi không khả thi, không lấp bằng nhãn kiểm. Chuẩn hóa EEG/mắt cũng học lại theo đúng tập con. Dự đoán thầy trên ngườiX chỉ để đánh giá thầy, tuyệt đối không làm mục tiêu học trò.

Sáu người tương ứng tối đa30 lượt thầy trong,12 lượt trò (2 nhánh×6 người). Dùng lại các cặp loại người trùng nhau nếu đúng hoàn toàn, lưu nguồn; không tăng số lần ngẫu nhiên cho logistic xác định. Không chuyển sang mô hình lớn nếu trò chưa tiếp thu.

**Giữ ứng viên trò khi:** giảm ít nhất3 bỏ sótO1 so với trò cùng cấu hình không chưng cất, không tăng bỏ sótO2 hoặc báo nhầmO0. Báo cả so với mốc nhị phân cũ. Nếu thầy tốt nhưng trò không cải thiện, kết luận lợi ích chưa chuyển được sang raw16; chưa được kết luận không thể chưng cất với mọi biểu diễn.

## 7. Vai trò KSS: tham chiếu trước, không thêm nhánh mặc định

Trong vòng A–C, KSS dùng phân nhóm báo cáo theo phiên để nhận diện bất đồng giữa cảm nhận và O. Không đưa KSS thật của người kiểm vào đầu vào thầy/trò và không đổi O thành nhãnKSS.

Học phụ theo KSS chỉ là hướng dự phòng cần đề xuất riêng sau kết quả EEG: phải tổng hợp theo phiên, mỗi phiên không được nhân thành hàng trăm nhãn độc lập. Nếu thầy chỉ dự đoánKSS, không gọi xác suấtKSS là xác suấtO1/O2 rồi trộn trực tiếp vào mục tiêu O. Cần nhiệm vụ phụ riêng hoặc ánh xạ có căn cứ trên dữ liệu học. Không mở hướng này tự động khi B thất bại.

## 8. Tiêu chí kiểm của Astra

Trước chạy: phép thử có thay đổi đúng một giả thuyết không; đã từng thử chưa; dữ liệu có thật không; tại sao EEG có thể bổ sung; cấu hình/số lượt học có hữu hạn không; tập kiểm có bị dùng chọn tham số không?

Sau chạy: đọc CSV dự đoán, tự tính lại lỗi, nạp lại mô hình đại diện và kiểm đủ tệp; đối chiếu manifest theo người, nguồn và mốc thời gian; kiểm thầy không đã thấy người kiểm; kiểm các nhãn mềm tạo ngoài mẫu. Nếu kiểm khác biệt phát hiện rủi ro thì mở rộng vừa đủ. Không viết bộ test/framework chung hoặc web/dashboard mới.

Phải trả lời bốn câu: EEG thêm được gì; sửa đúng ai/đoạn nào và làm sai đâu; trò có tiếp thu thật không; lợi ích có đáng chi phí triển khai không? Thầy tốt hơn chưa đồng nghĩa trò tốt hơn. Đổi metric không được gọi là nâng chất lượng.

## 9. Phần cứng và kết thúc vòng

Đầu ra triển khai vẫn chỉ có mắt; thầy/EEG không chạy trên board. Nếu trò đạt gate, xuất hợp đồng đầu vào, chuẩn hóa, hệ số/trọng số và vài vector kiểm. Bộ tuyến tính không cần dựng thêm mạng sâu để xuất. Kiểm chi phí bộ tìm mắt/điểm mí riêng: tọa độ có sẵn trong DROZY không hiện diện trên camera thật. deployment/README.md nói về nhánh ảnh mặt cũ, không tự tái sử dụng như cùng đầu vào raw16.

Chưa cần flash board hoặc tối ưu8bit trong vòng kiểm giả thuyết. Nếu không có thiết bị, ghi chưa đo; không suy tốc độ/RAM trên P4 từ laptop. Có thể chuẩn bị hợp đồng triển khai song song, nhưng không lấy việc chuyển thành công làm chứng cứ nhận buồn ngủ tốt.

Mốc sản phẩm dài hạn (đề xuất, chưa đạt): nhận ≥90%đợt cảnh báo, nhóm nghiêm trọng≥95%; ≤1 cảnh báo nhầm/giờ; p95 độ trễ cảnh báo≤10s; p95 xử lý sau ảnh cuối≤1s cho nhịp5s. Bộ247 đoạn chọn lọc không đo được các chỉ số theođợt/giờ. Chưa có onset (mốc bắt đầu đợt) độc lập nên không tự suy từKSS. Chúng không thay gate nghiên cứu A–C.

## 10. Bàn giao ngắn và đầy đủ

Tạo outputs/teacher_student_current_O_20261118_runXX/ mới. Terra lưu protocol trước chạy, manifest nguồn/split/hash, dự đoán từng đoạn, mô hình, results.json, kiểm tra nạp lại và log lỗi. Sol viết SOL_DE_XUAT.md và SOL_TONG_HOP.md tối đa một trang mỗi quyết định. Astra viết ASTRA_QUYET_DINH.md: đạt/không đạt; giữ/bỏ hướng nào; lý do; bước tiếp cụ thể hoặc dừng. Báo người dùng bằng bảng mốc–thầy–trò và giải thích ngắn, không bắt đọc log.

Giữ nguyên dữ liệu gốc/nhãn/kết quả cũ. Không sinh video hoặc tải dữ liệu ra ngoài. Không đưa đầu/gật rũ trở lại. Không gọi nhãn AI là nhãn người, không bắt chấm lại diện rộng. Sửa lỗi kỹ thuật và khôi phục báo cáo từ mô hình đã học được phép; không dùng lý do lỗi kỹ thuật để âm thầm đổi cấu hình sau khi xem điểm.

Nếu công cụ chỉ hỗ trợ model khác hoặc không có đủ khả năng chạy agent: báo đúng điều đã làm và điều chưa làm. Không giả Sol/Terra đã nghiên cứu hoặc Astra đã duyệt. Khi nhận prompt này để thực thi, bắt đầu bằng bướcA; không chỉ trả lại một kế hoạch khác.
