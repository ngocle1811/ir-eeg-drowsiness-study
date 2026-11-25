# Thử dữ liệu mắt công khai với ngân sách hữu hạn

Làm việc tại `D:\test_cam`, đọc `AGENTS.md`. Đọc hết file này rồi thực hiện, không dừng ở việc nhắc lại kế hoạch. Python: `ir_eeg_poc/.venv/Scripts/python.exe`. Kế hoạch lập ngày 19/11/2026; các thí nghiệm dưới đây **chưa chạy** khi lập kế hoạch.

## 1. Việc cần làm và vì sao

Chỉ kiểm hai hướng có dữ liệu thật tải được:

1. **MRL Eye → bộ đọc mắt IR → cảnh báo O.** Kiểm xem bộ đọc ảnh mắt học từ nhiều người có bổ sung thông tin cho 16 thống kê độ mở mắt hiện tại hay không. Khác phép cũ học trước 24 khung của một clip: dùng dữ liệu thật nhiều người và thử xác suất mắt nhắm đã đóng băng, không mặc định huấn luyện lại cả mạng O.
2. **UTA → biểu diễn diễn biến chớp mắt.** Dùng đặc trưng tác giả đã cung cấp để kiểm hiệu quả một mạng chuỗi nhỏ so với bộ thống kê đơn giản. Đây là phép kiểm trên nhãn UTA; chưa phải cách đổi nhãn hoặc mô hình UTA thành O của DROZY.

Thứ tự A kiểm dữ liệu → B MRL và B2 kiểm trên O nếu B đạt → C UTA → D tổng hợp. C độc lập với B: B không đạt thì vẫn làm C nếu dữ liệu C hợp lệ. Không tự mở hướng thứ ba khi cả hai không đạt. Chưa sinh thêm video, chưa học thêm EEG, không thêm miệng/đầu/gật rũ và không thay cách cảnh báo để làm đẹp số.

## 2. Điều phối

- Một **Terra** thực hiện dữ liệu/mã/chạy, tái sử dụng qua các bước.
- Một **Sol** đọc kết quả Terra, tổng hợp ngắn: câu hỏi, bằng chứng, lợi ích, điểm yếu, đề xuất đi tiếp/dừng.
- **Astra chính** duyệt cấu hình đã cụ thể trước mỗi lượt học; sau học tự tính lại số từ dự đoán và nạp lại mô hình đại diện. Không chỉ đọc lời kết của Sol.

Không thêm agent con, không cho nhiều agent cùng sửa một file. Dùng đúng tên model thực sự khả dụng; thiếu model thì báo, không giả danh. Sau khi người dùng giao thực hiện file này, các lượt học đã mô tả được phép chạy khi qua điều kiện; không xin xác nhận lại từng bước nội bộ.

Tạo thư mục mới `ir_eeg_poc/outputs/public_eye_20261119_run01/` gồm `terra/`, `sol/`, `astra/`. Nếu tồn tại, dùng số run mới; không ghi đè kết quả cũ. Mỗi bước lưu cấu hình chốt trước chạy, nguồn và mã kiểm SHA-256, cách chia người, thời gian, mô hình, dự đoán từng mẫu và số đo.

## 3. Dữ liệu đã chuẩn bị và bằng chứng cũ

Đường dẫn dưới đây tính từ `ir_eeg_poc/`:

- `data/external/public_eye_20261119/download_manifest.json`: URL, dung lượng, mã kiểm các tệp tải.
- `data/external/public_eye_20261119/data_audit.json`: kết quả kiểm cấu trúc và phân bố.
- `data/external/public_eye_20261119/mrl/mrlEyes_2018_01.zip`: ảnh MRL nguyên gói, chưa giải nén.
- `data/external/public_eye_20261119/mrl/image_index.csv`: tên ảnh trong ZIP, mã người, nhãn mở/nhắm và điều kiện quay.
- `data/external/public_eye_20261119/uta/author_repo/`: 20 mảng `.npy` và mã nguồn tham khảo, chốt phiên bản `2bafc985c46526fa0dfe3a93bb96fcee1d8d7ac4`.
- `plans/20261119_public_eye_data/DU_LIEU_DA_LAY.md`: trạng thái tải thực tế và các giới hạn.
- `reports/research_mat_buon_ngu_20261119.md`: đối chiếu nguồn nghiên cứu.
- `outputs/post_review_20261118_run01/main/QUYET_DINH.md`, `README.md`: kết quả hiện tại.
- `tools/eye_current_O_train_20261116.py`, `tools/alarm_decision_sol_20261117.py`, `outputs/post_review_20261118_run01/experiments/`: mã có thể tái sử dụng.

Mốc cảnh báo hiện tại trên 247 đoạn, nhãn O0/O1/O2 = 100/65/82: **bỏ sót O1 = 26/65, bỏ sót O2 = 0/82, báo nhầm O0 = 25/100**. Bỏ sót nghĩa là mô hình không cảnh báo, không phải nhầm O1 sang O2. Cấu hình: raw16 + logistic nhị phân, cân bằng người/lớp, C=1, ngưỡng 0,5; lịch sử 30 giây, cập nhật 5 giây. Đã thử EAR tương đối, tăng nhịp lấy mẫu, thống kê diễn biến, mạng ảnh, KSS phụ, EEG và học trước ít ảnh sinh; không gọi chạy lại những phép đó là hướng mới.

247 đoạn đã được dùng nhiều lần để phát triển; không gọi đó là tập kiểm cuối độc lập. Không mở dữ liệu gốc người 1 dành riêng. Không dùng nhãn O làm nhãn mắt, không dùng nhãn mắt/UTA/KSS làm O thật.

## 4. Bước A — kiểm dữ liệu, chưa học

Terra kiểm mã SHA-256 so với manifest; nạp `.npy` với `allow_pickle=False`. Không thực thi nguyên script tải từ mạng hoặc nạp `.sav` dạng pickle. Gói này không cần TensorFlow 1.8, mô hình HM-LSTM cũ hoặc tải toàn bộ 111 GB video UTA.

**MRL:** kiểm 37 mã người, tổng ảnh/nhãn theo audit, đủ hai lớp; kiểm giải mã toàn bộ ảnh khi xây cache, ghi ảnh hỏng rõ ràng. Cắt/cỡ ảnh và ý nghĩa nhãn phải xác nhận bằng mẫu. So mã ảnh trùng bằng nội dung giữa người; nếu có, lập nhóm trùng và đảm bảo không qua hai phía học/kiểm. Không dùng chia ngẫu nhiên từng ảnh. Có thể đọc ZIP hoặc tạo một cache ảnh nhỏ; nếu giải nén, kiểm mọi đường dẫn đều nằm trong thư mục đích.

Chia người MRL một lần: sắp mã người, xáo bằng `np.random.default_rng(20261119).permutation`, 26 người học, 6 người chọn mô hình/ngưỡng, 5 người kiểm cuối của nguồn. Lưu danh sách trước huấn luyện. Nếu nhóm thiếu một lớp hoặc có nội dung trùng qua nhóm, dừng để Sol/Astra chốt sửa phép chia trước khi xem kết quả mô hình; không bốc lại nhiều lần để kiếm điểm đẹp.

**UTA:** xác nhận 4 cột là tần suất, biên độ, thời lượng, tốc độ mở theo mã nguồn; nhãn chỉ 0/5/10. Kiểm kích thước X/Y, giá trị hữu hạn, khung đệm và mối quan hệ từng cặp học/kiểm. Giữ nguyên 5 cặp tác giả, không trộn các tập học lặp nhau thành mẫu độc lập.

Các điểm đã phát hiện cần ghi rõ:

- Bài nghiên cứu mô tả phần đầu video tỉnh để chuẩn hóa, nhưng `Preprocessing.py` tải về dùng **một phần ba cuối** (`Freq[-bunch_size:]` và các đại lượng khác). Đây là dữ liệu chuẩn hóa ngoại tuyến có mẫu tỉnh biết trước, chưa đáp ứng điều kiện chạy trực tiếp. Không lén đổi dữ liệu tải sẵn rồi gọi là tái lập cùng phép.
- Tổng năm tập kiểm là 8.661 chuỗi, mỗi chuỗi 30 lần chớp × 4 thông số. So khớp nội dung cho thấy tập học của fold 1/2/4/5 thiếu 13 chuỗi so với hợp các tập kiểm còn lại; fold 3 khớp. Chưa thấy hàng trùng hoàn toàn giữa tập học và tập kiểm của chính một fold trong kiểm sơ bộ. Cần lưu kiểm chứng này; không tự thêm 13 hàng hoặc kết luận sai lệch đó là rò dữ liệu.
- Mảng có sẵn không cung cấp đầy đủ thời điểm thực và mã người từng hàng. Giữ mô tả “phép chia do tác giả cung cấp”, phân biệt với việc tự xác minh đủ 60 định danh. Chỉ tính kết quả cả video nếu `start_indices` thực sự khớp, mỗi khoảng có một nhãn và xác nhận được cách gom; thiếu thì chỉ báo kết quả theo chuỗi.

**Đi tiếp:** từng nguồn có thể nạp, nhãn và cách chia có thể dùng cho phép kiểm hữu hạn tương ứng. Điểm yếu chuẩn hóa UTA chặn tuyên bố thời gian thực/chuyển thẳng sang O, nhưng không tự chặn so sánh hai mô hình ngoại tuyến trên cùng dữ liệu. Nguồn nào hỏng thì dừng nguồn đó; nguồn độc lập còn hợp lệ vẫn làm. Sol nộp tối đa một trang, Astra chốt cấu hình trước B/C.

## 5. Bước B — học bộ đọc mắt MRL, tối đa 2 lượt

Tái dùng encoder nhỏ của `Net(image=True)` hiện tại, thêm đầu phân loại một mắt. Đầu vào ảnh xám 32×16, giá trị chia 255; nhãn đích 1 = nhắm, 0 = mở, **đảo đúng nhãn MRL**. Không trộn ảnh sinh trong phép này để giữ câu hỏi rõ.

Cố định: encoder Conv2d 1→4→8→8, mỗi lớp kernel 3/stride 2/padding 1 + ReLU, lấy trung bình không gian ra 8 số; Linear 8→2. Adam lr=0,001, weight decay=0,0001, batch=256, tối đa 15 vòng qua dữ liệu, hai khởi tạo ngẫu nhiên 11/29, CPU tối đa 2 luồng. Dùng trọng số từ phần học theo cách cân người rồi cân lớp hiện có; tổng ảnh MRL cân bằng không có nghĩa từng người cân bằng. Ảnh tăng cường nếu dùng chỉ lật ngang, độ sáng 0,8–1,2, chỉ áp dụng khi học và chốt trước chạy. Không tìm thêm kiến trúc hoặc bộ tham số.

Chọn vòng học và một model dựa trên macro-F1 ở 6 người chọn cấu hình; macro-F1 là F1 tính riêng hai lớp rồi lấy trung bình. Ngưỡng xác suất nhắm cố định 0,5. Chỉ mở kết quả 5 người kiểm sau khi chốt model. Báo theo từng người và toàn nhóm: số nhắm/mở, ma trận nhầm, tỷ lệ nhận đúng mắt nhắm, tỷ lệ nhận đúng mắt mở, macro-F1, thời gian/mắt. Không chỉ báo accuracy chung.

**Điều kiện sang B2:** trên 5 người kiểm, cả tỷ lệ nhận mắt nhắm và nhận mắt mở đạt ít nhất 95%, không người nào có ít nhất20 ảnh của một lớp nhưng tỷ lệ nhận lớp đó dưới80%. Với ô người/lớp dưới20 ảnh, báo số đúng/tổng và ghi chưa đủ mẫu, không lấy tỷ lệ từ một vài ảnh làm điều kiện cứng hoặc khẳng định ổn định. Đây là ngưỡng sàng lọc thực dụng được đề xuất trước chạy, không phải tiêu chuẩn sản phẩm hay cam kết nghiên cứu. Chưa đạt thì dừng B, lưu nhóm lỗi; không quét lại ngưỡng theo tập kiểm.

## 6. Bước B2 — bộ đọc mắt có giúp O không, tối đa 12 lượt logistic

Chỉ làm nếu B đạt. Đóng băng model MRL đã chọn, không huấn luyện lại encoder bằng O. Đọc các crop mắt của đúng 247 cửa sổ đã dùng, cùng mốc lấy mẫu 5 Hz và mặt nạ ảnh hợp lệ. Bắt đầu từ dữ liệu/cache hiện có; không dùng trực tiếp toàn khung thay crop. Kiểm mẫu crop bằng ảnh tổng hợp để xác nhận cỡ ảnh/chiều mắt và ánh xạ trước chạy toàn bộ.

Tính xác suất nhắm mỗi mắt, rồi lấy 8 thống kê/mắt theo cùng hàm raw16: mean/std/min/max/q10/median/q90/tỷ lệ thiếu. Gọi bộ mới `eye_probability16`, không đổi nghĩa raw16 cũ. Hai bộ được duyệt:

- eye_probability16 → logistic;
- raw16 + eye_probability16, tổng 32 thông số → logistic.

Giữ nguyên logistic C=1, cân bằng người/lớp, bộ điền thiếu và chuẩn hóa có trọng số chỉ học trên người học, ngưỡng cảnh báo 0,5. Luân phiên giữ nguyên một người ngoài học với 6 người của bộ 247; tối đa 2 bộ × 6 = 12 lượt. Model MRL độc lập người DROZY, nhưng vẫn phải ghi nguồn riêng. Tái dùng dự đoán mốc cũ khi hash và cửa sổ khớp, không học lại đối chứng chỉ để cho đủ bảng.

Đánh giá đủ 247 đoạn hoặc báo chính xác đoạn thiếu; không âm thầm bỏ đoạn khó. Nếu chỉ dùng được một tập con, chấm lại cả mốc và ứng viên trên chính tập con, và báo độ phủ. Không gọi bỏ đoạn lỗi là tăng hiệu quả. Bộ đọc ảnh có thể không chạy được khi chưa có crop: không chuyển thiếu mắt thành O0.

**Giữ ứng viên trên bộ phát triển:** giảm ít nhất 3 bỏ sót O1, không tăng bỏ sót O2 hoặc báo nhầm O0 so với mốc trên cùng mẫu. Trên đủ 247 tương ứng O1 ≤23, O2=0, O0 báo nhầm ≤25. Báo mọi đoạn đổi đúng/sai, từng người, xác suất và Brier (sai số xác suất). Nếu cả hai đạt, chọn ít bỏ sót O1 hơn; hòa thì ít báo nhầm hơn; hòa tiếp chọn bộ ít thông số hơn. Không dò thêm ngưỡng sau khi thấy kết quả.

MRL tốt nhưng B2 không đạt chỉ cho phép kết luận “thông tin bộ đọc này chưa giúp O theo phép thử”, không kết luận nhãn người dùng sai hoặc chỉ mắt không thể làm được. Không dùng kết quả B2 để quay lại chọn seed/vòng học MRL khác.

## 7. Bước C — UTA, tối đa 20 lượt nhỏ, không chuyển nhãn sang O

Nếu A cho phép UTA, thử hai cấu hình, 5 cặp fold tác giả và hai khởi tạo 11/29:

1. `blink_stats16`: mean/std/min/max của từng trong 4 thông số qua 30 lần chớp → logistic ba lớp, C=1, cân lớp.
2. `blink_GRU`: mạng nhớ chuỗi GRU một lớp, đầu vào 4, hidden=16, đầu Linear16→3; Adam lr=0,001, batch64, cố định30 vòng, không chọn vòng dựa trên tập kiểm. Cân lớp từ phần học.

Logistic xác định chỉ cần 5 lượt, không chạy lại chỉ để đổi seed. GRU 10 lượt; **15 lượt dự kiến, trần20 chỉ dành sửa lỗi kỹ thuật đã xác định**, không thử cấu hình thứ ba. Với bộ có khung đệm, dùng cùng thông tin độ dài/mặt nạ xác định được cho cả hai cấu hình; không đoán hàng toàn0 luôn là padding vì dữ liệu đã chuẩn hóa. Nếu không thể xác định padding, giữ đúng biểu diễn gốc và ghi giới hạn thay vì giả sửa.

Chuẩn hóa bổ sung chỉ tính trên tập học của từng fold, áp dụng y hệt tập kiểm. Mã nhãn ánh xạ 0/5/10 → 0/1/2 và lưu cả mã gốc. Không dùng O hay KSS DROZY để chọn cấu hình UTA. Báo macro-F1 ba lớp, ma trận nhầm, tỷ lệ mức trung gian/cao bị đoán thành tỉnh, tỷ lệ tỉnh bị cảnh báo và số chuỗi từng fold. Các cửa sổ chồng không được coi là hàng nghìn người độc lập. Nếu gom video được A xác minh, báo thêm kết quả video, tách rõ khỏi kết quả chuỗi.

**Đáng cân nhắc chuyển tiếp** khi GRU tăng macro-F1 trung bình ít nhất0,03 so với logistic ở cả hai seed và mức trung gian/cao bị thành tỉnh không tăng; đồng thời báo số fold tăng/giảm. Đây là tiêu chí sàng lọc, không tự chứng minh lợi ích đến riêng từ thứ tự thời gian vì kiến trúc hai bộ khác nhau.

Dù C đạt cũng **không tự fine-tune UTA→DROZY trong lượt này**: còn khác đơn vị 30 lần chớp/30 giây, chuẩn hóa theo video tỉnh biết trước, tốc độ đo và nhãn. Sol phải chỉ ra một cách chuyển cụ thể, cần dữ liệu gì và lợi ích dự kiến; Astra chốt là đề xuất, chưa phải đã hiệu quả. Chưa tải thêm toàn bộ video; nếu cần nguồn thô, chỉ liệt kê phần tối thiểu, URL, dung lượng và lý do ở kế hoạch tiếp.

## 8. Kiểm và kết thúc

Ngân sách dự kiến tối đa 2 MRL + 12 B2 + 15 UTA =29 lượt mới; trần34 bao gồm tối đa5 lượt khắc phục lỗi kỹ thuật, không tính lượt dự đoán. Lỗi kỹ thuật phải lưu traceback/nguyên nhân và chốt sửa một điểm; sửa hợp đồng dữ liệu/kiến trúc là thay thí nghiệm, không dùng lý do này để mở rộng ngầm. Không chạy lại lượt đã xong và khớp hash.

Sol viết `sol/TONG_HOP.md`: giữ nguồn nào, đạt/không đạt ở bước nào, sửa ai và làm hỏng đâu, điều chưa biết, một bước tiếp đáng làm nhất hoặc dừng. Không chép lại log.

Astra viết `astra/KET_LUAN.md`, kiểm dự đoán tính lại số, mã người/phân chia, nạp lại model và một ít đầu vào đủ xác nhận. Khi đạt một hướng, chỉ gọi ứng viên nghiên cứu; chưa thay mốc, chưa khẳng định chạy trên bo. Không mở người1. Không đòi người dùng chấm lại hàng loạt; nếu thiếu nhãn mắt thật để giải thích lỗi, liệt kê tối đa8 trường hợp đã chuẩn bị sẵn và nói rõ cần duyệt gì, chưa tự gán chúng thành nhãn người.

Cập nhật README phần kết quả bằng số đã đo và dẫn file; giữ lịch sử âm tính. Trả lời tiếng Việt: tải được gì, đã học gì, mức bỏ sót/báo nhầm ra sao, nguồn nào giúp thật, bước tiếp có đáng làm không. Bảng MRL/UTA/O phải tách riêng vì đo các đáp án khác nhau. Nếu không hướng nào đạt thì dừng và nêu nguyên nhân được bằng chứng hỗ trợ; không tự sinh thêm hoặc bắt đầu huấn luyện lớn.
