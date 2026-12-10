# Kết quả so sánh dự báo dựa trên Massoz với camera36

**Đã chạy xong cả 13 lượt giữ riêng người cho mỗi nhánh.** Đây là hai biến thể dự báo **dựa trên Massoz**, đã đổi đầu ra sang phản ứng chậm trong 30–60 giây tiếp theo; không phải tái hiện nguyên bản bài năm 2018.

## 1. Kết quả chính để đưa vào quyển

Cùng **215 thời điểm, 13 người, 29 phiên**: 47 khoảng chậm, 168 không chậm, 18 mới chuyển chậm. Cả ba cách học và chấm trên cùng danh sách.

Ví dụ: tại giây 300, mô hình chỉ xem camera từ giây 180 đến trước giây 300, rồi dự báo phản ứng trong khoảng giây 330 đến trước giây 360. “Mới chuyển chậm” nghĩa là trung bình phản ứng trong 60 giây trước thời điểm dự báo dưới 450 mili giây, nhưng trung bình của khoảng tương lai từ 450 mili giây trở lên; không phải nhãn xác nhận bắt đầu ngủ.

| Cách làm | Phát hiện chậm | Báo nhầm | Mới chuyển chậm | AUC | Độ đúng cân bằng |
|---|---:|---:|---:|---:|---:|
| Camera 36 số | 24/47 (51,1%) | 27/168 (16,1%) | 5/18 (27,8%) | 0.677 | 67,5% |
| Massoz-inspired — điểm mí dự án | 16/47 (34,0%) | 16/168 (9,5%) | 1/18 (5,6%) | 0.599 | 62,3% |
| Massoz-inspired — chuỗi tác giả | 28/47 (59,6%) | 35/168 (20,8%) | 7/18 (38,9%) | 0.750 | 69,4% |

**Đọc trực tiếp kết quả:** nhánh điểm mí phát hiện ít hơn camera 8 khoảng chậm, đồng thời báo nhầm ít hơn 11 khoảng không chậm. Nhánh chuỗi tác giả phát hiện thêm 4 khoảng chậm và thêm 2 khoảng mới chuyển chậm, nhưng tăng 8 báo nhầm. Vì vậy không thể chỉ nhìn số phát hiện cao nhất để chọn bên tốt nhất.

Phát hiện chậm càng cao càng tốt; báo nhầm càng thấp càng tốt. AUC là khả năng xếp khoảng chậm có điểm nguy cơ cao hơn khoảng không chậm; 0,5 tương đương không phân biệt được. Độ đúng cân bằng là trung bình tỷ lệ phát hiện chậm và tỷ lệ nhận đúng không chậm.

Mỗi tỷ lệ tính trên **khoảng thời gian**, không phải số người. Quy tắc báo nhầm ≤20% chỉ dùng chọn ngưỡng từ người ở vòng trong; tỷ lệ báo nhầm trên người được chấm có thể cao hơn 20%. Không chỉnh ngưỡng sau khi thấy điểm của người đó.

Khoảng bất định 95% bên dưới ước lượng độ dao động khi lấy lại nhóm người từ 13 người hiện có. Nếu khoảng chênh lệch chứa 0, dữ liệu chưa loại trừ khả năng không có ưu thế; điều đó cũng không chứng minh hai cách làm bằng nhau.

**Chưa xác lập bên nào tốt hơn ổn định: khoảng bất định của chênh lệch độ đúng cân bằng còn chứa 0.** Chênh lệch độ đúng cân bằng của nhánh điểm mí so với camera là -5,2 điểm phần trăm, khoảng bất định 95% [-15,0; +4,3].

Về chuyển trạng thái: camera phát hiện 5/18; nhánh điểm mí 1/18; nhánh chuỗi tác giả 7/18. Đây là con số cần tách riêng khi nói về báo trước, vì phát hiện tình trạng chậm kéo dài dễ bị hiểu thành dự báo khởi phát.

Riêng nhánh điểm mí, chênh lệch phát hiện mới chuyển chậm so với camera là -22,2 điểm phần trăm, khoảng bất định 95% [-38,9; -7,1]. Khoảng này nằm dưới 0 trong phép lấy lại theo người hiện tại: kết quả về chuyển trạng thái của nhánh này thấp hơn camera trong lượt thử này. Chưa tách được nguyên nhân do bộ đo mí, biểu diễn hay cách học.

Nhánh chuỗi tác giả có độ đúng cân bằng cao hơn camera +1,9 điểm phần trăm, nhưng khoảng [-11,7; +15,2] còn chứa 0; **chưa chứng minh cải thiện ổn định**. Trong những lần phát hiện chậm đúng, 19/24 của camera, 15/16 của nhánh điểm mí và 21/28 của chuỗi tác giả thuộc nhóm đã chậm từ trước. Khả năng dự báo chuyển trạng thái vẫn là hạn chế cần nêu rõ.

## 2. Hai nhánh Massoz khác nhau ở đâu?

- **Điểm mí dự án:** dùng khoảng cách giữa các điểm mí trên–dưới và cấu trúc nhiều thang Massoz. Các quan sát hợp lệ truy được về khung nguồn; đã kiểm không lấy khung sau thời điểm dự báo. Phần thiếu được điền bằng trung bình từ nhóm học. Bộ đo hình học còn thô, không phải bộ hồi quy khoảng cách mí bằng ảnh của Massoz.
- **Chuỗi tác giả:** dùng đúng chuỗi khoảng cách mí được công bố, đã ghép phiên bằng nội dung tệp phản ứng trùng hoàn toàn. Tuy nhiên chưa xác minh được thời gian nguồn của từng giá trị và danh tính từng người đã học trong bộ đọc mí. Kết quả này là đối chiếu bổ sung trên biểu diễn xử lý sẵn, chưa đủ chứng minh toàn hệ thống chỉ nhận quá khứ hoặc chưa từng học ảnh của người chấm.

Hai nhánh đều dùng 120 giây lịch sử, hai đoạn 60 giây qua chung bộ trích, và một đầu dự báo tương lai. Có hiệu chỉnh từ quá khứ cá nhân. Chỉ một cấu hình và một quy tắc khởi tạo, tối đa 60 vòng học; số vòng cuối chọn từ người vòng trong. Không chọn cấu hình theo điểm của người chấm.

Thực tế sử dụng giới hạn học: Massoz-inspired — điểm mí dự án: 0/39 lượt bên trong chạm giới hạn 60 vòng; Massoz-inspired — chuỗi tác giả: 0/39 lượt bên trong chạm giới hạn 60 vòng. “Chạm giới hạn” nghĩa là lượt đó đã chạy tới số vòng tối đa; không tự coi mô hình đã học đủ hoặc lấy điểm chấm để tăng số vòng. [Số vòng học đã dùng](training_budget.csv).

| Thành phần | Massoz 2018 nguyên bản | Biến thể đã chạy trong đồ án |
|---|---|---|
| Câu hỏi | Phân loại mức buồn ngủ ở bốn thang quanh hiện tại | Dự báo phản ứng chậm trong 30–60 giây tiếp theo |
| Chuỗi đầu vào | 60 giây khoảng cách mí | 120 giây, chia hai đoạn 60 giây |
| Nhãn khi chấm | Phản ứng đã chuẩn hóa; bỏ vùng không rõ 400–500 mili giây | Trung bình phản ứng thô ≥450 mili giây; giữ vùng gần ngưỡng |
| Chia người | 29 người; mỗi lượt 23 học, 5 chọn mô hình, 1 chấm | 13 người; mỗi lượt 12 dùng cho học/chọn bên trong, 1 chấm |
| Ý nghĩa phép so | Kết quả công bố của bài gốc | So các cách làm trên cùng dữ liệu và đích tương lai của đồ án |

Đối chiếu nội dung tệp phản ứng đã xác minh 36/36 phiên DROZY tương ứng với kho tác giả, bao gồm đủ 29 phiên đang dùng. Đây là bằng chứng mạnh hơn việc chỉ thấy cùng tên bộ dữ liệu; không có nghĩa mọi phiên bản nhãn và bộ xử lý đầu vào giống nhau. [Ánh xạ phiên](../development_session_mapping.json).

## 3. Kết luận có thể dùng

> Trên cùng 215 thời điểm đủ đầu vào thuộc 13 người, camera 36 đặc trưng phát hiện 24/47 khoảng phản ứng chậm, báo nhầm 27/168 khoảng không chậm và phát hiện 5/18 khoảng mới chuyển chậm. Biến thể dự báo dựa trên Massoz dùng khoảng cách từ điểm mí đạt các số tương ứng 16/47, 16/168 và 1/18. Chưa xác lập bên nào tốt hơn ổn định: khoảng bất định của chênh lệch độ đúng cân bằng còn chứa 0. Phép đối chiếu bổ sung dùng chuỗi mí do tác giả phát hành đạt 28/47, 35/168 và 7/18, nhưng còn giới hạn về khả năng truy vết thời gian và nguồn học của bộ đọc mí. Các kết quả phản ánh những biến thể dự báo trong điều kiện nghiên cứu hiện tại, chưa cho phép khẳng định hơn hoặc kém phương pháp Massoz nguyên bản.

Hai mẫu F30_6-1_t480 và F30_6-1_t540 không đạt quy tắc mất chuỗi tối đa 2 giây đã khóa; cả hai đều không chậm. Vì học lại camera trên tập 215, không thay số này vào bảng cũ 217 mẫu mà bỏ chú thích. Giữ bảng cũ cho nghiên cứu học từ thầy và bảng này cho phép so Massoz.

**Cách đưa vào quyển:** đặt bảng ba nhánh này ở mục “So sánh với biến thể dựa trên Massoz”; dùng phát hiện chậm, báo nhầm và mới chuyển chậm làm ba con số dễ đọc, kèm độ đúng cân bằng và khoảng bất định. Các bảng từng người, trong từng phiên và đồng bộ nghiêm để ở phần phân tích hoặc phụ lục. Phép so này không có nhánh học từ thầy nên tự nó không thay đổi kết luận về lợi ích của thầy ở bảng cũ.

13 người đã được dùng phát triển nhiều lần; chưa phải xác nhận độc lập. Bộ điểm mắt chỉ được máy kiểm ảnh, chưa có nhãn mí do người thật duyệt. Không kết luận ngủ sinh lý, khả năng cảnh báo lái xe thực tế, hoặc kiến trúc nào tối ưu.

## 4. Chênh lệch và kiểm tra

Khoảng bất định 95% lấy lại nguyên người 10.000 lần, giữ hai mô hình ghép cặp trên cùng mẫu. Đơn vị bảng sau là **điểm phần trăm**; chênh lệch báo nhầm dương là bất lợi. Đây là độ bất định của dự báo đã lưu, chưa bao gồm việc học lại hay thay khởi tạo.

| Nhánh so với camera36 | Chỉ số | Chênh lệch | Khoảng bất định 95% |
|---|---|---:|---:|
| Massoz-inspired — điểm mí dự án | độ đúng cân bằng | -5,2 | [-15,0; +4,3] |
| Massoz-inspired — điểm mí dự án | phát hiện chậm | -17,0 | [-34,7; +0,0] |
| Massoz-inspired — điểm mí dự án | báo nhầm | -6,5 | [-17,6; +5,9] |
| Massoz-inspired — điểm mí dự án | phát hiện mới chuyển chậm | -22,2 | [-38,9; -7,1] |
| Massoz-inspired — chuỗi tác giả | độ đúng cân bằng | +1,9 | [-11,7; +15,2] |
| Massoz-inspired — chuỗi tác giả | phát hiện chậm | +8,5 | [-18,6; +36,4] |
| Massoz-inspired — chuỗi tác giả | báo nhầm | +4,8 | [-5,9; +16,8] |
| Massoz-inspired — chuỗi tác giả | phát hiện mới chuyển chậm | +11,1 | [-20,0; +42,9] |

Phân tích phụ trên giao với tập đạt đồng bộ nghiêm cũ:

| Cách làm | Phát hiện chậm | Báo nhầm | Mới chuyển chậm |
|---|---:|---:|---:|
| Camera 36 số | 11/26 | 27/161 | 3/14 |
| Massoz-inspired — điểm mí dự án | 5/26 | 14/161 | 0/14 |
| Massoz-inspired — chuỗi tác giả | 7/26 | 37/161 | 3/14 |

Phân tích phụ này giữ mô hình đã học trên 215 mẫu, chọn ngưỡng bằng các hàng đạt đồng bộ ở vòng trong và chỉ chấm các hàng đạt đồng bộ ngoài. Không phải thí nghiệm học lại sau khi lọc đồng bộ.

Trong 13 phiên có cả khoảng chậm và không chậm, AUC được tính riêng từng phiên rồi lấy trung bình là 0.651 cho camera, 0.534 cho điểm mí và 0.646 cho chuỗi tác giả. Vì vậy điểm AUC gộp cao hơn của chuỗi tác giả chưa đồng nghĩa theo dõi biến động trong cùng phiên tốt hơn camera. [Kết quả trong từng phiên](within_session.csv) · [Chia theo trạng thái trước đó](transitions.csv).

Kiểm tra cuối: tái nạp và đối chiếu 26 mô hình mạng đã lưu; kiểm 117 phạm vi chia người bên trong; kiểm mốc tham chiếu cá nhân cho 217 thời điểm; 742 tệp nguồn/kết quả cũ không đổi.

[Giao thức và khác biệt so với bài](GIAO_THUC_DA_KHOA.md) · [Kết quả từng người](by_person.csv) · [Khoảng chênh](paired_differences.csv) · [Kiểm tra cuối](final_verification.json).

![Ba chỉ số chính cùng khoảng bất định theo người](comparison.png)

[Biểu đồ để chèn quyển, dạng PDF](comparison.pdf).

## 5. Phần thiếu đã xử lý và giới hạn còn lại

- Đã tạo đầu vào khoảng cách từ điểm mí có mốc nguồn, kiểm 217 lần cắt bỏ dữ liệu tương lai, đối chiếu lại 48 ảnh, khóa quy tắc mất dữ liệu và học/chấm cùng tập. Nhận xét ảnh vẫn là của máy.
- Đã học lại camera và hai nhánh dựa trên Massoz. Bộ điều phối ban đầu gặp lỗi đặt lại luồng PyTorch khi tái dùng tiến trình; các người còn thiếu được chạy trong tiến trình riêng, giữ nguyên mã học, dữ liệu, cấu hình và quy tắc khởi tạo. [Ghi nhận thực thi](EXECUTION_NOTE.md).
- Đối chứng bỏ mẫu tương đương (C) trong kiểm tra đồng bộ vẫn không có nhóm ghép đầy đủ về số mẫu chậm, người và phiên. Cho phép huấn luyện không khắc phục thiếu hụt dữ liệu này; không ép tạo một đối chứng lệch rồi quy nguyên nhân cho đồng bộ. [Kiểm chứng A/B và khả năng ghép C](../../massoz_precomparison_audit_20261210_run01/BAO_CAO_BO_SUNG.md).
- Chưa xác minh toàn bộ cách tạo chuỗi mí tác giả, chưa phục hồi đầy đủ chuẩn hóa bộ đọc ảnh nguyên bản, chưa có người mới độc lập. Các điểm này giới hạn phạm vi kết luận, không được đánh dấu đã hoàn tất.

Các tài liệu `TRANG_THAI_SO_SANH.md`, `VIET_QUYEN_TRUOC.md` ở thư mục cha và báo cáo kiểm chứng cũ phản ánh thời điểm trước huấn luyện; trạng thái thực nghiệm hiện hành nằm trong báo cáo này và [training_completion.json](training_completion.json).

Nguồn phương pháp: [Massoz, Verly và Van Droogenbroeck (2018), *Multi-Timescale Drowsiness Characterization Based on a Video of a Driver’s Face*](https://pmc.ncbi.nlm.nih.gov/articles/PMC6165048/). Không đặt độ đúng 94,22% của bài gốc cạnh các tỷ lệ phát hiện trên đây để kết luận hơn/kém.
