# Kế hoạch so sánh công bằng các phương án chỉ camera trên PC và ESP32-P4

Ngày lập: **30/11/2026**. Trạng thái: **kế hoạch, chưa thực hiện các phép thử mới trong tài liệu này**.

## 1. Việc cần làm trước mắt và kết quả muốn nhận

Mục tiêu là chọn **một cấu hình thực dụng cho PC và một cấu hình thực dụng cho ESP32-P4**, bằng kết quả trên cùng dữ liệu, cùng nhãn và phép đo toàn hệ thống. Hai cấu hình có thể khác nhau. Cũng có thể một cấu hình ghép thành phần của cả hai bên tốt hơn từng hệ gốc.

**Tạm gác toàn bộ EEG/EOG, thầy–trò sinh lý và tải thêm dữ liệu điện não.** PVT vẫn được dùng làm nhãn khi nghiên cứu phản xạ theo phút; mô hình khi chạy chỉ nhận camera. Không cần EEG để thực hiện kế hoạch này.

Thứ tự thực hiện:

1. Khóa mã, mô hình, dữ liệu, quy tắc chấm và ngân sách thử; dựng bộ chạy chung.
2. Chạy lại hệ gốc trên dữ liệu phát triển để xác nhận đã nạp đúng; đo sớm chương trình trên bo làm mốc tốc độ/bộ nhớ.
3. Hoàn tất hai seed MRL còn thiếu; máy kiểm kê và tái sử dụng nhãn video cũ, chỉ lập danh sách cần người bổ sung nếu thực sự thiếu.
4. So đọc mắt và cảnh báo sự kiện; chọn tối đa hai bộ đọc mắt đi tiếp.
5. So các cách ước lượng KSS và phản xạ theo phút với đầu vào chung; thử nền cá nhân riêng.
6. Ghép tối đa ba hệ hoàn chỉnh trên PC; đưa tối đa hai ứng viên nhẹ lên ESP.
7. Khóa ứng viên mỗi nền tảng rồi kiểm trên người/video mới; ghi rõ nếu chưa có tập mới.

**Không chọn sẵn ResNet18, mạng chuỗi của mình hay logistic của Phong làm người thắng.** Nếu phương án đơn giản đủ tốt và nhẹ hơn, chọn phương án đơn giản. Nếu chưa có bằng chứng phân biệt, báo “chưa phân định” thay vì ép chọn một kết luận khoa học.

## 2. Những gì đã có, cần dùng lại

| Nguồn | Trạng thái được xác minh | Vai trò trong vòng mới |
|---|---|---|
| Repo Phong, nhánh `kss-training`, commit `300090bf8e11ab93a9eca62be5e86cc02af29079` | Đã đọc mã KSS và chương trình ESP | Mốc nguồn của phía Phong; không tự đổi sang bản mới giữa phép so |
| Bản mình v2.1, `release/v2-p6-final-lock`, commit `55092bfac3bf57eed15f8ef4aa9d00eb3dcb4090` | Có báo cáo, mã và kết quả đã lưu | Mốc camera toàn mặt, KSS phụ, cách chia người |
| Bản mình v3.2 ngày 28/11 | Có phép so camera và mục tiêu phụ phản xạ trên 244 phút | Tận dụng bộ chạy/kiểm tra; không chạy lại các nhánh EEG |
| MRL ngày 29/11, `results.zip` | CNN64 v3 và ResNet18 IR96 đã chạy seed 11; chỉ có TRAIN/VAL | Giữ seed 11, chạy thêm 29/47; không học lại chỉ để có điểm đẹp hơn |
| Kiểm tra ngày 30/11 | 21 mã băm khớp; tính lại toàn bộ 19.875 dự đoán VAL; nạp chạy mẫu trên PC khớp quyết định | Bằng chứng tệp tải về dùng được; chưa thay cho đánh giá video |
| Gói duyệt C/A/B và công cụ duyệt | Có dữ liệu và hướng dẫn; trạng thái nhãn thực tế phải kiểm kê lại ở bước đầu | Dùng phần đã chấm; không tự ghi “đã duyệt” cho phần còn trống |

Đường dẫn kiểm tra: [hồ sơ đối chiếu](ir_eeg_poc/outputs/comparison_audit_20261130/audit_manifest.json), [kết quả MRL tính lại](ir_eeg_poc/outputs/comparison_audit_20261130/mrl_audit_results.json), [báo cáo v2.1 được lưu riêng](ir_eeg_poc/outputs/comparison_audit_20261130/user_v2_snapshot/FINAL_REPORT_V2.md), [báo cáo v3.2](ir_eeg_poc/outputs/v3_2_pc_first_20261128/REPORT_V32_EXECUTION.md), [hướng dẫn duyệt](HUONG_DAN_DUYET_VIDEO_IR.md).

Tài liệu này thay **thứ tự ưu tiên công việc tiếp theo** của v3.3 cho phạm vi so sánh camera. Không sửa kết quả lịch sử, nhãn gốc hay tự gộp nhánh Git. Các mốc ±8%, 87%, 0,8186… chỉ là số lịch sử có điều kiện; không dùng làm bảng thắng/thua mới.

## 3. Bốn bài toán phải được chấm riêng

| Bài toán | Nhãn đúng là gì? | Đơn vị chấm | Vai trò |
|---|---|---|---|
| A — Mắt mở/nhắm | Trạng thái mắt ở ảnh, có trạng thái không rõ trên dữ liệu tự duyệt | Ảnh mắt | Kiểm bộ đọc mắt; MRL phục vụ bài này |
| B — Cảnh báo sự kiện | Người quan sát đánh dấu thời điểm nhắm dài, đầu gục–ngẩng; miệng/ngáp tách riêng | Sự kiện và giờ video | **Ưu tiên để chọn hệ dùng thật** |
| C — KSS | Mức buồn ngủ tự báo 1–9 của người tham gia cho cả phiên | Phiên | So đúng mục tiêu gốc của Phong |
| D — Phản xạ theo phút | RT, tức thời gian từ kích thích đến lúc bấm nút; nhãn chính `mean RT >= 450 ms` | Phút không chồng lấn | So đúng mục tiêu camera hiện tại của mình |

Mắt nhắm ở một ảnh không phải nhãn buồn ngủ. KSS thấp không bảo đảm không có nhắm mắt dài. PVT chậm không đồng nghĩa đang ngủ. KSS và PVT không được dùng tự động gán nhãn mắt/gật đầu.

Vòng chính **đánh giá trạng thái vừa quan sát**, không hứa dự báo tương lai. Dự báo trước 30–60 giây chỉ mở thành đề bài riêng sau khi có hệ đánh giá hiện tại tốt và dữ liệu đủ phù hợp; không đưa vào ngân sách vòng này.

## 4. Hai kiểu so sánh để không thiên vị hệ nào

### 4.1. So thuật toán trên cùng đầu vào

Giữ cùng ảnh nguồn, điểm mặt, mốc thời gian và danh sách mẫu. Chỉ thay một thành phần đang xét, ví dụ bộ đọc mắt hoặc bộ phân loại KSS.

- Khi so bộ đọc mắt: dùng cùng vùng mắt hình học từ cùng khung. Mỗi mô hình vẫn được đổi kích thước, chuẩn hóa và số kênh theo đúng cách nó đã học. Ép mọi mô hình về cùng một tiền xử lý sai sẽ không công bằng.
- Khi so bộ suy luận theo phút/phiên: dùng cùng luồng camera nguồn và cùng bộ đọc mắt đã khóa. Mỗi cách được tạo đặc trưng riêng, nhưng không được nhận thêm thời gian tương lai hoặc nhãn.
- Thay bộ mắt thì trích lại đặc trưng và học lại các bộ phân loại phía sau trên tập học. Không cắm xác suất bộ mới vào bộ KSS cũ rồi coi đó là phép đánh giá mô hình mới hoàn chỉnh.

### 4.2. So toàn bộ hệ thống thực tế

Giữ nguyên các thành phần gốc của từng hệ, rồi đo từ nhận ảnh đến quyết định/còi báo. Báo chất lượng, độ trễ, thời gian mất dịch vụ, bộ nhớ và tốc độ thực.

**Khác biệt đã biết phải ghi rõ:** Python KSS của Phong dùng YuNet, nhưng chương trình trên ESP dùng `HumanFaceDetect` MSR+MNP. Phần của mình dùng các cấu hình trích xuất khác về nhịp lấy mẫu/ngưỡng tìm mặt. Không gọi chúng là “cùng toàn bộ pipeline”. Pipeline nghĩa là chuỗi các bước xử lý từ ảnh đến cảnh báo.

Hai bảng trả lời hai câu khác nhau: thuật toán nào tận dụng cùng thông tin tốt hơn; và gói triển khai nào thực tế tốt hơn. Không lấy kết quả bảng này thay cho bảng kia.

### 4.3. Phân biệt chương trình ESP đã có với các phương án nghiên cứu trên PC

**Bổ sung theo câu hỏi người dùng:** Phong có chuỗi camera → tìm mặt → điểm mặt → đọc mắt/miệng → luật thời gian → loa trên ESP32-P4. Đây là chương trình cảnh báo sự kiện hoàn chỉnh về mặt mã nguồn đã kiểm, không đồng nghĩa mọi mô hình KSS/thầy–trò trong repo đã tích hợp lên bo. Chưa chạy lại trên bo trong lượt kiểm này; tốc độ ghi trong README là số phía tác giả báo cáo.

| Phương án | Đường xử lý đã thấy trong nguồn/kết quả | Trạng thái đối với chương trình ESP gốc |
|---|---|---|
| Phong: cảnh báo mắt/ngáp | Camera OV5647 → `HumanFaceDetect` MSR+MNP → PFLD → `open_closed_eye`/miệng → hiệu chuẩn 3 giây → luật nhắm 0,8 giây/ngáp 1,5 giây → loa | Có mã triển khai trên ESP; giữ làm mốc nguyên bản, cần đo lại |
| Phong: KSS logistic/MIL và trò học từ thầy | Video DROZY → Python dùng YuNet/PFLD/bộ mắt → thống kê cửa sổ → phân loại KSS | Đã thử ngoại tuyến trên PC; README KSS còn liệt kê đưa logistic lên firmware là việc tiếp theo. Chưa có bằng chứng toàn nhánh này chạy trên bo ở bản nguồn đã kiểm |
| Mình: camera v2.1/v3.2, S-eye/S2/S3/S4 | Trích thông tin camera → đặc trưng/chuỗi → phân loại theo phút hoặc phiên | Có thử nghiệm PC; chưa chứng minh dùng nguyên chuỗi ESP của Phong hoặc đã chạy toàn hệ trên bo |
| Mình: CNN64/ResNet18 MRL | Ảnh mắt đã cắt → xác suất mắt mở/nhắm | Là một thành phần đọc mắt; điểm MRL chưa chứng minh tìm mặt, cắt mắt, cảnh báo hoặc tốc độ toàn hệ |
| Hệ ghép dự kiến | Nền chương trình ESP của Phong + bộ mắt hoặc tầng trạng thái được chọn | Là ứng viên mới cần tích hợp và kiểm, không được ghi thành kết quả đã có |

**Ba phép so bổ sung cho phần triển khai, dùng lại ứng viên trong ngân sách hiện có:**

1. **Giữ mốc nguyên bản:** đo chương trình ESP của Phong với đúng mô hình, ngưỡng, hiệu chuẩn và lịch chạy gốc. Không sửa ngầm mốc để giống hệ mình. Bản PC thay bộ tìm mặt chỉ được gọi là bản chuyển sang PC, không gọi là tái lập chính xác toàn bộ ESP.
2. **Dùng chung nền chương trình ESP:** giữ camera, định dạng ảnh, bộ tìm mặt, PFLD, vùng cắt hình học, lịch xử lý, xử lý mất mặt và loa. Trước tiên chỉ thay E0 bằng bộ mắt nhẹ đã chọn; sau đó mới thử thêm tầng trạng thái đủ điều kiện. Tiền xử lý riêng từng mô hình vẫn phải đúng cách nó đã học. Mỗi lần thay có cấu hình/mã phiên bản và đo cả chất lượng lẫn tài nguyên. Như vậy biết thay thành phần nào giúp, thay vì cộng nhiều thay đổi rồi quy công cho một mạng.
3. **So gói tối ưu từng nền tảng:** PC được dùng cấu hình phù hợp PC, ESP được dùng cấu hình phù hợp ESP. Không ép mọi ứng viên dùng nguyên nền ESP nếu điều đó làm mất lợi thế hợp lệ trên PC; báo bảng riêng với phép dùng chung nền ở trên.

Trước khi gọi một nhánh là “đã triển khai trên ESP”, phải chạy được toàn bộ: trích đúng đặc trưng → lưu lịch sử → chuẩn hóa bằng tham số đã học → dự đoán → quy tắc hiển thị/cảnh báo. Xuất được trọng số logistic sang C chưa đủ. Trên dữ liệu phát lại có cặp, kiểm cả đặc trưng trung gian và quyết định PC–ESP; khác biệt do bộ tìm mặt, cắt/đổi màu ảnh, số học INT8, lấy mẫu hoặc thiếu khung phải có ghi nhận. Nếu phải sửa đặc trưng, học lại theo đúng đầu vào triển khai trên phần học; kiểm cuối không dùng để sửa.

**Hai điểm dễ làm sai kết luận:**

- Hiệu chuẩn mắt/miệng 3 giây của chương trình ESP khác việc lấy nền KSS khoảng 2 phút đầu. Không coi đã có bước thứ nhất là đã có bước thứ hai; thời gian chờ và điều kiện người mới đều được chấm.
- Mốc gốc báo nhắm sau 0,8 giây, kế hoạch chọn sự kiện mục tiêu từ 1,2 giây. Giữ bảng vận hành gốc riêng; phép so thành phần dùng cùng luật thời gian đã khóa, và bảng chọn hệ so tại cùng mức báo sai trên cùng định nghĩa sự kiện. Báo riêng nhắm 0,8–1,2 giây để tránh biến khác biệt mục tiêu thành lỗi bộ đọc mắt. Không chỉnh ngưỡng bằng tập kiểm.

EAR còn có thể tham gia kiểm tra hiệu chuẩn hoặc nhánh dự phòng trong chương trình ESP, dù mắt được đọc bằng mạng ảnh. Khi triển khai ứng viên bỏ EAR theo mục 6.3, phải kiểm cả các đường phụ này; bỏ hai cột EAR khỏi bộ KSS chưa có nghĩa toàn hệ không dùng EAR. Chỉ mở phép đo ảnh hưởng EAR toàn chương trình nếu triển khai bản bỏ EAR, không tự nhân toàn bộ ma trận thử.

Đầu ra P0/P1 bổ sung: `pipeline_inventory.csv` liệt kê mỗi ứng viên, từng bước xử lý, nền tảng và bằng chứng đã chạy; `deployment_parity_report.json` ghi so khớp PC–ESP và các sai khác chưa giải quyết. P6 chỉ đánh dấu “đã đo trên ESP” khi có nhật ký bo thật; nếu chưa có thiết bị thì ghi “chưa đo”. Các phép này tận dụng video/nhãn cũ và không tự tạo yêu cầu đánh nhãn lại.

## 5. Dữ liệu và cách tách người

### 5.1. MRL — dùng đúng phần sạch, không chia lại để kiếm điểm

- Giữ 26 người TRAIN, 6 người VAL, 5 người TEST hiện có. TRAIN học trọng số; VAL chọn cấu hình/ngưỡng; TEST kiểm sau khi khóa.
- Số hiện có: 59.725 ảnh TRAIN, 19.875 VAL, 5.227 TEST sau lọc. Dùng mã ảnh cụ thể để đối chiếu, không chỉ đối chiếu tổng số.
- TEST đã được xem trong lịch sử. Kết quả mới trên TEST là kiểm ngoài tập chọn của lượt này, **không phải một tập kiểm hoàn toàn mới**.
- Kiểm nguồn học của `open_closed_eye` có sẵn. Nếu không biết ảnh/người MRL nào đã tham gia huấn luyện mô hình đó, dòng MRL của nó phải ghi **chưa chứng minh tách khỏi tập học gốc**. Không dùng MRL một mình để tuyên bố mô hình ấy thắng/thua về tổng quát hóa.
- Không huấn luyện thêm hoặc chỉnh ngưỡng sau khi xem TEST trong vòng này. Nếu sửa, tạo phiên bản phát triển mới và giữ nguyên dấu vết lần đã xem.

### 5.2. DROZY — camera được dùng cả phiên không đạt đồng bộ EEG

- Phát triển trên người 2–14 như vòng hiện tại, dự kiến 33 phiên. Người 1 không đưa vào chọn cấu hình; người này đã được xem trước đây nên không gọi là kiểm mới.
- Bài KSS chính: giữ cả KSS=6, chia `<=5` và `>=6` giống Phong. Bài ba mức `<=4 / 5–7 / 8–9` là phụ, chỉ chấm các cấu hình cuối đã khóa. Quy tắc bỏ KSS=6 của mình chỉ giữ bảng phụ để nối lịch sử.
- Bài PVT chính: tập camera đủ điều kiện, dự kiến gần mốc 273 phút cũ. Tính lại từ dữ liệu, không ép số mẫu đúng 273 nếu quy tắc nguồn đổi. Tập 244 phút đồng bộ EEG chỉ dùng đối chiếu lịch sử.
- Bộ chọn mẫu dựa trên nhãn nguồn, thời gian và điều kiện chất lượng đã khóa, không phụ thuộc mô hình nào đang có điểm cao. Không loại phiên chỉ vì thiếu EEG.
- Mỗi vòng ngoài giữ toàn bộ một người để chấm. Phần người còn lại chia thành ba nhóm nội bộ để chọn cấu hình/ngưỡng. Đây là **kiểm tra chéo lồng nhau**: tách người dùng chọn mô hình khỏi người dùng chấm cuối lượt.
- Những phép lấy trung bình, chuẩn hóa, điền số thiếu, giảm chiều ảnh đều chỉ học từ phần TRAIN của đúng lượt. Các cửa sổ chồng nhau của một người không được rơi sang các tập khác nhau.

Đầu vào chung ngoại tuyến lấy theo dấu thời gian thật, mặc định 12 mẫu/giây để phù hợp cả video 15/30 khung/giây. Chọn khung tại hoặc trước mốc, không dùng khung tương lai. Khung quá cũ được đánh dấu thiếu; không sao chép một khung qua khoảng mất dài để tạo đủ độ phủ giả. Các kết quả nguyên bản 12/15 Hz vẫn lưu ở bảng tái lập riêng.

### 5.3. Video người duyệt và video mới

- Gói C 24 phút là dữ liệu thử quy trình chấm và tìm lỗi. Nếu dùng chỉnh thuật toán thì không gọi nó là tập kiểm kín.
- Kiểm kê nhãn đã có, nguồn người chấm, đoạn đã xem gợi ý máy, đoạn dùng chỉnh cấu hình. Giữ nhãn người riêng với nhãn máy đề xuất.
- Bổ sung video liên tục được lấy mẫu trước, gồm cả đoạn không có cảnh báo máy. Clip chỉ cắt quanh báo động dùng tìm lỗi, không dùng ước lượng tỷ lệ báo sai mỗi giờ trong sử dụng tự nhiên.
- Đợt thu kỹ thuật đầu có thể bắt đầu với 3–5 người ở trạng thái tỉnh, có/không kính, nhìn thẳng/quay đầu, nói/cười, cúi nhìn bàn phím và nhắm mắt chủ động khi ngồi an toàn. Đây là kiểm kỹ thuật, không phải nhãn buồn ngủ tự nhiên.
- Trước khi thu bộ kiểm cuối, ấn định người dành riêng và phạm vi điều kiện. Các đoạn của một người không được chia vào cả phát triển và kiểm cuối. Không coi một clip mới của người đã dùng học là người mới.
- Số người/giờ cần cho kết luận cuối được tính từ tần suất sự kiện và độ biến thiên đo ở đợt đầu; không hứa 3–5 người là đủ chứng minh dùng rộng rãi.
- Dữ liệu ngoài sẵn có như UTA chỉ dùng theo nhãn thật và miền ảnh của nó. Màu RGB khác hồng ngoại IR; nếu phải chấm sự kiện mới thì làm riêng, không đổi nhãn có sẵn thành nhãn sự kiện.

### 5.4. Ưu tiên dùng nhãn đã làm; máy đảm nhiệm phần lớn việc chuẩn bị

**Bổ sung theo yêu cầu người dùng:** không yêu cầu đánh nhãn lại toàn bộ video, không mặc định phải duyệt lại C → A/B vì bảng mới còn trống. Kiểm kê và ghép nhãn cũ trước mọi yêu cầu người dùng xem thêm. Các phép MRL, KSS, PVT và giữ/bỏ EAR tiếp tục bằng nhãn nguồn hiện có, không chờ hoàn thiện mọi nhãn sự kiện.

Các nguồn đã tìm thấy khi lập bổ sung:

- `outputs/assisted_review_20261108/user_review_20261109/receipt.json` có 38 xác nhận nhắm mắt, 18 bác bỏ gật đầu, 2 xác nhận ngáp và 1 bác bỏ ngáp theo hồ sơ lịch sử.
- `outputs/real_data_03_20261111_run02/review_receipt.json` ghi thêm 4 sự kiện mắt xác nhận và tổng hợp 44 sự kiện mắt xác nhận của lượt đó. **Không cộng 38 + 44**, vì tổng hợp đã gồm nhãn cũ; cần đối chiếu mã sự kiện để khử bản sao.
- Kho nhãn O và gói sau duyệt 18/11 cũng đã có. Nhãn O nói mức cảnh báo theo đoạn; không tự chuyển thành biên nhắm mắt. Nhãn ảnh mắt sinh được giữ riêng với video thật.
- Các bảng V3-0 kiểm tra hiện tại vẫn ghi chờ duyệt: C của người A/B, A, B mắt và B đầu. Đây là trạng thái của **bảng mới**, chưa chứng minh video nguồn chưa từng được người dùng xem/ghi nhãn ở nguồn khác.

Số trên là số ghi trong từng hồ sơ lịch sử, chưa phải số sự kiện cuối đủ điều kiện chấm mục tiêu >=1,2 giây. Cần kiểm loại sự kiện, thời lượng, hai mắt hay một mắt, người/phiên, biên thời gian và phạm vi đã xem.

| Việc | Máy/agent thực hiện | Người dùng cần làm |
|---|---|---|
| Tìm và hợp nhất nguồn | Đọc nhãn/cơ sở dữ liệu ở chế độ chỉ đọc, loại bản sao/sao lưu/thử phần mềm, đối chiếu nguồn video và mốc thời gian | Chỉ cung cấp vị trí khác nếu kho hiện tại không có bản đã chấm |
| Đưa nhãn cũ sang bộ chấm mới | Ghép theo video nguồn + thời gian/khung, giữ bản gốc và nguồn xác nhận; ghi xung đột, không tự ghi đè | Không chấm lại nhãn hợp lệ chỉ vì đổi tên clip/giao diện |
| Nhận xét sơ bộ | Agent có thể xem clip, đề xuất loại sự kiện/biên và chọn đoạn cần kiểm tra; lưu rõ `machine_proposal` | Có thể xác nhận/sửa đề xuất ở nhánh phát triển bằng ít thao tác |
| Chấm kết quả | Tự ghép cảnh báo với nhãn người, tính lỗi, độ trễ, độ phủ và bảng so | Không tự đếm lỗi hay điền bảng điểm |
| Phần thật sự thiếu | Cắt sẵn clip có ngữ cảnh, đưa đúng mục cần xác nhận, cho phép “không rõ/bỏ qua” | Chỉ xem phần còn thiếu, mâu thuẫn hoặc cần xác nhận biên |

Quy tắc bảo đảm nhãn dùng đúng:

- Nhãn người đã xác nhận giữ nguồn `human`/`human_assisted_review`; đề xuất mới của agent vẫn là máy cho đến khi có xác nhận thật. Không đổi nhãn máy thành nhãn người để hoàn tất kế hoạch.
- Có sự kiện nhắm mắt được xác nhận không có nghĩa phần thời gian còn lại đã được xem hết và không có sự kiện. Chỉ tính báo sai/giờ và tỷ lệ bắt đúng đầy đủ trên khoảng có hồ sơ duyệt liên tục phù hợp; các nhãn rời rạc vẫn dùng kiểm sự kiện đã biết và tìm lỗi.
- Nhãn mắt ở một khung, nhãn O và ghi chú “buồn ngủ” không tự cung cấp biên đóng/mở theo giây. Chỉ đề nghị bổ sung phần thông tin thiếu, không chấm lại cả clip.
- Nếu người dùng đã thấy đề xuất máy, lưu đó là duyệt có hỗ trợ; dùng được cho phát triển nhưng không gọi là chấm mù. Tập kiểm cuối muốn có chấm mù thì không hiển thị cảnh báo/nhãn đề xuất trước lượt chấm sạch.
- Danh sách bổ sung dùng phát triển ưu tiên tối đa khoảng 10–15 mục mỗi đợt, báo tổng thời lượng cần xem trước khi giao. Đây là giới hạn tải công việc, không cam kết đủ cho kết luận thống kê. Không bắt mở đợt tiếp theo để được chạy các phép so tự động.
- Nếu người dùng chưa muốn xem thêm, hoàn thành các phép có nhãn sẵn và ghi mức giới hạn cho đánh giá sự kiện. Không tự điền nhãn hoặc tuyên bố hệ đã đạt mức báo sai/giờ thấp khi thiếu thời gian duyệt liên tục.

Đầu ra bắt buộc trước khi giao thêm việc người dùng: `label_reuse_inventory.csv` (loại/nguồn/phạm vi nhãn), `label_reuse_mapping.csv` (mã cũ sang clip/thời gian mới), `label_conflicts.csv`, `minimal_human_review_queue.csv` và tổng thời lượng chưa được duyệt. Bản bổ sung kế hoạch này mới xác nhận có các nguồn nhãn lịch sử; **chưa hoàn thành hợp nhất hoặc xác định số clip thực sự cần xem thêm**.

## 6. Ma trận thử nghiệm có giới hạn

### 6.1. Bộ đọc mắt

| Mã | Ứng viên | Vai trò | Học mới trong vòng này |
|---|---|---|---|
| E0 | `open_closed_eye` hiện dùng, bản số thực và bản ESP hiện có | Mốc vận hành của Phong và đầu vào nhiều phép thử cũ của mình | Không |
| E1 | CNN64 v2 đã lưu | Mốc MRL cũ của mình | Không |
| E2 | CNN64 v3 | Ứng viên nhẹ | Thêm seed 29/47, giữ seed 11 |
| E3 | ResNet18 IR96 | Ứng viên PC | Thêm seed 29/47, giữ seed 11 |

Seed là mã khởi tạo ngẫu nhiên. Không chọn riêng seed tốt nhất bằng kết quả kiểm. Báo cả ba seed và độ dao động. Nếu triển khai một mô hình, chọn seed bằng quy tắc VAL đã khóa; nếu lấy trung bình ba mô hình, gọi rõ là **tổ hợp ba mô hình**, đo lại chi phí thực và so với tổ hợp tương ứng nếu có.

Giữ cấu hình MRL của lượt 29/11 cho hai seed bổ sung: dữ liệu sạch, kiến trúc, cách chọn vòng học và ngân sách vòng học. Có lỗi kỹ thuật thì sửa có phiên bản và chạy lại đủ các nhánh bị ảnh hưởng, không chỉ nhánh đang thua.

Sau bước này không mở thêm ConvNeXt hay mạng mới. Chỉ giữ tối đa hai bộ mắt cho thử tích hợp: một ứng viên PC và một ứng viên nhẹ. E0 vẫn là đối chứng bắt buộc khi chấm video.

### 6.2. Bộ suy luận KSS/phản xạ

Các mã sau là **ứng viên cần xây/đối chiếu**, không khẳng định đều đã có sẵn mã chạy chung.

| Mã | Thành phần | Bài chính | Câu hỏi |
|---|---|---|---|
| S0 | Ngưỡng tỷ lệ thời gian nhắm mắt, gọi là PERCLOS | KSS và PVT | Quy tắc đơn giản đã đủ chưa? |
| S-eye | 20 đặc trưng mắt của `run01` + logistic | PVT; KSS nếu học lại cùng nhãn | Mốc chỉ mắt của mình; kiểm phần tăng thực sự khi thêm toàn mặt |
| S1 | 22 thống kê của Phong + hồi quy logistic | KSS; học lại theo nhãn PVT ở bảng riêng | Cách nhẹ của Phong mạnh đến đâu trong cùng đề bài? |
| S2 | Chuỗi 24 kênh của mình, lấy trung bình và độ lệch chuẩn thành 48 số + logistic | KSS và PVT | Thông tin của mình có tốt mà không cần mạng chuỗi không? |
| S3 | Mạng camera 24 kênh, chỉ học phân loại | KSS và PVT | Học diễn biến theo thời gian có hơn S2 không? |
| S4 | Cùng mạng với S3, thêm mục tiêu học tốc độ phản xạ `1000/mean_RT_ms` | Chỉ PVT | Nhãn PVT liên tục giúp hơn chỉ phân loại không? |

Hồi quy logistic là bộ phân loại học trọng số cho các số đầu vào. Độ lệch chuẩn đo mức dao động. Mạng chuỗi đọc dãy số theo thời gian. Mục tiêu phụ ở S4 vẫn là nhãn phản xạ của **phần học**, không phải cảm biến đầu vào lúc chạy và không phải EEG.

- KSS: S1 dùng một vector trung bình phiên như ý tưởng gốc; S2/S3 cũng chỉ được chấm một kết quả mỗi phiên, trên cùng khoảng thời gian hợp lệ. Không nhân một nhãn phiên thành hàng trăm nhãn độc lập để tính cỡ mẫu.
- PVT: tất cả dùng cùng phút quan sát và cùng danh sách phản ứng; S1 được học lại bằng nhãn PVT. Không lấy mô hình KSS chưa học PVT đi đấu với mô hình đã học PVT rồi kết luận kiến trúc thua.
- Bản v2.1 `A_net` và v3.2 `A_reg` nguyên gốc được giữ làm mốc tái lập riêng. S3/S4 chỉ gọi là tái lập chúng nếu khớp đầy đủ kiến trúc, cách gộp, mục tiêu và tiền xử lý; nếu đổi thì ghi là ứng viên mới.
- Không chạy mọi tổ hợp E×S×nền ngay từ đầu. Vòng chính dùng E0 cố định; sau khi chọn tối đa hai cách S mới thử thay E bằng ứng viên mắt đã chọn. Nhờ vậy biết cải thiện đến từ bộ mắt hay bộ suy luận.
- Nhánh raw16 trên 247 đoạn nhãn O cũ giữ bảng lịch sử riêng. Nếu muốn chấm lại để nối lịch sử, dùng đúng nhãn O và danh sách đoạn cũ; không đặt điểm đó vào bảng thắng/thua KSS/PVT. Không mở thêm một chiến dịch học nhãn O trong vòng chính.
- Vector mô tả ảnh học được (**embedding**, ví dụ 128 số của ResNet18) là phép phụ cuối: chỉ thêm vào một ứng viên đã chọn. Nếu giảm về 8 hoặc 16 số bằng PCA — phép nén các chiều biến thiên — PCA chỉ được học trong TRAIN của từng lượt. Không mặc định embedding tốt vì mở/nhắm tốt.

### 6.3. Phép bắt buộc: EAR có giúp hay gây hại?

**Bổ sung ngày 30/11 từ câu hỏi ở side chat:** bảng S-eye so với toàn mặt chưa trả lời riêng đóng góp của EAR. Cần hai bản giống nhau, chỉ khác quyền nhận EAR và các thông tin tính từ EAR. Đây gọi là **phép loại bỏ thành phần (ablation)**.

**EAR (Eye Aspect Ratio)** là tỷ lệ độ mở dọc so với chiều ngang mắt, tính từ các điểm trên mí mắt. EAR nhỏ có thể do nhắm mắt, mắt vốn híp, góc nhìn hoặc sai số điểm mặt. Không mặc định EAR luôn có ích hoặc luôn gây hại.

| Bản | Thông tin được dùng | Câu hỏi |
|---|---|---|
| `EAR_ON` | Giữ EAR và toàn bộ đại lượng dẫn xuất như bản gốc | Mốc đầy đủ |
| `EAR_OFF` | Bỏ EAR và mọi thông tin dẫn xuất từ EAR; giữ các đầu vào camera khác | Khi không biết độ mở hình học EAR, chất lượng thay đổi thế nào? |

Phạm vi đầu tiên: áp dụng cho S3 và S4 trên bài PVT theo phút, E0 cố định, C0 không nền cá nhân. Với S1 của Phong, thực hiện cùng phép trên bài KSS nhị phân. Không nhân thêm mọi bộ mắt, chế độ nền hay bài ba mức ở vòng đầu.

**Cách bỏ đúng và giữ phép so công bằng:**

- Lập bảng nguồn gốc đặc trưng trước khi học. Trong mã 24 kênh v2.1 đã đọc, ít nhất `ear_mean`, `ear_q10`, `ear_vel_abs_mean` và `avr_mean` phụ thuộc EAR. AVR là biên độ thay đổi EAR chia tốc độ thay đổi lớn nhất; nó vẫn mang EAR dù tên không có chữ EAR. Với S1, ít nhất bỏ `ear_med` và `ear_std`; kiểm lại mọi phụ thuộc trong bản mã thực chạy.
- Kiểm cả ngưỡng nhắm, số lần chớp, độ dài chớp, cờ hợp lệ, điền thiếu, chuẩn hóa và mốc nền: nếu bước nào dùng EAR thì `EAR_OFF` không được nhận thông tin EAR gián tiếp qua bước ấy. Ví dụ một đại lượng tính từ xác suất mắt nhưng chỉ hợp lệ khi EAR hữu hạn vẫn cần được rà soát. Lưu danh sách phụ thuộc và cách xử lý trong `ear_feature_lineage.csv`.
- Giữ bộ tìm mặt và điểm mắt để cắt ảnh mắt, tính miệng/đầu/mày. Bỏ EAR không đồng nghĩa bỏ toàn bộ landmark — các điểm mốc khuôn mặt. Xác suất nhắm từ bộ đọc ảnh E0 và sự kiện tính thuần từ xác suất ấy vẫn giữ, trừ khi phát hiện nhánh dự phòng dùng EAR; nhánh dự phòng đó phải tắt hoặc thay bằng quy tắc chung không dùng EAR.
- Dùng cùng người, cùng đoạn, nhãn, dấu thời gian, ảnh nguồn và danh sách mẫu cố định. Không lọc lại mẫu `EAR_OFF` theo lỗi EAR. Giữ kết quả trên tập giao và báo riêng độ phủ nếu hệ gốc từng loại mẫu vì EAR.
- Cả hai bản được **huấn luyện lại**. Không lấy mô hình đã học có EAR rồi xóa EAR chỉ lúc dự đoán; cách đó đo phản ứng khi đầu vào bị thay đổi, không trả lời mô hình có thể học tốt ra sao khi không dùng EAR.
- Phép chính giữ cùng cấu trúc và số chiều đầu vào: sau chuẩn hóa, thay các cột EAR/dẫn xuất bị loại bằng hằng số 0 ở cả lúc học và dự đoán. Không tạo thêm cờ “thiếu EAR”. Như vậy mạng không đổi kích thước chỉ vì bỏ cột. Phiên bản bỏ hẳn cột để tiết kiệm phép tính là phép đo triển khai riêng sau đó.
- Trong từng cặp dùng cùng seed, trọng số khởi tạo, thứ tự lô, giới hạn vòng học và cấu hình. Số vòng/ngưỡng có thể được chọn theo cùng quy tắc trên phần nội bộ, không theo người ngoài lượt. Cấu hình cho phép so chính được khóa trong phần nội bộ bằng nhánh đầy đủ rồi dùng chung; ngân sách ba seed 11/29/47 áp dụng cả hai phía.
- Kiểm cách bỏ bằng hai đầu vào chỉ khác giá trị EAR: tensor mà `EAR_OFF` thật sự nhận và dự đoán của nó phải không đổi, kể cả cờ hợp lệ/nhánh dự phòng. Nếu chưa đạt, chưa diễn giải bảng kết quả là tác dụng riêng của EAR.

**Cách kết luận:** lưu dự đoán có cặp, tính `EAR_ON − EAR_OFF` cho AUC, BA, lỗi báo nhầm/bỏ sót và Brier theo đúng bài. Báo từng seed, từng người và khoảng bất định lấy mẫu lại theo người. Với AUC/BA, chênh dương có lợi cho EAR; với lỗi/Brier, chênh âm mới có lợi cho EAR. Không kết luận từ một seed hoặc một chỉ số.

- Nếu giữ EAR giúp ổn định, giữ nó trong cấu hình tương ứng.
- Nếu bỏ EAR tốt hơn ổn định, chọn bản bỏ EAR và kiểm lại toàn hệ trước triển khai.
- Nếu chênh lệch chưa phân biệt được với mức bất định, ghi **chưa xác định lợi ích của EAR**, không gọi là đã chứng minh không có tác dụng. Cần cân thêm độ gọn và các nhóm lỗi.

Phép này đo **giá trị bổ sung của EAR khi đã có các đầu vào khác**, không chứng minh EAR vô ích trong mọi hệ camera. Việc có cần dùng EAR làm phương án dự phòng lúc bộ đọc ảnh hỏng là câu hỏi triển khai khác, phải chấm riêng.

Đầu ra: `ear_feature_lineage.csv`, `ear_ablation_protocol.json`, dự đoán OOF từng cặp và `ear_ablation_results.csv`. Bảng kết quả phải có số người/đoạn, seed, cấu hình, chỉ số từng bản, chênh lệch và độ bất định.

## 7. Hiệu chuẩn cá nhân phải được so thành một phép riêng

**Hiệu chuẩn nền** là lấy trạng thái riêng của người đó làm mốc. Khác với hiệu chỉnh xác suất MRL: việc sau chỉ đổi thang điểm của mô hình bằng dữ liệu VAL, không phải đăng ký khuôn mặt từng người.

| Mã nền | Định nghĩa thực thi | Điều kiện diễn giải |
|---|---|---|
| C0 | Không nền cá nhân; chuẩn hóa từ TRAIN | Dùng ngay cho người mới |
| C1 | Lấy 60 giây đầu chính phiên, đóng băng sau đó | Không giả định phút đầu là tỉnh |
| C2 | Lấy khoảng 120 giây đầu của phiên sớm nhất còn dữ liệu, giữ qua các phiên sau | Tái hiện ý tưởng Phong; gọi đúng là nền phiên sớm nhất |
| C3 — chỉ khi có dữ liệu mới phù hợp | Đăng ký riêng khoảng hai phút trong điều kiện tỉnh theo quy trình thu đã định | Đánh giá thực tế quy trình đăng ký; không hứa xác nhận trạng thái sinh lý tuyệt đối |

- Chỉ thử C0/C1/C2 trên tối đa hai ứng viên S cuối. Giữ C0 làm mặc định, không yêu cầu đăng ký để được tham gia phép so chính.
- So trên **cùng các thời điểm sau khi đã thu đủ nền**; với phép C0/C1/C2 chung, không chấm các cửa sổ dùng chính dữ liệu đăng ký. Định nghĩa một danh sách mẫu giao cố định trước khi xem điểm, rồi báo thêm độ phủ của mỗi chế độ.
- Nếu không có đủ nền, trả `baseline_unavailable`; không lén dùng cả phiên hoặc phiên tương lai làm nền. Chính sách quay về C0 phải được chấm riêng như một hệ hoàn chỉnh.
- Không chọn “phiên tỉnh nhất” bằng nhãn KSS của các phiên kiểm rồi lấy làm nền. C2 chọn theo thứ tự thu có sẵn, không theo đáp án. Người 9 và 13 có nền sớm nhất KSS=6 phải được ghi rõ; không bỏ họ chỉ để làm nền đẹp.
- Thử tác động đổi ghế, khoảng cách, góc camera giữa đăng ký và sử dụng trên dữ liệu thu mới. Giữ cả số đo tuyệt đối và độ lệch nền như một lựa chọn hữu hạn trong phần chọn, không mặc định trừ nền luôn có lợi.

### 7.1. Không nhầm nền khuôn mặt với nền phản xạ

**Bổ sung ngày 01/12/2026:** một người có thể có mức phản xạ thường ngày khác người khác. Vì vậy nhãn `mean RT >= 450 ms` chỉ xác định **phản xạ chậm theo ngưỡng tuyệt đối của nghiên cứu**, không tự chứng minh người ấy chậm đi hoặc nguyên nhân là buồn ngủ. Ví dụ giả định: A từ 470 lên 480 ms vẫn trên ngưỡng dù chỉ tăng 10 ms; B từ 250 lên 400 ms tăng 150 ms nhưng chưa vượt ngưỡng. Không lấy ví dụ này làm ngưỡng suy giảm mới.

- C0/C1/C2 ở mục 7 là các chế độ nền **đặc trưng camera**. Chúng có thể điều chỉnh khác biệt hình dáng mắt/tư thế nhưng không đo được phản xạ thường ngày. Việc trừ nền camera không tự sửa được ý nghĩa của nhãn PVT tuyệt đối. PVT là bài đo chú ý qua thời gian phản ứng khi bấm nút sau kích thích.
- Giữ nhãn 450 ms để nối lịch sử và so công bằng, đồng thời bắt buộc kiểm riêng mô hình có theo dõi thay đổi **trong cùng người** hay chỉ đạt điểm gộp cao nhờ khác biệt giữa người/phiên. Tách người học và người kiểm vẫn cần thiết nhưng không tự giải quyết câu hỏi này.
- Không bắt người dùng sản phẩm làm PVT hoặc đăng ký nền để nhận cảnh báo nhắm mắt dài. Camera-only vẫn không nhận thời gian phản ứng lúc dự đoán. Nếu thử hệ có PVT đăng ký ban đầu làm đầu vào thì đó là một chế độ dùng có bước đo bổ sung, nằm ngoài vòng camera-only hiện tại.

### 7.2. Phép kiểm bắt buộc về khác biệt phản xạ giữa người

Thực hiện bằng nhãn PVT đã có và dự đoán ngoài lượt học ở P4/P5, không mở thêm họ mạng hoặc yêu cầu đánh nhãn video:

1. **Kiểm kê theo người và phiên:** số phản ứng/phút hợp lệ, phân bố RT, tỷ lệ vượt 450 ms, mức biến thiên và thứ tự thu. Phân biệt người chỉ có một lớp với người có cả phút nhanh/chậm. Không gọi trung bình toàn bộ các phiên của một người là “nền tỉnh”.
2. **Chấm thay đổi trong người:** báo AUC riêng từng người đủ hai lớp rồi trung bình đều theo người; ghi số người/phút thực đóng góp. AUC ở đây đo điểm camera có xếp phút phản xạ chậm cao hơn phút nhanh của cùng người không. Báo thêm trong từng phiên đủ hai lớp để kiểm xem kết quả chỉ đến từ khác biệt giữa các phiên. Với điểm liên tục, báo quan hệ thứ hạng với RT trong từng người/phiên đủ biến thiên; không chọn độ trễ theo kết quả kiểm. Người không đủ lớp/biến thiên ghi không xác định, không gán điểm giả. Chỉ dùng dự đoán ngoài lượt học; kết quả này vẫn là liên hệ, chưa xác nhận nguyên nhân buồn ngủ.
3. **Đối chiếu mức phản xạ đầu kỳ khi dữ liệu đủ:** khóa ở P0 quy tắc chọn khoảng tham chiếu đầu tiên, độ dài và số phản ứng hợp lệ tối thiểu dựa trên thiết kế thu, trước khi xem điểm mô hình. Dùng phần tham chiếu có trước thời điểm chấm, loại các cửa sổ chồng lấn với nó, giữ mốc cố định. Tính RT hiện tại trừ RT tham chiếu và mức thay đổi tương đối để phân tích liên tục; không tự đặt ngưỡng phần trăm “buồn ngủ”. Gọi là nền đầu kỳ, chỉ gọi nền tỉnh khi có hồ sơ thu phù hợp; không chọn phiên nhanh nhất hoặc KSS thấp nhất bằng cách nhìn toàn bộ dữ liệu kiểm.
4. **Nền RT chỉ phục vụ bảng chấm phụ:** không truyền RT tham chiếu, RT hiện tại hoặc nhãn PVT của người kiểm vào mô hình camera/chuẩn hóa/ngưỡng. Nếu nền thiếu hoặc quá ít phản ứng, ghi không đủ nền; không ước lượng nền “thật” từ dự đoán camera rồi dùng nó làm đáp án. Báo số người đủ nền và so các hệ trên cùng phần dữ liệu. Phân tích trừ trung bình toàn bộ người, nếu có, chỉ là phân tích hồi cứu, không được trình bày như quy trình vận hành thời gian thật.
5. **Điều kiện diễn giải:** nếu điểm gộp tốt nhưng theo dõi trong người yếu hoặc dữ liệu quá ít, chỉ kết luận dự đoán nhãn phản xạ tuyệt đối trong tập đã kiểm. Không quảng bá là phát hiện người đó đang buồn ngủ hơn. Kiểm tra KSS và sự kiện video bằng đúng nhãn/đơn vị riêng; chúng bổ sung bằng chứng, không biến tương quan PVT thành chứng minh nhân quả. Không dùng bảng phụ để chọn lại ứng viên sau khi xem tập kiểm.

Đầu ra thêm: `pvt_person_session_audit.csv`, `pvt_within_person_results.csv`, `pvt_reference_manifest.csv` và bảng thay đổi so với nền khi đủ dữ liệu. Bảng báo cáo cuối phải phân biệt **phản xạ chậm tuyệt đối**, **phản xạ chậm đi so với mốc trước**, và **buồn ngủ**. Kế hoạch chưa bắt buộc thu nền mới; nếu nguồn hiện có không đủ thì ghi giới hạn và tiếp tục các phép camera độc lập.

## 8. Chấm mắt và cảnh báo video như thế nào?

### 8.1. Ảnh mắt

Báo accuracy (tỷ lệ ảnh đúng), BA (trung bình tỷ lệ đúng từng lớp), macro-F1 (điểm kết hợp bắt đúng và báo đúng, cân các lớp), bỏ sót mắt nhắm và tỷ lệ mắt mở bị gọi nhắm (**FPR**).

- Báo ở ngưỡng 0,50 và ở ngưỡng chọn trên VAL theo cùng quy tắc: giảm bỏ sót nhắm dưới giới hạn FPR toàn VAL 4,42%. Đây là mốc phát triển kế thừa, không phải tiêu chuẩn an toàn ngoài đời.
- Dùng tỷ lệ chưa làm tròn để xét ngưỡng. Mô hình không có điểm khả thi phải ghi không đạt, không lặng lẽ nâng giới hạn.
- Báo từng người, có/không kính, ánh sáng, phản xạ và cảm biến; báo mẫu số từng nhóm. Không bỏ nhóm chỉ có một lớp; để chỉ số không xác định trống và vẫn báo lỗi đo được.
- Phân biệt ngưỡng trên điểm thô với ngưỡng sau hiệu chỉnh xác suất; lưu cả cách biến đổi và ngưỡng vào cùng gói mô hình.

### 8.2. Nhãn và luật sự kiện

- Mục tiêu chính nhắm dài: hai mắt nhắm liên tục **ít nhất 1,2 giây**, theo hướng dẫn hiện có. Mốc gốc Phong 0,8 giây và mốc 1,5 giây chỉ báo riêng trên nhãn đủ chi tiết.
- Nhãn hiện chỉ đánh dấu >=1,2 giây không đủ chấm bài >=0,8 giây. Nếu cần phép phụ này, người chấm bổ sung các lần nhắm từ 0,5 giây để suy ra các ngưỡng thống nhất. Không coi nhắm 0,9 giây là báo nhầm chỉ vì chưa có trong bảng nhãn cũ.
- Xem clip sạch trước khi xem cảnh báo/điểm mốc. Ưu tiên hai người chấm độc lập và phân xử bất đồng. Nếu chỉ có một người chấm, công bố giới hạn; không trì hoãn việc kiểm kỹ thuật đã làm được.
- Gật đầu, cúi giữ tĩnh, nói/cười, mở miệng kéo dài được ghi thành hành vi riêng. Không tự suy ra ngáp hoặc buồn ngủ chỉ từ một tỷ lệ hình học.
- Giữ luật chung 1,2 giây khi so các bộ đọc mắt. Báo thêm luật nguyên bản mỗi hệ ở bảng riêng để phản ánh hành vi sản phẩm đang có.

### 8.3. Đối khớp và chỉ số

Khóa một phiên bản quy tắc trước chấm. Dùng gói quy trình V3-0 làm nền, làm rõ các điểm sau trong mã kiểm:

- Mỗi cảnh báo chỉ ghép một sự kiện người thật cùng loại. Thời điểm phát phải nằm trong sự kiện hoặc tối đa 1 giây sau khi kết thúc; chỉ một khoảng dự đoán dài chồng lên sự kiện nhưng phát báo quá muộn không đủ để nhận đúng.
- Một sự kiện chỉ có một lần bắt đúng. Tiếng còi nhắc theo thiết kế không đếm thành nhiều sự kiện bắt đúng. Báo riêng số thông báo/còi lặp và tổng thời gian còi gây phiền.
- Báo động không ghép được là báo sai; sự kiện không được ghép là bỏ sót. Quy tắc chia/gộp khoảng và xử lý sát biên clip phải giống nhau cho mọi mô hình.
- Độ trễ báo cả từ lúc bắt đầu nhắm và từ lúc đủ 1,2 giây. Không trừ đi thời gian xử lý camera/bo để làm độ trễ đẹp hơn.
- Lưu trạng thái **không nhìn rõ** tách khỏi mắt mở. Khoảng mất hình dài ngắt tích lũy sự kiện. Không dùng khung tương lai để quyết định lúc hiện tại; không cộng thời gian không quan sát vào thời gian nhắm xác nhận.
- Người chấm nhìn rõ nhưng máy mất mặt: trong đánh giá toàn hệ, sự kiện không được báo vẫn là bỏ sót; không được loại nó để tăng tỷ lệ bắt đúng. Phần người chấm cũng không nhìn rõ được tách thành thời gian không chấm được.
- Báo ba mẫu số: tổng giờ ghi, giờ người chấm nhìn rõ, giờ hệ phục vụ. Báo sai/giờ chính dùng giờ người chấm nhìn rõ; kèm tỷ lệ mất dịch vụ và báo sai/giờ phục vụ để lộ việc hệ tránh báo bằng cách từ chối nhiều.

Chỉ số chính: **tỷ lệ bắt đúng sự kiện tại mức báo sai/giờ đã khóa**, độ trễ trung vị và p95, tỷ lệ mất dịch vụ. p95 là mức mà 95% quan sát không vượt quá; ví dụ p95=200 ms nghĩa là 95% lần xử lý không quá 0,2 giây trong phép đo đó.

## 9. Chấm KSS và PVT, ngân sách chọn cấu hình

### 9.1. Chỉ số và chống đường tắt

- KSS nhị phân: BA gộp phiên là chỉ số chính; báo thêm accuracy, macro-F1, ma trận nhầm và kết quả từng người. Mốc thứ tự phiên `test_index` bắt buộc có, cùng với mốc chỉ đoán lớp nhiều nhất và PERCLOS.
- PVT phút: AUC gộp là chỉ số chính của phép so nghiên cứu về nhãn tuyệt đối; bắt buộc kèm kiểm thay đổi trong người/phiên và nền phản xạ theo 7.1–7.2, BA, tỷ lệ bắt đúng, FPR và Brier. AUC đo xếp hạng hai nhóm; Brier đo sai số điểm xác suất, càng thấp càng tốt. Điểm gộp không thay cho bằng chứng theo dõi suy giảm của cùng người.
- Báo thêm mốc chỉ dùng thứ tự phiên, mốc chỉ độ phủ/thiếu khung và thống kê nhãn. Mốc chỉ chất lượng gần ngẫu nhiên không đủ tự loại trừ mọi đường tắt theo quy trình.
- Các mô hình đều báo BA gộp và cùng một cách cân theo người; không đặt `bal_acc` của Phong cạnh `person_BA` của mình như cùng một số. Ghi công thức và người nào thiếu lớp. Người chỉ có một lớp không bị gán AUC=0,5.
- Bài PVT chính giữ cùng định nghĩa phản ứng và mốc phút; phản ứng qua biên, thiếu đáp ứng, số phản ứng tối thiểu phải khóa từ dữ liệu gốc. Báo phụ ngưỡng 500 ms mà không học/chọn lại để tìm số đẹp.
- Nhóm “mắt mở” phải có danh sách cố định độc lập với mô hình đang chấm. Ưu tiên nhãn người trên tập con; nếu dùng một bộ máy tham chiếu khóa sẵn, gọi rõ là nhóm theo máy. Không để mỗi bộ mắt tự chọn nhóm dễ riêng.

### 9.2. Ngân sách ngang nhau và chọn trong phần nội bộ

- Logistic: tối đa ba mức độ phạt `C={0.1,0.3,1.0}`. C điều khiển mức hạn chế trọng số lớn để giảm học quá sát dữ liệu.
- Mạng: tối đa ba cấu hình được ghi đầy đủ trước khi chạy, ba seed 11/29/47. Cùng số vòng học tối đa và luật dừng sớm cho S3/S4; chọn bằng phần nội bộ. Không cho nhánh của mình hàng chục lượt còn Phong chỉ một mặc định.
- Bộ quyết định nhắm: một cấu hình nguyên bản và tối đa ba cấu hình ứng viên đã liệt kê trước; ví dụ xác suất thô, làm mượt kiểu gốc, một mức làm mượt nhẹ. Không ghép thêm hàng chục ngưỡng thời gian/lọc sau khi xem kiểm.
- Ngưỡng phân loại được chọn trên dự đoán nội bộ, rồi đóng băng cho người ngoài lượt. Bảng phụ không được quay lại chọn ứng viên chính.
- Lưu dự đoán từng mẫu ngoài lượt học (**OOF**) để tính chênh lệch có cặp: hai mô hình chấm đúng cùng mẫu. Nếu thiếu ảnh/đặc trưng, báo cả tập giao và độ phủ toàn hệ; không chỉ giữ tập giao đẹp.
- Độ bất định lấy mẫu lại theo **người**; với video dài có thể thêm khối thời gian trong người. Không coi 20.000 ảnh hoặc 273 phút là 20.000/273 người độc lập. Không lấy độ dao động ba seed làm độ bất định của người mới.
- Nếu dùng kiểm định xáo nhãn, phải thiết kế theo cấu trúc người/phiên và giả thuyết cần kiểm; không mặc định xáo tất cả cửa sổ độc lập. Không diễn giải p-value thành xác suất kết luận đúng/sai.

### 9.3. Hiểu đúng “thắng”

1. **Thắng trong số liệu phát triển:** điểm tốt hơn trong phép so đã khóa, không chỉ một seed; báo số lỗi sửa được và số lỗi mới.
2. **Có bằng chứng cải thiện:** chênh lệch ổn định và khoảng bất định đủ phân biệt trong phạm vi dữ liệu; xét cả nhóm khó và chi phí. Không dùng một ngưỡng p để bỏ qua mọi yếu tố khác.
3. **Đáng chọn để triển khai thử:** đạt giới hạn tài nguyên và hành vi; có thể chọn bản nhẹ hơn khi chất lượng chưa phân định, nhưng không gọi là “đã chứng minh tương đương”.

## 10. Đo trên PC và ESP ngay từ đầu, rồi đo lại hệ cuối

### 10.1. Ba đường đo tách biệt

| Đường đo | Cách làm | Kết luận cho phép |
|---|---|---|
| PC ngoại tuyến | Cùng video/timestamp, cùng danh sách khung; chạy tuần tự thời gian | So chất lượng thuật toán tái lập được |
| Phát lại có nhịp trên ESP | Đưa đúng khung đã lưu vào đường tiền xử lý/suy luận, có mốc thời gian và áp lực tốc độ giống đầu vào | So số thực/INT8 và kiểm phần xử lý; **không bao gồm cảm biến/ISP** nếu bỏ qua chúng |
| Camera trực tiếp | Cùng bo/camera/ánh sáng/cự ly với từng cấu hình, hoặc dùng cùng luồng khi kỹ thuật cho phép | Đo toàn hệ gồm cảm biến, xử lý, giao diện, còi và mất khung |

ISP là bộ xử lý tín hiệu ảnh của camera; thay cảm biến/ISP có thể đổi chất lượng đầu vào. Không gọi phát lại tensor vào mạng là chạy toàn camera thật. Nếu PC và ESP không nhận được cùng ảnh, chất lượng chỉ so có cặp ở đường phát lại; đường trực tiếp báo riêng điều kiện và hạn chế.

### 10.2. Mốc cần đo

- Tên CPU/GPU, RAM PC; mã bo ESP32-P4, camera OV5647 NoIR thực có, PSRAM/flash, phiên bản công cụ biên dịch và thư viện. Đây là mục tiêu dự kiến theo repo Phong, cần xác nhận khi cắm thiết bị.
- Thời gian từng bước: nhận ảnh, tìm mặt, điểm mặt, cắt/đọc mắt, tạo đặc trưng, suy luận KSS/PVT, phát cảnh báo. Đo cả khởi động và sau khi máy đã chạy ổn định.
- Tốc độ khung camera nhận vào khác tốc độ khung thực sự được suy luận; báo cả hai, số khung rơi, độ tuổi ảnh lúc ra quyết định và hàng đợi có tăng dần không.
- RAM và PSRAM đỉnh, vùng liên tục còn trống, flash mô hình/chương trình, lỗi cấp phát, treo hoặc khởi động lại. Bộ nhớ tệp mô hình không phải tổng bộ nhớ lúc chạy.
- PC báo CPU đơn cấu hình đã khóa, GPU báo bảng riêng. Không so tốc độ PC GPU với ESP rồi quy kết kiến trúc kém.
- ESP đo lúc không mở web và lúc đang stream web/loa hoạt động, cùng độ phân giải và điều kiện; ghi rõ chế độ nào đạt.

**Mốc kỹ thuật đề xuất cho bản thử**, khóa ở đầu vòng trước khi xem ứng viên: một khuôn mặt; ít nhất 10 cập nhật mắt thực/giây; độ tuổi ảnh p95 không quá 250 ms; độ trễ phát cảnh báo p95 sau khi đủ điều kiện nhắm 1,2 s không quá 300 ms; cập nhật tầng trạng thái mỗi 10–30 s với lịch sử 60 s; chạy liên tục tối thiểu 60 phút không treo/khởi động lại hoặc tăng bộ nhớ không giới hạn.

Đây là yêu cầu kỹ thuật để chọn bản thử, không phải chứng nhận an toàn. Nếu phần cứng mốc cũng không đạt, báo không đạt và sửa lịch xử lý/độ phân giải theo một vòng mới có ghi nhận; không âm thầm hạ yêu cầu chỉ cho ứng viên mình muốn chọn. Nếu chưa tiếp cận được bo, phần này giữ trạng thái **chưa đo**, vẫn hoàn thành các phép PC độc lập.

### 10.3. Đưa lên ESP có đối chứng số học

- Giữ E0/chương trình gốc làm mốc chạy thật, đo trước các cải tiến PC để biết ngân sách tài nguyên thực.
- Kiểm sớm xuất/chạy được S1 logistic và E2 CNN64. Không đợi huấn luyện hết mới phát hiện phép toán không được hỗ trợ. ResNet18 không bắt buộc đưa nguyên mạng lên bo.
- **INT8** là biểu diễn số bằng số nguyên 8 bit để giảm bộ nhớ/tính toán. Dữ liệu dùng hiệu chuẩn INT8 chỉ lấy từ TRAIN, không dùng VAL/TEST làm tập hiệu chuẩn lượng tử.
- Trên cùng khung mắt, so bản số thực với bản INT8 trên bo: phân bố chênh điểm, số quyết định đổi, bỏ sót/báo nhầm, sự kiện và ngưỡng. Sai số số học nhỏ chưa đủ nếu ảnh sát ngưỡng bị đổi quyết định.
- Nếu cần ngưỡng riêng sau INT8, chọn lại chỉ trên VAL rồi khóa trước kiểm video. Lưu rõ ngưỡng gắn với phiên bản mô hình nào.
- Chỉ mở thêm **một** hướng giảm kích thước mạng camera nếu E2 không đáp ứng bo hoặc kém chất lượng đáng kể. Không mở thầy EEG; mọi nén mô hình vẫn dựa trên camera và nhãn đã có.

## 11. Cách chọn hệ PC và hệ ESP cuối

**Tầng sự kiện** nhận nhắm mắt dài/gật đầu; **tầng trạng thái** ước lượng KSS hoặc phản xạ theo 60 giây. Hai tầng có đầu ra/ý nghĩa riêng. KSS cao chưa tự động phát còi liên tục; luật kết hợp giao diện/cảnh báo phải được chọn và chấm riêng.

Vòng ghép PC tối đa ba gói:

1. Mốc Phong được chạy đúng thành phần khả dụng; phần khác bo, nếu có, ghi rõ.
2. Mốc mình trên camera hiện tại, không EEG.
3. Gói ghép từ các thành phần đã vượt bước sàng lọc, có thể là mắt mới + logistic Phong, hoặc mắt cũ + mạng của mình. Không chỉ cho phép “gói ghép” theo hướng có lợi cho một bên.

Vòng ESP giữ chương trình gốc và tối đa hai ứng viên nhẹ. Một gói chỉ có tầng sự kiện vẫn là phương án hợp lệ nếu tầng trạng thái chưa đủ chắc hoặc quá nặng; phải ghi đúng phạm vi.

Quy tắc chọn theo thứ tự:

1. Loại các bản sai thời gian, đọc nhãn lúc suy luận, không tái lập được, treo hoặc vượt tài nguyên.
2. So tỷ lệ bắt đúng sự kiện **ở cùng mức báo sai**, độ trễ và thời gian mất dịch vụ. Vẽ/ghi các điểm đánh đổi; không chọn bản chỉ im lặng hơn vì bỏ sót nhiều hơn.
3. Chọn tầng trạng thái bằng cùng bài KSS/PVT đã khóa; báo sự khác nhau giữa mức phiên và mức phút. Có thể tầng trạng thái chỉ hiển thị xu hướng nếu chưa đủ để phát cảnh báo.
4. Khi chất lượng chưa phân định, ưu tiên bản đơn giản, ít RAM, dễ hiệu chuẩn và ổn định, nhưng ghi đó là quyết định kỹ thuật có đánh đổi.

Mục tiêu phát triển ban đầu cho sự kiện nhắm >=1,2 s: tỷ lệ bắt đúng >=90%, báo sai <=1 lần/giờ trên video nhìn rõ, cùng giới hạn độ trễ/độ phủ nêu trên. Đây là **mục tiêu cần kiểm**, chưa đạt thì giữ bản nghiên cứu/đo lại; không công bố đã đạt chỉ từ một tỷ lệ trên ít clip.

Với 0 báo sai trên 24 phút, vẫn chưa chứng minh mức <=1/giờ. Theo mô hình Poisson đơn giản, khoảng 3 giờ không báo sai mới cho cận trên một phía 95% gần 1/giờ; nhiều người/điều kiện và phụ thuộc thời gian vẫn cần được xét. Số giờ này không chứng minh đủ tỷ lệ bắt đúng; cần đủ sự kiện thật và báo khoảng bất định riêng. Nhắm chủ động chỉ kiểm kỹ thuật, không thay sự kiện buồn ngủ tự nhiên.

## 12. Các pha, đầu ra và điều kiện dừng

| Pha | Công việc | Đầu ra bắt buộc | Đi tiếp khi / nếu chưa đạt |
|---|---|---|---|
| P0 | Khóa nguồn, chia người, nhãn, chỉ số, ngân sách, quy tắc người mới; kiểm kê tái dùng nhãn theo 5.4 trước khi yêu cầu chấm thêm | `protocol.json`, `sources.json`, `split_manifest.json`, `experiment_matrix.csv`, danh mục nhãn dùng lại/phần thiếu | Không đủ mô hình/timestamp thì ghi thiếu, không tự thay bằng bản khác mà giữ tên cũ |
| P1 | Bộ chạy chung + tái lập mốc + đo bo gốc | Bảng sai khác mã gốc/chung, mốc PC/ESP, kiểm thời gian/đầu vào | Không khớp thì sửa bộ chuyển đổi; số công bố chưa tái lập để riêng |
| P2 | E2/E3 thêm seed 29/47, chấm E0/E1 tham chiếu, kiểm video song song | Điểm từng seed/người/nhóm, mô hình nạp được, hồ sơ nguồn học | Giữ tối đa hai ứng viên, không mở mạng mới vì một điểm chưa đẹp |
| P3 | Dùng nhãn sự kiện cũ đã ghép; máy chuẩn bị đề xuất, chỉ người xác nhận phần thật sự thiếu theo 5.4; so bộ mắt/luật thời gian | Dự đoán thời gian, bảng ghép, bỏ sót/báo sai/lặp/độ trễ/mất dịch vụ | Nhãn ít thì chỉ kết luận thử nghiệm, tiếp tục MRL/KSS/PVT/EAR và phần PC không phụ thuộc nhãn mới |
| P4 | S0–S4 và mốc S-eye trên đầu vào E0 và cùng đề bài, C0 là chính; thêm cặp EAR_ON/EAR_OFF theo mục 6.3 | Bảng OOF KSS/PVT, tác dụng riêng EAR, chênh lệch có cặp, lỗi theo người | Không chọn bằng điểm kiểm; loại hướng không có lợi khỏi các bước ghép tiếp |
| P5 | C0/C1/C2 trên hai ứng viên; thay bộ mắt và phép embedding hữu hạn | Bảng tách tác dụng nền/bộ mắt/bộ suy luận | Không cộng dồn mọi thay đổi rồi gọi riêng một thành phần hiệu quả |
| P6 | Ghép tối đa ba gói PC, hai ứng viên ESP, INT8 và chạy liên tục | Chất lượng + tài nguyên + độ trễ toàn hệ | Không đủ bo thì bàn giao PC và trạng thái ESP chưa đo, không giả lập số đo |
| P7 | Khóa ứng viên và kiểm người/video mới | Báo cáo cuối PC/ESP, điều kiện dùng, phần chưa chứng minh | Nếu sửa sau khi xem kiểm: chuyển tập đó thành phát triển, cần kiểm mới cho tuyên bố cuối |

P2 và chuẩn bị nhãn P3 có thể làm đồng thời. Đo khả thi ESP bắt đầu ở P1; lựa chọn cuối bo vẫn phải chờ chất lượng video và số đo toàn hệ. Không cần chờ một nghiên cứu EEG mới.

Ngân sách vòng đầu: **4 lượt học MRL bổ sung**, tối đa 3 cấu hình mỗi họ S, 3 seed mạng, tối đa 2 ứng viên cho nền cá nhân, tối đa 1 phép thêm embedding, tối đa 3 gói PC và 2 ứng viên ESP. Phép EAR bổ sung một nhánh `EAR_OFF` cho từng S3/S4 trên PVT (mỗi nhánh đủ ba seed và các lượt giữ riêng người), cùng một nhánh S1 bỏ EAR trên KSS; dùng lại `EAR_ON` chỉ khi khớp đầy đủ giao thức, không mở thêm lưới cấu hình cho phép này. Số lượt học thực trong kiểm tra chéo lớn hơn số cấu hình; bộ chạy phải tính trước tổng lượt và đo một lượt đại diện để ước lượng thời gian. Không cam kết số giờ hoặc chi phí GPU khi chưa đo. Kế hoạch này không tự khởi chạy dịch vụ tính phí hay tải dữ liệu mới.

## 13. Cách ly công việc Git theo yêu cầu người dùng

Kho đích: `https://github.com/ngocle1811/ir-eeg-drowsiness-study`. Khi người dùng yêu cầu thực hiện kế hoạch, tạo **nhánh mới ngay trước lần sửa mã triển khai đầu tiên**, tên dự kiến `camera-fair-pc-esp-20261130` theo yêu cầu không có chữ `codex` trong tên; nếu tên đã có thì chọn hậu tố mới, không đặt lại nhánh cũ.

- Làm trong **Git worktree riêng**, tức một thư mục làm việc tách biệt nhưng dùng chung kho lịch sử Git. Không chuyển nhánh ở `D:/test_cam`, vì thư mục này đang có thay đổi và tệp chưa lưu vào Git.
- Ghi commit gốc của nhánh mới trong hồ sơ thực hiện. Đọc và chọn lọc mã cần dùng từ v2.1/v3.2 cùng các tệp kế hoạch/huấn luyện hiện có sang worktree mới; không tự gộp hoặc thay đổi các nhánh nguồn. Kiểm kê tệp chưa có trong Git trước khi sao chép; không mang thay đổi ngoài phạm vi vào commit.
- Mọi sửa mã/cấu hình mới, commit và báo cáo bàn giao của phép so thuộc nhánh mới. Không tự merge vào `main`, không rebase/reset/xóa các nhánh hiện có, không force-push. Nếu người dùng yêu cầu đưa kết quả lên GitHub, chỉ đẩy nhánh mới, không cập nhật nhánh nguồn.
- Nhánh riêng chỉ cách ly mã được Git quản lý; nó không bảo vệ tự động dữ liệu, mô hình hay nhãn dùng chung. Các nguồn đó chỉ đọc, nhãn hợp nhất và mô hình/kết quả mới ghi vào thư mục đầu ra riêng. Không chạy lệnh có đường đầu ra mặc định trỏ về kết quả lịch sử.
- Khi hoàn thành, bàn giao tên nhánh, commit, danh sách thay đổi, kiểm tra đã chạy và liên kết nhánh nếu đã đẩy lên GitHub. Việc gộp vào nhánh chính là bước riêng khi người dùng yêu cầu.

Việc ghi yêu cầu này vào kế hoạch **chưa phải khởi chạy thực nghiệm hay tạo nhánh triển khai**. Không đợi hoàn thành mới tách nhánh, vì cần cách ly công việc ngay từ lúc bắt đầu.

## 14. Bàn giao để người khác kiểm tra được

Khi thực hiện, tạo thư mục đầu ra mới `ir_eeg_poc/outputs/camera_fair_pc_esp_20261130/`; không ghi đè đầu ra hiện có. Mỗi lượt lưu:

- Mã nguồn/commit, mã băm mô hình và dữ liệu; cấu hình đầy đủ, seed, phần cứng, phiên bản thư viện.
- Danh sách người/mẫu thuộc từng phần học/chọn/chấm; lý do loại mẫu và thiếu nhãn.
- Dự đoán theo ảnh/phút/phiên/sự kiện, kèm thời gian, nhãn gốc, nguồn nhãn và trạng thái không phục vụ.
- Mô hình, tiền xử lý, hiệu chỉnh điểm, ngưỡng và quy tắc thời gian cùng một gói; mã nạp lại chỉ nhận camera.
- Bảng chất lượng theo người/nhóm; bảng tốc độ/RAM/flash; nhật ký thời gian thật và báo lặp.
- Báo cáo một trang dễ đọc: cấu hình PC được chọn, cấu hình ESP được chọn hoặc chưa đo, vì sao, lỗi còn lại, phạm vi dữ liệu, việc cần làm tiếp.

Nếu một thành phần Phong thắng, giữ thành phần đó và ghi nguồn. Nếu thành phần của mình thắng, dùng cùng tiêu chuẩn bằng chứng. Nếu hệ ghép thắng, bàn giao hệ ghép. Nếu chưa đủ dữ liệu, bàn giao **ứng viên tốt nhất trong phép thử đã làm**, không gọi là tốt nhất cho mọi người và mọi tình huống.
