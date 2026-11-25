# Plan: kiểm EAR, phát triển nhánh ảnh mắt và học chuỗi trên nhiều nguồn

Ngày lập: **19/11/2026**. Đây là kế hoạch mới, **chưa thực hiện các phép học bên dưới**. Làm việc tại `D:\test_cam`, đọc `AGENTS.md`. Không tiếp tục chạy tự động chỉ vì đọc được file này: bắt đầu khi người dùng giao thực hiện plan.

## 1. Mục tiêu và thứ tự ưu tiên

Mục tiêu là một luồng camera đọc mắt và cảnh báo buồn ngủ đáng tin, không bắt buộc giữ EAR, raw16 hoặc chỉ học trên DROZY. EAR là tỷ lệ khoảng mở mí so với chiều ngang mắt. Điểm cảnh báo tốt không tự chứng minh số đo EAR đúng, và ảnh mắt được đọc đúng không tự chứng minh nhận buồn ngủ đúng.

Thực hiện theo thứ tự:

1. **A — thiết lập phép so công bằng và lấy dữ liệu cần thiết.** Trả lời được đang đo sai mắt, học sai quan hệ với buồn ngủ hay thiếu nhãn phù hợp.
2. **B — bộ đọc ảnh mạnh hơn.** Dùng dữ liệu mắt thật và một mô hình đủ khả năng làm mốc nghiên cứu trước khi ép nó nhỏ để chạy bo.
3. **C — cùng bộ đọc mắt, so hai cách học buồn ngủ.** So thông số mắt theo thời gian với mạng đọc trực tiếp đặc trưng ảnh mắt. Thực hiện trên video nguồn có thời gian và người rõ ràng.
4. **D — kiểm sang nguồn khác, sau đó mới thu nhỏ mô hình nếu có ứng viên tốt.** DROZY là một nguồn đối chiếu, không là đáp án duy nhất của toàn bộ nghiên cứu.

Chưa hứa phương pháp nào chắc chắn hiệu quả. Không thêm EEG, miệng, đầu/gật rũ hoặc sinh thêm video trong plan này. Không đổi nhãn để làm điểm đẹp, không làm giao diện mới hoặc mở tìm kiếm hàng chục kiến trúc.

## 2. Điều đã biết, cần đọc để tránh lặp lại

Đường dẫn tương đối từ `ir_eeg_poc/`:

- `outputs/public_eye_20261119_run01/astra/KET_LUAN.md` và `sol/HISTORY.md`.
- `outputs/public_eye_20261119_run01/terra/B/`: CNN nhỏ ảnh32×16 nhận nhắm67,35%, mở88,79% trên5người giữ riêng; chưa chạy ghép vàoO.
- `outputs/public_eye_20261119_run01/terra/C/`: GRU trên đặc trưng UTA có giảm bỏ sót nhưng tăng báo nhầm. F1 trung bình5nhóm là0,4823 đối chứng và0,5281/0,5077 với GRU. Không chạy lại để đổi ngưỡng chấp nhận sau khi thấy kết quả.
- `data/external/public_eye_20261119/`: đủ ảnh MRL, chỉ có đặc trưng UTA và mã tham khảo, **chưa có video UTA thô**.
- `outputs/onnx_handoff_20261119/README_GUI_BAN.md`: mô hình cảnh báo tốt nhất cũ vẫn là EAR→raw16→logistic; phần định vị mắt camera thật chưa được chứng minh bằng điểmO.

Mốc DROZY O:247đoạn, bỏ sótO1=26/65,O2=0/82,báo nhầmO0=25/100. Mốc đã được dùng phát triển nhiều lần; không gọi nó là kiểm cuối độc lập. Không mở dữ liệu gốc DROZY người1 dành riêng. Mã người s0001 của MRL là người thuộc nguồn khác, không phải DROZY người1.

Thất bại của một CNN rất nhỏ trong15vòng học không đủ bác bỏ mọi nhánh ảnh. Ngược lại, việc tăng cỡ mô hình không tự chứng minh sẽ tốt hơn. Chênh lệch giữa ảnh MRL vuông và crop mắt DROZY hình chữ nhật cần được kiểm, không chỉ đổi tên dữ liệu.

## 3. Điều phối và bảo toàn kết quả

Khi plan được giao thực hiện ở chat chính: một worker thực hiện mã/chạy, một người/agent kiểm tổng hợp, main kiểm độc lập và quyết định. Nếu dùng mô hình Terra/Sol/Astra theo yêu cầu của người dùng, phải dùng đúng model khả dụng, không giả danh. Không tạo chuỗi agent con hoặc giao hai người sửa cùng file.

Tạo thư mục đầu ra mới `outputs/image_temporal_multidata_20261119_run01/`; đã tồn tại thì tăng số run. Không ghi đè các lượt cũ, góiONNX, nhãn hoặc README lịch sử. Lưu quyết định trước chạy, mã SHA-256 của dữ liệu/mã, danh sách người, cấu hình, mô hình, dự đoán và thời gian. Tái sử dụng tệp đã kiểm đúng nguồn thay vì học lại đối chứng.

## 4. A — dữ liệu và phép kiểm: làm trước huấn luyện

### Các nguồn có vai trò khác nhau

| Nguồn | Vai trò | Trạng thái và giới hạn |
| --- | --- | --- |
| MRL Eye | Học đọc mắt IR mở/nhắm | Đã có84.898ảnh/37người. Có mã người; không có nhãn buồn ngủ hay chuỗi thời gian đầy đủ. |
| UTA-RLDD thô | Học diễn biến mắt với ba mức buồn ngủ | Cần video gốc. Nhãn theo cả video, do người tham gia tự báo, không phải nhãn chính xác từng5giây. RGB không tự trở thànhIR khi đổi sang xám. |
| RT-BENE | Kiểm bộ đọc mắt ở nguồn khác | Có ảnh mắt và nhãn chớp. Muốn so EAR cần thêm tọa độ mắt hợp lệ hoặc dữ liệu mặt tương ứng. Có điều khoản không thương mại. |
| mEBAL2 | Bổ sung chuỗi chớp RGB/NIR nếu lấy được quyền | Cần ký giấy phép/xin tải; không mặc định đã có. Thông tin chú ý/EEG của nguồn không tự là nhãn buồn ngủ. |
| DROZY | Đối chiếu IR, KSS theo phiên và O đã có | Từng loại nhãn báo riêng. Không bắt buộc một mô hình học UTA phải tối ưu nhãnO để được coi là có thông tin hữu ích. |

Nguồn chính thức: [MRL](https://mrl.cs.vsb.cz/eyedataset.html), [UTA](https://sites.google.com/view/utarldd/home), [UTA code](https://github.com/rezaghoddoosian/Early-Drowsiness-Detection), [RT-BENE code/data](https://github.com/Tobias-Fischer/rt_gene), [RT-BENE download](https://zenodo.org/records/3685316), [mEBAL2](https://github.com/BiDAlab/mEBAL2).

Khi triển khai plan, kiểm lại quyền truy cập và dung lượng. Chỉ tải công khai từ nguồn chính thức; không ký thay người dùng, tự gửi email hoặc điền thông tin cá nhân. Nguồn phải xin quyền chưa có thì ghi phần thiếu và tiếp tục việc độc lập, không dừng cả dự án.

Ngân sách tải bổ sung vòng này tối đa50GB; kiểm đĩa trống đủ cho tệp nén, dữ liệu dẫn xuất và ít nhất10GB dự phòng. Không tự tải toàn bộ111GB UTA. Ưu tiên lấy video đầy đủ ba mức của24người, chốt định danh trước khi xem kết quả; nếu nguồn đóng gói không cho lấy phần phù hợp trong ngân sách thì báo chính xác URL/dung lượng cần, không giả đã có video. Có thể dùng tập nhỏ hơn để kiểm mã, nhưng không dùng nó làm bằng chứng chất lượng cuối. Chưa có video thô thì C chưa thể chạy đúng; B vẫn làm được.

### Kiểm đúng câu hỏi bạn của người dùng đang nghi ngờ về EAR

Phân biệt ba phép đo:

- EAR từ tọa độ mí DROZY cấp sẵn: kiểm bộ quyết định phía sau một nguồn tọa độ có sẵn.
- EAR từ bộ tìm điểm chạy trên ảnh/video thật: gồm lỗi tìm điểm, góc nhìn và chất lượng ảnh.
- CNN đọc crop mắt: không cần dùng EAR để phân loại, nhưng vẫn có thể sai do cắt mắt hoặc chất lượng ảnh.

Muốn kết luận CNN hơn EAR, phải chấm trên **cùng khung hình có nhãn mắt độc lập**, cùng người giữ riêng, cùng đầu vào ảnh và báo độ phủ. Không soF1O của EAR vớiF1nhắm/mở của CNN. MRL chỉ có ảnh mắt không đủ cho bộ tìm mặt MediaPipe; không giả chạy được EAR trên mọi ảnh MRL. Nguồn không có đầu vào phù hợp thì chỉ dùng so các bộ đọc ảnh; câu hỏi EAR còn phải kiểm trên bộ có dữ liệu mặt/điểm mí.

Ưu tiên nhãn mắt/chớp sẵn có từ nguồn công khai. Nhãn EAR tự tạo không được làm đáp án để chứng minh CNN chính xác hơn EAR. Không yêu cầu người dùng chấm lại hàng nghìn ảnh; nếu thật sự cần kiểm nhãn nguồn IR, chuẩn bị tối đa8đoạn khó để người dùng chỉ xác nhận/chỉnh, tách đề xuất máy khỏi quyết định người.

### Chốt cách chia và hợp đồng ảnh

MRL giữ nguyên26người học/6người chọn cấu hình/5người đối chiếu của lượt trước. **5người đó đã được xem kết quả nên nay là đối chiếu phát triển**, không phải tập kiểm mới. Không bốc lại người để tìm điểm cao.

Video UTA: khi đủ24người, chia cố định16học/4chọn/4kiểm bằng mã người và seed20261119, bảo đảm toàn bộ video ba mức của một người cùng nhóm. Lưu danh sách trước huấn luyện. Những người UTA từng xuất hiện trong đặc trưng cũ không được quảng cáo là hoàn toàn chưa dùng phát triển; cần nguồn ngoài để đánh giá khả năng chuyển nguồn. Không chia cửa sổ chồng của một người sang hai phía.

Ảnh giữ tỷ lệ hình học: dùng cùng quy tắc cắt theo mắt, lề và letterbox (thêm viền để vừa khung) trên các nguồn, không kéo giãn tùy tiện. Không mặc định ảnh mắt vuông MRL có cùng vùng nhìn với cropDROZY. Xác nhận bằng ảnh tổng hợp. Ảnh thiếu/hỏng/che khuất có cờ hợp lệ; không biến thành mắt mở hoặc O0. Báo tỷ lệ không đo được bên cạnh điểm trên ảnh đo được.

Sản phẩm A: bảng nguồn có thật/chưa có, bảng nhãn và đơn vị, phép chia, giao thức ảnh, kế hoạch thử hữu hạn. Main chốt trước B/C; không cần xin người dùng duyệt lại các lựa chọn kỹ thuật trong phạm vi đã giao.

## 5. B — bộ đọc mắt ảnh: ưu tiên xác định giới hạn của mô hình nhỏ

Không bắt đầu bằng ép mọi model chạy trênbo. Khả năng trênPC phải được kiểm trước, rồi mới cân nhắc thu nhỏ. M0 là checkpoint CNN32×16 cũ, chỉ phát lại, không học lại.

Chỉ cho phép ba ứng viên mới, hai khởi tạo11/29, tối đa6lượt học:

| Ứng viên | Cách thử | Câu hỏi |
| --- | --- | --- |
| M1 | Encoder nhỏ cũ, đầu vào64×64 giữ tỷ lệ | Mất chi tiết do ảnh nhỏ có phải vấn đề đáng kể? Các thay đổi tiền xử lý phải công khai, không quy mọi lợi ích riêng cho độ phân giải. |
| M2 | ResNet18 có trọng sốImageNet chính thức, học nhãn mắt MRL, ảnh96×96 | Một bộ ảnh đủ khả năng hơn có đọc mắt người mới tốt hơn không? Đây là ứng viên chất lượng/thầy, chưa phải model chạybo. |
| M3 | CNN16→32→64, giữ lưới không gian2×2, đầu đặc trưng32số, ảnh64×64 | Có đạt gần ứng viên mạnh bằng mạng nhỏ nhưng giữ cấu trúc mí tốt hơn không? |

M2 dùng [Torchvision ResNet18](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet18.html), không lấy checkpoint không rõ nguồn. Thay đầu phân loại bằng Linear512→32, ReLU, Linear32→2; vector32chiều này được học cùng nhãn mắt. Ảnh IR xám lặp thành3kênh chỉ để khớp mạng; không gọi đó là ảnhRGB thật. Chốt chuẩn hóa theo bộ trọng số và cách đổi kích thước. Không tự nâng hạTorch trong môi trường chung nếu xung đột; dùng môi trường riêng.

Recipe chốt trước: M1/M3 tối đa20vòng, AdamW lr0,001, weight_decay0,0001; M2 học đầu mới2vòng lr0,001, sau đó mở khối cuối+đầu tối đa8vòng lr0,0001. Lô64 hoặc giảm một lần vì bộ nhớ, ghi lý do; gradient tích lũy nếu cần giữ lôhiệu dụng64. Cân người rồi lớp chỉ từ phần học. Tăng cường chỉ ở phần học: lật ngang, độ sáng0,8–1,2; không tạo thêm nhãn. Chọn vòng bằng macro-F1 phần chọn cấu hình; không điều chỉnh sau khi nhìn nguồn kiểm ngoài. Lưu đầu ra xác suất và đặc trưng ảnh, không chỉ nhãn cứng.

Nếu có checkpoint RT-BENE đã học, có thể dùng làm tham khảo dự đoán, không tăng lượt học. Phải ghi rõ nguồn nó từng học; không dùng RT-BENE làm tập ngoài độc lập của chính model đã học nguồn đó. Không dựng toàn bộ ROS nếu chỉ cần một hàm dự đoán ảnh mắt. Không dùng mEBAL2 làm phụ thuộc bắt buộc của B.

### Đánh giá và điều kiện đi tiếp

Báo tỷ lệ nhận mắt nhắm, mắt mở, macro-F1, ma trận nhầm, độ phủ, từng người/điều kiệnIR/RGB/kính; số mẫu và đơn vị luôn đi kèm. Thêm đường đánh đổi giữa bỏ sót nhắm và báo nhầm mở. Ngưỡng được chọn trên phần chọn cấu hình, rồi khóa. So các bộ tại cùng mức báo nhầm mắt mở mục tiêu5%, bên cạnh kết quả ngưỡng0,5; không chọn ngưỡng bằng nhãn kiểm ngoài.

Chọn ứng viên bằng phần chọn cấu hình, rồi đối chiếuMRL5người và nguồn ngoài. **Có tiến bộ nghiên cứu** nếu giảm ít nhất20%tương đối số ảnh nhắm bị bỏ sót so vớiM0 ở cùng điểm vận hành5%, không giảm độ phủ quá2điểm phần trăm, và không sụt so vớiM0 trên nguồn ngoài phù hợp. Nếu không có đầu vào choM0 ở nguồn ngoài hoặc không đủ ít nhất100ảnh nhắm từ≥5người, báo thiếu bằng chứng, không bịa tỷ lệ vững chắc. Tính khoảng bất định theo người khi đủ người; ảnh liên tiếp không là quan sát độc lập.

Mốc95%nhận đúng cảhai lớp giữ như **mục tiêu bộ đọc tốt**, không dùng duy nhất nó để bác bỏ mọi lợi ích cho chuỗi. Plan mới cho phép một phép C nghiên cứu nếu có cải thiện so vớiM0 và chất lượng đầu vào hợp lệ; chưa95%thì chưa gọi sẵn triển khai. Không thay đổi ngưỡng thành công sau kết quả.

Nếu chỉM2tốt, giữM2làm mốc nghiên cứu. Nếu cả ba không hơnM0, dừng học ảnh; nêu nhóm lỗi, không tăng kiến trúc/vòng học vô hạn. Nếu EAR trên phép chấm cặp vẫn tốt hơn ảnh, có thể giữEAR; không bắt buộc bỏ nó vì nghi ngờ ban đầu.

## 6. C — học buồn ngủ: hai đường ảnh, một đối chứng EAR

Chỉ bắt đầu khi có video thô, người/thời gian rõ và bộ đọc đủ điều kiện nghiên cứu ởB. Đóng băng cùng bộ đọc đã chọn để tách câu hỏi biểu diễn. Hai đường mới không được dùng crop/chuẩn hóa/chia người khác nhau.

1. **Ảnh → diễn biến mắt → cảnh báo.** Trích điểm nhắm theo thời gian ở nhịp nguồn, đo tỷ lệ thời gian nhắm, đoạn nhắm kéo dài và thống kê sự kiện chớp. So logistic và GRU nhỏ trên cùng thông tin. GRU học quan hệ theo thời gian, thay vì chỉ lấy trung bình cả đoạn.
2. **Ảnh → đặc trưng ảnh → GRU → cảnh báo.** Lấy vector đã học từ cùng bộ đọc:8chiều nếuM1,32chiều nếuM2/M3, lưu đúng kích thước trong hợp đồng. Không chèn phép chiếu ngẫu nhiên chưa học để đổi sốchiều. Cho GRU học chuỗi vector này, không bắt buộc mọi thông tin phải nén thànhmộtđiểmnhắm hoặc vài con số chớp. Đây là cách kiểm liệu bước tóm tắt mắt có làm mất tín hiệu không.
3. **Đối chứng EAR trên cùng video.** Dùng bộ định vị mắt thực sự, không dùng tọa độ đáp án của một nguồn trong khi ứng viên khác phải tự đo. Tách thêm EAR từ tọa độ cấp sẵn nếu muốn chẩn đoán; không trộn hai mốc đó. Chọn ngưỡng/chuẩn hóa từ phần học/chọn, không từ nhãn người kiểm.

Thống nhất mỗi5giây tạo đầu ra từ30giây quá khứ; không dùng tương lai. Dùng thời gian thực của video, không giả số khung bằng số giây; đo nhịp xử lý và khoảng mất mẫu. Khi đo chớp cần nhịp nguồn đủ quan sát sự kiện ngắn; giảm nhịp cho phần chuỗi chỉ sau khi đo mất mát thông tin. Một sự kiện chỉ hoàn tất khi quan sát được kết thúc, không dùng khung tương lai để gán kết quả sớm hơn.

Đo mở/nhắm chỉ cho tỷ lệ thời gian được phân loại nhắm; không tự gọi làPERCLOS chuẩn80%độ khép mí nếu chưa xác minh định nghĩa. Điểm nhắm củaCNN không cùng đơn vị EAR. **Không đưa điểmCNN vào modelUTA cũ như thể đó là bốn thông số chớp cũ.** Mảng UTA tải sẵn chỉ làm đối chiếu lịch sử; phải trích lại cùng bộ đọc/định nghĩa ở các nguồn dùng cho pipeline mới.

Không dùng chuẩn hóa bằng toàn bộ video tỉnh của người kiểm. Mặc định không cần biết trước trạng thái người mới. Nếu thử hiệu chỉnh lúc khởi động thì chỉ dùng quá khứ, không tra nhãn để tìm đúng đoạn tỉnh; xem là một chế độ riêng, không tự thêm trong vòngnày.

### Nhãn theo video không phải đáp án từng5giây

UTA có nhãn cả video. Học bằng cách tổng hợp dự đoán các cửa sổ của một video để so với nhãnvideo, thay vì tuyên bố mọi đoạn con có nhãn thật chính xác như nhau. Cố định cách tổng hợp trung bình xác suất, tính loss ở cấpvideo; sốvideo/nguồn/người quyết định trọng số, không sốkhung. Các cửa sổ của một video luôn cùng phía. Đây là học nhãn thô, cần ghi giới hạn.

Bốn cấu hình được chốt, cùng lịch sử và cách tổng hợp: **EAR/thống kê→logistic; điểm ảnh mắt/thống kê→logistic; thông số sự kiện mắt→GRU; đặc trưng ảnh→GRU**. Hai bộ logistic cho biết đổi bộ đo có giúp không; hai GRU kiểm biểu diễn sự kiện và ảnh. Chốt định nghĩa đầu vào/mặt nạ của từng bộ trước học. GRU1lớp, hidden32; Adam0,001, tối đa20vòng, chọn vòng bằng video của phần chọn mô hình. Hai khởi tạo11/29 cho mỗi cấu hình, tối đa8lượt học. Encoder đóng băng, không tự thêm fine-tune toàn mạng.

Ở hai bộ logistic, dùng đầu tuyến tính+softmax, tối ưu cùngloss ở cấpvideo nhưGRU; không dùng `sklearn.fit` bằng nhãnvideo lặp cho mọi5giây rồi coi đó là cùng cách học nhãnthô. Hệ số phạtL2=0,0001 cố định; không dòC. Việc tổng hợp lossvideo không được kéo nhãnvideo vào đầu vào lúc dự đoán. Mô hình thầy cũ trên đặc trưngUTA không được dùng làm nhãn giả đúng mặc định.

Báo mức trung gian/cao bị thành tỉnh, mức tỉnh bị cảnh báo, macro-F1, từng người và từngvideo. Ngưỡng cảnh báo chọn trên phần chọn với giới hạn báo nhầm video tỉnh≤20%, rồi khóa. Đối chiếu cùng điểm vận hành khi khả thi; không quy đổi20%video thành20%thời gian hay sốchuông/giờ. Tiêu chí nghiên cứu: giảm ít nhất20%tương đối bỏ sót mức cao so với đối chứngEAR cùng dữ liệu, không tăng bỏ sót trung gian, không tăng báo nhầm quá2điểm phần trăm; hai seed phải cùng chiều. Với số người nhỏ, chỉ coi là sàng lọc.

Nếu mô hình tốt theo nhãnvideo, vẫn chưa chứng minh phát hiện đúng thời điểm trong mỗi5giây. Chỉ đo độ trễ và cảnh báo nhầm/giờ khi có nhãn sự kiện/thời gian độc lập trên video liên tục. Không yêu cầu người dùng chấm lại toàn bộUTA; dùng nguồn có nhãn thích hợp hoặc báo chưa đo được.

## 7. D — kiểm nguồn khác và thu nhỏ có điều kiện

Giữ nguyên mô hình/ngưỡng đã chọn để kiểm nguồn ngoài, không chỉnh lại bằng kết quả ngoài. MRL→RT-BENE kiểm đọc mắtRGB chưa đủ chứng minhIR; phải báo riêng. Có thể dùngDROZYđể xem chuyển miềnIR và dùngKSS/Otheo đúng mục tiêu, không gán nhãn nguồn này sang nguồn kia.

DROZY O vẫn có giá trị đối chiếu quan sát. Nếu cần mô hình quyết định riêng choO, cho phép đúng một bộlogistic trên đặc trưng mắt/ảnh đã khóa, luân phiên6người, tối đa6lượt; so với26/0/25trên cùng247đoạn. Đây là đánh giá phát triển bổ sung, **không bắt buộc là mục tiêu tối ưu duy nhất**. Mô hình huấn luyện UTA dự đoán sai một nhãnO chưa đủ để kết luận đọc mắt sai; tách bất đồng nhãn và lỗi đo. KSS cũng không ghi đèO. Không soF1video UTA vớiF1đoạnO để tuyên bố model thắng.

Chỉ khi chất lượng đã cải thiện mới thử mô hìnhthầy–trò: model ảnh mạnh làm thầy, mạng nhỏ học điểm/đặc trưng thầy cùng nhãn mắt, tối đa2lượt. Thầy chỉ sinh hướng dẫn cho dữ liệu phần học; không thêm người kiểm vào học. So mạng nhỏ cùng kiến trúc có/không hướng dẫn, tối đa2lượt đối chứng nếu chưa có đối chứng khớp. Sau đó đo suy giảm chất lượng, kích thước, tốc độ/bộ nhớ trên máy đích. Không tự giả địnhResNet18chạy trênESP32-P4, không tối ưu một model chưa đọc đúng mắt.

## 8. Ngân sách, kiểm và đầu ra bắt buộc

Trần huấn luyện: B6 + C8 + tùy chọnO6 + thu nhỏ4 = **24lượt mới**. Không tính dự đoán/kiểm dữ liệu. Không thêm lượt chỉ vì chưa đạt. Trước mỗi giai đoạn chốt cả ngân sáchCPU/GPU và thời gian dự kiến bằng một kiểm tra tốc độ ngắn; thiếuGPUkhông phải lý do hạ model mạnh thành CNN cũ mà vẫn gọi cùng phép. Không thay môi trường/chiếm GPUđang chạy tác vụ khác.

Nếu nguồn dữ liệu cần thiết không lấy được thì hoàn thành phần độc lập và nộp điểm thiếu cụ thể. Không gọi kế hoạch chưa chạy thành kết quả. Không tự mở nhánh mới sau thất bại; ghi chính xác thử cái gì và chưa biết cái gì.

Main kiểm lại phép chia người, ảnhtrùng, mặt nạchất lượng, nhãn/mốc thời gian, cách học nhãnvideo và tính lại số từ dự đoán; nạp model đại diện và mở rộng kiểm nếu có lệch. Cập nhật tài liệu sau khi có kết quả, giữ lịch sử âm tính. Không sửa README/góiONNXđang bàn giao trước khi có quyết định model mới.

Đầu ra cuối:

- `DATA_AND_LABELS.md`: dữ liệu dùng thật, quyền/dung lượng, nhãn và người đã từng dùng phát triển.
- `EAR_VS_IMAGE.md`: phép so cặp cùngkhung nào có/chưa có, tỷ lệ sai mắt và không đo được theo điều kiện.
- `RESULTS.csv` và dự đoán: tách bài toánmắt/nhãnvideo/nhãnO, cómẫu số và từngngười.
- `KET_LUAN.md`: nên giữEAR, dùngảnh, dùngchuỗiảnh hay chưađủbằngchứng; nguyên nhân nào đã đo được, nguyên nhân nào chỉ là giả thuyết; model nào khả thiPC/bo và chưa kiểm gì.
- Tin nhắn tiếng Việt: bảng so cũ/mới, giảm bỏ sót được bao nhiêu ở cùng mức báo nhầm, tại sao chọn/dừng. Không dùng một sốaccuracychung để trả lời mọi câu hỏi.

Plan này ưu tiên **xác minh bộ đọc mắt đủ tốt → kiểm quan hệ với buồn ngủ trên video nhiều người → kiểm sang nguồn khác → thu nhỏ**, thay vì mặc định mọi thứ phải quay vềEARhoặcDROZY.
