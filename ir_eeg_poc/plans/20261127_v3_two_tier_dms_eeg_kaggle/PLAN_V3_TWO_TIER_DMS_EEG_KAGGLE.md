# Kế hoạch v3.2 — PC trước, hệ hai tầng IR và kiểm chứng công bằng Thầy EEG

Cập nhật 27/11/2026. Thay v3.1; bản cũ giữ ở `archive_v3_1/`. Đây là kế hoạch, chưa phải kết quả v3.2. Giữ nguyên dữ liệu và mô hình v2.1.

## 1. Việc làm trước mắt và các phương pháp được giữ

Mục tiêu: bản tốt nhất trên PC về chất lượng và độ tin cậy khoa học. Hệ giám sát người lái (DMS) dùng camera hồng ngoại (IR), điện não đồ (EEG) hỗ trợ học Tầng 2; ESP32-P4 để sau.

Ba việc tuần này:
1. Khóa nhãn, thời gian, chia người và đối chứng; hoàn thiện một lượt nhỏ xuyên suốt trước lượt GPU lớn.
2. Hoàn thiện nhãn người, xuất thời điểm sự kiện và sàng lọc bộ mốc IR trước trích toàn bộ video.
3. Thử quy trình thu 3–5 người phát triển để đo đồng bộ, chất lượng EEG và lượng phút dương; từ đó chốt quy mô thu chính.

Không loại phương pháp chỉ vì mới/lớn hoặc vì v2 chưa thắng. Không gọi phương pháp chưa đo là chắc chắn cải thiện. Giữ thành phần tốt làm đối chứng; mở rộng theo bằng chứng.

| Phương pháp | Bằng chứng hiện có | Cách giữ và sử dụng |
|---|---|---|
| Camera toàn mặt 24 kênh, TCN-GRU v2 | Tốt hơn riêng mắt trong nghiên cứu DROZY | Đối chứng bắt buộc và phương án dự phòng |
| CNN64 v2 | Giảm mạnh báo nhắm sai MRL VAL, hụt cổng bỏ sót cũ | Giữ ứng viên; không loại chỉ vì hụt một cổng lịch sử |
| ResNet18, ConvNeXt-Tiny / EfficientNet-B0 | Chưa đo v3 | Thử ResNet18 trước, mở một ứng viên lớn hơn khi còn lỗi |
| MediaPipe 478/52, SPIGA / 2D-FAN / InsightFace | Chưa xác minh trên IR đích | Sàng lọc MediaPipe với PFLD, giữ các bộ khác xử lý lỗi còn lại |
| Embedding ảnh và blendshapes | Giả thuyết cung cấp thông tin bổ sung | Giữ, đo đóng góp riêng và giảm chiều trong lượt học |
| B1 EEG + Streaming EA | Có cải thiện nội bộ cho đánh giá hiện tại | Thầy cơ sở; dự báo phải kiểm lại riêng |
| KD mắt mở, hồi quy RT, AUX | Chưa chứng minh lợi ích mới | Giữ cùng đối chứng công bằng, không bỏ vì Thầy ghép chưa thắng |
| Hiệu chuẩn nền cá nhân | Có lý do khảo sát, chưa bảo đảm sửa lỗi | Giữ cùng không nền và nền chưa biết tỉnh |
| SEED-VIG, EEGConformer, CBraMod/LaBraM | Tiềm năng nâng Thầy, chưa chứng minh giúp camera này | Giữ nhánh có điều kiện, không chạy tất cả mặc định |
| NTHU IR và UTA RGB | Tiềm năng tăng đa dạng điều kiện/người | Giữ, tách nhãn và người học/kiểm ngoài |
| Thuê GPU | Công cụ tăng tốc | Thuê khi lượt đo nhỏ chứng minh đáng tiền và quyền dữ liệu cho phép |

## 2. Mốc v2 và giới hạn kết luận

Nguồn: `../../outputs/fullface_eeg_distill_v2_20261126_run01/FINAL_REPORT_V2.md`, `p6_final/final_lock_v2.json`, hai CSV P1/M2b; `../../outputs/camera_eeg_target_study_20261125_run01/eye_event_audit.csv`.

- 244 phút đồng bộ, 45 dương, 13 người, chỉ 8 người đủ hai lớp. Camera AUC 0,8186; B1 EEG 0,7549. AUC đo khả năng xếp điểm dương cao hơn âm, không phải số báo sai/giờ.
- Nhóm `last5_closed=0`: 115 phút, 21 dương, 12 người. Camera 0,7261; EEG 0,8060. Đây là tiêu chí 5 giây cuối, không phải mắt mở cả phút.
- Dự báo v2: camera 0,7898; B1 EEG 0,4847. Không suy lợi ích Thầy hiện tại sang dự báo.
- 0,8559 trong khóa cuối là tổ hợp ba mã khởi tạo trên 273 phút camera; không so như cùng phép đo với 0,8186.
- P1 có 21 mục chưa duyệt. Mắt có 65 dòng/24 clip chưa duyệt. M2b đếm 65 cảnh báo mắt và 21 đầu trên khoảng 5,5 giờ, chưa phải sự kiện thật; 41 cảnh báo mắt ở 7-3, 15 cảnh báo đầu ở Người 4/8.
- Năm người TEST MRL đã xem ngày 19/11; 13 người DROZY đã phát triển lặp lại. Kết quả mới trên các bộ này là phát triển/thăm dò. Chia lại không xóa lịch sử chọn ý tưởng.

## 3. Hợp đồng hai tầng và thời gian

Tầng 1: camera bắt nhắm dài/gật đầu; mục tiêu 1–2 giây phải đo thực. Giữ mốc nhắm 1,2 giây; 1,5 giây là ứng viên chọn trên tập chỉnh. Gật đầu cần diễn tiến chuyển động và phân biệt cúi nhìn xuống, không chỉ đầu thấp ≥1 giây.

Tầng 2 giữ cả hai bài, đầu ra/nhãn/bảng kết quả riêng:

| Bài | Camera tại thời điểm t | Nhãn |
|---|---|---|
| Đánh giá hiện tại, chính vòng đầu | [t−60,t) | mean RT ≥450 ms trong [t−60,t), ≥3 phản ứng hợp lệ |
| Dự báo 30 giây, phụ | [t−60,t) | mean RT trong [t+30,t+60), ≥3 phản ứng hợp lệ |

RT là thời gian phản ứng, PVT là bài bấm khi thấy kích thích, KSS là thang tự chấm buồn ngủ. Không đồng nhất các nhãn. Hồi quy đề xuất `1000/mean_RT_ms`, đơn vị giây⁻¹; khác `mean(1000/RT_ms)`. Khóa cách xử lý bỏ đáp ứng/đáp ứng sớm và lỗi thiết bị trước chạy. Dự báo một khoảng tương lai không tự là báo trước thời điểm khởi phát; muốn tuyên bố đó cần nhãn khởi phát riêng.

Chỉ dùng quá khứ tại lúc xuất điểm; cấm lọc hai chiều/nội suy tương lai/thống kê cả phiên. Nếu chia trong phiên, bỏ vùng giáp ranh đủ toàn khoảng đầu vào và nhãn. Kiểm cắt dữ liệu tại t phải giữ nguyên đầu ra tại t.

Giữ nhóm mắt mở 5 giây cuối với độ phủ ≥80% để đối chiếu v2, cùng ID phút cho mọi mô hình. Mắt mở cả cửa sổ là nhóm riêng, phải khóa quy tắc chớp mắt. Mất mặt là không biết, không là mắt mở/nhắm.

## 4. V3-0 — Nhãn người và kiểm bộ mốc IR

Giữ Gói A 21 clip 5 giây, Gói B 24 clip mắt +21 ứng viên đầu. CSV tổng M2b không có thời điểm: xuất nhật ký `session,start,end,alarm_time,coverage` từ bộ giải mã rồi cắt clip. Không tự tạo nhãn người.

Gói C 12×2 phút là thử hướng dẫn chấm. Lấy cả đoạn không báo, rải người/phiên/kính/ánh sáng; lưu cách lấy mẫu. Hai người chấm độc lập không thấy cảnh báo máy; lớp vẽ mốc để chẩn đoán ở lượt riêng. Khóa biên mắt/đầu, khung không rõ, nối khoảng mất, ghép một cảnh báo–một sự kiện, báo lặp, và phân xử bất đồng. Nhãn chuyển động quan sát được khác suy đoán buồn ngủ.

Đo Recall (tỷ lệ bắt đúng sự kiện), FP/giờ (báo sai mỗi giờ), độ trễ từ khởi phát và từ lúc đủ 1,2 giây, tỷ lệ thời gian không phục vụ. Tập chỉnh/kiểm tách người/phiên. Báo độ đồng thuận và sai khác biên giữa người chấm. Ngáp/nói, cúi/gật phải có mẫu đối chứng.

24 phút không đủ chứng minh báo sai thấp: 0 báo sai vẫn có cận trên một phía 95% Poisson khoảng 7,5/giờ; khoảng 3 giờ không báo sai mới tương ứng 1/giờ. Tương quan theo người còn làm phép tính lạc quan. Mở rộng theo mục tiêu Recall/FP/giờ và số người/sự kiện khóa trước kiểm cuối. Không dùng KSS tỉnh làm nhãn không có sự kiện. Lấy đều KSS không đại diện tần suất thực: báo từng nhóm hoặc trọng số lấy mẫu.

Sàng lọc khoảng 300–500 khung, 20–30 clip rải điều kiện trước toàn bộ 33 phiên. So PFLD/MediaPipe bằng điểm chung gán tay, rung, mất bám, kính/góc đầu và độ trễ toàn luồng; mở SPIGA khi cần. MAR tương quan 0,618 với nhãn tự động chưa chứng minh PFLD sai. Mốc 3D đơn camera là ước lượng; không chọn chỉ vì nhiều điểm hay khớp bộ tự động cũ.

## 5. V3-1 — Bộ mắt PC và cổng thay thế

Giữ CNN64 v2, thử ResNet18; ConvNeXt-Tiny/EfficientNet-B0 là ứng viên mở rộng. Trích crop 96/128 từ ảnh nguồn khi có; phóng ảnh 64 không tạo chi tiết. Lưu tiền xử lý, nguồn trọng số, phép chuyển RGB sang xám. Mạng mở/nhắm không tự chứng minh đo được ánh mắt đờ đẫn.

Tăng cường sáng/tương phản/nhiễu/chói/mờ/dịch crop có đệm, không cuộn vòng. So hàm phạt nhị phân BCE thường với trọng số hoặc Focal khi cần, không bắt buộc chồng tất cả. `pos_weight` tính trong tập học; không cân bằng lớp hai lần vô thức. MRL gốc 0=nhắm,1=mở; cache v2 đã đảo thành `y_closed`.

Chia theo người, kiểm trùng ảnh và phạm vi tiền huấn luyện. VAL là tập chỉnh, TEST tập kiểm; chọn ngưỡng/hiệu chuẩn nhiệt độ trong phát triển, không sửa theo TEST. Ba seed [11,29,47] là mã khởi tạo ngẫu nhiên, không là ba tập người mới.

Cổng lịch sử giữ để đối chiếu: giảm bỏ sót ≥30% từ 9,09%, FPR tăng ≤2 điểm phần trăm từ 36,51%. Không dùng riêng để thay mô hình vì vẫn cho phép FPR 38,51%. Cổng ứng viên mới đề xuất: cải thiện bỏ sót so CNN64 v2 (6,85%) tại FPR ≤4,42%, xác minh mốc cùng giao thức. Có thể chọn đánh đổi khác theo sự kiện nhưng khóa trước kiểm cuối. Không loại CNN64 chỉ vì hụt cổng lịch sử. Quyết định triển khai còn cần sự kiện video, nhóm kính/cảm biến và bất định theo người. Trích bản `v3_pc_features` riêng khi đổi bộ trích.

## 6. V3-2 — Đặc trưng, nền cá nhân và chưng cất

LOPO là lần lượt giữ một người để kiểm. Kiểm tra chéo lồng nhau (nested CV) chọn cấu hình bằng lượt nội bộ trong người còn lại. Chia theo người, không theo khung.

Giữ 24 kênh v2; thử thêm embedding (vector mô tả ảnh) đóng băng học ngoài DROZY. PCA là nén theo hướng biến thiên, chọn {8,16} chiều nội bộ rồi thử nhóm blendshapes (hệ số biểu cảm). Điền thiếu/chuẩn hóa/PCA/chọn biến đều học trên phần huấn luyện từng lượt, cân bằng người/phiên khi lấy mẫu. Chiếu tuyến tính có nhãn cũng tuân thủ lượt. Tinh chỉnh bộ ảnh trên DROZY phải học riêng từng lượt. Tối đa hai cấu hình mỗi câu hỏi ở vòng đầu; lưu sổ thử. Giữ TCN-GRU v2 và ứng viên ghép hai nửa có thứ tự/cả 60 giây; Transformer mở khi có lý do, không bị loại vĩnh viễn.

Hiệu chuẩn: so không nền, nền tỉnh xác nhận, nền chưa biết tỉnh. Năm phút nền chỉ dùng sau phút 5. KSS≤3 chưa đủ, khóa thêm tiêu chí PVT/chất lượng. Nếu cần thông tin đó lúc khởi động, công bố chế độ có hỗ trợ bổ sung. Giữ đặc trưng tuyệt đối + độ lệch nền; sàn độ chia theo đặc trưng từ tập học, mặt nạ thiếu, từ chối nền hỏng và quay về mô hình không nền riêng. Không tự cập nhật theo sự mệt. Kiểm mệt từ đầu, thay ánh sáng/phơi sáng, góc/kính, khác ngày. Không hứa sửa triệt để Người 6.

Giữ B1 + Streaming EA (căn chỉnh hiệp phương sai dần theo quá khứ phiên). EEG+EOG là họ phụ; EOG là điện nhãn đồ. EEG-only không bảo đảm sạch nhiễu mắt/cơ. Kiểm chất lượng, hiệu chuẩn xác suất Thầy, EOG riêng và độ nhạy nhiễu trước khi quy cơ chế cho não.

**OOF (dự đoán ngoài lượt học) phải tạo lại đúng ranh giới.** Giữ Người 8 kiểm Trò thì mục tiêu Thầy cho Người 4 không được sinh từ Thầy từng học/chọn tham số bằng Người 8. Với mỗi phần học Trò S, chia chéo Thầy chỉ trong S; cả chuẩn hóa/chọn tham số/hiệu chuẩn Thầy không dùng người đang được dự đoán. Lặp trong từng lượt nội bộ Trò để người kiểm nội bộ cũng không đi vòng qua Thầy. Lưu người mục tiêu, tập học/tập chọn tham số, lượt, cửa sổ, mã dữ liệu/mô hình. Không tái dùng bảng OOF toàn 13 người cho mọi lượt.

Đối chứng chạy theo giai đoạn, không bỏ nhánh hữu ích:
- A camera cùng bộ trích/kiến trúc/số vòng học.
- A-reg thêm hồi quy RT; nhánh camera ưu tiên mắt mở kiểm tác động cách học.
- C-KD: A-reg + KD đồng đều. KD là Trò học xác suất mềm Thầy.
- C-EO: A-reg + KD mắt mở 1, nhắm 0,25, không rõ 0. Mẫu số không chứa hệ số mắt mở để không triệt tiêu giảm lực tuyệt đối.
- C-control: cùng quy trình, mục tiêu phá đồng bộ. Dịch vài phút có thể còn tín hiệu buồn ngủ chậm; kiểm tự tương quan, giữ đối chứng dịch v2 và bổ sung nếu chưa đủ.
- AUX: giám sát phụ dự đoán mục tiêu sinh lý, vẫn được thử độc lập dù ghép Thầy chưa thắng.

So cùng người/phút/độ phủ/nền/mục tiêu hồi quy. Báo lợi ích từng thay đổi. Camera+EEG có thêm thông tin là phép sàng lọc, không là luật cấm mọi KD/AUX khi ghép chưa tăng. Thầy dự báo phải kiểm đúng nhãn tương lai.

## 7. V3-3 — Nâng cấp có điều kiện, không xóa phương pháp

V3-3A giữ SEED-VIG, EEGConformer, CBraMod/LaBraM và thuê GPU. Mở khi có dữ liệu/quyền phù hợp, Thầy cơ sở có giới hạn cần giải quyết và phép đo chuyển sang camera. PERCLOS là tỷ lệ nhắm mắt, không tương đương RT mắt mở. Không có cặp video phù hợp thì SEED-VIG chưa chứng minh KD camera.

Xác minh có dạng sóng thô, tần số, đơn vị, kênh/tham chiếu, nguồn tiền huấn luyện. Đặc trưng PSD/DE làm sẵn không thay dạng sóng và không tự chứng minh xử lý nhân quả. Thử bộ mã hóa đóng băng+đầu nhỏ, rồi một mô hình tinh chỉnh khi có ích; không chạy mặc định mọi mô hình 23 lượt × 3 seed. O1/O2 so với đối chứng cùng số kênh để tách vị trí với tăng số lượng.

V3-3B giữ NTHU IR kính/đêm, UTA RGB khi có lỗi chuyển miền hoặc cần kiểm ngoài. Người dùng học không dùng kiểm ngoài. Nhãn UTA cả video không là nhãn mắt từng khung hay RT phút. RGB đổi xám không thành IR. Tiền huấn luyện crop phải chứng minh ích trên đích IR.

## 8. V3-4 — Thu người mới và sức thuyết phục

Thu thử 3–5 người thuộc phát triển; dự kiến 20–30 người không phải cỡ mẫu đã đủ cho ΔAUC 0,015. Mô phỏng sức kiểm/lấy mẫu lại theo người từ lô thử để chốt quy mô và quy tắc mở rộng trước tập cuối. Nhiều phút một người không thay nhiều người. Phiên 30–60 phút không bảo đảm chuyển tỉnh→mệt; cân nhắc nhiều phiên khác giờ, ghi giấc ngủ/tác vụ/kính/thiết bị. Không đổi ngưỡng hoặc loại người để tạo đủ dương. Thu có giám sát, không gây buồn ngủ khi lái đường thật.

O1/O2/Fz/Cz/Pz cần ít nhất 5 kênh đo, chưa tính tham chiếu/đất. Kiểm tiếp xúc, bão hòa, nhiễu lưới/chuyển động, mất gói; khóa tiêu chí loại trước xem điểm. EOG đối chứng khi có thiết bị. Mẫu dương là phản ứng chậm, không đồng nhất mọi dạng buồn ngủ.

Đồng bộ mục tiêu <30 ms cần đo lệch cố định/dao động/trôi đầu–giữa–cuối bằng mốc chung. Timestamp là thời điểm gắn mẫu, không mặc định thời gian phơi sáng. Dùng phần cứng nếu phù hợp; phần mềm phải kiểm đầu-cuối. 15 hình/giây cách 66,7 ms nên không hứa biên ảnh chính xác <30 ms. Đo độ trễ màn hình/nút PVT; PVT và mô phỏng lái tách phân tích, kiểm đường tắt động tác bấm.

Giữ lô kín dự kiến 6–8 người sau khóa quy trình; cỡ cuối theo sức kiểm. Tổng 20 giữ 8 thì phát triển 12, không mặc định 14. Tất cả phiên một người cùng tập. Ghi thay đổi thiết bị/người vận hành giữa lô. Người thiếu lớp vẫn báo FPR/độ phủ, AUC trong người không xác định. Thiếu dương tập cuối là giới hạn, không tuyển tiếp tùy điểm đạt.

Khóa một phép so chính C-EO/A-reg cùng chế độ trên mắt mở 5 giây cuối ở đánh giá hiện tại; toàn tập/dự báo là phụ. Khóa cả đối chứng trước mở lô kín một lần. Báo ΔAUC, ΔBA (chính xác cân bằng), FPR, Brier (sai số xác suất), Recall, khoảng bất định ghép cặp lấy mẫu lại theo người. Báo từng seed/trung bình chỉ số/tổ hợp xác suất riêng. ΔAUC≥0,015, ΔBA≥0,020 là mục tiêu thực tiễn đề xuất, không thay khoảng bất định. Ba seed dương không là ba thí nghiệm độc lập. FPR 12–15% là mục tiêu cần định nghĩa trung bình/phân vị, không hứa mọi người đạt.

Không thắng: kết luận chưa phát hiện lợi ích đủ lớn trong giao thức này. Khoảng rộng là chưa rõ, không gọi chạm trần. Muốn loại trừ ích thực tiễn cần khoảng bất định đủ hẹp so mức ích khóa trước.

## 9. V3-5/6 — PC toàn luồng rồi mới nhúng

Khóa `final_lock_v3_pc.json`: nhãn/thời gian/bộ trích/biến đổi/ngưỡng/nền/thiếu ảnh/mã băm. Nạp lại CPU float32 cùng đường tính sai khác <1e-6; GPU/AMP đặt dung sai riêng trước đo. Chạy chính chỉ camera; chế độ nền cần KSS/PVT công bố riêng. Thử toàn luồng 60 phút, bộ nhớ, mất mặt, kính/ánh sáng, độ trễ trường hợp chậm; không lấy tốc độ riêng mạng làm tốc độ hệ. Sau bằng chứng PC mới nén PC→ESP32-P4/INT8 và đánh giá lại.

## 10. GPU, notebook và quyền dữ liệu

Notebook là khung mô hình/hàm hỗ trợ, **chưa có trainer xuyên suốt, nested CV, tạo OOF, chạy đa seed hoặc checkpoint khôi phục**. Chạy hết không lỗi không có nghĩa đã học. Cổng trước lượt lớn: một lượt nhỏ tạo OOF đúng ranh giới, nạp lại và dừng–tiếp tục đạt.

Đo thời gian một cấu hình/một lượt trước nhân theo người×lượt nội bộ×cấu hình×seed×nhánh. Ví dụ 13×3×2×3×4 = 936 lượt nội bộ, chưa tính Thầy/học lại ngoài. Ghi riêng đọc/giải mã/trích/học/đánh giá. Mạng chuỗi nhỏ đo cả CPU; GPU có thể không nhanh hơn. Thuê khi nút thắt là GPU và có ngân sách trần cho câu hỏi. Không hứa tổng 10–30 USD hoặc tốc độ 4090/A100 khi chưa đo.

Hai T4 16 GB không tự thành vùng 32 GB. Công việc mỗi GPU nên là tiến trình riêng, ngẫu nhiên riêng. Xác minh thiết bị/quota/giới hạn phiên thực lúc chạy; không dựa vào P100 đã ngừng hay tỷ lệ quota 1:1 cố định. Tài liệu Kaggle nêu khoảng 12 giờ/phiên, 20 GB đầu ra; không coi là cam kết bất biến. Giá thuê có ngày/nhà cung cấp/lưu trữ.

Checkpoint là trạng thái tiếp tục học: mô hình, optimizer, scheduler, AMP scaler, ngẫu nhiên Python/NumPy/Torch/CUDA, lượt/seed/epoch(vòng học), bộ biến đổi, mã dữ liệu. Lưu nguyên tử mỗi vòng/lượt, thử dừng–tiếp tục, chuyển bản xác minh ra nơi bền vững được phép trước hạn phiên. Không chỉ ghi ổ tạm rồi coi đã an toàn.

Dung lượng ví dụ 291.457 khung × 128 float32 ≈149 MB, 52 hệ số thêm 61 MB, một crop xám 128² uint8 ≈4,8 GB trước nén. UTA 30 giờ × 15 hình/giây ×112² ≈20 GB xám. Muốn 8–15 GB phải ghi giảm tần số/nén/chọn mẫu. Gói 85 MB v2 không có embedding v3.

Private không thay giấy phép. Lập hồ sơ từng MRL/DROZY/SEED-VIG/NTHU/UTA/người mới: điều khoản, dẫn xuất, nhà xử lý/vị trí/lưu bao lâu/ai truy cập/bằng chứng cho phép. Chưa rõ thì xử lý cục bộ. Crop/embedding có thể còn định danh; không gọi tensor tự động ẩn danh. Người mới cần đồng ý phạm vi xử lý ngoài máy. Không tự tải dữ liệu lớn/upload/thuê máy trong bước sửa tài liệu này. Không commit khóa API/mặt/tensor cá nhân/mô hình nặng; kiểm riêng tư cả bảng chi tiết theo người. Xóa ổ thuê không tự bảo đảm xóa mọi bản sao lưu.

## 11. Cổng đi tiếp và nguồn

| Cổng | Đi tiếp khi | Chưa đạt |
|---|---|---|
| G0 | Hợp đồng nhãn/thời gian/chia người và nguồn dữ liệu rõ | Sửa thiết kế trước học lớn |
| G1 | Một lượt xuyên suốt, OOF đúng, nạp lại và tiếp tục đạt | Hoàn thiện mã, không coi khung là trainer |
| G2 | Camera tốt hơn mốc phù hợp, không phá sự kiện/độ phủ | Giữ bộ cũ tốt, thử ứng viên xử lý đúng lỗi |
| G3 | EEG/nền có đối chứng công bằng và bất định rõ | Chẩn đoán nhãn/Thầy/đồng bộ, chưa kết luận trần |
| G4 | Thu thử khả thi, quy mô/lô kín đã khóa | Sửa trên phát triển trước lô cuối |
| G5 | PC khóa, kiểm người mới và toàn luồng | Công bố giới hạn, không chỉnh theo tập cuối |

Nguồn đã đối chiếu trong phản biện, kiểm phiên bản lúc sử dụng: [MediaPipe](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker), [MRL](https://mrl.cs.vsb.cz/eyedataset.html), [DROZY](https://www.drozy.ulg.ac.be/), [SEED-VIG](https://bcmi.sjtu.edu.cn/home/seed/seed-vig.html), [thỏa thuận](https://bcmi.sjtu.edu.cn/home/seed/resource/license/SEED-VIG%20license.pdf), [UTA](https://sites.google.com/view/utarldd/home), [CBraMod](https://github.com/wjq-learning/CBraMod), [LaBraM](https://github.com/935963004/LaBraM), [Kaggle](https://www.kaggle.com/docs/notebooks), [Runpod](https://www.runpod.io/pricing), [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html).


## 12. Trạng thái sửa mã và cách kiểm lại

Đã sửa trong bộ sinh notebook: mẫu số KD giữ mức giảm 0,25; bỏ KD khi trạng thái mắt chưa biết; BCE xác suất tính float32 ngoài autocast; kiểm nhãn/trọng số; cổng ứng viên MRL so CNN64; dịch crop có đệm; kiểm nền thiếu dữ liệu/thời điểm/sàn chia; giữ đặc trưng tuyệt đối; tách xem trước thiết bị khỏi chạy thực; manifest không tự nhận đã đo quota hoặc học. Bộ sinh dùng đường dẫn tương đối và không tự sao chép ra thư mục ngoài repo.

Đã chạy kiểm CPU bằng dữ liệu giả ngày 27/11/2026: cả năm ô chạy được; kiểm hệ số KD, dữ liệu thiếu/gradient, cổng MRL báo sai cao, từ chối nền chưa kết thúc/chưa xác nhận/toàn thiếu, BatchNorm ở chế độ đánh giá, crop không vuông. Chưa xác minh học CUDA, chất lượng dữ liệu thật, tạo OOF hoặc tiếp tục checkpoint. Mạng hai nửa vẫn giữ làm mốc v2; mạng có thứ tự là ứng viên cần triển khai/đo riêng.

Chạy từ D:/test_cam:

```powershell
& ir_eeg_poc/.venv/Scripts/python.exe ir_eeg_poc/plans/20261127_v3_two_tier_dms_eeg_kaggle/build_v3_kaggle_notebook.py
& ir_eeg_poc/.venv/Scripts/python.exe ir_eeg_poc/plans/20261127_v3_two_tier_dms_eeg_kaggle/check_v32_notebook.py
```

Sửa bộ sinh trước rồi sinh lại notebook để không mất thay đổi. Bản v3.1 trong archive chỉ phục vụ lịch sử, không dùng làm kế hoạch đang áp dụng.
