# Luna 2 — Quyết định tự thu IR

Ngày 21/10/2026 (Asia/Bangkok). Memo để Astra phản biện, chưa thực hiện thu. Đã đọc báo cáo 01–06, `config.json` và [đối chiếu pipeline](research_doi_chieu_pipeline.md). Không tải dataset, gửi email hoặc sửa code.

## 1. Chốt phạm vi

Có camera IR, chưa có EEG: dùng thiết bị hiện có, **không mặc định mua EEG**. Pilot 5 người, sau đó 24 người mới nếu qua cổng tiếp tục. Mọi cỡ mẫu, lịch, góc/ánh sáng và ngưỡng QC dưới đây là **đề xuất thực dụng**, không phải chuẩn được xác nhận hoặc power calculation. Con số lấy từ nghiên cứu được ghi nguồn riêng.

PoC hiện có 14 người/28 phiên/3.211 cửa sổ; F1 A/B/C khoảng 0,527/0,571/0,513, C thắng A 2/6; 5 người chỉ một lớp. Cần thêm người và miền camera đích, không chỉ thêm cửa sổ. Video mới đánh giá được A/C; không đánh giá B hoặc chất lượng teacher EEG mới. So sánh A/C chỉ có ý nghĩa khi cùng dữ liệu, ngân sách và tiền xử lý.

## 2. Nhãn và cơ sở protocol

|Phép đo|Cơ sở đã đối chiếu|Dùng trong đợt thu|
|---|---|---|
|KSS|Thang tự báo 9 mức; nguồn gốc Åkerstedt–Gillberg 1990 [1], DROZY dẫn nguồn này [7]. Không phải nhãn ngủ từng giây.|Giữ điểm 1–9; 1–5 thấp, 7–9 cao, 6 không dùng phân loại, theo quy ước PoC.|
|PVT|Bài gốc dùng lượt 10 phút [2]. Protocol chi tiết: ISI 2–10 giây, lapse RT ≥500 ms, false start không có kích thích hoặc RT <100 ms; ưu tiên mean 1/RT và số lapse [3].|Hai lượt 10 phút/buổi; lưu từng trial và lỗi. Không biến một lapse thành nhãn KSS cao.|
|PERCLOS|FHWA mô tả tỷ lệ thời gian mắt đóng ≥80% trong một phút, chú trọng đóng chậm hơn chớp mắt [6].|Chỉ báo mắt phụ, tính từ video đầy đủ; không làm ground truth độc lập cho model cùng nhìn mắt.|

KSS hỏi “Bạn cảm thấy buồn ngủ mức nào ngay lúc này?”, dùng bảng mô tả cố định; bản Việt tự dịch phải ghi chưa được kiểm định, kiểm tra hiểu câu trong pilot. Không hướng người tham gia chọn mức cao. Nguồn gốc không quy định lịch hỏi 5 phút của đề xuất này.

PVT giữ cùng máy, màn hình, thiết bị bấm, phần mềm/phiên bản. Sai số hiển thị và đầu vào cần đo; nghiên cứu PC-PVT đã chỉ ra ảnh hưởng thiết bị [5]. Nếu chưa kiểm tra thời gian phần cứng, ghi `timing_unverified`, chỉ dùng hỗ trợ; không nhận độ chính xác mili giây từ độ phân giải timestamp.

## 3. Lịch thu cố định, ít gián đoạn

Mỗi người: **2 buổi ×60 phút**, cách nhau 2–7 ngày; một buổi ban ngày sau ngủ thông thường, một buổi gần giờ ngủ thường lệ. Hai buổi là hai cơ hội quan sát, không mặc định một thấp/một cao. Thêm **10 phút kỹ thuật riêng sau buổi đầu**, khi người tham gia còn thoải mái.

Chọn ngồi yên trước tác vụ quan sát đơn điệu; simulator chỉ dùng nếu có sẵn và phải ghi thành protocol khác. Không chạy xe thật, yêu cầu thức trắng, giảm ngủ hay dùng thuốc gây buồn ngủ. Có người giám sát; dừng khi muốn nghỉ, khó chịu, ngủ gật lặp lại hoặc KSS 9. Không kéo dài để lấy đủ nhãn; bố trí nghỉ/di chuyển an toàn.

|Phút danh nghĩa|Hoạt động|
|---|---|
|0–5|Đồng thuận, nhật ký ngủ/caffeine/thuốc, chỉnh camera, kiểm tra đồng hồ; tập bấm ngắn.|
|5–15|PVT-10 đầu buổi; KSS ngay trước/sau, không hỏi xen PVT.|
|15–45|Quan sát đơn điệu 30 phút; KSS ở phút 20,25,30,35,40,45.|
|45–55|PVT-10 cuối buổi; KSS sau bài.|
|55–60|Nghỉ, xác nhận tệp/log, kết thúc.|

Mốc là lịch dự kiến: ghi thời điểm thực tế; PVT kết thúc theo implementation, không cắt trial để khớp phút. Nếu quá 60 phút, bỏ phần nghỉ/ghi thiếu hoạt động, không rút ngắn PVT âm thầm.

Quan sát tự nhiên giữ camera chính diện, khoảng cách mục tiêu 60 cm, cao ngang mắt. Ánh sáng **cố định suốt buổi**: sáng phòng mục tiêu 200–400 lux hoặc mờ 5–30 lux; IR emitter giữ nguyên. Nửa người bắt đầu sáng, nửa bắt đầu mờ; buổi hai đổi điều kiện. Giữ màn hình cố định, đo lux thực nếu có máy; thiếu thì lưu trạng thái đèn, không bịa lux. Cách này tránh gắn buổi tối đồng nghĩa ảnh tối.

Ma trận kỹ thuật riêng: 2 ánh sáng ×3 vị trí camera (chính diện, lệch trái/phải khoảng 20°), mỗi ô 1 phút =6 phút. Đổi vị trí camera, không bắt quay đầu liên tục. Bốn phút còn lại: 1 phút mở mắt/chớp tự nhiên; 1 phút lặp đóng 2s–mở 8s; 1 phút đóng 5s–mở 5s; 1 phút quay đầu/che mắt. Gắn `scripted=true` toàn phần này. Nó kiểm tra capture/detector/mắt, **không chứng minh nhận buồn ngủ tự nhiên theo góc**.

## 4. Ánh xạ KSS, uncertainty và người gán nhãn

Lưu KSS là sự kiện điểm: giờ hiện câu hỏi, trả lời, điểm, độ chắc chắn tự báo. Nhãn dẫn xuất tên `weak_kss_association`: chỉ nối điểm ở cuối mỗi đoạn quan sát với **90 giây kết thúc 10 giây trước lúc hiện câu hỏi**. Đây là giả định cục bộ cần kiểm tra trên development, không phải nhãn tức thời được xác nhận. Không nội suy toàn phiên hoặc kéo nhãn qua PVT/đổi điều kiện.

Loại liên kết nếu trả lời chậm >20s, không chắc, có gián đoạn hoặc báo trạng thái vừa thay đổi; giữ nguyên dữ liệu gốc. KSS 6, thiếu và bất đồng giữa các phép đo vẫn lưu riêng, không ép về thấp/cao. Sáu lần hỏi cho tối đa 9 phút nhãn liên kết/buổi: **18 phút/người**, chưa trừ lỗi hoặc KSS 6. Với 24 người, trần là 432 phút/5.184 cửa sổ 5s, không phải cam kết có đủ hai lớp.

Đánh giá chính gom xác suất mỗi đoạn 90s để đối chiếu KSS; metric cửa sổ là phụ. Không báo onset/microsleep. PVT chỉ liên kết với thời gian bài PVT; xem tương quan với KSS, không lan kết quả sang 30 phút quan sát.

Người gán nhãn mắt không xem dự đoán model/KSS: đánh dấu mở, đóng ≥80%, che khuất/không chắc, chớp mắt và biên sự kiện từ video gốc. Hai người chấm độc lập 20% thời lượng, phân tầng theo người/ánh sáng/góc, cộng mọi đoạn khó; phân xử sau khi đo đồng thuận. Đề xuất kappa ≥0,80; báo thêm agreement/confusion khi hiếm mắt đóng, không chỉ kappa. Nếu chưa đạt, sửa hướng dẫn trên pilot và chấm lại; không sửa nhãn theo model.

Tính phút P80 theo thời gian quan sát hợp lệ, xuất cả độ phủ và tỷ lệ thô. Bản loại chớp có thể dùng quy tắc sự kiện đóng ≥0,5s **do dự án đề xuất**, đặt tên `P80_slow_proxy`; không gọi đó là định nghĩa PERCLOS chuẩn đã tái lập. Mắt không thấy là unknown, không tính như mở. 5 ảnh/5s của CNN hiện tại không đủ làm bộ đo này.

## 5. QC, timestamp và dữ liệu cần giữ

Các tiêu chí sau là cổng đề xuất, chốt sau pilot rồi khóa trước scale:

- Thử camera IR thực ở cấu hình mục tiêu 640×480/30fps nếu hỗ trợ; lưu fps thực, exposure/gain, emitter, kính, vị trí. Giữ video gốc trước crop/32×32.
- Timestamp từng frame: sequence, thời gian thiết bị nếu có, monotonic lúc nhận, PTS; ghi queue/drop/duplicate/disconnect. Cùng đồng hồ monotonic cho KSS/PVT; lưu mốc UTC đầu/cuối. Không lấy `frame/fps` thay thời gian đo.
- Không timestamp đảo chiều không giải thích được; mục tiêu mất frame <1%. Gap >0,2s đánh dấu đoạn hỏng, không nhân bản ảnh để che lỗi. Timestamp lúc nhận chưa chứng minh thời điểm phơi sáng; kiểm tra marker đầu/cuối để phát hiện drift, ghi uncertainty nếu chưa đo được.
- Cửa sổ CNN: đủ 5 ảnh gần vị trí yêu cầu trong ≤0,10s, kế thừa config; không chứa gap lớn hoặc hoạt động bị loại. Mục tiêu crop đúng ≥90% thời gian quan sát, báo theo từng điều kiện.
- Phút chấm mắt: thấy mắt ≥90% thời gian, không gap >0,2s; không đạt thì P80=null. Kiểm tra trực quan đầu/giữa/cuối mọi buổi; lỗi nén che mí mắt phải chỉnh capture ở pilot.

Manifest cần `(dataset_id, subject_id, session_id)`, định danh người toàn cục nếu trùng nguồn, split, consent_version, protocol_version, video/timestamp/annotation paths, `label_type`, thời gian/giá trị nhãn, uncertainty, scripted, điều kiện, QC và `has_eeg=false`, `eeg_path=null`. Thông tin định danh/đồng thuận cất riêng; hạn chế truy cập video mặt, thống nhất thời hạn giữ và cách rút dữ liệu.

## 6. Vì sao 5 rồi 24, khi nào dừng

Pilot 5 người =10 buổi, **10 giờ 50 phút** kể cả kỹ thuật. Chỉ tiếp tục khi ≥4/5 người qua QC và có ≥2 người đạt cao, ≥3 người đạt thấp, mỗi nhóm ở mỗi người có ≥2 liên kết KSS hợp lệ. Nếu không có cao tự nhiên, dừng nhánh phân loại buồn ngủ; giữ kết quả capture/mắt, không thay bằng diễn nhắm mắt. Sửa protocol chỉ trong development rồi đánh giá lại khả thi, không tự động mở rộng.

Chọn **24 người mới**, thay vì 20–30 tùy hứng: chia trước 12 train/4 validation/8 locked test; pilot chỉ phát triển protocol. Đây là thỏa hiệp ngân sách và số người test, không đủ để hứa phát hiện mức tăng F1 nào. Scale cần 52 giờ thu; người nhiều cửa sổ vẫn chỉ là một cụm độc lập. Hướng tuyển đa dạng tuổi trưởng thành/kính/ngoại hình trong khả năng, không tuyên bố đại diện dân số.

Sau 8 người development đầu, nếu <3 người có ≥2 liên kết cao hợp lệ thì dừng tuyển scale để phản biện lại khả thi. Không thêm phiên vô hạn hoặc gây thiếu ngủ. Sau thu, báo số người/phút thực mỗi lớp và số người có cả hai lớp. Nếu test thiếu một lớp, không gọi đó là đánh giá phân loại hai lớp hoàn chỉnh; không thay người sau khi xem kết quả.

Khóa danh sách người trước trích frame; test không dùng tiền huấn luyện, normalization, calibration hay chọn ngưỡng. Test cũ đã xem chỉ là development minh bạch. Khóa model/config/nhãn/QC trước mở test mới; báo A/C cùng người, bootstrap theo người và chênh lệch theo cặp, không coi cửa sổ là mẫu độc lập.

## 7. Chi phí dữ liệu và phương án nhỏ

Tổng pilot+scale: 62 giờ 50 phút. Giả định codec trung bình **2 Mb/s**, video khoảng **56,55 GB**; 4 Mb/s gấp đôi. Khoảng 6,786 triệu frame ở 30fps; timestamp 50 byte/dòng khoảng 339 MB. Gray8 thô 640×480×30 khoảng 2,085 TB. Đây là phép tính dung lượng, không phải bitrate đã đo; đo pilot rồi dự toán lại. Ở 2 Mb/s, hai bản gốc kiểm checksum và phần làm việc dự phòng 25% khoảng 128 GB; dự trù 150 GB trống.

Thiếu ngân sách: hoàn thành pilot, sau đó tối đa 8 người mới ×2 buổi; khóa model trước thu để làm đánh giá khả thi ngoài miền, không tuning bằng 8 người này. Thiếu timing PVT đáng tin thì hạ nó thành phép đo thăm dò, không thay KSS. PVT-B 3 phút có ISI 1–4s và lapse 355ms trong nghiên cứu riêng [4]; nếu chọn phải đổi protocol trước thu, không cắt PVT-10 rồi trộn kết quả. Trang PC-PVT yêu cầu đăng ký/email [8]; chưa đăng ký, chưa cài.

Trước huấn luyện cần importer video-only và schema/mask đúng như memo parent: prepare hiện mở EDF, train đọc EEG bắt buộc. Không điền EEG giả/ghép chéo người; loss EEG chỉ ở cặp thật đồng bộ, video-only chỉ loss nhãn. Đây là việc tiếp theo, chưa được triển khai trong nghiên cứu này.

## 8. Nguồn và mức truy cập

Chỉ 8 nguồn primary/official; kiểm tra ngày 21/10/2026. Mở trang/PDF nghiên cứu không đồng nghĩa đã tải dataset hoặc phần mềm.

1. [Åkerstedt & Gillberg, 1990, KSS gốc](https://pubmed.ncbi.nlm.nih.gov/2265922/), DOI 10.3109/00207459008994241. Chỉ mục trả abstract; mở trực tiếp không trả đủ nội dung. Chưa đọc toàn văn; nhận diện thư mục đối chiếu [7], không suy protocol chi tiết từ snippet.
2. [Dinges & Powell, 1985](https://link.springer.com/article/10.3758/BF03200977). Đã mở abstract nhà xuất bản; toàn văn có giới hạn truy cập.
3. [Basner & Dinges, 2011, PVT-10](https://www.med.upenn.edu/uep/assets/user-content/documents/Basner2011-MaximizingsensitivtyofthePVTtosleeploss.pdf). PDF tác giả, đã mở; Table 3 là căn cứ thông số PVT.
4. [Basner và cộng sự, 2011, PVT-B](https://www.med.upenn.edu/uep/assets/user-content/documents/Basner2011-ValidityandsensitivityofabriefPVT.pdf). PDF tác giả đã mở; không chứng minh PVT-B tương đương mọi bối cảnh.
5. [Khitrov và cộng sự, PC-PVT, 2014](https://link.springer.com/article/10.3758/s13428-013-0339-9). Toàn văn nhà xuất bản đã mở; Methods/Discussion về kiểm tra timing.
6. [FHWA, PERCLOS, 1998](https://rosap.ntl.bts.gov/view/dot/113/dot_113_DS1.pdf). Tech Brief chính thức đã mở, trang 1–2; không phải chuẩn QC cho camera hiện tại.
7. [Massoz và cộng sự, DROZY, 2016](https://orbi.uliege.be/handle/2268/191620). Trang tác giả đã mở, xác nhận nghiên cứu IR và thư mục KSS/PVT; không tải ZIP, không coi link dữ liệu là đã truy cập dữ liệu.
8. [BHSAI, trang đăng ký PC-PVT](https://pcpvt.bhsai.org/pcpvt/register.xhtml). Đã mở, xác nhận điều kiện nhận link qua email; chưa gửi biểu mẫu.
