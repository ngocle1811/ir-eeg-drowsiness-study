# Kế hoạch hợp nhất: kiểm mắt–miệng, dữ liệu thật và phép so công bằng

Ngày 05/11/2026, UTC+7. Đây là bản cập nhật cho [kế hoạch 13](13_ke_hoach_nghien_cuu_va_so_sanh_cong_bang.md) và [kế hoạch 17](17_sau_duyet_E4A_nhan_canh_bao_va_ke_hoach_20261031.md). Các kết quả lịch sử giữ nguyên. Đợt thực hiện mới lưu ở [research_execution_20261105](../outputs/research_execution_20261105/).

## 1. Việc làm trước mắt

Hai người tiếp tục chấm độc lập bằng đúng gói và mã đã được giao. Cuối buổi lưu, xuất JSON và giữ bản sao. Chỉ khi người dùng xác nhận bàn giao thì bản xuất mới được tiếp nhận để nghiên cứu; bản tiến độ không tự thành bản hoàn tất. Không cần chờ chấm xong để kiểm kỹ thuật miệng, DMD hoặc thử cách chọn vòng học E30.

Đợt này ưu tiên bốn công việc độc lập: kiểm tỷ lệ mở miệng; chạy cặp mắt so với mắt + miệng trên cùng đoạn; thử cách chọn vòng học E30; kiểm nguồn DMD. Công cụ chấm được kiểm trên bộ giả riêng. Phần chuẩn bị H3 và camera mục tiêu tiến hành song song, chưa phát sinh tiền hay dữ liệu thu mới.

**Không có cam kết thêm miệng, thêm nhãn chi tiết hoặc học trước sẽ làm điểm cuối tăng.** Phải đo riêng chất lượng nhận dấu hiệu và chất lượng nhiệm vụ cuối. DROZY đã được dùng phát triển nhiều lần; kết quả mới trên bộ này vẫn là thăm dò.

## 2. Các loại nhãn và đầu ra phải giữ riêng

| Công việc | Đầu vào | Nhãn dùng học/chấm | Đầu ra và giới hạn |
|---|---|---|---|
| Phân loại KSS lịch sử | Ảnh hoặc số đo camera trong 30 giây vừa qua | KSS là mức buồn ngủ người tham gia tự báo theo phiên: 1–5 thấp, 7–9 cao; loại 6 | Điểm thấp/cao của đoạn theo nhãn phiên; không chỉ ra thời điểm bắt đầu ngủ |
| Mức quan sát | Video đoạn mục tiêu 5 giây và tối đa 25 giây trước | O0/O1/O2 hoặc không xác định do người xem chấm | O0 nghĩa là chưa thấy dấu hiệu rõ, không chứng minh tỉnh; chưa có bộ hoàn tất được bàn giao trong yêu cầu này |
| Sự kiện | Diễn biến video và mốc thời gian nguồn | Khoảng mắt gần khép, ngáp, gật đầu và độ chắc của người chấm | Mở miệng lớn không tự thành ngáp; mắt khép lâu không tự thành ngủ thoáng qua |
| Chất lượng | Vùng mắt/miệng/mặt, thời gian và khung nguồn | Mờ, che, quay mặt, mất mặt, không nhìn được | Thiếu số đo/không nhìn được không phải nhãn thấp, O0 hoặc không sự kiện |

Nhãn chi tiết hướng dẫn học rõ hơn nhưng không thêm thông tin miệng vào đầu vào chỉ có mắt. **EAR (Eye Aspect Ratio)** là tỷ lệ mở mắt; **MAR (Mouth Aspect Ratio)** là tỷ lệ mở miệng tính từ điểm môi, đều không có đơn vị. Thêm MAR mới bổ sung nguồn thông tin miệng. Học trước nhận mắt không tự bổ sung ngáp hoặc chứng minh cảnh báo buồn ngủ tốt hơn.

Mức KSS 6 vẫn có trong trang xem dữ liệu và bộ chấm thử; nó không được âm thầm đưa vào nhãn thấp/cao của phép so lịch sử. Nếu đổi mục tiêu phải đặt nhánh mới, với đối chứng cùng mục tiêu mới.

## 3. Đối chiếu trạng thái và thay đổi ưu tiên

Trạng thái trong bảng phân biệt **đã làm**, **đang làm**, **đề xuất**, **chờ đầu vào**. Đầu ra mới được xác nhận ở báo cáo thực hiện cuối đợt; tên E cũ giữ để truy vết.

| Công việc/mã nhánh | Bằng chứng đã có | Trạng thái và ưu tiên mới | Đầu vào → đầu ra | Điều kiện đi tiếp | Chưa đạt thì xử lý | Phụ thuộc và việc song song |
|---|---|---|---|---|---|---|
| E0–E2 | [Báo cáo 15](15_ket_qua_dot_1_so_sanh_cong_bang_20261028.md), thư mục `experiments/20261028_camera_screening_v1` | Đã làm; giữ đối chứng lịch sử | Chỉ mục chung, ảnh/EAR/KSS → dự đoán đã lưu | Chỉ tái dùng khi người, đoạn, nhãn và quy trình thật sự khớp | Nếu khác điều kiện thì chạy lại đối chứng mới | Không chờ nhãn A/B |
| E4A, ảnh mắt học từ đầu | [Báo cáo 16](16_ket_qua_E4A_anh_vung_mat_20261030.md), [kiểm định 01/11](../outputs/e4a_human_ear_e30_audit_20261101/bao_cao_kiem_dinh_E4A_E30_20261101.md) | Đã làm; không đánh dấu lại là chưa chạy | Ảnh mắt 30 giây → KSS thấp/cao | Dùng để truy vết, không chọn triển khai từ một điểm | Phân tích suy biến, giữ cả lần chạy kém | Song song kiểm MAR/DMD |
| 93 nhãn mắt và chính sách ngưỡng | Báo cáo kiểm định trên; [báo cáo ngưỡng](../outputs/recall90_threshold_audit_20261101/bao_cao_nguong_uu_tien_khong_bo_sot_20261101.md) | Đã làm; không học lại chỉ để tái tạo bảng | Nhãn mắt đã xuất riêng; điểm đã lưu → đối chiếu mắt/ngưỡng | Giữ đúng nguồn và mẫu số | Không tạo nhãn cho mẫu chưa chấm | Nhãn mắt không thay KSS hoặc nhãn A/B mới |
| E3-MAR-QC | [Báo cáo 11](11_pfld_dau_thieu_mieng_goc_dau.md); [kiểm mới và hướng dẫn duyệt](../outputs/research_execution_20261105/mar/README.md) | Đã kiểm kỹ thuật; gói 60 video và ảnh chồng điểm đã có; chờ người duyệt sau vòng A/B độc lập | Điểm môi, video, thời gian → 83.700 mốc truy vết, 30 mẫu ngẫu nhiên + 30 mẫu khó, biểu mẫu trống | Nguồn/thời gian/công thức được đối chiếu; cần xác nhận chất lượng từng tình huống, không coi hữu hạn là đo đúng | Chưa đủ phủ nói/ngáp/tay che/quay mặt thì bổ sung mẫu phát triển; không gán nhãn hộ người | Kiểm song song mắt; không đưa điểm/gợi ý vào A/B đang chấm |
| E3-MM-558, cặp thống kê | Thử cũ 486 đoạn giữ riêng; nay có [kết quả mới 558 đoạn](../outputs/research_execution_20261105/mar/metrics_mean_over_seeds.json) | Đã chạy thăm dò và kiểm số liệu; chính sách recall90 chưa cho lợi ích khi thêm MAR | Cùng 558 đoạn EAR hoặc EAR+MAR → hồi quy logistic, bộ phân loại học trọng số từ thống kê; 6 bản ngoài cho hai nhánh | Giữ điều kiện so chung; trạng thái MAR chưa qua người duyệt đã khóa trước học | Không chọn theo chính sách phụ có điểm đẹp; duyệt phép đo, sửa lỗi nếu có rồi chạy cả cặp | Không chờ nhãn A/B; học nhận biểu hiện chi tiết vẫn chờ bản nộp |
| E3-MM-558, cặp mạng chuỗi | G30 đã có ở E1/E4A; nay thêm MAR trên đúng 558 đoạn và [kiểm độc lập tính toán](../outputs/research_execution_20261105/mar/verification.json) | Đã chạy một cấu hình, 18 bản ngoài cho hai nhánh; chưa có lợi ích rõ | 150 mốc trong 30 giây, mắt hoặc mắt+MAR và dấu thiếu → cùng bộ thời gian; 1.418 → 1.450 tham số | Quy tắc chọn vòng cũ giữ nguyên; kết quả mới không làm MAR thành đã qua chất lượng | Giảm báo nhầm nhưng tăng bỏ sót không tự là tốt hơn; cần người duyệt và ảnh mục tiêu | Dùng chung chỉ mục với cặp thống kê; không thêm EEG/góc đầu/DMD/H3 |
| E30-SELECT-AUC | Mục 9 báo cáo ngưỡng từng là đề xuất; nay có [đối chứng đã chạy 05/11](../outputs/research_execution_20261105/e30_epoch/README.md) | Đã chạy và kiểm độc lập: 2 nhánh × 3 lượt ngoài × 3 seed; chưa có lợi ích đủ cơ sở đổi quy tắc | Cùng 558 đoạn/ảnh mắt/KSS → dự đoán, số đếm, bất định và kiểm chuyển ngưỡng | Quy trình và kế hoạch bất định đã khóa trước ngoài; quy tắc hiện tại chạy mới làm đối chứng chính | Lưu kết quả chưa ủng hộ giả thuyết; không dò tiêu chí trên nhóm ngoài. Chưa kiểm học tiếp sau điểm dừng chung | Riêng với mắt+miệng; không phải thử DMD |
| Công cụ chấm và nghiệm thu giao diện | [Bàn giao 05/11](../outputs/temporal_annotation_20261104/BAO_CAO_BAN_GIAO.md); [kiểm mới trên bộ giả](../outputs/research_execution_20261105/annotation_sandbox/README.md) | Đã kiểm máy chủ/lưu/khôi phục; có [bản sửa đường dẫn xuất riêng chưa áp dụng](../outputs/research_execution_20261105/annotation_sandbox/annotation_update/README.md). Giao diện thật chờ do công cụ bị chặn URL Windows | Mã nguồn sao riêng, kho/cổng thử → log kiểm và diff bản sửa | Phải quan sát được thao tác; logic mô phỏng và máy chủ không đủ nghiệm thu bố cục | Giữ mục UI chưa kiểm; áp dụng bản cập nhật chỉ sau lưu/xuất/sao lưu/đóng ứng dụng | Không dừng ứng dụng thật; không chạy prepare/package vào bộ đang dùng |
| Chấm thử hai người | Sáu phiên, bốn người, 714 đoạn 5 giây/người và luyện tập riêng | Người dùng đang chấm; nhánh phân tích chờ bản xuất được xác nhận | Hai bản nộp độc lập cùng bộ/phiên bản → kiểm độ phủ, đồng thuận trước thảo luận | Đủ bản hoàn tất, đúng nguồn/người/bộ/phiên bản; giữ bản gốc bất biến | Bản thiếu giữ là tiến độ; không tự điền hoặc giả làm A/B | Không chặn các nhánh máy; không công bố gợi ý đáp án các phiên đang chấm |
| DMD-AUDIT / E4B-DMD có điều kiện | [Kiểm thật 05/11](../outputs/research_execution_20261105/dmd/BAO_CAO_DMD_20261105.md), [YuNet 30 ảnh gốc](../outputs/research_execution_20261105/dmd/eye_pilot_03/README.md) | Đã giải mã 16.536 khung/3 video, kiểm 4 JSON; đã có đường trích tự động 60 vùng mắt. Học trước chờ chất lượng/phủ người và khóa đối chứng | RGB/định danh/nhãn → kiểm nhãn/PTS/ảnh và vùng cắt có truy vết | Tách người trước trích học/chấm; nguồn học thuật đã có bằng chứng; cần duyệt vùng mắt trên thêm người | Giữ lượt seek ảnh hỏng không hợp lệ; không gọi 30/30 tìm mặt là cắt đúng; opening/closing/undefined riêng | Không chờ MRL; không gọi DMD hoàn tất E4B-MRL hoặc đã tăng điểm KSS |
| E4B-MRL | Nguồn từng hết thời gian chờ ở lượt 31/10 | Chờ nguồn được xác minh; không chặn dự án | Ảnh hồng ngoại mở/đóng có quyền dùng → học trước rồi học đích | So cùng kiến trúc và quy trình học đích; kiểm chuyển miền sang IR/camera mục tiêu | Không thay MRL bằng DMD mà giữ tên thí nghiệm | DMD là nhánh khác, không mặc định có IR/EEG |
| H3-PREP / nhánh dữ liệu AI | Có ý tưởng, chưa có bằng chứng cải thiện nhiệm vụ đích | Đang chuẩn bị; sinh video/học còn có điều kiện | Tình huống thiếu, nguồn chính thức, mẫu lệnh và bảng chi phí → thiết kế A/B/C | Có đối chứng thật, quyền dùng đầu ra để học, ngân sách và người duyệt | Không chi tiền, thuê máy hoặc tải video người thật ra ngoài; dừng riêng bước phụ thuộc | Làm giấy tờ/mẫu lệnh song song; chưa đưa H3 vào cặp miệng |
| E7, camera mục tiêu | Có thiết kế triển khai; chưa có số đo bo đủ bằng chứng | Đang chuẩn bị biểu mẫu; đo thật chờ thiết bị | Camera/ESP32-P4/time log → ảnh thật, tài nguyên đầu-cuối và số khung mất | Đo camera → tìm mặt/điểm → số đo/mạng → quyết định | Không suy tốc độ từ số tham số; sửa công đoạn lỗi rồi đo lại | Có thể chuẩn bị ngay; không chặn nghiên cứu trên máy |
| E8, người/camera mới | DROZY đã luân phiên dùng phát triển; bộ chấm thử không là tập cuối độc lập | Chờ người mới, chuẩn bị danh mục nhóm | Người phát triển tách người cuối → bộ đánh giá sau khóa | Không dùng người cuối để chọn cắt ảnh/chuẩn hóa/học trước/ngưỡng | Dữ liệu đã dùng chỉnh thiết kế phải chuyển về phát triển; thu nhóm khác | Không đánh dấu hoàn tất chỉ vì chia lại DROZY |
| EEG, góc đầu, dự báo 30–60 giây | Cách cũ đã có đối chứng nhưng chưa chứng minh lợi ích ổn định; nhãn tương lai chưa phù hợp | Đề xuất có điều kiện, chưa mở đồng thời đợt này | Camera ổn định + nhãn/đồng bộ đúng đích → phép so riêng | EEG là điện não đồ; cần kiểm nhiễu mắt/cơ/hàm; dự báo cần nhãn chuyển trạng thái thật | Không nội suy KSS phiên thành nhãn từng giây; không coi diễn động tác là buồn ngủ thật | Sau đối chứng camera và nhãn phù hợp; không gộp vào E3/E30 |

Ba thay đổi so với lịch cũ: **kiểm miệng cùng lúc với mắt; kiểm DMD trước để MRL không chặn; bỏ thứ tự cứng chấm hết rồi mới làm mọi nhánh học**. E3–E8 không được đánh dấu hoàn tất chỉ nhờ bản kế hoạch hoặc một kiểm nhỏ.

## 4. Quy trình khóa và thực hiện

**Protocol** là bản quy định cách làm trước khi xem kết quả ngoài. Mỗi nhánh mới có cấu hình riêng, danh mục đầu vào và dấu nhận biết nội dung tệp (SHA-256). Không sửa protocol đang giao A/B. Mã mới đặt trong thư mục đợt này; đầu ra không ghi vào thư mục lịch sử.

1. Kiểm chỉ mục: 558 đoạn chung, cùng người/phiên/mốc/KSS giữa các bản. Hồ sơ cũ có 292 thấp và 266 cao; phải đối chiếu bằng dữ liệu trước dùng. Mẫu số độ phủ cũ là 591 mốc đúng mục tiêu, không tính 95 mốc KSS 6. Nếu chỉ mục khác, dừng ghép so với điểm lịch sử và ghi nguyên nhân.
2. Khóa tách theo người, nguồn ảnh, thời gian, cách lấy mẫu quá khứ, xử lý thiếu, cấu hình, ngân sách học và ngưỡng. Không chia ngẫu nhiên từng khung. Cùng người ở nhiều phiên/góc hoặc biến thể cùng nguồn phải ở cùng nhóm trong mỗi lượt.
3. Chạy nhỏ để kiểm đường dữ liệu, bộ nhớ và thời gian; đây không phải điểm kết luận. Giới hạn số luồng CPU, bộ xử lý trung tâm, và lượng dữ liệu giữ trong RAM, bộ nhớ làm việc. Không dừng tiến trình của người chấm. Nếu máy thiếu tài nguyên, giảm tải hoặc hoãn riêng lượt nặng.
4. Khi kiểm kỹ thuật đạt thì chạy chính cấu hình đã khóa. **Epoch** là một vòng qua nhóm học; **seed** là số điều khiển ngẫu nhiên để có thể chạy lại, không phải người mới. Dùng các lần khởi tạo đã định; không chọn lần tốt nhất để đại diện tất cả.
5. **Validation**, nhóm dùng chọn mô hình/ngưỡng, được tách khỏi nhóm chấm ngoài. Chỉ dùng nhóm này để chọn, rồi khóa trước chấm ngoài. Không tạo dự đoán validation cho seed chưa được chạy.
6. Xuất điểm/nhãn từng đoạn, ngưỡng, số đếm đúng/sai và bảng từng người/seed. Tính lại bằng mã riêng, kiểm độ phủ và các bản luôn cao/thấp. Chỉ đánh dấu kết quả đã chạy khi có tệp thật và phép kiểm đạt.

Nhánh MAR có hai cặp riêng: thống kê mắt so với thống kê mắt+miệng bằng cùng hồi quy logistic; mạng G30 mắt so với mạng thời gian cùng thiết kế thêm MAR và dấu thiếu. Cả hai dùng lịch sử 30 giây, nhịp 5 mẫu/giây và cùng đoạn. Mỗi cặp có cùng cơ hội chọn cấu hình. Báo số tham số khi tăng đầu vào. Thiếu MAR được điền theo thống kê **nhóm học** cùng dấu thiếu, không điền số thô 0 rồi gọi là miệng khép.

Nếu chất lượng làm thay tập đoạn, chạy lại **cả hai** bản trên tập mới; báo lý do loại và tỷ lệ còn lại trên tập gốc. Nếu chưa có nhãn người duyệt MAR, ghi trạng thái **thăm dò, chất lượng miệng chưa được xác nhận** trước học. Kết quả đẹp không thay đổi trạng thái này. Mọi lỗi công thức/nguồn/thời gian phải sửa trước chạy chính.

Nhánh E30 chỉ đổi quy tắc chọn vòng. **AUROC** đo khả năng xếp hạng nhóm cao so với thấp khi xét nhiều ngưỡng; không bảo đảm điểm là xác suất đúng hoặc ngưỡng chuyển tốt sang mô hình học lại. Cấu hình, ảnh, kiến trúc, nhãn, người và seed giữ chung; quy tắc hòa, dừng sớm/học lại và ngưỡng được ghi ở protocol nhánh trước chấm ngoài. Không thêm miệng hoặc dữ liệu ngoài vào phép thử này.

## 5. Chỉ số và điều kiện chọn tiếp

| Cần báo | Cách hiểu và quy tắc |
|---|---|
| Độ đúng cân bằng | Trung bình tỷ lệ nhận đúng hai lớp. Ví dụ nhận đúng 80% thấp và 60% cao cho 70%; luôn báo một lớp cho 50% nếu tập có hai lớp |
| Macro-F1 | Trung bình F1 của hai lớp, kết hợp tìm đủ và dự đoán đúng; thang 0–1, không phải phần trăm mọi đoạn đúng |
| AUROC | Đo xếp hạng cao/thấp qua nhiều ngưỡng; không thay chỉ số ở ngưỡng vận hành |
| Recall cao | Trong 100 đoạn mang nhãn cao tìm đúng bao nhiêu; bỏ sót bằng phần còn lại |
| Báo nhầm thấp | Trong 100 đoạn thấp bao nhiêu bị báo cao; không đổi thành số đợt còi/giờ |
| Độ phủ | Số đoạn trả lời/mẫu số mốc cần xét; không coi đoạn loại hoặc mất mặt là thấp |
| Dự đoán hằng | Tỷ lệ lượt/seed báo toàn cao/toàn thấp và tỷ lệ mọi đoạn báo cao; luôn cao không là thành công |
| Theo người và seed | Báo tách, rồi ghi rõ cách gộp: gộp đoạn trong mỗi seed và trung bình seed; báo riêng trung bình lượt nếu dùng |

Chính sách ngưỡng chung: chọn ngưỡng đạt recall ≥90% ở nhóm chọn rồi giảm báo nhầm; khóa cách hòa trước chạy. 90% là mục tiêu nghiên cứu, không là chuẩn an toàn. Chấm ngoài bằng ngưỡng đã khóa, không ép lại cho đủ 90%. Giữ bảng ngưỡng lịch sử để truy vết khi phù hợp.

Xem lợi ích cùng bất định, bỏ sót, báo nhầm, độ phủ và độ ổn định theo người. Tăng 3 điểm phần trăm cân bằng chỉ là mốc thực dụng tham khảo; không tự động chọn hệ thống. Nếu chưa rõ lợi ích, giữ ứng viên đơn giản và ghi chưa phân biệt được. Không kết luận hai phương án tương đương chỉ vì chưa thấy tăng.

Nếu ước lượng khoảng bất định bằng lấy mẫu lặp, lấy cả cụm người và giữ cặp dự đoán; không coi hàng nghìn khung/đoạn hoặc ba seed là hàng nghìn người độc lập. Ít người và tái dùng DROZY vẫn giới hạn kết luận. Số đợt báo nhầm/giờ và độ trễ chỉ báo khi có video liên tục, nhãn sự kiện và quy tắc gộp cảnh báo phù hợp.

Trang `feature_timeline.html` phục vụ khám phá, không thay phép thử lợi ích dự đoán. Nếu làm tương quan phải ghi biến, đơn vị, ghép thời gian, dữ liệu thiếu, cấu trúc người/phiên; EEG cần kiểm nhiễu cơ/hàm và đồng bộ. Vài đỉnh cùng tăng không chứng minh liên hệ buồn ngủ. Đồ thị lọc ngoại tuyến có thể dùng ảnh/tín hiệu tương lai, không làm bằng chứng phát hiện trực tiếp.

## 6. Bảo vệ việc chấm và tiếp nhận bản nộp

Không đọc nhãn đang làm để huấn luyện hoặc báo tiến độ chấm. Không sửa reviewer.json, dataset, manifest, protocol, video, gói ZIP, work, exports, backups hoặc cơ sở dữ liệu A/B. Không giả làm A/B để hoàn tất nhãn. Bản gói bàn giao từng ghi trống là thông tin tại thời điểm bàn giao, **không chứng minh kho hiện tại trống**.

Yêu cầu hiện tại chưa kèm đường dẫn JSON đã xuất và xác nhận bàn giao. Vì vậy trạng thái nhãn mới là **chưa được tiếp nhận**, không phải “không tồn tại”. Không quét kho đang dùng để tự tìm bản nộp. Khi có bản nộp: giữ nguyên bản gốc, kiểm mã bộ/người/phiên bản/checksum/trạng thái, xác minh phạm vi. Chỉ khi đủ hai bản hoàn tất mới tính đồng thuận trước thảo luận; lưu bất đồng, không xác định, sai khác biên và kết luận điều phối riêng.

Luyện tập riêng → chấm mức độc lập → khóa bản mức → rà sự kiện → nộp độc lập → đối chiếu. Giữ bốn trạng thái chưa rà/không nhìn được/đã rà không sự kiện/có sự kiện. Sự kiện có thể xuyên biên 5 giây, chồng nhau, bị cắt hoặc có biên chưa chắc. Không bịa thời điểm chính xác.

Không hiện KSS, MAR/EAR hoặc dự đoán làm gợi ý đáp án cho A/B. Chi tiết kỹ thuật các phiên đang chấm giữ trong báo cáo kỹ thuật riêng; cập nhật tiến độ người dùng chỉ nêu trạng thái. Nếu cần cập nhật ứng dụng, bàn giao bản riêng và hướng dẫn áp dụng sau khi người chấm đã lưu, xuất sao lưu và đóng; không âm thầm đổi hướng dẫn giữa đợt.

## 7. DMD, H3 và camera: làm phần chuẩn bị ngay

DMD đang có là RGB, ảnh màu nhìn thấy; đổi xám không tạo ảnh hồng ngoại IR. Phải kiểm người trùng giữa các gói, video mặt, đơn vị nhãn/thời gian, giải mã và nhãn so hình. Giữ opening/closing/undefined riêng. Chỉ học trước mở/đóng khi dữ liệu và điều kiện sử dụng đủ rõ; sau đó so cùng bộ nhận mắt học từ đầu và học trước rồi học đích. Đo nhận mắt trên người/IR mục tiêu ngoài nhóm học riêng với đo nhiệm vụ KSS. Không gọi cải thiện mắt là đã cải thiện cảnh báo cuối.

H3 chỉ chuẩn bị 40–60 video dài 5–10 giây với tình huống thiếu cụ thể; thông số/giá/điều kiện phải kiểm nguồn chính thức mới nhất. Nhãn do người xem video đầu ra xác nhận, không lấy câu lệnh sinh làm đáp án. Kiểm cả ảnh gốc và ảnh đã cắt/thu nhỏ đúng đầu vào mô hình, ghi tỷ lệ loại và chi phí mỗi video dùng được. Không gán KSS thật, EEG hoặc ngủ thật cho nhân vật AI; không dùng người cuối làm tham chiếu; không lặp video ngắn thành chuỗi 30 giây tự nhiên. So A=thật, B=thật+biến đổi ảnh giữ nhãn, C=B+H3 đã duyệt, cùng ngân sách học; chọn tỷ lệ trộn bằng nhóm chọn thật và chấm trên video thật. Chưa có phép mua dịch vụ/thuê máy/upload video người thật trong lượt này.

Camera mục tiêu chuẩn bị biểu mẫu thông số bo/camera, ánh sáng, khoảng cách, kính/che/góc mặt, số điểm ảnh thật vùng mắt/miệng, dấu thời gian và khung mất. Phân nhóm người phát triển và người mới chấm cuối trước thu. Video diễn động tác chỉ kiểm nhận hành vi, không tự chứng minh KSS cao hoặc buồn ngủ thật. Chưa có thiết bị/số đo thì để trống; không suy tốc độ ESP32-P4 từ số tham số. Khi có bo, đo toàn đường xử lý và bộ nhớ, không chỉ mạng cuối.

## 8. Hồ sơ thực hiện và việc còn chờ

Các protocol, mã chạy lại, danh mục đầu vào, kết quả và kiểm độc lập được lưu trong thư mục đợt này. [Kiểm bảo toàn](../outputs/research_execution_20261105/audit_preservation.py) chỉ đọc hồ sơ nghiên cứu lịch sử được liệt kê; không truy cập kho A/B. Các tệp lớn chỉ kiểm metadata khi nêu rõ, không tự nhận đã băm toàn bộ video.

Kết quả cuối đợt và việc cần tiếp tục xem [báo cáo thực hiện](../outputs/research_execution_20261105/BAO_CAO_THUC_HIEN.md). Tài liệu này được cập nhật trạng thái khi có đầu ra thật, không dùng kế hoạch thay kết quả.

Người dùng cần làm ngay: tiếp tục chấm độc lập, cuối buổi xuất và giữ JSON; khi sẵn sàng gửi thì chỉ rõ bản tiến độ hay hoàn tất và xác nhận bàn giao. Thiết bị, người mới, duyệt MAR và ngân sách H3 là các đầu vào riêng; chúng không chặn các nhánh đang đủ dữ liệu trên máy.
