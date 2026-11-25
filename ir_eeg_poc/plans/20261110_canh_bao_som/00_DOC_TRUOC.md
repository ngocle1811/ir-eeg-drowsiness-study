# Đọc trước — Các kế hoạch tiến tới cảnh báo sớm

<!-- project-status-20261115 -->
**Cập nhật hiện tại 15/11/2026.** Đã hoàn tất các lượt thử cải thiện tìm mặt, cắt mắt và bộ đọc từng khung. Phần cắt có tiến bộ đo được; bộ đọc còn cần kiểm người/camera khác. Đang ở nhiệm vụ 05, trước kiểm chuỗi mới của nhiệm vụ 06. Xem [Tổng quan và ảnh camera ngày 15/11](../../outputs/project_status_20261115_run01/XEM_TONG_QUAN.html). Các mục có ngày cũ bên dưới là bằng chứng lịch sử.


**Phạm vi chốt ngày 13/11/2026.** Mắt là tín hiệu chính. Tư thế đầu chỉ phục vụ kiểm khả năng nhìn rõ mắt khi đổi góc. Bản hiện tại bỏ nhánh hành vi gật/rũ và đầu vào trực tiếp góc/tốc độ đầu cho cảnh báo. Thực hiện ma trận đối chứng và phép so ở [phạm vi mắt và góc nhìn](12_PHAM_VI_MAT_VA_GOC_NHIN.md).

Bản soạn ban đầu ngày 10/11/2026. Trạng thái hiện tại lấy từ TASK_STATUS.csv; đã có video sinh, kết quả duyệt và lượt kiểm kỹ thuật hai luồng. Chưa học mới hoặc xác nhận hiệu quả cảnh báo trong lượt 12/11.

Mục tiêu cập nhật ngày 13/11/2026 là lấy mắt làm tín hiệu chính, kiểm thêm miệng và dùng ngữ cảnh tư thế để đánh giá độ nhìn rõ mắt, nhằm cảnh báo trước khi xuất hiện **chỉ một đoạn O2 dài 5 giây**, không bắt O2 liên tiếp. Giữ KSS làm đầu ra ước lượng/tham chiếu bổ sung; EEG xem xét sau bản camera. Ưu tiên giảm bỏ sót, đồng thời đo báo nhầm và thời gian không nhìn rõ.

## Mở tệp nào trước?

- [Trang đọc và sao chép prompt](XEM_KE_HOACH.html): xem cả 10 nhiệm vụ, tìm tình huống, chọn cấu hình và sao chép một prompt hoàn chỉnh.
- [Hướng dẫn sinh video](PROMPT_SINH_VIDEO.md), [lô thử 12 video](LO_THU_12.md), [prompt tổng hợp giao AI](PROMPT_TONG_HOP_CHO_AI.txt).
- [Quy tắc nhãn và đánh giá](11_HOP_DONG_NHAN_VA_DANH_GIA.md) dùng chung cho mọi nhiệm vụ.

## Ta đang ở đâu?

Thử mắt ngày 09/11 dùng 93 ảnh cặp mắt cũ và thêm 38 đoạn nhắm, đều của người số 4, lấy 114 ảnh bên trong đoạn. Đối chiếu chính 60 ảnh/8 người, chỉ 6 ảnh nhắm. Tỷ lệ bắt nhắm trung bình 66,67% → 72,22%, nhầm mở thành nhắm 2,47% → 3,09%; trung bình tỷ lệ đúng hai lớp 82,10% → 84,57%, chưa ổn định qua các lần khởi tạo. Chưa kiểm chứng lợi ích với O2, KSS hoặc cảnh báo sớm. [Báo cáo](../../outputs/eye_detail_ab_20261109_run01/KET_QUA.md).

Thử thêm miệng trước đây chưa cho lợi ích rõ và phép đo miệng chưa được kiểm đầy đủ. Góc đầu hiện chưa xác nhận là góc vật lý chính xác; 18 gợi ý gật/rũ bị người dùng bác bỏ cần được giữ như ví dụ chuyển động thường. Phạm vi ngày 13/11 bỏ nhánh gật/rũ khỏi bản cảnh báo hiện tại; tư thế phục vụ kiểm mắt khi đổi góc. Lợi ích của miệng và ngữ cảnh quan sát cần có phép so riêng.

## Mười nhiệm vụ

| Số | Làm gì | Câu hỏi sẽ trả lời |
|---|---|---|
| 01 | [Kiểm kê nhãn và định nghĩa mục tiêu O2](01_NHAN_VA_MUC_TIEU.md) | Biết dữ liệu thực sự trả lời được câu hỏi nào, tìm đoạn thiếu quanh O2 và tránh học sai từ nhãn trống. |
| 02 | [Hoàn thiện công cụ nhận xét và duyệt nhẹ](02_CONG_CU_NHAN_XET_VA_DUYET.md) | Để người dùng mô tả điều nhìn thấy, máy tìm mốc và giữ đầy đủ lịch sử; không lặp lỗi đã lưu nhưng vẫn bị nhắc chưa lưu. |
| 03 | [Bổ sung người thật và kiểm chất lượng nguồn](03_DU_LIEU_THAT_VA_CHAT_LUONG.md) | 38 đoạn nhắm mới đều thuộc người số 4. Cần mẫu khác người và tình huống khó thật để biết mô hình có học được ngoài người này không. |
| 04 | [Sinh video có đối chứng và duyệt trước khi học](04_SINH_VIDEO_VA_DUYET.md) | Bù các tình huống khó như quay đầu nhưng mắt mở, nói nhưng không ngáp, che mắt và thay đổi góc camera; tránh sinh nhiều clip chỉ khác hình thức. |
| 05 | [Đo mắt, miệng và độ nhìn rõ khi đổi góc](05_MAT_MIENG_DAU_CHAT_LUONG.md) | Mô hình kết hợp chỉ hữu ích khi biết mỗi thông tin có đo đúng không. Cần xử lý quay đầu làm mắt khó nhìn trước khi coi đó là nhắm mắt. |
| 06 | [Học diễn biến mắt và kiểm lợi ích bổ sung của miệng](06_KET_HOP_CAMERA.md) | Đo xem thêm từng thành phần có ích thật không trước khi đưa tất cả vào hệ thống cảnh báo. |
| 07 | [Dự báo O2 đơn lẻ và đánh giá cảnh báo sớm](07_DU_BAO_O2_VA_CANH_BAO.md) | Chuyển từ “đang thấy biểu hiện” sang “báo trước khi xuất hiện O2”, giữ đúng yêu cầu không bỏ qua một đoạn O2 đơn lẻ. |
| 08 | [Ước lượng KSS và kiểm lợi ích bổ sung](08_KSS_UOC_LUONG.md) | Giữ mục tiêu đầu ra KSS nhưng không nhầm KSS theo phiên với trạng thái tại từng giây hoặc nhãn O2. |
| 09 | [Đo EEG giúp thêm được gì sau bản camera](09_EEG_SAU_CAMERA.md) | Đo riêng lợi ích điện não đồ (EEG), tránh che lỗi camera hoặc phụ thuộc vào thiết bị không có khi sử dụng. |
| 10 | [Kiểm trên camera thật và chuẩn bị vận hành](10_KIEM_THUC_TE_VA_TRIEN_KHAI.md) | Kết quả trên video cũ hoặc video sinh không cho biết độ trễ, báo nhầm và độ nhìn rõ trên camera thực tế. |

## Thứ tự dễ theo dõi

**Bắt đầu 01.** Sau đó 02, 03 và chuẩn bị 04 có thể làm song song. 05 kiểm các bộ phận; 06 so cách kết hợp; 07 thử cảnh báo trước O2. 08 thử thêm KSS sau khi có bản camera; KSS không chặn 07. 10 kiểm bản camera trên dữ liệu/thiết bị thật. 09 thêm EEG sau khi có bản camera làm mốc rồi quay lại phép kiểm 10.

Không cần chờ đủ 240 video mới học, cũng không cần xong toàn bộ việc chấm mới kiểm dữ liệu. 240 là thư viện yêu cầu bao phủ trường hợp, không phải số phải mua/sinh hay cỡ mẫu bảo đảm thành công. Bắt đầu 12 clip để xem công cụ làm đúng không; phần còn lại chọn theo lỗi thực tế.

## Người dùng làm gì, máy làm gì?

Máy kiểm nguồn/nhãn, tìm đoạn thiếu, đề xuất mốc, trích đặc trưng, học/so sánh và báo kết quả. Bạn viết nhận xét hoặc duyệt đoạn ở những chỗ cần phán đoán. Không yêu cầu bạn tự bấm đúng từng phần giây. Nhận xét chưa đủ để xác nhận mốc thì lưu nguyên là gợi ý, không chặn nút lưu.

## Những số đang là lựa chọn thiết kế, không phải thành tích

Lịch sử 60 giây, dự báo 30 giây và cập nhật 5 giây là mặc định để có phép thử cụ thể. H=10/60 giây là khảo sát phụ. Mục tiêu bắt 95% ở phần phát triển chỉ giúp tìm bảng đánh đổi; chưa có ngưỡng báo nhầm/giờ được xác nhận đủ cho vận hành. Nếu dữ liệu không đủ, báo thiếu; không lặng lẽ đổi mục tiêu O2 đơn lẻ.

## Trạng thái và bàn giao

Trạng thái từng nhiệm vụ được cập nhật từ TASK_STATUS.csv và chứng cứ. Theo dõi ở [TASK_STATUS.csv](TASK_STATUS.csv); chỉ chuyển hoàn tất khi có đầu ra và kiểm thực. Mỗi kế hoạch có prompt giao riêng cho AI; [PROMPT_DIEU_PHOI_THUC_HIEN.txt](PROMPT_DIEU_PHOI_THUC_HIEN.txt) dùng khi muốn bắt đầu thực hiện nhiều nhiệm vụ.

Các tệp cũ vẫn được giữ nguyên. Bản này cập nhật hướng phát triển cho yêu cầu hiện tại, không sửa bằng chứng hoặc mở lại nhãn của người chấm khác chưa bàn giao. Các điều kiện nguồn/quyền/kiểm chất lượng của thí nghiệm DMD riêng vẫn được kiểm nếu tái dùng nó.
