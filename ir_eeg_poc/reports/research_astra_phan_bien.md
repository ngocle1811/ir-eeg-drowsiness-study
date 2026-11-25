# Astra — Phản biện quyết định bổ sung dữ liệu

21/10/2026, Asia/Bangkok. Đã đọc hai memo Luna, đối chiếu pipeline và báo cáo 06. Hai vai trò Luna dùng model mặc định vì không có model Luna. Đây là quyết định nghiên cứu, chưa thu dữ liệu hoặc chạy thí nghiệm mới.

**Chốt: thử pilot IR giản lược trước; UTA là nhánh tiền huấn luyện có điều kiện.** Giữ 5 người pilot, sau đó mới cân nhắc 24 người mới. Giảm lịch xuống 2×30 phút +5 phút kỹ thuật/người. Chưa mua EEG. Kế hoạch thao tác và cửa dừng nằm trong [bản 08](08_ke_hoach_bo_sung_du_lieu.md).

## Audit các đề xuất

| Đề xuất | Phán quyết và lý do |
|---|---|
| Luna1: ưu tiên UTA | **Sửa thứ tự.** Ưu tiên trong nhóm công khai, nhưng sau kiểm tra camera/crop và khả năng lấy nhãn IR. RGB→IR chưa chứng minh hữu ích; lỗi capture hoặc không có KSS cao sẽ khiến pretrain không giải quyết nút thắt. |
| UTA→tinyCNN, A/C cùng khởi tạo | **Chấp nhận có điều kiện.** Thử giới hạn 30 người, một recipe; xác minh quyền sử dụng/tệp trước. Không cần tải toàn bộ nguồn để quyết định tính khả thi. |
| MRL mắt là phụ | **Chấp nhận.** Khớp IR nhưng khác vùng ảnh và nhãn. Chỉ mở nhánh mắt khi pilot chỉ ra nhu cầu cụ thể. |
| SEED-VIG làm nguồn camera–EEG | **Bác bỏ ở vòng này.** Danh mục chính thức không xác nhận video mặt; EEG/EOG và nhãn PERCLOS không tạo cặp camera KSS. |
| S³VE/SACD cho distillation ngay | **Bác bỏ.** Sleep stage khác KSS; repo cấp đặc trưng IR qua xét duyệt, chưa xác nhận raw video phù hợp tinyCNN. |
| Luna2: 5 rồi 24 người | **Chấp nhận có cổng.** Pilot phát triển protocol; 24 người mới chia 12 train/4 validation/8 test. Đây là ngân sách thực dụng, không phải power calculation. |
| Hai buổi 60 phút, PVT hai lần/buổi | **Sửa mạnh.** Bỏ PVT vòng đầu, hai buổi 30 phút. Chấp nhận giảm cơ hội quan sát cao để kiểm tra khả thi với chi phí nhỏ hơn. |
| KSS gắn 90 giây trước hỏi | **Không chấp nhận như nhãn tức thời.** Dùng liên kết yếu 60 giây, phân tích độ nhạy 30 giây; rút ngắn không tự xác nhận tính đúng. |
| Ánh sáng đổi giữa hai buổi | **Sửa.** Cả sáng và mờ xuất hiện trong mỗi buổi; cân thứ tự và kiểm tra phân bố theo trạng thái thực. |
| Chấm mắt/PERCLOS rộng, chấm kép 20% | **Bác bỏ làm điều kiện mặc định.** Chỉ tập con tùy chọn có trần giờ công; bài toán chính là KSS. |
| C là hướng cần ưu tiên | **Bác bỏ tiền đề.** Chưa có bằng chứng C hơn A; giữ A làm ứng viên mặc định, C là ablation. |

## Chi phí và mẫu: phép tính đúng chưa đồng nghĩa đáng làm

Luna2 tính đúng: 24×130 phút =52 giờ; pilot 5×130 =10 giờ 50 phút; tổng 62 giờ 50 phút. Vấn đề là giá trị thu được mỗi giờ, chưa phải lỗi số học. Hai PVT-10 mỗi buổi chiếm 40 phút/người, còn nhãn KSS liên kết chỉ tối đa 18 phút/người. Thêm giờ quay không bảo đảm thêm người có cả hai lớp.

Phương án chốt: 65 phút/người. Pilot =325 phút =5 giờ 25 phút; chính =1.560 phút =26 giờ; tổng =1.885 phút =31 giờ 25 phút. Chỉ pilot được ưu tiên bước đầu; 26 giờ còn lại không phải cam kết tuyển ngay. Mỗi người tối đa 8 liên kết×60 giây =8 phút =96 clip 5 giây không chồng. Đợt chính tối đa 192 liên kết/2.304 clip; QC, KSS6 và thiếu lớp làm số thực thấp hơn. Không coi 2.304 clip là 2.304 quan sát độc lập.

Tổng video giả định 2 Mb/s: 113.100×2.000.000/8 =28,275 GB thập phân; 4 Mb/s gấp đôi. Đây là dự toán, phải đo bitrate pilot. Khoảng 3,393 triệu frame ở 30fps; timestamp 50 byte/frame thêm 0,170 GB. Hai bản và vùng làm việc 25% cần khoảng 64 GB ở 2 Mb/s, chưa tính UTA.

Chấm mắt từng frame có thể đắt hơn thu. Pilot chỉ chấm tối đa 20 phút video, chấm kép 4 phút, tổng trần 4 giờ công; đo tốc độ thực trước mọi mở rộng. Không đạt trần thì giảm mẫu phụ, không chặn KSS. Giờ tuyển, thiết lập, QC và xử lý dữ liệu phải dự toán riêng.

## Rủi ro quyết định

[Báo cáo 06](06_ket_luan.md) cho A/C Macro-F1 0,527/0,513; recall cao 0,398/0,309, báo nhầm 0,270/0,187. C giảm cả phát hiện cao lẫn báo nhầm; không được diễn giải riêng mức báo nhầm thấp là tiến bộ. Teacher B chỉ F1≈0,571. Cần chọn điểm vận hành recall–FAR trên development rồi khóa, không chỉ tối đa F1.

KSS là tự báo tại lúc hỏi. Không có nguồn đã đọc nào xác nhận quy tắc 90 hoặc 60 giây của dự án. Thu gần giờ ngủ thường lệ tạo cơ hội, không bảo đảm KSS cao. Nếu pilot thiếu cao, dừng mở rộng hoặc thu hẹp sang capture/mắt; không diễn nhắm mắt để bù, không ép thiếu ngủ. Test 8 người vẫn rất nhỏ, có thể thiếu lớp; bootstrap theo người chỉ mô tả bất định, không cứu được độ phủ.

Bảng fps–nhãn trong [đối chiếu pipeline](research_doi_chieu_pipeline.md) gợi ý kiểm tra nhiễu điều kiện, **không chứng minh CNN dùng fps**. Cần cả hai ánh sáng trong các trạng thái quan sát được, đối chứng độ sáng và báo độ phủ từng ô. Nếu cao chỉ xuất hiện trong tối, phép thử chưa tách được trạng thái khỏi điều kiện.

## Nguồn quyết định và trạng thái kiểm chứng

Astra đọc trực tiếp ngày 21/10: [UTA](https://sites.google.com/view/utarldd/home), [MRL](https://mrl.cs.vsb.cz/eyedataset.html), [SEED-VIG](https://bcmi.sjtu.edu.cn/home/seed/seed-vig.html), [repo SACD](https://github.com/SPIresearch/SACD). UTA có ba nhãn video; low-vigilant bao KSS6–7 nên không đổi sang nhãn nhị phân PoC. MRL là ảnh mắt IR. SEED liệt kê đặc trưng EEG/EOG và PERCLOS. SACD yêu cầu xét duyệt và liệt kê IR features. Đây là metadata/quy trình công khai đã đọc, chưa phải quyền truy cập archive đã xác minh.

[Bài PC-PVT, mục Method](https://link.springer.com/article/10.3758/s13428-013-0339-9) cho thấy cần kiểm tra trễ toàn hệ thống; timestamp có nhiều chữ số không đủ. Vì PVT không phải nhãn chính và tăng gánh nặng, hoãn nó là quyết định chi phí, không phủ nhận giá trị phép đo.

[Luna1](research_luna_1_nguon_cong_khai.md) giữ chi tiết nguồn và các ứng viên loại; [Luna2](research_luna_2_tu_thu.md) giữ phương án đầy đủ/PVT. Khi lịch, cadence hoặc ngân sách khác nhau, dùng bản 08. Không sửa hai memo, không thực hiện tải/đăng ký/email/code trong lượt này.
