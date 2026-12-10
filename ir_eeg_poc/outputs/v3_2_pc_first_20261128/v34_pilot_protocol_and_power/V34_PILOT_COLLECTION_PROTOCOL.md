# Giao thức Thu Thử 3–5 Người Phát triển và Mô phỏng Sức kiểm Thống kê (Chuẩn bị V3-4 — Kế hoạch v3.2)

Tài liệu này phục vụ **Việc thứ 3 trong tuần** của Kế hoạch v3.2: chốt quy trình thu thử `3–5` người phát triển để đo đồng bộ thực, chất lượng điện não đồ (`EEG`) và tỷ lệ phút dương (`mean RT ≥ 450 ms`), từ đó dùng dữ liệu thực tính lại cỡ mẫu thu chính thức thay vì đoán trước `20–30` người.

## 1. An toàn, Đạo đức và Quyền Dữ liệu (Bắt buộc trước ngày thu)
1. **Giám sát an toàn:** Chỉ thu trong phòng thí nghiệm hoặc buồng mô phỏng lái xe có người giám sát; **tuyệt đối không** gây buồn ngủ khi lái xe ngoài đường thật.
2. **Phiếu đồng thuận bằng văn bản (*Informed Consent*):** Ghi rõ loại dữ liệu (video IR mặt, `EEG`, `EOG` nếu có, phản xạ `PVT`, thang tự chấm `KSS`), nơi lưu trữ (mặc định **chỉ máy PC cục bộ**), thời hạn lưu, ai được truy cập và có cho phép xử lý ngoài máy hay không.
3. **Không coi tensor/embedding mặt là ẩn danh tự động:** Ảnh cắt vùng mắt/mặt và vector đặc trưng (`embedding`) vẫn có nguy cơ định danh sinh trắc; không commit lên GitHub và không đẩy lên mây nếu chưa có chấp thuận bằng văn bản ghi rõ nhà xử lý.

## 2. Cấu hình Phần cứng, Kênh EEG và Đo Đồng bộ Thực
- **Camera hồng ngoại (IR):** `15–30 hình/giây (fps)`. Lưu ý vật lý (Mục 8 v3.2): ở `15 fps`, khoảng cách giữa hai khung là `66,7 ms` nên **không hứa** biên ảnh chính xác `< 30 ms`; muốn đo biên sự kiện sát hơn cần `≥ 30 fps` (`33,3 ms/khung`) và ghi rõ nguồn dấu thời gian (*timestamp*: thời điểm nhận khung ở máy tính khác thời điểm phơi sáng cảm biến!).
- **Kênh EEG tối thiểu:** Ít nhất **5 kênh đo** `O1, O2, Fz, Cz, Pz`, **chưa tính** điện cực tham chiếu (*Reference*) và nối đất (*Ground/Bias*). Nếu thiết bị có thêm kênh, ưu tiên gắn thêm `EOG-V / EOG-H` (điện nhãn đồ) để làm đối chứng tách nhiễu mắt khỏi tín hiệu não.
- **Tiêu chí kiểm tra chất lượng (`QC`) khóa trước khi xem điểm:**
  - Đo trở kháng tiếp xúc (*impedance*) đầu phiên và cuối phiên (mục tiêu `< 10–20 kΩ` theo thiết bị; ghi lại giá trị thực).
  - Bão hòa tín hiệu (`|raw| ≥ 3.000 µV`), đường phẳng (`std < 0,1 µV`), tỷ lệ nhiễu lưới `50 Hz`, tỷ lệ mất gói dữ liệu.
  - Khóa cứng ngưỡng loại khối 3 giây hỏng và ngưỡng loại phiên hỏng **trước khi chấm điểm mô hình**.
- **Đo đồng bộ đầu–giữa–cuối (mục tiêu lệch `< 30 ms`):**
  - Dùng mốc vật lý chung ở **đầu phiên, giữa phiên và cuối phiên** (ví dụ: đèn LED IR nháy đồng thời cấp xung điện vào kênh trigger của máy EEG và phát tín hiệu trên màn hình PVT, hoặc bộ phát xung phần cứng).
  - Ghi rõ 3 đại lượng riêng biệt: **(1) độ lệch cố định (*fixed offset*)**, **(2) độ dao động (*jitter*)**, và **(3) độ trôi đồng hồ (*clock drift*, ms/giờ)**.
  - Đo riêng độ trễ hiển thị màn hình và nút bấm `PVT`; **tách riêng phân tích** phiên `PVT` với phiên mô phỏng lái xe (kiểm tra đường tắt động tác tay bấm nút trên ảnh camera!).

## 3. Cấu trúc Phiên Thu và Tiêu chí Khóa 5 Phút Nền Tỉnh
- **Không mặc định 1 phiên 30–60 phút tự tạo đủ phút dương:** Cân nhắc thu **2 phiên/người vào hai khung giờ khác nhau** (ví dụ: buổi sáng ngủ đủ giấc vs chiều muộn hoặc cuối ngày làm việc mệt tự nhiên), ghi rõ số giờ ngủ đêm trước, caffeine, kính cận/chống chói, thiết bị và người vận hành.
- **5 phút nền tỉnh táo (`Known-Alert Baseline`):**
  - Chỉ dùng làm mốc nền cho các phút **sau phút thứ 5** (`prediction_time_s ≥ baseline_end_s = 300s`).
  - **Không chỉ dựa vào `KSS ≤ 3`:** Khóa đủ 3 điều kiện xác nhận nền:
    1. Tự chấm `KSS ≤ 3`, **VÀ**
    2. Phản xạ `PVT` trong 5 phút nền đạt ổn định (`mean RT < 380 ms` và `0` phút có `mean RT ≥ 450 ms`), **VÀ**
    3. Độ phủ khuôn mặt/mắt trong 5 phút nền `≥ 80%` (không bão hòa/mất mặt).
  - Nếu bất kỳ điều kiện nào không đạt → **từ chối nền** và tự động chuyển sang mô hình không nền (`Mode 0`) huấn luyện riêng.
  - **Công bố chế độ vận hành:** Vì cần xác nhận `KSS/PVT` lúc khởi động, đây là chế độ **có hỗ trợ hiệu chuẩn đầu phiên**, phải báo tách biệt hoàn toàn với chế độ chỉ camera không cần nền (`Mode 0`).
- **Chống sai lệch chọn mẫu:** Tuyệt đối **không** đổi ngưỡng `450 ms` hoặc loại bỏ người tham gia chỉ vì họ có ít phút dương.

## 4. Kết quả Mô phỏng Sức kiểm Thống kê Sơ bộ (Từ Biến thiên Ghép cặp Thực trên 13 Người DROZY)
Để biết cỡ mẫu `20–30` người có đủ sức kiểm (*statistical power* — xác suất phát hiện được lợi ích thật với cận dưới khoảng tin cậy 95% > 0) cho mục tiêu `ΔAUC = +0,015` hay không, ta đo sai số chuẩn theo cụm người (`cluster SE`) thực tế giữa `C_eo_weighted` và `A_reg` trên 13 người DROZY, rồi chiếu sang các cỡ mẫu lớn hơn:

| Kịch bản mô phỏng | `SE` thực đo trên DROZY | Cỡ mẫu cần để đạt sức kiểm `80%` ở `ΔAUC = +0,015` | Cỡ mẫu cần ở `ΔAUC = +0,025` | Cỡ mẫu cần ở `ΔAUC = +0,040` |
|---|---:|---:|---:|---:|
| **Nhóm mắt mở `last5_closed=0` (chính v3.2)** — biến thiên cỡ DROZY (~18 phút/người) | `0.0278` (`12` người) | **`324` người** | `117` người | `46` người |
| **Nhóm mắt mở `last5_closed=0`** — phiên dài hơn 45–60 phút (giả định `SE` giảm còn `0,75×`) | `0.0209` | **`183` người** | `66` người | `26` người |
| **Toàn tập (như 244 phút)** — biến thiên cỡ DROZY (~18 phút/người) | `0.0211` (`13` người) | **`202` người** | `73` người | `29` người |
| **Toàn tập** — phiên dài hơn 45–60 phút (giả định `SE` giảm còn `0,75×`) | `0.0158` | **`114` người** | `41` người | `16` người |

**Ý nghĩa thực tế cực quan trọng (chứng minh cảnh báo của v3.2 bằng số đo thật):**
- Với biến thiên giữa các người quan sát được trên DROZY, **nhóm `20–30` người KHÔNG ĐỦ sức kiểm 80% để chứng minh lợi ích nhỏ `ΔAUC = +0,015` trên nhóm mắt mở** (cỡ mẫu thực tế chỉ đủ sức kiểm tốt khi lợi ích thật đủ lớn cỡ `+0,040` đến `+0,060`, hoặc cần nhiều người hơn hẳn!).
- Sau khi hoàn tất **lô thu thử `3–5` người phát triển**, ta sẽ thay các con số giả định trên bằng **tỷ lệ phút dương, số phút mắt mở và phương sai theo người đo thực trên thiết bị mới (có `O1/O2`)** để chốt quy mô lô chính và kích thước **lô kiểm kín (ví dụ tổng `N`, giữ kín `K` người cuối → phát triển đúng `N - K` người, mọi phiên của cùng một người vào chung một tập)** trước khi thu lô kín!
