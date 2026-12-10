# Hướng dẫn duyệt video IR

Mở [công cụ duyệt trên máy](http://127.0.0.1:8766/). Nếu công cụ chưa chạy, nhấp đúp vào `MO_DUYET_VIDEO_IR.cmd` trong thư mục dự án.

1. **Gói C — xem clip gốc trước.** Chọn **Người chấm A** nếu bạn chấm một mình. Mỗi clip dài khoảng hai phút. Xem ở tốc độ **1×** và dùng **0.5×** khi cần xem kỹ.
2. **Nếu thấy sự kiện hoặc có đoạn bị khuất:** dừng clip, tua về đầu đoạn rồi bấm **B**, tua tới cuối đoạn rồi bấm **E**. Chọn loại bên dưới để thêm đoạn. Bạn có thể thêm nhiều đoạn trong một clip.
   - **1 — Hai mắt nhắm từ 1,2 giây.** Tính từ lúc hai mí khép đến lúc mở lại.
   - **2 — Đầu gục rồi ngẩng rõ.** Ghi chuyển động bạn nhìn thấy. Cúi và giữ đầu thấp không tính.
   - **4 — Không nhìn rõ mắt hoặc mặt.** Dùng khi bị che, mất mặt hoặc không đủ hình để xác định.
3. Xem hết clip rồi bấm **Enter** để lưu các đoạn đã đánh dấu. Nếu xem hết và không thấy sự kiện hay đoạn khuất, bấm **0**. Đợi thông báo **Đã lưu**. Nếu lưu lỗi, công cụ giữ lựa chọn và ở lại clip để bạn thử lại.
4. Khi lưu hết Gói C, duyệt tiếp **A → B1 → B2**. Gói A kiểm các điểm vẽ trên mặt, B1 kiểm chuyển động đầu, B2 kiểm trạng thái mắt. Chọn nhãn rồi bấm **Lưu**. Nếu có người thứ hai, họ chọn **Người chấm B** và xem Gói C độc lập trước khi xem các clip có gợi ý của máy.

**Space** phát hoặc dừng, **J/L** tua lùi hoặc tới một giây, **R** phát lại. Bạn cũng có thể bấm trực tiếp các nút trên màn hình.

Gói C gồm 24 phút video để thử cách chấm và tìm lỗi. Sau khi chấm, cần ghép từng sự kiện với cảnh báo theo thời điểm để tính tỷ lệ bắt đúng và số báo sai mỗi giờ trên mẫu này.
