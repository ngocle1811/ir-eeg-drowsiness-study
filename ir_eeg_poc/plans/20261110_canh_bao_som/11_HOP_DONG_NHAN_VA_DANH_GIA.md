# Quy tắc chung về nhãn, thời gian và đánh giá

Ngày 10/11/2026. Đây là thiết kế để thực hiện, chưa phải kết quả.

## Các lớp thông tin giữ riêng

| Trường | Có thể lấy từ đâu? | Không được suy ra tự động từ đâu? |
|---|---|---|
| eye_state / mouth_event / head_motion | Quan sát video và nguồn nhãn được xác minh | KSS, góc cúi đơn lẻ, prompt |
| visible / quality | Video/vùng cắt thực sự được nhìn thấy | Không thấy không có nghĩa nhắm mắt |
| observer_O | Phiếu O0/O1/O2 theo đoạn của người chấm | Nhãn mắt, KSS hoặc câu lệnh sinh |
| self_reported_KSS | Người tham gia tự báo và mốc đo nguồn | Người xem đoán hoặc video sinh |
| observation_hint | Nhận xét của người dùng, giữ nguyên câu gốc | Không tự coi là xác nhận từng khung |
| machine_proposal | Mốc do máy đề xuất, có bằng chứng | Không ghi reviewer là người nếu chưa có duyệt |
| synthetic_observed_label | Nội dung video sinh sau duyệt | Không suy từ prompt đã yêu cầu |

Nhãn nhắm mắt mới duyệt có nguồn `machine_proposal_accepted_by_user`: hợp lệ theo mức duyệt đã có, nhưng không mô tả thành người chấm độc lập từng ảnh. Nhãn bên mắt “unknown” không được nhân thành hai nhãn riêng. Không dùng 18 lần bác bỏ gật đầu làm nhãn “mắt mở” hoặc “tỉnh táo”.

## Đáp án dự báo

Đầu vào tại t chỉ dùng dữ liệu đã có đến t, không dùng hình ảnh/EEG/nhãn tương lai. Nhãn tương lai chỉ phục vụ học và chấm điểm. Đoạn trước t gần nhất phải có trạng thái chưa O2 để chấm dự báo chuyển mức; đang O2 thì chấm nhánh phát hiện hiện tại.

Mặc định thăm dò L=60 giây lịch sử, H=30 giây tương lai, bước cập nhật 5 giây. Với các đoạn nhãn trên lưới 5 giây, xét các đoạn bắt đầu trong [t,t+H). Nếu có đoạn O2 đã xác nhận: y=1. Nếu toàn khoảng có nhãn O0/O1 hoàn tất: y=0. Các trường hợp khác: y chưa biết, không học/chấm như âm. Nếu O2 bắt đầu ngay t thì độ sớm 0, không tính là cảnh báo trước. Báo khoảng bất định do nhãn mỗi 5 giây.

Một đoạn O2 đơn lẻ luôn là đích. Các O2 sát nhau có thể gộp thành đợt để đếm sự kiện, không phải lọc theo thời lượng. Không nối qua đoạn thiếu. Các đoạn sát cuối video thiếu tương lai, đầu video thiếu quá khứ, đợt có phần đầu chưa được quan sát được báo riêng và vẫn hiện trong thống kê dữ liệu toàn bộ.

## Chia dữ liệu

Học (train): cập nhật mô hình. Phát triển (validation): chọn ngưỡng/cấu hình. Kiểm tra cuối (test): đo sau khi đã khóa lựa chọn. Phải chia theo người và nhóm nguồn trước cắt cửa sổ; đoạn chồng nhau, hai mắt, phiên của cùng người, clip nối dài, biến thể sinh cùng nhân vật/tham chiếu không rải sang hai phía. Nếu nhân vật sinh dựa trên người thật, nhóm của người thật chi phối toàn bộ dòng phái sinh.

Dữ liệu đã dùng nhiều lần như DROZY hiện tại là nguồn phát triển/thăm dò. Không đổi tên một fold cũ thành bộ cuối độc lập. Giữ seed (số khởi tạo ngẫu nhiên) tương ứng giữa các bản; báo cả các seed, không chỉ seed thắng.

## Đếm cảnh báo đúng và sai

Một cảnh báo ghép tối đa một đợt O2 tiếp theo trong H. Một đợt chỉ được tính bắt được một lần bởi cảnh báo hợp lệ đầu tiên. Báo tại hoặc sau khởi đầu O2 không phải báo trước. Báo khi O2 đang diễn ra được thống kê riêng.

Báo nhầm/giờ = số lần cảnh báo mới không có O2 trong H trên vùng được chấm đủ, chia thời lượng đủ điều kiện tính bằng giờ. Cảnh báo có tương lai chưa chấm phải giữ “chưa đánh giá được”, không tự đúng/sai. Báo thêm phần trăm thời gian báo động, số thông báo lặp và độ phủ nhãn. Luôn báo hệ thống thường trực cảnh báo như một mốc đối chứng xấu, không coi recall cao là đủ.

Bảng kết quả bắt buộc: O2 toàn bộ; O2 đơn lẻ; đợt O2; số có cơ hội dự báo; bắt/bỏ sót; phần mất quan sát; phần chưa chấm; báo nhầm/giờ; phân bố độ sớm; độ trễ thực tế; kết quả từng người/góc. Không loại ngầm các ca khó khỏi mẫu số.

## Chọn ngưỡng và quyết định đi tiếp

Chọn ngưỡng trên phần phát triển, ưu tiên bắt O2. Khảo sát mốc recall 95% (tỷ lệ đợt O2 bắt được); nếu không đạt thì báo mức đạt thật. Nếu đạt nhưng báo quá thường xuyên, chưa coi thành công. Ngưỡng được đánh giá trên người giữ lại mà không chỉnh. Mức báo nhầm tối đa để vận hành cần chốt dựa trên kết quả và điều kiện sử dụng, không có con số an toàn được giả định trong tài liệu này.

## Nguồn, lưu trữ và nhãn sinh

Lưu thời gian nguồn, ID người/phiên/clip/nhóm phái sinh, nhãn gốc, người hoặc máy tạo nhãn, mức duyệt, chất lượng, phiên bản và dấu băm tệp. KSS thật của video sinh luôn trống. Cảnh sinh có nhắm hoặc chuyển động giống rũ không tự là O2 hay KSS cao. RGB chuyển xám hoặc prompt “infrared-like” chỉ tạo phong cách, không số đo hồng ngoại thật.
