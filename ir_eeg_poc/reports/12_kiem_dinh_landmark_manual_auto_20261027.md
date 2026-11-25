# Kiểm định điểm mặt thủ công và tự động của DROZY

Thực hiện ngày **27/10/2026, múi giờ Asia/Bangkok**. Kết quả mới nằm trong `outputs/landmark_audit/20261027_full/`. **Manual** là tọa độ được đánh dấu thủ công; **auto** là tọa độ tự động do DROZY cung cấp. Kiểm định ở đây là đọc lại dữ liệu, kiểm tra phép ghép, tính số đo và rà soát ảnh; không huấn luyện lại mô hình.

## 1. Đọc trước: đã biết gì và làm gì ngay?

**Có bằng chứng:** đã kiểm kê **14 người, 710 mẫu manual, 36 phiên auto/video**, giải mã đủ **497.609 khung hình**. Có **710 cặp trùng đúng dấu thời gian và chỉ có một ứng viên**, thuộc **35 phiên có manual**. Không dùng phép ghép gần nhất cho các phép so sánh. Phiên **6-3 có auto/video nhưng không có manual**.

**Phát hiện chính:** khoảng cách trung bình auto–manual trên từng điểm toàn mặt là **0,538 pixel**, mắt trái **0,516 pixel**, mắt phải **0,530 pixel**. Pixel là điểm ảnh. Tuy vậy, độ chênh tuyệt đối trung bình của **EAR (Eye Aspect Ratio — tỷ lệ mở mắt theo hình học)** là **0,0595 ở mắt trái và 0,0558 ở mắt phải**. EAR không có đơn vị. Mắt ở ảnh gốc rất nhỏ: trung vị bề ngang khoảng **9,53 và 9,68 pixel**, nên lệch dưới một pixel vẫn có thể làm tỷ lệ đổi đáng chú ý về giá trị số.

**Manual dùng được tới đâu:** đã thực sự xem **159/710 mẫu**, phủ đủ **14 người và 35 phiên có manual**, qua 11 bảng ảnh và 13 ảnh chi tiết. Có **90 mẫu tạm dùng được cả hai mắt**, thêm **7 mẫu chỉ mắt trái** và **3 mẫu chỉ mắt phải**; **69 mẫu có ít nhất một mắt mơ hồ**. **551 mẫu chưa được xem trực quan**. Đây là nhận xét hỗ trợ của Codex, có thể sai, **không phải nhãn đã được con người xác nhận**. Không có tập tham chiếu toàn bộ 68 điểm đã được xác nhận độc lập.

**Chưa xác định được:** độ chính xác phân loại mắt mở/đóng, chất lượng trên camera hồng ngoại khác DROZY, và nguyên nhân chính làm mô hình buồn ngủ yếu. Tọa độ mặt và EAR không phải nhãn trạng thái mắt hay nhãn buồn ngủ.

Việc trước mắt: mở [trang xem ảnh](../outputs/landmark_audit/20261027_full/index.html), xem [danh sách cần xác nhận](../outputs/landmark_audit/20261027_full/human_review_queue.csv), ưu tiên các ảnh mơ hồ và các ảnh có chênh EAR lớn. Chốt được khóe/bờ mi và quy tắc đánh dấu thì mới dùng làm tham chiếu đáng tin hơn. Nếu ảnh vẫn không cho phép phân xử, giữ trạng thái mơ hồ; thu hoặc đánh dấu dữ liệu rõ hơn, không tự sửa tọa độ cho khớp một phía.

![Ví dụ thật 06_014: các điểm lệch nhỏ nhưng EAR thay đổi; ảnh có cả raw, manual, auto và hai bộ chồng nhau](../outputs/landmark_audit/20261027_full/details/06_014.png)

**Ví dụ thật phía trên:** phiên 6-1, manual dòng 15, auto dòng 12.292: chênh điểm mắt trung bình **0,749 pixel**, EAR trái **0,4323 → 0,3068**, phải **0,3952 → 0,2905**. Manual được xếp tham chiếu tạm ở vùng mắt, chưa phải tọa độ chuẩn tuyệt đối. Không gọi thay đổi này là thay đổi trạng thái mắt thật: đó là hai cách đo **cùng một ảnh**.

## 2. Kết luận riêng năm câu hỏi

| Câu hỏi | Mức kết luận | Bằng chứng và giới hạn |
|---|---|---|
| File chứa gì, ghép ảnh nào? | **Có bằng chứng** | Đủ 150 tệp số liệu được đọc; 1.420 PNG manual; 710 mốc khớp chính xác; số khung thực giải mã khớp s2/s3/thời gian ở cả 36 phiên. Quy ước ảnh manual từ 0 được đối chiếu thêm bằng ảnh video. |
| Manual có thể làm tham chiếu không? | **Có dấu hiệu cần kiểm tra thêm** | 159 mẫu đã xem; 97 mắt trái và 93 mắt phải có thể dùng tạm. Chưa có xác nhận của người đánh dấu, độ lặp lại hay kiểm tra chi tiết toàn bộ 68 điểm. Không duyệt cả tập từ phần đã xem. |
| Auto khác manual bao nhiêu, nhất là mắt? | **Có bằng chứng** | Bảng chênh lệch theo từng điểm/mẫu/vùng/người/phiên; mắt thường dưới 1 pixel nhưng có ngoại lệ. Chưa gọi mọi chênh lệch là sai số auto. |
| Tỷ lệ mắt mà mô hình dùng thay đổi thế nào? | **Có bằng chứng** | Dùng đúng hai hàm tính của mã gốc; chênh tuyệt đối EAR trung bình 0,0595/0,0558; đối chiếu lại 238 số EAR trùng đầu vào mô hình đã lưu cho sai khác bằng 0. Không đo thay đổi dự đoán cuối. |
| Điểm mặt có phải nút thắt chính của mô hình buồn ngủ? | **Chưa đủ dữ liệu để kết luận** | Có rủi ro đo mắt trên ảnh nhỏ, nhưng manual thưa và nhãn trạng thái mắt thiếu; chưa có phép đối chứng chuỗi đầy đủ để tách điểm mặt khỏi nhãn, tần suất lấy mẫu, lượng thông tin và cách học. |

## 3. Nguồn đã đọc và những gì được giữ nguyên

Đã đọc [README DROZY](../data/DROZY/README.md), [README dự án](../README.md), [sequence_features.py](../sequence_features.py), [plot_feature_timeline.py](../plot_feature_timeline.py), [báo cáo 09](09_thi_nghiem_chuoi_dac_trung.md), [báo cáo 10](10_giai_thich_pipeline_va_nut_that.md), [báo cáo 11](11_pfld_dau_thieu_mieng_goc_dau.md) và [kết quả mô hình chuỗi đã lưu](../outputs/sequence_extension/training/summary.json). Chỉ dùng nguồn cục bộ; không tải ảnh người tham gia lên dịch vụ bên ngoài.

Mã kiểm định, bảng và ảnh đều là tệp mới trong thư mục kiểm định; tài liệu này là báo cáo mới. Không sửa dữ liệu gốc, cấu hình, kết quả học hoặc báo cáo cũ. [Kiểm tra bảo toàn](../outputs/landmark_audit/20261027_full/preservation_check.json) so kích thước và thời gian sửa tới nano giây của **2.610 tệp có sẵn**, không phát hiện thay đổi. Mã SHA-256 — dấu vân tay nội dung — của 150 tệp số liệu và 1.420 ảnh manual có trong bảng kiểm kê; không tuyên bố đã băm lại toàn bộ video hoặc mọi trọng số mô hình.

## 4. Mỗi tệp thực sự chứa gì?

| Nguồn | Cấu trúc đã kiểm | Đơn vị, hệ trục và cách đọc |
|---|---|---|
| `annotations-manual/<người>/annot-s2.txt` | 14 tệp, tổng 710 dòng dữ liệu; mỗi dòng 136 số = 68 cặp `(x,y)` | Pixel trên ảnh 512×424; `(0,0)` ở góc trái trên; x là cột, tăng sang phải; y là hàng, tăng xuống. Thứ tự `[x1,y1,…,x68,y68]`. |
| `annot-s3.txt` | 14 tệp, 710 dòng; mỗi dòng 204 số = 68 bộ `(X,Y,Z)` | Milimét theo README, gốc ở camera; X sang phải, Y xuống dưới, Z ra phía trước camera. Không phải đơn vị pixel. |
| `annot-timestamps.txt` | 14 tệp, 710 dòng, 8 cột | `[phiên,năm,tháng,ngày,giờ,phút,giây,mili giây]`; 1 mili giây = 1/1.000 giây. |
| Manual `nir/<i>.png`, `depth/<i>.png` | 710 ảnh mỗi loại; tất cả đọc được, 512×424, một kênh `uint16` | NIR là ảnh cận hồng ngoại; depth là ảnh khoảng cách. Số 16-bit nguyên không dấu có khoảng biểu diễn 0–65.535. Hai ảnh cùng chỉ số và cùng hệ tọa độ theo README. |
| `annotations-auto/<người>-<phiên>-s2.txt` | 36 tệp, tổng 497.609 dòng, 136 số/dòng | Một dòng tương ứng một khung video; cùng hệ tọa độ s2. |
| `…-s3.txt` | 36 tệp, tổng 497.609 dòng, 204 số/dòng | Tọa độ 3D tự động, cùng quy ước s3 của README. |
| `timestamps/<người>-<phiên>.txt` | 36 tệp, tổng 497.609 dòng, 8 cột | `[năm,tháng,ngày,giờ,phút,giây,mili giây,thời gian đã trôi qua theo ms]`. |
| `videos_i8/*.mp4` | 36 video, đủ 497.609 khung giải mã, 512×424 | Video 8-bit đã nén. Không dùng giây hiển thị trong trình phát để thay dấu thời gian gốc. |

Không có dòng trống, dòng sai số cột hoặc số không hữu hạn trong 150 tệp đã kiểm. Số không hữu hạn là các giá trị như `NaN` — không biểu diễn được một số hợp lệ — hoặc vô cực. Không có điểm s2 ngoài ảnh trong toàn bộ manual và 497.609 dòng auto. S3 không có tọa độ không hữu hạn hoặc điểm Z ≤ 0 trong phạm vi đã quét. Điều này chỉ xác nhận cấu trúc và giới hạn số; điểm đặt sai nhưng nằm trong ảnh vẫn có thể qua kiểm tra.

[Kiểm kê tệp số liệu](../outputs/landmark_audit/20261027_full/inventory_text.csv) ghi số dòng vật lý, dòng dữ liệu và số vị trí dòng trình soạn thảo; [kiểm kê ảnh](../outputs/landmark_audit/20261027_full/inventory_images.csv) có kiểu dữ liệu, kích thước, số pixel bằng 0/bão hòa và dấu vân tay ảnh. Pixel bằng 0 ở ảnh depth cần coi là khả năng thiếu đo, không mặc định là khoảng cách thật bằng 0.

**Ví dụ thật về dòng:** manual người 1 có **51 dòng dữ liệu**, nhưng tệp kết thúc bằng ký tự xuống dòng nên trình soạn thảo có thể hiện thêm vị trí dòng **52** rỗng. Auto 1-1 có **17.865 dòng dữ liệu**, vị trí dòng cuối rỗng có thể hiện là **17.866**. Không lấy số dòng hiện ở cuối trình soạn thảo làm số mẫu.

## 5. Ghép manual → ảnh riêng → khung video → auto

1. Đọc người từ tên thư mục; đọc phiên và đủ bảy thành phần thời gian từ dòng `annot-timestamps.txt` cùng chỉ số dữ liệu với s2/s3.
2. Manual dùng ảnh PNG đánh số **từ 0**: dòng dữ liệu 1 ghép `nir/0.png` và `depth/0.png`. Các thư mục thực có đúng dãy `0…N−1`. Đây là quy ước ảnh riêng, không phải chỉ số khung video.
3. Trong tệp thời gian của **đúng người, đúng phiên**, tìm mốc trùng hoàn toàn năm/tháng/ngày/giờ/phút/giây/mili giây. Chỉ so sánh khi đúng một ứng viên, số dòng không lệch và video đủ khung.
4. Vị trí dữ liệu thời gian từ 0 là chỉ số khung video từ 0, đồng thời là vị trí dữ liệu s2/s3 auto từ 0. Lưu riêng số dòng trình soạn thảo từ 1.

**Ví dụ thật `01_000`:** manual người 1, s2 dòng 1, ảnh `nir/0.png`; mốc `2014-11-26 10:08:40.798`, phiên 1-1, trùng dòng thời gian **46**. Vì vậy auto s2 dòng **46**, khung video từ 0 là **45**, thời gian từ đầu phiên **1,524 giây**. Không phải khung video 0.

Trong dữ liệu thực: **710/710 mốc khớp chính xác, độ lệch 0 ms, không có mốc hai ứng viên**. Không cần chọn gần nhất. Mã vẫn ghi các ứng viên gần nhất và độ lệch để các lần dữ liệu khác không âm thầm chọn ảnh.

Không tự đổi múi giờ cho mốc DROZY: README không nêu múi giờ của các dấu thời gian gốc. Hai nguồn được so theo đúng thành phần ngày/giờ đã lưu. Asia/Bangkok ở đầu tài liệu chỉ là múi giờ ghi ngày thực hiện báo cáo.

**Bằng chứng ảnh bổ sung, không che giấu ngoại lệ:** ảnh NIR được đổi mức xám sang 8-bit rồi so với khung video giải mã đúng mốc. Hệ số tương quan — mức giống nhau về biến thiên cường độ, từ −1 đến 1 — nằm trong **0,998286–0,999740**, trung vị **0,999413**. Với mỗi mẫu, so thêm PNG chỉ số trước/sau: ảnh đúng chỉ số có chênh cường độ nhỏ nhất ở **674/710 mẫu**. Ở **36 mẫu** còn lại, PNG trước đó nhỉnh hơn rất ít, lớn nhất **0,0873 mức xám về RMSE**. RMSE là căn trung bình bình phương chênh cường độ pixel; thang ảnh ở đây 0–255. Các ảnh liên tiếp gần giống và video đã nén nên phép so pixel không đủ tự phân biệt tuyệt đối các ảnh này. **Giữ phép ghép theo mốc thời gian và quy ước tệp; không đổi sang ảnh trước chỉ vì điểm giống ảnh cao hơn.** Đây không phải 36 mốc thời gian mơ hồ, nhưng cũng không được gọi là xác nhận danh tính ảnh độc lập bằng pixel ở mọi mẫu.

[Bảng ánh xạ đầy đủ](../outputs/landmark_audit/20261027_full/mapping.csv) chứa đường dẫn, người/phiên, dòng editor/dữ liệu, chỉ số ảnh riêng, chỉ số video, mốc gốc, thời gian từ đầu phiên, số ứng viên và độ lệch. [Kiểm tra ảnh và lân cận](../outputs/landmark_audit/20261027_full/image_alignment_checks.csv) giữ cả 36 ngoại lệ. [Độ nhạy khi chỉ giữ 674 ảnh có xác nhận giống ảnh tốt nhất hoặc bỏ mẫu trùng hoàn toàn](../outputs/landmark_audit/20261027_full/matching_sensitivity.csv) giúp kiểm tra kết luận phụ thuộc phép lọc tới đâu. Không dùng `interpIndices` như chỉ số dòng auto: nó ánh xạ sang lưới thời gian giả định 30 khung/giây, khác khung thực trong video đã mất ảnh.

## 6. Rà soát manual: đã xem gì, chưa xem gì?

Đã tạo **710 ảnh so sánh ba cột**, 48 bảng ảnh cho toàn bộ 710 mẫu, cùng ảnh NIR hiển thị và khung video tương ứng. Có cả toàn cảnh và phần phóng mắt. Chú giải: vòng xanh là manual, dấu × hồng là auto. Trong ảnh chi tiết, dấu được vẽ **sau khi phóng ảnh** để không che bờ mi bằng các điểm quá lớn. Nhãn `Raw` trong các ảnh này nghĩa là ảnh chưa vẽ điểm, đã tăng tương phản để xem; ảnh PNG 16-bit gốc vẫn nằm nguyên trong `data/`.

Đổi 16-bit → 8-bit bằng `floor(giá_trị / 65535 × 255)` chỉ đổi độ sáng, giữ nguyên mảng 424 hàng × 512 cột. Tùy chọn tăng tương phản cục bộ CLAHE giúp thấy vùng tối; nó không dịch/cắt/đổi thứ tự tọa độ. Ảnh toàn cảnh không đổi kích thước; ảnh mắt phóng từ hộp cắt có lưu `(x0,y0,x1,y1)`, điểm được dịch và nhân đúng cùng hệ số phóng. Cả 710 ảnh hiển thị đơn giản đã được kiểm tra bằng từng pixel so với phép chuyển từ ảnh gốc; không chỉ xem bằng mắt.

**Cách chọn phần đã xem:** chọn tối đa bốn vị trí trải từ đầu đến cuối danh sách của mỗi phiên có manual; bổ sung 15 mẫu có |chênh EAR| lớn nhất và 10 mẫu có chênh điểm mắt lớn nhất; loại trùng còn 157 mẫu. Xem thêm hai ảnh chi tiết `14_081`, `14_011`, tổng **159 mẫu**. Đây là chọn có chủ đích để tìm lỗi, **không phải lấy mẫu ngẫu nhiên đại diện cho video**.

| Nhóm ở cấp mẫu | Số mẫu | Ý nghĩa |
|---|---:|---|
| Hai mắt tham chiếu tạm | 90 | Thấy được khóe và vùng bờ mi; chưa thấy manual lệch rõ khỏi viền trong khả năng xem ảnh. |
| Ít nhất một mắt mơ hồ | 69 | Bờ mi nhỏ/nhòe, không tách chắc hai bờ; 10 mẫu vẫn dùng tạm một mắt. |
| Có dấu hiệu manual đặt sai rõ | 0 được xác nhận trong phần đã xem | Không có bằng chứng đủ chắc để gán nhóm này; không có nghĩa manual hoàn hảo. |
| Không ghép được theo mốc nguồn | 0 | Chỉ là kết quả đối chiếu dữ liệu đang có. |
| Chưa xem trực quan | 551 | Có ảnh để mở tiếp, không được đưa vào nhóm tham chiếu đã rà soát. |

Tách theo mắt: **97 mắt trái và 93 mắt phải** là tham chiếu tạm; **62 mắt trái và 66 mắt phải** mơ hồ trong 159 mẫu đã xem. Nhận xét chủ yếu ở **vùng mắt**, toàn mặt chỉ làm ngữ cảnh; chưa kiểm tỉ mỉ từng điểm hàm, mũi, miệng của cả tập. Vì vậy bảng “đã rà soát đủ điều kiện” chỉ có mắt, không tạo một tập toàn mặt giả như đã kiểm định.

[Nhật ký nhận xét và tệp ảnh đã xem](../outputs/landmark_audit/20261027_full/visual_review.json) ghi từng mã mẫu, trạng thái từng mắt, lý do, ảnh đã xem và dấu vân tay ảnh; [bảng trạng thái đủ 710 mẫu](../outputs/landmark_audit/20261027_full/review_status.csv) chỉ rõ cả phần chưa xem. Không có hai người đánh dấu độc lập, không sửa bất kỳ điểm manual nào. Nhóm tham chiếu tạm thiên về ảnh có bờ mi dễ thấy; không lấy kết quả tốt hơn trên nhóm này làm bằng chứng rằng toàn bộ điểm auto tốt.

## 7. Chênh lệch tọa độ auto–manual

Với điểm tương ứng i: `d_i = sqrt((x_auto−x_manual)^2 + (y_auto−y_manual)^2)`, đơn vị pixel. Gọi là **chênh lệch auto–manual**. Nếu chưa xác nhận manual đúng, hai bộ khác nhau chưa cho biết bên nào sai. Ngay cả nhóm tham chiếu tạm cũng chưa xác nhận chính xác tới phần nhỏ của pixel.

Trong bảng dưới, mỗi điểm là một quan sát: 710 mẫu × 68 = **48.280 cặp điểm mặt**; mỗi mắt có 710 × 6 = **4.260 cặp điểm**. Trung vị là giá trị ở giữa khi sắp xếp. p90/p95 là mức mà 90%/95% các chênh lệch không vượt quá; chúng không phải tỷ lệ điểm đúng. Các điểm và ảnh gần nhau có liên hệ, không được coi là chừng đó quan sát độc lập.

| Phạm vi | Vùng | Mẫu | Cặp điểm | Trung bình px | Trung vị px | p90 px | p95 px | Lớn nhất px |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Toàn bộ ghép đúng mốc | Toàn mặt | 710 | 48280 | 0.538 | 0.419 | 1.067 | 1.348 | 8.146 |
| Toàn bộ ghép đúng mốc | Mắt trái | 710 | 4260 | 0.516 | 0.436 | 0.974 | 1.179 | 5.389 |
| Toàn bộ ghép đúng mốc | Mắt phải | 710 | 4260 | 0.530 | 0.450 | 1.005 | 1.205 | 2.768 |
| Tham chiếu mắt tạm đã xem | Mắt trái | 97 | 582 | 0.443 | 0.365 | 0.799 | 0.977 | 5.389 |
| Tham chiếu mắt tạm đã xem | Mắt phải | 93 | 558 | 0.433 | 0.388 | 0.809 | 0.935 | 1.356 |

Các vùng khác cũng được tính: hàm, lông mày, mũi, miệng. Bảng [theo vùng từng mẫu](../outputs/landmark_audit/20261027_full/region_results.csv) có trung bình/trung vị/p90/p95/lớn nhất của từng mẫu; [theo từng điểm](../outputs/landmark_audit/20261027_full/point_results.csv) có x,y của cả hai bộ và độ dịch từng trục; [thống kê đầy đủ](../outputs/landmark_audit/20261027_full/statistics.csv) tách phân bố theo điểm với phân bố của **trung bình từng ảnh**. Không tráo p95 điểm thành p95 ảnh.

**Chuẩn hóa theo kích thước mắt:** lấy `d_i / bề_ngang_mắt_manual`. Mắt trái dùng khoảng cách điểm 42–45, mắt phải 36–39, chỉ số từ 0. Mẫu số từ manual, nên bản thân nó cũng có bất định. Nếu bề ngang dưới `1e−6` pixel thì bỏ phép chia và ghi thiếu; dữ liệu này không có mẫu bị bỏ. Trung bình tỷ lệ chênh là **5,72% bề ngang mắt trái**, **5,79% mắt phải** trên toàn bộ cặp; p95 tương ứng **13,80% và 14,29%**. Đây là khoảng cách tương đối, không là phần trăm độ chính xác. Ví dụ minh họa: lệch 0,5 pixel trên mắt ngang 10 pixel = 5% bề ngang.

**Các ngoại lệ phải xem ảnh:** mẫu `04_046` có chênh toàn mặt trung bình lớn nhất **1,868 pixel**, nhưng chênh hai mắt chỉ **0,373 pixel**. Mẫu `01_049` có chênh hai mắt trung bình lớn nhất **2,105 pixel**; mắt trái riêng **3,368 pixel**, có điểm lệch **5,389 pixel**. Không dùng một con số toàn mặt thay cho chất lượng mắt. [100 điểm lệch lớn nhất](../outputs/landmark_audit/20261027_full/worst_points.csv) và [25 mẫu đứng đầu mỗi thước đo](../outputs/landmark_audit/20261027_full/worst_samples.csv) có mã mẫu để truy ngược ảnh và nguồn.

### Theo người và theo phiên

| Người | Mẫu manual | Phiên có manual | Đã xem | Toàn mặt TB px | Mắt trái / phải TB px | Độ lớn ΔEAR TB trái / phải |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 51 | 3 | 17 | 0.782 | 0.605 / 0.567 | 0.0763 / 0.0764 |
| 2 | 31 | 3 | 10 | 0.829 | 0.554 / 0.538 | 0.0725 / 0.0659 |
| 3 | 33 | 3 | 12 | 0.660 | 0.518 / 0.405 | 0.0411 / 0.0406 |
| 4 | 47 | 3 | 13 | 0.632 | 0.508 / 0.468 | 0.0460 / 0.0461 |
| 5 | 57 | 3 | 13 | 0.521 | 0.462 / 0.539 | 0.0504 / 0.0508 |
| 6 | 42 | 2 | 8 | 0.581 | 0.475 / 0.506 | 0.0560 / 0.0532 |
| 7 | 33 | 2 | 10 | 0.490 | 0.569 / 0.563 | 0.0500 / 0.0516 |
| 8 | 58 | 3 | 14 | 0.527 | 0.492 / 0.598 | 0.0414 / 0.0445 |
| 9 | 48 | 2 | 9 | 0.417 | 0.496 / 0.527 | 0.0584 / 0.0435 |
| 10 | 70 | 2 | 9 | 0.458 | 0.519 / 0.611 | 0.0685 / 0.0625 |
| 11 | 81 | 3 | 14 | 0.549 | 0.610 / 0.594 | 0.0813 / 0.0657 |
| 12 | 40 | 1 | 5 | 0.333 | 0.389 / 0.391 | 0.0451 / 0.0469 |
| 13 | 36 | 2 | 9 | 0.456 | 0.464 / 0.457 | 0.0526 / 0.0512 |
| 14 | 83 | 3 | 16 | 0.455 | 0.507 / 0.502 | 0.0656 / 0.0635 |

Ở đây “TB” là trung bình. Cột mắt lấy trung bình các chênh điểm; cột EAR lấy trung bình **độ lớn** chênh tỷ lệ. [Theo người](../outputs/landmark_audit/20261027_full/by_subject.csv) và [theo phiên](../outputs/landmark_audit/20261027_full/by_session.csv) còn có trung vị/p90/p95/cực đại và phần tham chiếu tạm.

Để người có 83 ảnh không tự nặng hơn người có 31 ảnh, tính thêm trung bình riêng từng người rồi lấy trung bình của 14 người, mỗi người trọng số bằng nhau. Kết quả toàn mặt **0,549 pixel**, mắt trái/phải **0,512 / 0,519 pixel**; |ΔEAR| **0,0575 / 0,0545**. So với cách gộp mọi ảnh, mức trung bình gần nhau; đây vẫn là mô tả 14 người này, không là khoảng tin cậy cho dân số. [Bảng trọng số bằng nhau theo người](../outputs/landmark_audit/20261027_full/equal_subject_weight.csv) lưu cả phần tham chiếu tạm.

## 8. EAR: dùng đúng công thức của mô hình đang có

Đã lấy đúng hàm `geometry` từ `sequence_features.py` và `ratio` từ `plot_feature_timeline.py`, chỉ chạy hai hàm tính thuần, tránh chạy các bước ghi dữ liệu hoặc huấn luyện. Chỉ số trong mã **bắt đầu từ 0**:

```text
EAR trái = [d(43,47) + d(44,46)] / [2 × d(42,45)]
EAR phải = [d(37,41) + d(38,40)] / [2 × d(36,39)]
```

`d(a,b)` là độ dài đoạn thẳng nối hai điểm. “Trái/phải” theo người được quay, đúng chú thích mã nguồn và báo cáo 09: nhìn chính diện, nhóm 42–47 ở **bên phải ảnh**, nhóm 36–41 ở **bên trái ảnh**. Không gọi mắt bên trái ảnh là `ear_left`. README xác nhận hệ trục và 68 điểm nhưng không tự liệt kê tên từng mắt; quy ước tên hai kênh được đối chiếu với mã và ảnh, không đổi tên kênh của mô hình.

Ví dụ minh họa công thức, **không phải số đo mới**: hai độ dài dọc đều 3 pixel, ngang 10 pixel thì EAR = `(3+3)/(2×10)=0,30`. Nếu hai khoảng dọc thành 2 pixel mà ngang giữ nguyên thì EAR = 0,20. Cùng một độ dịch mọi điểm có thể làm tọa độ khác nhiều nhưng EAR không đổi; độ co/giãn riêng bờ mi lại có thể đổi EAR lớn. Đã kiểm tra hai tính chất này bằng dữ liệu và phép biến đổi hình học có kiểm soát.

Đặt `ΔEAR = EAR_auto − EAR_manual`; dùng `|ΔEAR|` để tránh chênh dương/âm triệt tiêu nhau.

| Phạm vi | Mắt | Mẫu | Δ trung bình có dấu | abs(Δ) trung bình | abs(Δ) trung vị | abs(Δ) p90 | abs(Δ) p95 | abs(Δ) lớn nhất |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Toàn bộ ghép đúng mốc | Trái | 710 | -0.0011 | 0.0595 | 0.0471 | 0.1304 | 0.1604 | 0.2421 |
| Toàn bộ ghép đúng mốc | Phải | 710 | 0.0112 | 0.0558 | 0.0399 | 0.1326 | 0.1675 | 0.2781 |
| Tham chiếu mắt tạm đã xem | Trái | 97 | -0.0337 | 0.0384 | 0.0322 | 0.0792 | 0.0919 | 0.1293 |
| Tham chiếu mắt tạm đã xem | Phải | 93 | -0.0245 | 0.0341 | 0.0267 | 0.0710 | 0.0815 | 0.1313 |

Trung bình có dấu ở toàn bộ tập khá nhỏ, nhưng không đồng nghĩa hai bộ giống nhau trên từng ảnh. Ví dụ mắt trái trung bình Δ ≈ −0,0011 trong khi trung bình |Δ| ≈ 0,0595, vì có cả hướng tăng và giảm. Phần tham chiếu tạm có |Δ| thấp hơn và Δ chủ yếu âm; cách chọn ảnh rõ và việc loại ảnh mi quá hẹp có thể tạo khác biệt này. Không suy ra “mọi mắt auto bị thu nhỏ” từ nhóm đã chọn.

### Những ví dụ thật cần mở

| Mã mẫu / ảnh phóng | Tình huống | Phiên | Dòng manual / auto | TB chênh hai mắt px | EAR trái manual → auto | EAR phải manual → auto |
|---|---|---|---:|---:|---:|---:|
| [03_003](../outputs/landmark_audit/20261027_full/details/03_003.png) | Hai bộ gần nhau | 3-1 | 4 / 3823 | 0.211 | 0.4357 → 0.4232 | 0.4379 → 0.4301 |
| [14_011](../outputs/landmark_audit/20261027_full/details/14_011.png) | Điểm lệch nhưng tỷ lệ ít đổi | 14-1 | 12 / 2934 | 0.867 | 0.3346 → 0.3414 | 0.3454 → 0.3617 |
| [06_014](../outputs/landmark_audit/20261027_full/details/06_014.png) | Tỷ lệ thay đổi dù điểm lệch dưới một pixel | 6-1 | 15 / 12292 | 0.749 | 0.4323 → 0.3068 | 0.3952 → 0.2905 |
| [01_001](../outputs/landmark_audit/20261027_full/details/01_001.png) | Chênh tỷ lệ lớn nhất, ảnh còn mơ hồ | 1-1 | 2 / 47 | 1.035 | 0.2084 → 0.3410 | 0.0044 → 0.2825 |
| [11_075](../outputs/landmark_audit/20261027_full/details/11_075.png) | Hai bộ mô tả độ mở rất khác, cần người phân xử | 11-3 | 76 / 7613 | 1.085 | 0.0099 → 0.2388 | 0.0111 → 0.2731 |

`14_011` cho thấy tọa độ lệch **0,867 pixel** nhưng EAR chỉ đổi **0,0068 và 0,0164**. `06_014` lệch tọa độ ít hơn (**0,749 pixel**) mà EAR đổi **0,1255 và 0,1047**. Hai ví dụ trực tiếp bác bỏ cách đánh giá số đo mắt chỉ bằng một ngưỡng khoảng cách điểm chung.

`01_001` có EAR phải **0,0044 → 0,2825**, chênh **0,2781**, lớn nhất trong tập khi xét độ lớn chênh một mắt. `11_075` có hai EAR manual gần 0,01 trong khi auto khoảng 0,24–0,27. Ảnh gốc cho thấy bờ mi hẹp nhưng không đủ phân xử tọa độ thật ở mức phần nhỏ của pixel; giữ nhóm mơ hồ và hỏi người xem. Không tự gán manual là đúng, auto là sai hoặc gán nhãn mắt nhắm từ những tỷ lệ này.

![Mẫu 01_001: chênh EAR lớn nhưng vẫn cần người xác nhận bờ mi](../outputs/landmark_audit/20261027_full/details/01_001.png)

### Ảnh hưởng tới đầu vào đã lưu, chưa phải ảnh hưởng tới dự đoán

Trong 710 mẫu manual, **591 mẫu** thuộc 28 phiên có dữ liệu chuỗi đã lưu. **119 mẫu** thực sự được chọn làm khung ở nhịp **5 Hz — năm lần mỗi giây**, cả 119 có số đo hợp lệ. Có **79 mẫu** nằm trong **48/486 cửa sổ đã giữ**, cửa sổ là đoạn 30 giây dùng làm một đầu vào mô hình. Tính lại EAR auto ở các vị trí này khớp **238/238 số đã lưu, sai khác lớn nhất bằng 0**. [Bảng đối chiếu từng mẫu với đầu vào mô hình](../outputs/landmark_audit/20261027_full/model_input_overlap.csv) ghi các mốc và chỉ số cửa sổ.

Một đoạn mô hình cần 150 thời điểm liên tiếp; manual chỉ có ảnh rời rạc, nên không thay được toàn bộ chuỗi bằng manual. Chưa chạy mô hình với một chuỗi tham chiếu sạch đầy đủ, chưa tính mức đổi điểm dự đoán hoặc độ chính xác buồn ngủ. Các mẫu khác vẫn hữu ích để kiểm công thức/định vị nhưng không được nói là khung đã trực tiếp đi vào học hay chấm mô hình.

## 9. S3: kiểm được tính nhất quán tới đâu?

Đã kiểm cấu trúc 204 số/dòng, hữu hạn, Z dương của toàn bộ auto/manual. Đơn vị **milimét** và hệ trục dựa trên README; chưa có dụng cụ đo độc lập để xác nhận độ chính xác vật lý.

Trên 710 cặp, chiếu s3 trở lại ảnh bằng ma trận nội tại camera — thông số liên hệ tọa độ camera với pixel — theo mô hình lỗ kim `x=fx×X/Z+cx`, `y=fy×Y/Z+cy`: chênh trung bình với s2 là **0,000421 pixel ở manual**, **0,000424 pixel ở auto**, lớn nhất khoảng **0,00108 pixel**. Nếu cộng cả hệ số méo trong tệp camera, chênh trung bình khoảng **0,087 pixel**. Điều này cho thấy hai bộ biểu diễn s2/s3 đang nhất quán rất chặt với phép chiếu lỗ kim trong dữ liệu này; không tự thay hoặc “sửa méo” s2 trong kiểm định.

Đối chiếu Z manual với giá trị depth ở pixel làm tròn gần nhất có trung bình độ chênh tuyệt đối theo ảnh khoảng **4,845 mm**, trung vị của 710 trung bình ảnh **4,825 mm**. Có thể liên quan đến cách xây tọa độ, nội suy, lấy pixel và độ sâu; phép kiểm hiện tại không xác định được nguyên nhân. Ảnh depth và s3 cùng cảm biến, không phải hai phép đo chuẩn độc lập.

**Ngoại lệ quan trọng:** mẫu **`14_081`**, manual dòng 82, auto phiên 14-3 dòng **16.566**, trùng **toàn bộ 136 số s2 và 204 số s3**. Chưa biết đây là điểm khởi tạo được giữ lại, dữ liệu dùng trong quá trình tạo auto, hay lý do khác. Không suy ra có sao chép trái phép hoặc gian lận; cũng không dùng trùng hoàn toàn để quảng bá “auto chính xác tuyệt đối”. Việc tạo auto có độc lập với manual hay không **chưa được xác minh** bằng các tệp đang có. Mọi con số ở đây là độ phù hợp với manual, chưa là kết quả tổng quát hóa của một bộ tìm điểm chưa thấy các ảnh này. [Bảng nhất quán s3 từng mẫu](../outputs/landmark_audit/20261027_full/s3_consistency.csv) và [kết quả kiểm tra bổ sung](../outputs/landmark_audit/20261027_full/additional_checks.json) giữ số liệu đầy đủ.

Không coi s3 là điểm 3D chuẩn tuyệt đối; không suy ra góc đầu đúng, hướng nhìn đúng hoặc độ chính xác `solvePnP` chỉ vì chiếu lại khớp s2.

## 10. Độ phủ, ảnh gần nhau và giới hạn phép kiểm

- **35/36 phiên auto có manual**; 6-3 không có. Trong lưới 14 người × 3 phiên có sáu vị trí thiếu theo README: 7-1 không diễn ra; 9-1, 10-2, 12-2, 12-3, 13-3 bị mất. [Lưới đủ 42 vị trí](../outputs/landmark_audit/20261027_full/availability_42_slots.csv) tách phiên không có dữ liệu với phiên có video nhưng không có manual.
- **337/710 mẫu (47,5%) nằm trong phút đầu**, chỉ **31 mẫu (4,4%) trong phút 9–10**. Manual không phân bố đều theo thời gian. [Độ phủ từng phút/từng phiên](../outputs/landmark_audit/20261027_full/temporal_coverage.csv) lưu đầu/cuối, khoảng thời gian, số mẫu mỗi phút và khoảng giữa các ảnh.
- Có **390/675 khoảng cách giữa hai ảnh manual kề nhau cùng phiên ≤ 100 ms (57,8%)**. Nhiều ảnh nằm sát nhau, trong các bảng đã xem có ảnh gần giống. Không được coi 710 ảnh là 710 tình huống độc lập. Thống kê thêm khoảng ≤67/200 ms và số cụm theo khoảng cách 200 ms chỉ nhằm mô tả mức tập trung, không là quy tắc trạng thái mắt.
- **710/497.609 khung = khoảng 0,143%** số khung video hiện có. Một phần manual rất thưa không đại diện chất lượng toàn video, nhất là những tư thế, phản xạ, che khuất hoặc chuyển động chưa nằm trong phần đã xem. Không có nhãn điều kiện đủ để báo tỷ lệ sai riêng cho kính, che mắt hay góc quay thật.
- Nhóm tham chiếu tạm dựa vào một lượt xem hỗ trợ của Codex, chưa có con người xác nhận hoặc đo độ lặp lại. Mắt chỉ ngang khoảng 6–14 pixel trong toàn tập; không hứa xác nhận được tọa độ dưới 1 pixel bằng quan sát ảnh này.
- Không có nhãn trạng thái mắt được xác nhận để tính độ chính xác mở/đóng, số lần chớp mắt đúng hoặc tỷ lệ bỏ sót. **KSS — Karolinska Sleepiness Scale, thang tự đánh giá buồn ngủ** trong dự án được gán theo phiên, không thay cho nhãn mắt theo khung hình.
- Không có ảnh từ camera hồng ngoại mục tiêu khác DROZY trong phép kiểm này. Chưa chạy **PFLD — Practical Facial Landmark Detector, mô hình định vị điểm mặt**, nên không kết luận chất lượng PFLD hoặc tốc độ/độ chính xác từ camera thật đến nhãn.

### Độ nhạy khi thay ngưỡng sàng lọc

Không đặt ngưỡng đạt/chưa đạt được gọi là chuẩn công nhận. Để người xem ưu tiên ảnh, thử **ngưỡng đề xuất** theo mức chênh tuyệt đối EAR: lớn hơn **0,02 / 0,05 / 0,10 / 0,15** thì có lần lượt **623 / 407 / 165 / 74 mẫu** được đưa lên danh sách. Nếu dùng trung bình chênh hai mắt lớn hơn **1 / 2 / 3 / 5 pixel**, còn **32 / 1 / 0 / 0 mẫu**. Những lựa chọn này được đặt để thấy tác động của mức lọc; không định nghĩa thế nào là tọa độ đúng hoặc mắt nhắm. [Toàn bộ bảng độ nhạy, gồm cả phần hai mắt tham chiếu tạm](../outputs/landmark_audit/20261027_full/screening_sensitivity.csv).

## 11. Nút thắt của dự án và thứ tự đi tiếp

**Có bằng chứng:** phép ghép nguồn và công thức EAR nhất quán; chưa thấy lỗi lệch dòng hàng loạt. Điểm nằm trong ảnh, hữu hạn, có số đo không đủ bảo đảm bờ mi đúng. Khoảng cách điểm nhỏ có thể đi kèm thay đổi EAR lớn. Các ảnh có bờ mi hẹp cần được kiểm kỹ hơn nếu mục tiêu là đo hoạt động mắt.

**Có dấu hiệu cần kiểm tra thêm:** ở các ví dụ `01_001`, `11_075`, `05_029`, `14_061`, auto cho hình mắt có tỷ lệ cao hơn manual rõ rệt khi ảnh có bờ mi hẹp. Đây là nghi vấn phép định vị/tỷ lệ chưa bám sát ảnh ở các tình huống đó; độ phân giải và sự mơ hồ của tham chiếu ngăn kết luận toàn bộ là sai số auto.

**Chưa đủ dữ liệu để kết luận:** đây có phải nguyên nhân chính của mô hình chuỗi yếu hay không. Kết quả cũ A_seq có độ đúng cân bằng khoảng **45,1%**, C_seq khoảng **45,7%**; độ đúng cân bằng là trung bình tỷ lệ nhận đúng hai nhóm nhãn. Đây là số đã lưu, không phải thí nghiệm mới của kiểm định này. Nhãn phiên, lấy mẫu 5 Hz, thông tin chỉ hai EAR, cách tạo chuỗi, cách học và độ tin cậy điểm đều có thể liên quan; chưa có đối chứng tách từng yếu tố.

| Làm tiếp | Vì sao | Khi nào đi tiếp | Chưa đạt thì làm gì? |
|---|---|---|---|
| 1. Người xem xác nhận vùng mắt trong danh sách ưu tiên; ghi rõ khóe và bờ mi | Cần một tham chiếu có mức tin cậy được mô tả, nhất là ảnh lệch lớn/mơ hồ | Người xem nêu được từng điểm bám vào cấu trúc nào và chấp nhận/loại từng mắt; giữ lý do và phần chưa rõ | Giữ cờ mơ hồ; xem thêm ảnh liền kề hoặc thu ảnh rõ hơn. Không ép manual/auto phải đúng. |
| 2. Nếu cần chấm mở/đóng hoặc chớp mắt, đánh dấu đúng loại nhãn trên các đoạn liên tục, trải người/điều kiện | Điểm tọa độ không tự cung cấp đáp án trạng thái/sự kiện | Có quy tắc đánh dấu, xử lý trường hợp không nhìn rõ và phép kiểm nhất quán phù hợp với mục tiêu | Chỉnh quy tắc hoặc dữ liệu; không lấy EAR tự tính làm nhãn để tự chấm chính EAR đó. |
| 3. Tạo chuỗi mắt tham chiếu đủ dài và đối chiếu bộ tìm điểm trên cùng ảnh | Muốn đo sai số chuỗi, tỷ lệ bỏ sót và ảnh hưởng tới mô hình | Có cùng ảnh, cùng thứ tự điểm, dữ liệu liên tục và cách chấm cố định trước khi so | Chưa tăng độ phức tạp mô hình để che lỗi đầu vào; giải quyết ghép/ảnh mơ hồ trước. |
| 4. Tách phép thử đo mắt khỏi phép thử dự đoán KSS; so trên người giữ ngoài nhóm học | Cần biết cải thiện đo mắt có đi cùng cải thiện đích dự đoán hay không | Có nhóm học, nhóm chọn cấu hình và nhóm chấm độc lập đúng phạm vi; tiêu chí lựa chọn được chốt trước | Báo rõ kết quả không cải thiện hoặc tác động trái chiều; không hứa sửa điểm chắc chắn nâng điểm buồn ngủ. |
| 5. Đánh giá riêng trên camera IR mục tiêu | Cảm biến, độ phân giải, ánh sáng và cách cắt mặt có thể khác | Đã có dữ liệu thật, tham chiếu đủ rõ và đo độ trễ/tài nguyên thực | Điều chỉnh khâu thu/định vị và đánh giá lại; không lấy kết quả DROZY làm chứng nhận camera mới. |

Các điều kiện trên là quy trình đề xuất, chưa là kết quả đã hoàn thành. Đợt hiện tại dừng ở kiểm định dữ liệu và đo số học/ảnh, không huấn luyện lại, không sửa ngưỡng phân loại mô hình cũ.

## 12. Tệp bàn giao và cách kiểm tra lại

Mở [index.html — trang tương tác chạy trực tiếp bằng tệp cục bộ](../outputs/landmark_audit/20261027_full/index.html) để lọc người/phiên, tìm mã mẫu/dòng, xếp theo chênh lệch, bật/tắt manual/auto, xem điểm có số, đổi ảnh NIR thường/tăng tương phản/khung video. [contacts.html — toàn bộ 48 bảng ảnh](../outputs/landmark_audit/20261027_full/contacts.html) phục vụ xem tiếp phần chưa rà soát; có ảnh cho tất cả mẫu, không chỉ ảnh đẹp.

[README hướng dẫn chạy lại và giải thích các bảng](../outputs/landmark_audit/20261027_full/README.md) liệt kê các lệnh. Mã chính: [audit.py](../outputs/landmark_audit/20261027_full/audit.py), [finalize.py](../outputs/landmark_audit/20261027_full/finalize.py), [enrich_checks.py](../outputs/landmark_audit/20261027_full/enrich_checks.py), [model_overlap.py](../outputs/landmark_audit/20261027_full/model_overlap.py), [verify.py](../outputs/landmark_audit/20261027_full/verify.py). [issues.csv](../outputs/landmark_audit/20261027_full/issues.csv) hiện không có bản ghi lỗi cấu trúc/ghép; danh sách mơ hồ và chưa xem nằm riêng trong [human_review_queue.csv](../outputs/landmark_audit/20261027_full/human_review_queue.csv) với **620 mẫu**, mỗi mẫu có câu hỏi cụ thể, dòng nguồn và ảnh.

**Kiểm tra có ý nghĩa:** tính EAR độc lập bằng độ dài Euclid cho đủ 710 cặp; đọc lại tọa độ/thời gian thật; tính lại trung bình, trung vị, p90, p95 và cực đại; kiểm tọa độ không đổi sau chuyển 16→8 bit; thử dịch/co giãn ảnh hình học, thử mẫu số 0, thử tệp có dòng trống và dòng cuối. Kết quả máy lưu tại [verification_numeric.json](../outputs/landmark_audit/20261027_full/verification_numeric.json) và [verification_browser.json](../outputs/landmark_audit/20261027_full/verification_browser.json). **Đã hoàn tất và đạt kiểm tra:** 8 nhóm kiểm tra số học/nguồn/liên kết; 3 nhóm thao tác và tải ảnh trong Chromium thật. Cả 2.840 ảnh NIR hiển thị/tăng tương phản/so sánh/khung video đều tải được; không có lỗi JavaScript hoặc yêu cầu mạng ngoài. Đã xem ảnh chụp bố cục máy tính và điện thoại. Ảnh chụp bằng trình duyệt: [máy tính](../outputs/landmark_audit/20261027_full/viewer_verified_desktop.png), [điện thoại](../outputs/landmark_audit/20261027_full/viewer_verified_mobile.png).

Không dùng các phép kiểm chạy được này để thay cho xác nhận của người đánh dấu hoặc nhãn trạng thái mắt còn thiếu.
