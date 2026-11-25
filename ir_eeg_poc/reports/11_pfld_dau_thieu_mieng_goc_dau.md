# PFLD, dấu thiếu, miệng và góc đầu: kiểm tra bằng video và thử nghiệm bổ sung

Đối chiếu và chạy ngày **27/10/2026, giờ Asia/Bangkok**. Việc đã làm: xem chuỗi khung hình thật của các đoạn dưới đây, xuất video theo dấu thời gian gốc, huấn luyện bốn nhóm đầu vào, và kiểm tra ảnh hưởng của số đo miệng/góc đầu trên cùng một mô hình. Chưa chạy PFLD; chưa thay đầu vào hoặc trọng số của thí nghiệm cũ.

**Kết quả cần đọc trước:** lo ngại về PFLD là có cơ sở: kết quả từ tọa độ DROZY chưa xác nhận chất lượng khi dùng PFLD trên ảnh thật. Trong phép so sánh mới, thêm miệng cải thiện điểm phân loại trung bình nhưng cũng tăng báo nhầm; thêm góc đầu hiện chưa cho thấy lợi ích ổn định. Đã có ví dụ mà thay đổi riêng số đo miệng làm đổi quyết định của cùng một mô hình. Các nhãn dùng để chấm vẫn là mức buồn ngủ tự đánh giá cho cả phiên, không phải nhãn ngáp/gật đầu theo từng giây.

## 1. Mở các đoạn này trước

Các mốc dưới đây là **giây từ đầu phiên theo tệp dấu thời gian gốc**, không phải vị trí tương ứng trong trình phát MP4 nguồn. Video trích đã được dựng lại theo thời gian gốc, phát 25 khung hình mỗi giây. Dòng dưới ảnh ghi thời gian gốc, chỉ số khung hình và số đo; `NA` nghĩa là thiếu số đo. Phần số đo mắt/miệng cập nhật 5 lần mỗi giây, giống dữ liệu đầu vào học.

| Đoạn đã xuất | Điều nhìn thấy | Có thể kết luận đến đâu? |
|---|---|---|
| [14-3, 548–563 giây](../outputs/mouth_pose_review/clips/14-3_0548_0563_yawn.mp4) | Khoảng 554–557 giây, miệng mở rộng rồi khép, động tác trông như ngáp; mắt vẫn mở ở nhiều khung. | Miệng cung cấp thông tin hình ảnh mà hai số đo mắt không mô tả hết. Có ảnh hưởng đến điểm dự đoán, nhưng chưa làm đổi quyết định khi chỉ làm phẳng sự kiện này; xem phần 5. |
| [4-3, 450–480 giây](../outputs/mouth_pose_review/clips/4-3_0450_0480_mouth_prediction.mp4) | Miệng mở kéo dài/thay đổi độ mở; khoảng 458–460 giây mở lớn hơn. Có nhiều lần mắt nhỏ lại. | Đây là ví dụ cụ thể số đo miệng có thể làm đổi nhãn dự đoán cuối; không cần khẳng định động tác này chắc chắn là ngáp. |
| [7-3, 338–355 giây](../outputs/mouth_pose_review/clips/7-3_0338_0355_head_drop.mp4) | Khoảng 343–345 giây, mắt nhỏ lại/nhắm, đầu hạ xuống rồi nâng lại. | Là đoạn đáng xem để nghiên cứu gật đầu. Chưa có nhãn sự kiện xác nhận đây là gật gù do buồn ngủ. Thêm góc đầu hiện chưa sửa được dự đoán thấp của cửa sổ này. |
| [8-3, 537–551 giây](../outputs/mouth_pose_review/clips/8-3_0537_0551_head_motion.mp4) | Ngửa đầu rồi nghiêng mạnh; sau đó tư thế và độ mở mắt tiếp tục thay đổi. | Hướng đầu có thể giúp giải thích vì sao số đo mắt biến động, đồng thời làm khâu ước lượng góc đầu mất số. Không đủ bằng chứng gọi mọi chuyển động này là gật gù. |
| [6-2, 509–523 giây](../outputs/mouth_pose_review/clips/6-2_0509_0523_yawn_low_session_kss.mp4) | Khoảng 515–518 giây, há miệng trông như ngáp và đưa tay lên che miệng. | Phiên có KSS 3, thuộc nhóm thấp. Ngáp và nhãn cao của cả phiên không tương đương. Tay che cũng làm tọa độ miệng khó tin cậy. |
| [11-2, 326–338 giây](../outputs/mouth_pose_review/clips/11-2_0326_0338_pose_missing.mp4) | Thay đổi tư thế/ngửa đầu rõ quanh 333 giây, trong khi nhiều mẫu không có góc đầu hợp lệ. | Không phải cứ nhìn thấy chuyển động đầu là code hiện tại đo được góc ổn định. |

Ảnh ghép để xem nhanh: [ngáp 14-3](../outputs/mouth_pose_review/14-3_yawn_in_scored_window.jpg), [miệng 4-3](../outputs/mouth_pose_review/4-3_mouth_full_window.jpg), [cúi/nâng đầu 7-3 ở nhịp 0,25 giây](../outputs/mouth_pose_review/7-3_head_detail.jpg), [tư thế 8-3](../outputs/mouth_pose_review/8-3_head.jpg).

Một đoạn ngáp khác rất rõ ở [14-3, 585–599 giây](../outputs/mouth_pose_review/clips/14-3_0585_0599_yawn_outside_scored_windows.mp4). **Đoạn này nằm ngoài các cửa sổ đã được chấm của phiên 14-3**, vốn kết thúc ở 570 giây theo cách dựng cửa sổ cũ. Không lấy nó làm ví dụ rằng mô hình cũ đã đổi nhãn hoặc bỏ sót một cửa sổ được chấm. Vì vậy phần phân tích dự đoán dưới đây dùng lần ngáp sớm hơn, trong cửa sổ 540–570 giây.

## 2. Vì sao chưa dùng PFLD? Có ảnh hưởng dự đoán cuối không?

**PFLD — Practical Facial Landmark Detector** là mạng tìm tọa độ các điểm trên mặt, ví dụ các điểm viền mắt và môi; bản thân nó không trả nhãn buồn ngủ. Vai trò này được mô tả trong [bài báo PFLD gốc](https://arxiv.org/abs/1902.10859).

Mã hiện tại đọc sẵn tọa độ hai chiều từ `annotations-auto/*-s2.txt` của DROZY. Đây là kết quả định vị tự động đã được bộ dữ liệu cung cấp, **không phải tọa độ hoàn hảo được người chấm từng khung hình**. Cách làm này giúp thử phần “chuỗi số đo → nhãn” trước khi tích hợp đầy đủ phần “ảnh → tọa độ”. Nó chưa trả lời mô hình nào tìm điểm tốt nhất, và chưa chứng minh toàn bộ hệ thống chạy từ camera thật.

Hai trường hợp cần phân biệt:

- **Lúc học dùng tọa độ DROZY, lúc chạy thật dùng PFLD:** số đo có thể thay đổi do sai số định vị, cách cắt ảnh mặt, thứ tự điểm, ảnh hồng ngoại hoặc góc quay. Kết quả phân loại cuối có thể tốt lên hoặc xấu đi. Chưa có số đo so sánh PFLD nên không biết chiều và mức thay đổi.
- **Lúc học và chạy đều dùng cùng một PFLD:** giảm được khác biệt giữa hai cách tạo đầu vào, nhưng vẫn cần đo xem các điểm mắt/miệng có đúng và dự đoán trên người chưa được học có tốt không. Không tự bảo đảm kết quả tốt hơn.

Ví dụ **minh họa, không phải kết quả đo PFLD**: nếu bề ngang mắt là 30 điểm ảnh, hai khoảng cách dọc đều 6 điểm ảnh, tỷ lệ mở mắt là `(6+6)/(2×30) = 0,20`. Nếu định vị sai khiến hai khoảng dọc chỉ còn 3 điểm ảnh, tỷ lệ thành `0,10` dù mắt thật không đổi. Mạng phía sau có thể hiểu đầu vào rất khác.

Vì vậy, không nên diễn giải “chưa dùng PFLD” thành “PFLD không quan trọng”. **Phần định vị điểm đang bị bỏ qua trong phép đánh giá từ ảnh đến nhãn.** PFLD là một phương án để hoàn thiện phần đó; cần được so sánh thực nghiệm trước khi chọn.

Tệp bạn đang mở `1-1-s3.txt` chứa tọa độ **ba chiều**, còn `1-1-s2.txt` chứa tọa độ **hai chiều**, theo [README dữ liệu](../data/DROZY/README.md). Code hiện tại dùng `s2`; góc đầu được ước lượng từ điểm hai chiều và một mẫu mặt ba chiều chung, chưa dùng trực tiếp `s3`. Tọa độ `s3` cũng là chú thích tự động; không tự coi đó là góc đầu chuẩn để chấm đúng/sai.

## 3. “Hai dấu thiếu” chính xác là gì?

Đó là **hai kênh số đánh dấu thiếu dữ liệu**, mỗi mắt một kênh. Chúng không phải độ trễ và cũng không phải hai đặc trưng sinh lý mới.

Tại mỗi mốc 0,2 giây, mạng nhận bốn số theo thứ tự:

```text
[tỷ lệ mắt trái đã chuẩn hóa,
 tỷ lệ mắt phải đã chuẩn hóa,
 dấu thiếu mắt trái,
 dấu thiếu mắt phải]
```

**Chuẩn hóa** nghĩa là trừ trung bình của nhóm dữ liệu dùng để học, rồi chia cho độ lệch chuẩn của nhóm đó. Dấu thiếu bằng **0 nếu có số đo**, **1 nếu thiếu**. Số đo thiếu được điền bằng trung bình nhóm học, nên sau chuẩn hóa bằng 0; kênh dấu thiếu giúp mô hình biết số 0 này là chỗ điền thay.

Ví dụ minh họa: trung bình EAR mắt trái của nhóm học là 0,30, độ lệch chuẩn 0,05. **EAR — Eye Aspect Ratio** là tỷ lệ độ mở mắt, không có đơn vị.

| Tình huống | EAR sau chuẩn hóa | Dấu thiếu | Ý nghĩa |
|---|---:|---:|---|
| Đo thật được EAR = 0,30 | 0 | 0 | Có số đo thật đúng bằng trung bình. |
| Không có số đo, điền EAR = 0,30 | 0 | 1 | Giá trị được điền thay; không được coi là đo thật. |
| Đo thật được EAR = 0,20 | −2 | 0 | Số đo thấp hơn trung bình hai độ lệch chuẩn. Chưa tự chứng minh mắt nhắm/buồn ngủ. |

Một ví dụ thiếu thật: ở phiên 1-1, mốc yêu cầu 72,8 giây chỉ có ảnh trước đó ở 72,557 giây. Ảnh cũ 0,243 giây, vượt giới hạn 0,10 giây, nên số đo tại mốc này bị coi là thiếu. Tọa độ không hữu hạn, ngoài ảnh hoặc hình học không tính được cũng có thể gây thiếu. Ngược lại, tọa độ sai nhưng vẫn trong giới hạn có thể **không** bị phát hiện bởi dấu thiếu.

Hai dấu cho phép biểu diễn từng mắt riêng. Trong 486 cửa sổ hiện có, mẫu thiếu trái/phải thực tế trùng nhau; không có nghĩa chúng bổ sung hai thông tin độc lập. Mỗi cửa sổ 30 giây có 150 mốc, nên đầu vào cũ có 4 kênh × 150 mốc. Mẫu thiếu không bị giả làm EAR thô bằng 0, vốn dễ nhầm với mắt khép.

## 4. Thêm miệng và góc đầu có tốt hơn không? Đã chạy thử

Đây là **so sánh bằng cách thêm/bớt đặc trưng (ablation)**: giữ cách học tương tự và thay nhóm số đo đầu vào. Bốn nhóm được khai báo trước khi huấn luyện mới; [quy trình đã ghi](../outputs/mouth_pose_review/ablation/protocol.json).

- Dùng nguyên **486 cửa sổ 30 giây**, của 14 người, với 279 cửa sổ nhãn thấp và 207 nhãn cao. Không chọn thêm/bớt cửa sổ dựa vào miệng/góc đầu hay kết quả mới.
- Giữ ba lượt chia người như cũ. Trong mỗi lượt, nhóm học, nhóm chọn phiên bản/ngưỡng và nhóm chấm cuối gồm những người không trùng nhau.
- Mỗi nhóm đầu vào học hai lần với **seed 11 và 29**. Seed là con số điều khiển các bước ngẫu nhiên để có thể tái tạo lần học. Mỗi lần chạy 12 vòng qua dữ liệu học.
- Chỉ so mạng camera A_seq; không dùng gợi ý điện não đồ để tránh trộn thêm một thay đổi khác.
- Mỗi số đo có kênh thiếu riêng. Chuẩn hóa và điền thiếu chỉ dùng số thống kê của nhóm học. Các góc bị bộ lọc hình học loại vẫn để thiếu, không biến thành góc bằng 0.
- Giữ độ rộng và số tầng của TinySequence; tăng số kênh đầu vào theo số đo. Số tham số được học tăng từ 858 lên 938 khi thêm miệng, 1.098 khi thêm góc đầu, 1.178 khi thêm cả hai. Vì vậy đây là so sánh các phương án đầu vào thực tế, chưa phải phép tách hoàn toàn ảnh hưởng của lượng thông tin với số tham số.
- Nhóm chỉ có mắt tái tạo đúng toàn bộ dự đoán cũ: sai khác lớn nhất của điểm dự đoán **bằng 0**.

**MAR — Mouth Aspect Ratio** là tỷ lệ độ mở miệng, không có đơn vị. “Góc đầu” gồm cúi/ngửa (pitch), quay trái/phải (yaw), nghiêng sang bên (roll), là các ước lượng hình học hiện có, chưa phải góc thật đã được xác nhận.

Các số dưới đây là **trung bình của sáu lần chạy mỗi nhóm**, gồm ba cách chia người × hai seed. Sáu lần này dùng lại những người/dữ liệu liên quan, không phải sáu bộ kiểm tra độc lập.

| Đầu vào | Macro-F1 ↑ | Độ chính xác cân bằng ↑ | Tỷ lệ tìm ra nhóm cao ↑ | Tỷ lệ báo cao nhầm ở nhóm thấp ↓ |
|---|---:|---:|---:|---:|
| Mắt | 0,361 | 45,1% | 12,4% | 22,2% |
| Mắt + miệng | **0,468** | **54,7%** | **40,0%** | 30,7% |
| Mắt + góc đầu | 0,372 | 47,3% | 24,4% | 29,7% |
| Mắt + miệng + góc đầu | 0,399 | 47,5% | 32,3% | 37,3% |

**Cách đọc:** Macro-F1 tổng hợp khả năng dự đoán đúng và tìm đủ ví dụ của từng nhóm, rồi lấy trung bình hai nhóm; giá trị từ 0 đến 1, cao hơn tốt hơn. Độ chính xác cân bằng là trung bình tỷ lệ nhận ra đúng nhóm thấp và nhóm cao. Tỷ lệ tìm ra nhóm cao đo trong các cửa sổ có nhãn cao; tỷ lệ báo nhầm đo trong các cửa sổ có nhãn thấp. Ví dụ 30,7% báo nhầm nghĩa là trung bình các lần chấm có khoảng 31 trên 100 cửa sổ nhãn thấp bị dự đoán cao, không phải 31% thời gian lái xe thực tế.

**Diễn giải theo đúng mức bằng chứng:**

- **Miệng đáng được giữ làm phương án nghiên cứu.** Macro-F1 tăng trong 5/6 cặp chạy, cặp còn lại không đổi. Mức tăng trung bình khoảng 0,107 điểm, nhưng báo nhầm cũng tăng khoảng 8,5 điểm phần trăm. Độ lệch chuẩn Macro-F1 giữa các lần chạy tăng từ 0,014 lên 0,082, cho thấy kết quả còn dao động nhiều theo cách chia người/khởi tạo.
- **Góc đầu hiện chưa giúp ổn định.** Macro-F1 có hai cặp tăng, hai cặp giảm, hai cặp không đổi. Thêm cả miệng và góc đầu kém phương án mắt + miệng về trung bình cả bốn chỉ số trong bảng.
- Không được kết luận “mọi góc đầu đều vô ích”. Có thể bộ đo góc, cách biểu diễn, dữ liệu hoặc mạng hiện tại chưa phù hợp. Trong các cửa sổ đang chấm, khoảng **17,15% mẫu góc đầu thiếu**, còn mắt/miệng thiếu khoảng **0,35%**; mặt khác số đo hữu hạn vẫn có thể sai.
- Chưa đủ cơ sở chọn phương án này để cảnh báo thực tế. Ngay phương án mắt + miệng mới đạt độ chính xác cân bằng trung bình 54,7%, và đây là **dữ liệu đã được xem/dùng trước đây**, không phải kiểm tra độc lập trên người hoặc camera mới.

Dữ liệu đối chiếu: [kết quả tổng hợp](../outputs/mouth_pose_review/ablation/summary.json), [từng lần chạy](../outputs/mouth_pose_review/ablation/results.json), [từng dự đoán](../outputs/mouth_pose_review/ablation/predictions.csv).

## 5. Đoạn nào thật sự ảnh hưởng đến dự đoán cuối?

### 5.1. Miệng: có ví dụ đổi nhãn cụ thể ở 4-3

Xem [video 4-3, 450–480 giây](../outputs/mouth_pose_review/clips/4-3_0450_0480_mouth_prediction.mp4). Phiên có **KSS 9**, nên nhãn đang chấm của cửa sổ là cao. Người này thuộc nhóm chấm cuối ở lượt chia số 2, không nằm trong nhóm học của các mô hình được so ở đây.

| Lần khởi tạo | Chỉ có mắt | Mắt + miệng |
|---|---|---|
| Seed 11 | Điểm cao 0,569 < ngưỡng 0,600 → thấp | 0,648 ≥ 0,600 → cao |
| Seed 29 | 0,484 < 0,500 → thấp | 0,718 ≥ 0,700 → cao |

Các điểm này là đầu ra của mô hình, **chưa được xác nhận là xác suất buồn ngủ thật đã hiệu chuẩn**. Mỗi mô hình chọn ngưỡng bằng nhóm dữ liệu riêng dùng để chọn cấu hình, nên không diễn giải chênh lệch điểm giữa hai mô hình thành mức tăng xác suất thực của người đó.

Để kiểm tra chặt hơn rằng mô hình có dùng miệng, tôi giữ nguyên **mô hình mắt + miệng, seed 29**, giữ nguyên mắt, dấu thiếu và ngưỡng **0,700**. Chỉ thay chuỗi MAR trong cửa sổ bằng một giá trị cố định **0,187**, là trung vị MAR ở đoạn trước 435–450 giây. Trung vị là giá trị ở giữa sau khi sắp các số đo từ nhỏ đến lớn.

- Dữ liệu đo thật: điểm **0,718 → dự đoán cao**.
- Sau khi làm phẳng riêng MAR: điểm **0,680 → dự đoán thấp**.

**Vậy thông tin miệng có thể quyết định việc vượt ngưỡng trong một bản mô hình cụ thể.** Đây là phép kiểm tra độ nhạy bằng đầu vào sửa giả định, không phải video đo mới và không phải nhãn chuẩn của một sự kiện ngáp. Nó chưa chứng minh miệng là nguyên nhân sinh lý làm người đó buồn ngủ. Với seed 11, thao tác tương tự giảm điểm từ 0,648 xuống 0,620 nhưng vẫn trên ngưỡng 0,600: hiệu ứng đổi nhãn không lặp lại ở cả hai seed.

### 5.2. Ngáp nhìn rõ ở 14-3: tăng điểm, chưa tự quyết định nhãn

Trong [video 14-3, 548–563 giây](../outputs/mouth_pose_review/clips/14-3_0548_0563_yawn.mp4), tại 552 giây MAR khoảng **0,026**; ở 556 giây khoảng **0,656**, trong khi EAR hai mắt tại 556 giây khoảng **0,433 và 0,426**. Tức là miệng mở lớn trong lúc số đo mắt vẫn lớn, minh họa một dấu hiệu bổ sung mà chỉ mắt có thể bỏ qua. Các tỷ lệ này không có đơn vị và không phải ngưỡng ngáp dùng chung cho mọi người.

Đoạn thuộc cửa sổ **540–570 giây**, KSS phiên **8**, nhãn cao. Ở seed 29: bản chỉ mắt dự đoán thấp (0,478; ngưỡng 0,600), bản mắt + miệng dự đoán cao (0,544; ngưỡng 0,400).

Nhưng khi giữ nguyên bản mắt + miệng đó và chỉ làm phẳng MAR trong **553,6–557,6 giây** về mức trước sự kiện, điểm giảm **0,544 → 0,464** và **vẫn dự đoán cao**. Vì vậy có bằng chứng phần miệng trong sự kiện ảnh hưởng đến điểm, nhưng không nên nói riêng lần ngáp này đã làm đổi nhãn. Với seed 11, điểm giảm 0,369 → 0,313 và cả hai vẫn dự đoán thấp.

### 5.3. Góc đầu: đã có đoạn đáng nghiên cứu, chưa có bằng chứng cải thiện chắc chắn

Trong [7-3, 338–355 giây](../outputs/mouth_pose_review/clips/7-3_0338_0355_head_drop.mp4), đầu hạ rồi nâng quanh 343–345 giây, đồng thời mắt nhỏ lại. Đây là ví dụ hình ảnh cụ thể nên kiểm nhãn gật đầu; quan sát video chưa xác định được động tác do buồn ngủ, chủ động nhìn xuống, hay nguyên nhân khác.

Cửa sổ 330–360 giây có KSS phiên 9, nhãn cao. Tuy nhiên bản chỉ mắt và bản mắt + góc đầu đều dự đoán thấp ở cả hai seed. Khi giữ bản mắt + góc đầu và làm phẳng góc trong 343,2–349 giây về tư thế trước đó, điểm chỉ giảm **0,500 → 0,483** ở seed 11, **0,396 → 0,376** ở seed 29; cả hai vẫn dưới ngưỡng 0,600.

Trong [8-3, 537–551 giây](../outputs/mouth_pose_review/clips/8-3_0537_0551_head_motion.mp4), tư thế thay đổi lớn hơn. Ở 544 giây, góc cúi/ngửa ước lượng khoảng −53,7°; ở 545 giây góc nghiêng khoảng −46,7°; 546–547 giây không có góc hợp lệ. Những con số này chỉ minh họa đầu ra của bộ ước lượng, không phải góc thật được người chấm xác nhận. Cửa sổ 540–570 giây đổi từ thấp ở bản chỉ mắt sang cao ở bản mắt + góc đầu với seed 11, nhưng hai bản có trọng số và ngưỡng khác nhau. Khi giữ cùng mô hình và chỉ làm phẳng đoạn chuyển động đầu 543,2–548 giây, điểm giảm **0,470 → 0,452**, vẫn cao hơn ngưỡng 0,400. Seed 29 vẫn dự đoán thấp ở cả hai trường hợp.

Vì vậy, **chưa tìm được bằng chứng chắc rằng các chuyển động đầu đã xem là yếu tố làm đổi quyết định theo hướng tốt hơn một cách ổn định**. Chúng có thể bổ sung ngữ cảnh và có tác động nhỏ đến điểm, nhưng không nên hứa rằng thêm chúng sẽ cải thiện hệ thống hiện tại.

Chi tiết các đầu vào sửa giả định và kết quả: [kiểm tra độ nhạy](../outputs/mouth_pose_review/sensitivity.json). Những chỉnh sửa này chỉ phục vụ kiểm tra phản ứng mô hình, không được đưa vào tập học hoặc bảng chất lượng ở phần 4.

## 6. Vì sao vẫn phải cẩn thận với nhãn và chất lượng đo?

**KSS — Karolinska Sleepiness Scale** là thang tự đánh giá mức buồn ngủ từ 1 đến 9. Trong repo, 1–5 được gộp thành thấp, 7–9 thành cao, mức 6 không dùng. KSS thuộc **cả phiên**, không phải đáp án được chấm từng lần ngáp, nhắm mắt hay gật đầu. Các quan sát hành vi trong báo cáo này do xem ảnh/video để mô tả, chưa phải bộ nhãn sự kiện được kiểm chứng.

Ví dụ [6-2, 509–523 giây](../outputs/mouth_pose_review/clips/6-2_0509_0523_yawn_low_session_kss.mp4) có động tác giống ngáp, nhưng phiên có KSS 3 nên cửa sổ vẫn mang nhãn thấp. Không được từ đó kết luận người đó chắc chắn tỉnh táo ở đúng giây 517; cũng không được tự đổi nhãn phiên thành cao vì nhìn thấy một lần ngáp. Nếu dùng MAR để nhận ra ngáp, ta đang làm một bài toán khác với dự đoán mức KSS của phiên.

Khi tay che môi, tọa độ tự động vẫn có thể tạo MAR hữu hạn; dấu thiếu không phát hiện hết lỗi này. Ngược lại, một góc đầu qua được phép kiểm tra sai số hình học vẫn chưa chắc là góc thật. Lý do thí nghiệm cũ giới hạn ở mắt là một cách thu hẹp phạm vi theo những lỗi đã nhìn thấy; kết quả bổ sung cho thấy **loại miệng hoàn toàn có thể bỏ mất thông tin hữu ích**, nhưng chưa sửa được lỗi đo hoặc sự khác nhau giữa các loại nhãn.

## 7. Việc nên làm tiếp và điều kiện đi tiếp

1. **Kiểm khâu ảnh → tọa độ.** Chọn một bản PFLD cụ thể, đối chiếu thứ tự điểm với công thức, rồi chạy trên chính các đoạn đã xuất và một tập ảnh phát triển có người chấm điểm/che khuất. Đo lỗi mắt/miệng và tỷ lệ thiếu theo người, góc đầu, kính và tay che. Chưa đạt thì sửa khâu tìm điểm/cắt mặt trước khi đánh giá mạng phía sau.
2. **Học và chạy bằng cùng cách tạo số đo.** So tọa độ DROZY với đầu ra PFLD; nếu khác đáng kể thì dựng lại dữ liệu học bằng PFLD, thay vì chỉ đổi bộ tìm điểm lúc triển khai. Chấm lại phân loại trên người chưa được học. Không dùng bộ điểm tự động hiện tại làm “chuẩn đúng” tuyệt đối.
3. **Ưu tiên kiểm chứng phương án mắt + miệng.** Giữ quy trình và cách chấm đã định trước, thêm đánh dấu che khuất/độ tin cậy khi có thể kiểm tra được. Đánh giá trên người/camera hoặc dữ liệu dành riêng mới; chỉ đi tiếp khi cải thiện đi kèm mức báo nhầm chấp nhận được theo mục tiêu ứng dụng đã thống nhất.
4. **Kiểm góc đầu trước khi kỳ vọng lợi ích.** Đối chiếu góc/hướng đầu thật trên dữ liệu riêng và xem các đoạn chuyển động liên tục. Có thể nghiên cứu thay đổi so với tư thế riêng của từng người, nhưng phải kiểm tra bằng dữ liệu phát triển; chưa làm trong báo cáo này.
5. **Nếu mục tiêu là cảnh báo theo sự kiện**, cần nhãn thời điểm bắt đầu/kết thúc ngáp, mắt khép kéo dài, gật đầu và mức chắc chắn của người chấm. Chưa có những nhãn đó thì kết quả chỉ nói về phân loại KSS theo cửa sổ, chưa nói được cảnh báo đúng thời điểm hay độ trễ cảnh báo.

## 8. Tệp và cách tái tạo

Các kết quả mới ở `outputs/mouth_pose_review`, tách khỏi `outputs/sequence_extension`. Cấu hình và trọng số gốc không bị sửa; báo cáo 10 chỉ được bổ sung giải nghĩa và liên kết đến báo cáo này.

```powershell
# Chạy tại D:\test_cam\ir_eeg_poc
& '.venv/Scripts/python.exe' review_mouth_pose.py scan
& '.venv/Scripts/python.exe' ablate_mouth_pose.py
& '.venv/Scripts/python.exe' export_mouth_pose_review.py
```

Xuất video dùng `imageio-ffmpeg==0.6.0`, đã cài trong môi trường Python `.venv`. Video được mã hóa H.264 và giải mã kiểm tra đầy đủ số ảnh/kích thước sau khi xuất. Khi cần xem lại cách chọn ảnh nguồn, mỗi video có tệp `_mapping.json` bên cạnh, lưu thời gian video trích, thời gian gốc yêu cầu, chỉ số ảnh và thời gian ảnh thật. Ảnh nguồn luôn không nằm sau thời gian yêu cầu; khi nguồn có khoảng hở, video có thể giữ lại ảnh cũ, không tạo chuyển động giả.

Mã: [xem ảnh thật](../review_mouth_pose.py), [so sánh bốn đầu vào](../ablate_mouth_pose.py), [kiểm tra độ nhạy và xuất video](../export_mouth_pose_review.py). Dữ liệu kiểm chứng: [quy trình so sánh](../outputs/mouth_pose_review/ablation/protocol.json), [bản tổng hợp](../outputs/mouth_pose_review/ablation/summary.json), [các đoạn đã xuất](../outputs/mouth_pose_review/clips.json), [kết quả kiểm tra](../outputs/mouth_pose_review/verification.json). Đã tính lại các chỉ số từ 3.888 dòng dự đoán, kiểm người giữa các nhóm không trùng, đối chiếu đầu ra gốc, kiểm ánh xạ thời gian video và lấy mẫu ảnh video trích để đối chiếu với ảnh nguồn.
