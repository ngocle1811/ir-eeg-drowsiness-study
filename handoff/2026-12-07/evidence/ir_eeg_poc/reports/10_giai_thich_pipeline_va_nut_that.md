# Hiểu toàn bộ luồng: mô hình nào làm gì, dữ liệu đi đâu và đang tắc ở đâu?

Đối chiếu mã và kết quả đã lưu ngày **27/10/2026, giờ Asia/Bangkok**. Tài liệu này giải thích hai thí nghiệm trong repo; không huấn luyện lại và không thay số liệu của báo cáo 06 hoặc 09. **Pipeline** nghĩa là chuỗi bước xử lý, từ dữ liệu đầu vào đến kết quả cuối.

## 1. Đọc trước: sửa lại hình dung về hệ thống

**Hiện có hai nhánh camera thử nghiệm riêng. TinyCamera và TinySequence là hai mạng phân loại thay thế nhau; không nối TinyCamera → PFLD → TinySequence → logistic.**

Trong tài liệu, **EEG** là điện não đồ, tín hiệu điện đo ở da đầu; **KSS** là thang người tham gia tự đánh giá buồn ngủ. **P4** chỉ phần cứng đích dùng chip ESP32-P4. Phần 4 giải thích dữ liệu và nhãn cụ thể.

| Điều dễ hiểu nhầm | Thực tế trong mã đang chạy |
|---|---|
| TinyCamera đọc video rồi tìm khuôn mặt? | Thư viện OpenCV đọc video. Code cắt mặt dựa trên điểm có sẵn của DROZY. TinyCamera chỉ nhận ảnh mặt đã cắt để dự đoán nhóm buồn ngủ. |
| PFLD tìm mắt–mũi–miệng trong lần thử này? | PFLD là một mô hình tìm điểm mặt, nhưng chưa được chạy trong hai thí nghiệm này. Điểm được đọc từ `annotations-auto` của DROZY. |
| Mô hình đọc thay đổi trong 30 giây là một bộ phận khác với mạng? | Chính **TinySequence**, một mạng tích chập một chiều theo thời gian, làm nhiệm vụ đọc chuỗi. Mạng đó là mô hình học máy. |
| Các đường mắt, miệng, góc đầu trên đồ thị đều đi vào mô hình? | Trong thí nghiệm chuỗi ban đầu, TinySequence nhận hai tỷ lệ mở mắt và hai kênh đánh dấu thiếu dữ liệu: mỗi mắt một kênh, 0 = có số đo, 1 = thiếu. Miệng và góc đầu chỉ được vẽ để kiểm tra. |
| Sau TinySequence có một mô hình logistic nữa? | Không. TinySequence xuất hai điểm thô; hàm softmax đổi chúng thành điểm thấp/cao rồi code so với ngưỡng. Logistic nằm ở nhánh EEG riêng. |
| Dùng EEG khi camera dự đoán? | A không học từ EEG. C học thêm gợi ý EEG trong lúc huấn luyện; lúc dự đoán C chỉ nhận camera. |

Bằng chứng: [E02], [E03], [E04], [E05], [E06], [E07] ở phần 12.

**Bổ sung sau câu hỏi về PFLD, miệng và góc đầu:** đã xem chuỗi ảnh thật, xuất các đoạn video và chạy riêng bốn nhóm đầu vào để so sánh. Xem [báo cáo 11: giải thích dấu thiếu, các đoạn video và kết quả thêm miệng/góc đầu](11_pfld_dau_thieu_mieng_goc_dau.md). Đây là thí nghiệm thăm dò mới trong `outputs/mouth_pose_review`; không thay kết quả hoặc cấu hình đã lưu của hai thí nghiệm mô tả trong báo cáo này.

**Bản ảnh ban đầu:**

```text
Video hồng ngoại + thời gian + 68 điểm mặt do DROZY cung cấp
    → đọc ảnh, cắt vùng mặt bằng các điểm có sẵn
    → gom 5 ảnh mặt 32×32 trong 5 giây, chuẩn hóa
    → TinyCamera đã học: chọn A HOẶC C
    → hai điểm thô → softmax → so ngưỡng
    → dự đoán nhóm KSS thấp/cao cho đoạn 5 giây
```

**Bản chuỗi mới:**

```text
68 điểm mặt + thời gian do DROZY cung cấp
    → chọn điểm của ảnh hiện tại/quá khứ ở nhịp 5 lần/giây
    → công thức tính tỷ lệ mở mắt trái và phải
    → gom 150 thời điểm trong 30 giây, kiểm tra thiếu
    → chuẩn hóa + hai kênh đánh dấu thiếu
    → TinySequence đã học: chọn A_seq HOẶC C_seq
    → hai điểm thô → softmax → so ngưỡng
    → dự đoán nhóm KSS thấp/cao cho đoạn 30 giây
```

**Riêng lúc học C/C_seq**, nhánh điện não đồ tạo gợi ý để thay đổi mục tiêu học. Nhánh đó không mắc thêm sau đầu ra camera. Xem [sơ đồ tương tác](../outputs/pipeline_explained/pipeline.html). Nội dung sơ đồ bằng tiếng Việt; nút điều khiển và thuộc tính ngôn ngữ HTML của công cụ vẽ dùng tiếng Anh mặc định.

Việc trước mắt: giữ A bản ảnh làm mốc; kiểm chất lượng điểm mắt và khả năng phân loại từ hai tỷ lệ mắt trước khi mở rộng mạng hoặc kết luận EEG có ích. Phần 10 ghi thứ tự và điều kiện đi tiếp.

## 2. Từ gốc: model, mạng, tầng mạng và feature khác nhau thế nào?

**Mô hình (model)** là một quy tắc dự đoán có các tham số được học từ dữ liệu. Ví dụ, đầu vào là số đo của một đoạn video; đầu ra là điểm nghiêng về nhóm buồn ngủ cao.

**Mạng nơ-ron (neural network)** là một loại mô hình, được ghép từ nhiều tầng tính toán có tham số. **Kiến trúc mạng** là cách ghép các tầng; **trọng số** là các con số học được trong những tầng đó. Cùng một kiến trúc có thể học ra nhiều bộ trọng số khác nhau.

`TinyCamera` là tên lớp Python mô tả kiến trúc mạng đọc ảnh. Khởi tạo lớp này tạo một mạng với trọng số ban đầu; huấn luyện điều chỉnh trọng số. A và C dùng cùng kiến trúc TinyCamera nhưng học với mục tiêu khác nhau nên có thể ra trọng số và dự đoán khác nhau. Tương tự, A_seq và C_seq cùng dùng kiến trúc TinySequence. [E03], [E04], [E06]

**Tầng mạng (layer)** là một khối bên trong mạng. `Conv1d`, `Conv2d`, `Linear` là các loại tầng; không phải cứ có ba tầng là hệ thống có ba mô hình độc lập. Các tầng bên trong TinySequence được học cùng nhau để tối ưu dự đoán cuối.

**CNN — Convolutional Neural Network** là mạng nơ-ron tích chập, dùng các bộ lọc được học. **2D** nghĩa là bộ lọc đi theo hai chiều ảnh; **1D** ở nhánh mới nghĩa là bộ lọc đi theo một chiều thời gian. Phần 5 và 6 minh họa từng tầng.

**Đặc trưng (feature)** là con số mô tả dữ liệu. Có hai cách tạo đặc trưng ở đây:

- **Tính bằng công thức cố định:** từ tọa độ mi mắt tính tỷ lệ mở mắt. Code không cần học ra công thức này.
- **Học bằng mạng:** TinyCamera tự học các mẫu trong ảnh; TinySequence tự học các mẫu trong chuỗi tỷ lệ mắt. Chúng tạo ra những số trung gian mà ta không được mặc định gọi là “số lần chớp mắt” hay “mức ngáp”.

**Huấn luyện (train)** là điều chỉnh tham số bằng dữ liệu và nhãn. **Dự đoán (inference)** là dùng tham số đã học để tính đầu ra cho dữ liệu đầu vào. **Mô hình huấn luyện sẵn (pretrained model)** đã có trọng số học từ một bộ dữ liệu trước đó. Hai mạng camera hiện tại khởi tạo ngẫu nhiên rồi học từ đầu trên DROZY; không nạp trọng số PFLD, MobileNet hoặc mạng từ các bài báo để làm bộ phân loại này. [E03], [E04], [E06]

**Hồi quy logistic (logistic regression)** cũng là một mô hình học máy: lấy tổng có trọng số của các đặc trưng rồi biến thành điểm xác suất cho hai nhóm. Tên có “hồi quy”, nhưng trong nhánh này nó làm phân loại thấp/cao. Nó không phải mạng tích chập nhiều tầng; thư viện cung cấp thuật toán, còn các hệ số vẫn phải được học trên dữ liệu thí nghiệm. [E04], [tài liệu chính thức scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)

## 3. Danh mục chính xác các mô hình và khâu xử lý

| Tên | Loại / vai trò | Nhận gì → trả gì? | Đã dùng đến đâu? |
|---|---|---|---|
| Bộ tìm mặt, thường gọi là face detector | Tìm vị trí mặt trong ảnh; có thể được xây bằng mô hình học máy | Ảnh toàn cảnh → hộp chữ nhật chứa mặt | Chưa tích hợp bộ tự tìm mặt thật vào hai thí nghiệm. `crop_face` có chỗ để thay bằng detector, nhưng lần chạy đã lưu dùng điểm DROZY. |
| PFLD — Practical Facial Landmark Detector | Mạng định vị điểm mặt (facial landmarks) | Ảnh mặt → tọa độ các điểm đặc trưng trên mặt | Chỉ được nhắc như phương án cho khâu ảnh; chưa chạy. Nó không mặc định trả xác suất buồn ngủ. |
| A / C | Hai bản học của **TinyCamera**, CNN 2D | 5 ảnh mặt 32×32 → hai điểm thấp/cao | Đã học và đánh giá. A học KSS; C học KSS + gợi ý EEG. |
| A_seq / C_seq | Hai bản học của **TinySequence**, CNN 1D | Hai tỷ lệ mắt + hai dấu thiếu tại 150 thời điểm → hai điểm thấp/cao | Đã học và đánh giá. `_seq` viết tắt của sequence, nghĩa là chuỗi. |
| B / B_seq | Chuẩn hóa bằng `StandardScaler` + hồi quy logistic | 25 đặc trưng EEG → điểm thấp/cao | Đã học, đánh giá EEG riêng và tạo gợi ý cho C/C_seq khi học. B dùng đoạn 5 giây; B_seq gộp sáu đoạn. |
| EAR — Eye Aspect Ratio, tỷ lệ mở mắt; MAR — Mouth Aspect Ratio, tỷ lệ mở miệng | Phép tính hình học, không phải mô hình được huấn luyện | Tọa độ điểm → tỷ lệ mắt/miệng | Đã tính; chỉ EAR đi vào mạng mới. |
| `solvePnP` | Thuật toán khớp hình học với mẫu mặt 3D cố định, không phải mạng học buồn ngủ | Một số điểm 2D + mẫu 3D + thông số camera → góc đầu ước lượng | Chỉ vẽ để xem; chưa xác nhận độ chính xác góc thật. |
| Softmax và so ngưỡng | Phép đổi điểm và quy tắc quyết định, không huấn luyện một mô hình riêng ở bước này | Hai điểm thô → điểm xác suất → thấp/cao | Đã dùng sau mạng camera. |
| Quy tắc phát cảnh báo liên tục | Ghép dự đoán theo thời gian thành hành động như báo còi | Chuỗi dự đoán + tình trạng dữ liệu → cảnh báo | Chưa có đánh giá hệ thống cảnh báo liên tục trong kết quả này. |

“Tìm mặt” trả lời mặt nằm ở đâu trong ảnh. “Nhận diện danh tính” trả lời đó là người nào; bài toán danh tính không nằm trong hai thí nghiệm này.

PFLD là một mạng định vị điểm mặt theo [bài báo gốc](https://arxiv.org/abs/1902.10859). Số lượng/thứ tự điểm của bản PFLD được chọn sau này phải được đối chiếu với công thức EAR hiện dùng; không được coi mọi bản xuất đều khớp bộ 68 điểm của DROZY. Chưa chọn hay kiểm một bản PFLD cụ thể trong lần thử này.

Các tệp như `A_fold0_seed11.pt` là **bản lưu trọng số và thông tin mô hình**; nhiều tệp có thể thuộc cùng một kiến trúc. `fold` là lượt chia người; `seed` là số điều khiển các bước ngẫu nhiên để có thể tái tạo lần học. Chúng là các lần thử/đánh giá, không phải các khối cần nối liên tiếp khi dự đoán. Nhánh EEG lưu mô hình bằng đuôi `.joblib`. [E04], [E06]

## 4. Trước mô hình: dữ liệu và đáp án đang có là gì?

### 4.1. Thực tế đang đọc dữ liệu đã ghi, chưa đọc camera trực tiếp

DROZY cung cấp video hồng ngoại (**IR — infrared**), tín hiệu điện não đồ (**EEG — electroencephalography**), dấu thời gian và các tọa độ mặt tự động. Một bộ điểm có **68 cặp (x,y)** theo từng ảnh. `x,y` tính bằng điểm ảnh, không phải điểm tự tin hay xác suất. README phân biệt `annotations-auto` theo từng ảnh với `annotations-manual` đánh dấu thủ công theo người; lần thử dùng loại tự động. [E01], [E02]

Code kiểm tra số ảnh giải mã, số dòng dấu thời gian và số dòng tọa độ khớp nhau. Kết quả: 36 phiên có dữ liệu, 28 phiên của 14 người được dùng sau lọc. Có sáu vị trí thiếu, bốn phiên đồng bộ không chắc, năm phiên không đạt nhãn hai nhóm; một phiên nằm trong cả hai nhóm loại. [E08]

**Dấu thời gian (timestamp)** cho biết ảnh ứng với lúc nào trong phiên ghi. **Đồng bộ** nghĩa là ghép ảnh và EEG cùng khoảng quan sát. Code đối chiếu dấu thời gian ảnh với kênh Cam-Sync, tín hiệu đổi mức khi ghi ảnh, rồi dịch khoảng EEG theo độ lệch đã tính. Đây là phép tính và kiểm dữ liệu, không phải một mạng nơ-ron. [E02], [E05]

Tệp `audit.log` bạn đang mở là nhật ký kiểm dữ liệu, không phải nhật ký mạng đang học. Ví dụ dòng `4-2 sync_uncertain ... sync_p95_ms 373.85` cho biết phiên 4-2 bị đánh dấu đồng bộ chưa chắc: 95% độ lệch tuyệt đối của các cặp mốc được ghép không vượt khoảng 373,85 mili giây. Con số này đo sự lệch giữa các mốc, không phải độ trễ mạng hay độ chính xác buồn ngủ. Nhất quán theo quy tắc ghép cạnh cũng chưa chứng minh đồng bộ tuyệt đối hoặc loại hết nguy cơ ghép nhầm chu kỳ. [E08]

### 4.2. Nhãn hiện tại chưa trả lời “đang nhắm mắt hay đã ngủ?”

**Nhãn** là đáp án dùng để dạy và chấm mô hình. **KSS — Karolinska Sleepiness Scale** là thang tự đánh giá buồn ngủ từ 1 đến 9. Quy ước trong lần học đang được giải thích: 1–5 → thấp (0); 7–9 → cao (1); 6 không dùng. [E01], [E02]

**Phân biệt với trang xem dữ liệu:** [đồ thị cập nhật ngày 30/10/2026](../outputs/sequence_extension/feature_timeline.html) đã có đủ 36 phiên có dữ liệu, gồm cả 5 phiên KSS = 6. Mức 6 vẫn giữ nguyên để xem, không tự gán thấp/cao và không thay đổi 28 phiên của lần học cũ. Trang hiển thị toàn bộ kênh EEG thực có trong từng tệp, gồm Oz ở hai phiên có ghi; bốn phiên ghép thời gian chưa chắc giữ EEG trên đồng hồ riêng và có chú thích. EAR, MAR, góc đầu và EEG hiện nằm trên một đồ thị chung để đối chiếu; mặc định chọn Fz, có thể chọn thêm kênh. Chế độ sóng lọc 0,5–30 Hz chỉ để xem ngoại tuyến, dùng bộ lọc hai chiều có dữ liệu tương lai; không dùng đồ thị đó làm bằng chứng về thời điểm phát hiện sớm.

KSS được gán cho **cả phiên**, không phải từng lần chớp mắt hoặc từng giây. Ví dụ, mọi đoạn hợp lệ trong một phiên KSS 7 đều mang nhãn cao, kể cả đoạn người đó mở mắt. Vì vậy:

- Học đúng KSS của phiên không chứng minh đã học đúng trạng thái mở/nhắm mắt.
- EAR nhỏ không tự chứng minh buồn ngủ cao; nó có thể là mắt nhắm, hình dáng mắt, góc quay hoặc sai số điểm mặt.
- Không thể dùng kết quả hiện tại để chấm chính xác thời điểm bắt đầu buồn ngủ hay ngủ rất ngắn khi chưa có nhãn sự kiện tương ứng.

Đây là giới hạn chắc chắn của loại nhãn đang dùng, chưa phải bằng chứng rằng mọi nhãn KSS đều sai.

## 5. Bản ảnh ban đầu: TinyCamera nằm ở đâu?

### 5.1. Đọc ảnh và cắt mặt trước khi vào mạng

`cv2.VideoCapture` của OpenCV đọc khung hình. Hàm `crop_face` lấy vùng bao quanh 68 điểm có sẵn, tạo hộp vuông rộng hơn 25%, cắt vùng mặt, đổi sang mức xám và thu về **32×32 điểm ảnh**. Đây là xử lý ảnh theo quy tắc; TinyCamera chưa tham gia bước này. [E03]

Trong đoạn 10–15 giây, code yêu cầu ảnh gần các mốc 10,5; 11,5; 12,5; 13,5; 14,5 giây. Ảnh gần nhất phải lệch không quá 0,10 giây; các ảnh phải khác nhau và EEG cùng đoạn phải hợp lệ. Sau khi gom, đầu vào mỗi mẫu có dạng **[5,32,32]**. Giá trị ảnh được chia 255 rồi chuẩn hóa bằng số thống kê của nhóm học. [E03], [E04]

Điểm mặt ở đây giúp **cắt mặt**. Code không tính EAR rồi đưa EAR vào TinyCamera; nó đưa giá trị các điểm ảnh của vùng mặt vào mạng.

### 5.2. TinyCamera tự học mẫu từ ảnh

**CNN — Convolutional Neural Network, mạng nơ-ron tích chập** dùng các bộ lọc có trọng số học được. Với **2D**, bộ lọc trượt theo hai chiều ngang/dọc của ảnh. Năm ảnh được ghép thành năm kênh đầu vào, giữ thứ tự ảnh ở mức kênh. Đây không phải năm mạng độc lập. [E03]

```text
5 kênh ảnh 32×32
    → Conv2D: 5 → 8 kênh, ảnh 16×16 → ReLU
    → Conv2D: 8 → 16 kênh, ảnh 8×8 → ReLU
    → Conv2D: 16 → 16 kênh, ảnh 4×4 → ReLU
    → trung bình mỗi bản đồ đặc trưng còn 16 số
    → tầng Linear: 16 số → 2 điểm thô thấp/cao
```

`ReLU` là phép giữ giá trị dương và đổi giá trị âm thành 0, giúp mạng biểu diễn quan hệ không tuyến tính. `Linear` là tầng lấy tổng có trọng số cộng độ lệch. Toàn mạng có **3.890 tham số học được**. Không có tầng nào được gán sẵn nhiệm vụ “đếm chớp mắt”; ta chưa biết chắc mạng đang dựa vào dấu hiệu sinh lý nào thay vì khác biệt người hoặc điều kiện ghi. [E03]

Mạng có thể phối hợp năm ảnh theo thứ tự kênh, nhưng không có tầng tích chập riêng theo trục thời gian như TinySequence. Gọi đây là bản đọc ảnh có thông tin thời gian thưa phù hợp hơn gọi nó là mạng hiểu đầy đủ chuyển động video.

### 5.3. A và C khác ở cách học, cùng cách chạy dự đoán

A học từ nhãn KSS. C dùng cùng TinyCamera nhưng mục tiêu học trộn nhãn KSS và điểm EEG. Khi chạy cả A lẫn C, ảnh đi thẳng qua mạng → softmax → ngưỡng. Không chạy PFLD hay B sau TinyCamera để hoàn tất dự đoán. [E04]

## 6. Bản chuỗi mới: từ tọa độ mắt đến TinySequence

### 6.1. Lấy điểm theo đúng thời gian

Nhịp yêu cầu là **5 Hz**, nghĩa là năm mẫu mỗi giây, cách nhau 0,2 giây. Code đọc tệp tọa độ và dấu thời gian, chọn ảnh cuối cùng không nằm sau mốc yêu cầu. Ảnh cũ quá 0,10 giây được coi là thiếu. Không có bước chạy PFLD để tìm lại các điểm này. Đọc video trong nhánh kiểm tra ảnh dùng để vẽ điểm lên ảnh và xem lại; đầu vào hình học để học được tính từ tọa độ có sẵn. [E05]

Ví dụ thật ở phiên 1-1: yêu cầu 72,8 giây, ảnh trước nằm ở 72,557 giây, cũ 0,243 giây nên đánh dấu thiếu; không coi đó là mắt nhắm. Tần suất 5 Hz có thể bỏ qua một sự kiện ngắn nằm trọn giữa hai mốc lấy mẫu; chưa đo tỷ lệ bỏ sót chớp mắt. [E16]

### 6.2. Tính đặc trưng bằng công thức, không huấn luyện một mạng mới

**EAR — Eye Aspect Ratio, tỷ lệ mở mắt** lấy độ mở dọc chia cho bề ngang mắt. Với ba cặp điểm dọc/dọc/ngang đang dùng:

```text
EAR = (khoảng cách dọc thứ nhất + khoảng cách dọc thứ hai)
      / (2 × khoảng cách ngang)
```

Ví dụ minh họa, không phải số đo mới: hai khoảng dọc đều 6 điểm ảnh, ngang 30 điểm ảnh thì EAR = 12/60 = 0,20. Nếu hai khoảng dọc còn 3 thì EAR = 0,10. Giá trị giảm cho biết tỷ lệ hình học giảm; chưa tự xác nhận người đó ngủ.

Code tính riêng mắt trái và phải. **MAR — Mouth Aspect Ratio, tỷ lệ mở miệng** cũng được tính bằng công thức; góc cúi/ngửa, quay, nghiêng dùng khớp hình học `solvePnP`. Nhưng **MAR và góc đầu chỉ có trên đồ thị, không nằm trong đầu vào học**. Kiểm tra ảnh đã thấy tay che miệng mà thuật toán của bộ dữ liệu vẫn trả tọa độ; góc đầu chưa xác minh được độ đúng. Đây là lý do thu hẹp phạm vi trước khi học. [E05], [E07]

Điều kiện có số hợp lệ như tọa độ trong ảnh, tỷ lệ trong khoảng rộng [0;1,5] chỉ chặn một số lỗi rõ ràng; không phải điểm tin cậy đã kiểm chứng. Một bộ điểm sai vẫn có thể tạo ra con số nhìn hợp lý.

### 6.3. Gom lịch sử 30 giây là lưu dữ liệu, chưa phải mô hình

Mỗi đoạn có **30 × 5 = 150 thời điểm**, lưu hai EAR và tình trạng thiếu. Các đoạn không chồng nhau, bước 30 giây. Ví dụ đoạn (30,60] lấy các mốc 30,2; 30,4; …; 60,0 giây; đoạn tiếp theo là (60,90]. Chưa chạy đánh giá kiểu cứ một giây lại cập nhật một cửa sổ 30 giây trượt. [E05], [E07]

Chỉ giữ đoạn khi mỗi EAR có ít nhất 90% mẫu hợp lệ, không thiếu liên tục quá một giây, đồng thời có đủ sáu đoạn EEG 5 giây để so A_seq, B_seq, C_seq trên cùng dữ liệu. Điều kiện EEG là phục vụ thí nghiệm so sánh; camera khi triển khai không phải đợi điện não đồ. Kết quả giữ **486 đoạn: 279 thấp, 207 cao**. Đây là tổng của cả bộ, không phải 486 đoạn đều dùng để học trong một lượt. [E09]

Chưa có đủ 30 giây lịch sử thì chưa tạo được đầu vào đầy đủ theo quy tắc hiện tại. Điều này là thời gian tích lũy dữ liệu, khác thời gian mạng tính toán sau khi đã nhận đủ đầu vào.

**Trong code hiện tại, các đoạn được dựng sẵn từ tệp để học và chấm**, chưa phải bộ đệm nhận camera trực tiếp. TinySequence tính lại từ đầu cho mỗi đoạn; không mang một trạng thái nhớ từ đoạn trước sang đoạn sau. Muốn chạy liên tục phải triển khai riêng bộ đệm lịch sử, nhịp cập nhật, xử lý thiếu dữ liệu và quy tắc cảnh báo. [E05], [E06]

### 6.4. Chuẩn hóa và giữ dấu thiếu

**Chuẩn hóa** đưa EAR về thang phù hợp bằng `z = (EAR − trung bình) / độ lệch chuẩn`, với số thống kê chỉ tính từ nhóm học. Thiếu số đo thì điền bằng trung bình nhóm học để z = 0, đồng thời bật dấu thiếu = 1. Đo thật đúng bằng trung bình cũng cho z = 0 nhưng dấu thiếu = 0; hai trường hợp vẫn phân biệt được. [E06]

Đầu vào là **tensor — khối số có nhiều chiều**, dạng **[1,4,150]** cho một đoạn: một đoạn, bốn kênh, 150 mốc. Bốn kênh là EAR trái đã chuẩn hóa, EAR phải đã chuẩn hóa, dấu thiếu trái, dấu thiếu phải. Hai kênh thiếu là thông tin có/không, không phải thêm hai đặc trưng sinh lý.

### 6.5. Chính TinySequence đọc mẫu thay đổi theo thời gian

Với **CNN 1D**, bộ lọc trượt dọc theo trục thời gian, phối hợp bốn kênh tại các mốc gần nhau. Nó có thể học một số mẫu như tỷ lệ mắt giảm rồi tăng trong đoạn ngắn, nếu dữ liệu và mục tiêu học thực sự giúp ích. Đó là khả năng của cấu trúc, chưa phải kết quả đã xác minh về nhận diện chớp mắt. [E06], [tài liệu Conv1d của PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv1d.html)

```text
4 kênh × 150 mốc
    → Conv1D: 4 → 8 kênh, bộ lọc dài 5, bước 2 → 8 × 75 → ReLU
    → Conv1D: 8 → 16 kênh, bộ lọc dài 5, bước 2 → 16 × 38 → ReLU
    → trung bình 38 vị trí thời gian → 16 số
    → Linear: 16 → 2 điểm thô thấp/cao
```

Mạng có **858 tham số**. Hai tầng tích chập và tầng cuối cùng học cùng nhau; không có thêm một mạng “đo sự thay đổi” đứng ngoài TinySequence.

**Giới hạn cấu trúc suy ra trực tiếp từ code:** mỗi vị trí sau tầng tích chập thứ hai phụ thuộc tối đa 13 mốc đầu vào, ngoài các vị trí biên được đệm. Khoảng từ mốc đầu đến mốc cuối là `(13−1) × 0,2 = 2,4 giây`. Công thức tính số mốc là `5 + (5−1) × 2 = 13`; bước 2 của tầng đầu làm giãn vùng bao phủ của tầng sau. [E06], [E15]

Sau đó mạng lấy trung bình các vị trí trên cả 30 giây. Vì vậy đầu ra có dùng thông tin toàn đoạn, nhưng chủ yếu tổng hợp các mẫu cục bộ. Nó không có cơ chế chuyên biệt lưu và so sánh thứ tự dài, chẳng hạn “mười giây đầu mở mắt bình thường rồi mười giây cuối nhắm kéo dài”. Không thể nói nó hoàn toàn không thấy thời gian, cũng không thể nói cứ đưa 30 giây vào là nó nhớ được toàn bộ thứ tự dài. Đây là giới hạn chắc chắn của cấu trúc; **chưa chứng minh giới hạn này là nguyên nhân chính gây điểm thấp**.

### 6.6. Từ hai điểm thô đến quyết định: softmax, không phải B logistic

**Logit** là điểm thô trước khi đổi thành xác suất. Ví dụ minh họa hai logit thấp/cao là `[0,0; 1,0]`; **softmax** biến chúng thành xấp xỉ `[0,269; 0,731]`, tổng bằng 1. Nếu ngưỡng là 0,6 thì code gọi cao; nếu điểm cao chỉ 0,58 thì gọi thấp. Đây là cách đổi điểm, chưa xác nhận 0,731 có nghĩa là rủi ro thật 73,1%. [E06], [tài liệu Softmax của PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.Softmax.html)

Ngưỡng được chọn trong 0,3; 0,4; 0,5; 0,6; 0,7 bằng nhóm chọn cấu hình. Không mặc định luôn dùng 0,5. Tầng `Linear` là phần đầu phân loại bên trong mạng; không gọi tiếp bộ `LogisticRegression` của B. Về toán học, hai logit tuyến tính cộng softmax có liên hệ với phân loại logistic trên biểu diễn mạng; về chương trình, chúng vẫn là phần đầu ra của cùng TinySequence, không phải ghép thêm mô hình EEG. [E04], [E06], [E07]

Đầu ra hiện tại là **điểm khớp nhãn KSS của phiên cho một đoạn**, chưa phải hệ thống phát còi, đo số cảnh báo sai mỗi giờ hoặc phát hiện thời điểm bắt đầu ngủ.

## 7. Nhánh EEG: logistic làm gì và hướng dẫn camera thế nào?

### 7.1. Biến tín hiệu điện thành 25 đặc trưng

EEG là tín hiệu điện đo ở da đầu; năm kênh dùng là Fz, Cz, C3, C4, Pz. Mỗi đoạn 5 giây được xử lý bằng **Welch**, phương pháp ước lượng phân bố năng lượng theo tần số. Code tính bốn dải delta, theta, alpha, beta và năng lượng tổng. **Hz** ở đây đo số dao động trong một giây, khác việc camera được lấy năm mẫu mỗi giây. [E03], [E07]

Mỗi kênh tạo bốn số logarit năng lượng tương đối và một số logarit năng lượng tổng: **5 kênh × 5 số = 25 đặc trưng**. Logarit là phép đổi thang số; tính phổ và các tỷ lệ này là phép toán cố định, không phải học một mạng EEG. B bản cũ dùng 25 số của một đoạn 5 giây. B_seq dùng trung bình của sáu bộ 25 số đã lấy log trong 30 giây; cách này không tương đương giữ chuỗi EEG 150 mốc hay tính lại phổ trên toàn đoạn 30 giây. [E03], [E05]

### 7.2. B là mô hình dự đoán từ EEG riêng

`StandardScaler` học trung bình/độ lệch chuẩn trên nhóm học để chuẩn hóa 25 đặc trưng. Hồi quy logistic học các hệ số để dự đoán KSS thấp/cao. Ví dụ minh họa: nó có thể cho một đoạn điểm cao 0,6. Đó là đầu ra của B, không phải một đáp án sinh lý độc lập đã được xác minh. B cũng được dạy bằng chính nhãn KSS của phiên. [E04], [E06]

Không có việc TinySequence đưa kết quả mắt sang B; đầu vào B là EEG, còn đầu vào TinySequence là chuỗi mắt.

### 7.3. C học thêm gợi ý, không cộng hai điểm vào lúc sử dụng

Với A/A_seq, mục tiêu học là nhãn `y`, bằng 0 hoặc 1. Với C/C_seq, mục tiêu được trộn:

```text
mục tiêu C = 0,7 × y + 0,3 × điểm B tạo cho đoạn học
```

Ví dụ y = 1 và B cho 0,6 thì mục tiêu là 0,88. Trong quá trình huấn luyện, mạng camera điều chỉnh trọng số để đầu ra phù hợp với mục tiêu mềm đó. Cách một mô hình hướng dẫn mô hình khác gọi là **truyền kiến thức (knowledge distillation)**. Trọng số 0,3 là lựa chọn thí nghiệm, chưa được chứng minh tối ưu. [E04], [E06], [E07]

Điểm hướng dẫn được tạo theo **OOF — out-of-fold**, ở đây nghĩa là thầy dự đoán cho người được giữ ngoài phần học của thầy. Ví dụ để hướng dẫn các đoạn của người 2 trong nhóm học, bản B tương ứng chỉ học những người khác trong nhóm học. Cách này giảm nguy cơ B trả lại đáp án của chính mẫu/người nó vừa học. Người thuộc nhóm chọn cấu hình và nhóm kiểm tra cuối không được dùng để học thầy OOF. Code có kiểm tra và lưu danh sách người; nếu nhóm học thầy chỉ có một lớp thì dùng dự đoán hằng số và ghi lại. [E04], [E06], [E14]

```text
KHI HUẤN LUYỆN C_seq:
EEG → công thức phổ → B OOF → điểm hướng dẫn ─┐
Nhãn KSS ───────────────────────────────────┼→ mục tiêu mềm
Chuỗi mắt → TinySequence → điểm dự đoán ────┘
                       so với mục tiêu, điều chỉnh trọng số mạng camera

KHI DỰ ĐOÁN BẰNG C_seq ĐÃ HỌC:
Chuỗi mắt → TinySequence với trọng số đã lưu → softmax → ngưỡng
```

Không cần EEG khi sử dụng C_seq. Việc chấm B_seq bằng EEG kiểm tra là một phép đánh giá riêng; điểm B_seq trên EEG kiểm tra không được đưa vào C_seq để tạo dự đoán camera. [E06], [E14]

## 8. Đã học và chấm thế nào? Vì sao chưa so hai phiên bản như một thay đổi duy nhất?

### 8.1. Người học, người chọn cấu hình, người kiểm tra được tách ra

**Train — nhóm học** điều chỉnh trọng số. **Validation — nhóm chọn cấu hình** chọn bản trọng số lưu và ngưỡng. **Test — nhóm kiểm tra cuối** dùng chấm sau lựa chọn. Trong mỗi lượt, mọi đoạn của một người chỉ ở một nhóm, để mô hình không được học trước người mà nó sắp bị chấm. Có ba lượt chia người; mỗi lượt mạng camera học với hai seed 11 và 29. [E04], [E06], [E14]

Mỗi lần học có **12 epoch — 12 vòng đi qua toàn bộ đoạn thuộc nhóm học**. Mỗi lần cập nhật trọng số xử lý tối đa **64 đoạn**, gọi là kích thước lô (batch size). **Loss — hàm phạt sai số** đo độ lệch giữa đầu ra và mục tiêu; thuật toán Adam điều chỉnh trọng số để giảm hàm phạt. Code dùng trọng số lớp tính từ nhóm học để cân bằng đóng góp hai nhóm. Không thể chỉ vì loss giảm mà khẳng định dự đoán tốt trên người mới. [E04], [E06]

Cả hai thí nghiệm đã chạy trên **CPU — bộ xử lý trung tâm**, không dùng **GPU — bộ xử lý thường giúp tăng tốc học mạng**. Chúng học từ đầu, không nạp trọng số huấn luyện sẵn. Chạy CPU không tự giải thích chất lượng yếu; chuyển sang GPU chủ yếu thay tốc độ tính, không tự bổ sung dữ liệu, nhãn hay khả năng biểu diễn. [E04], [E06], [E13]

### 8.2. Cùng 12 vòng nhưng số lần cập nhật khác nhau

Bảng dưới tính trực tiếp từ các tệp chia dữ liệu và vòng lặp học, không phải chạy lại mô hình. Mỗi lần học một A hoặc một C có số cập nhật như bảng. [E15]

| Lượt chia | Đoạn học bản ảnh | Cập nhật sau 12 vòng | Đoạn học bản chuỗi | Cập nhật sau 12 vòng |
|---:|---:|---:|---:|---:|
| 0 | 1.373 | 264 | 207 | 48 |
| 1 | 1.371 | 264 | 209 | 48 |
| 2 | 1.400 | 264 | 215 | 48 |

Ví dụ lượt 0, bản chuỗi có `ceil(207/64) = 4` lần cập nhật/vòng, tổng `4 × 12 = 48`. `ceil` nghĩa là làm tròn lên vì lô cuối ít hơn 64 đoạn vẫn được xử lý. Bản ảnh có 22 lần/vòng, tổng 264. Cùng 12 vòng không có nghĩa hai kiến trúc được điều chỉnh số lần bằng nhau. Tuy nhiên, không được suy ra cứ tăng vòng học là sẽ tốt hơn; cần lựa chọn bằng validation và kiểm quá học, tức học tốt dữ liệu cũ nhưng kém trên người khác.

### 8.3. Phạm vi kết luận của phép so hiện tại

Hai bản cùng dùng 14 người và danh sách chia người, nhưng khác thời lượng mỗi đoạn, lượng thông tin đầu vào, số đoạn, quy tắc hợp lệ và kiến trúc. Tổng 3.211 đoạn ảnh 5 giây so với 486 đoạn chuỗi 30 giây không có nghĩa thời lượng mất đi theo tỷ lệ đó; nhiều đoạn ngắn được gộp thành đoạn dài. Cũng không được coi các đoạn cùng phiên là những người độc lập. [E09], [E15], [E16]

Do đó kết luận đúng là **“cấu hình chuỗi hiện thử yếu hơn cấu hình ảnh đã lưu”**. Chưa tách được ảnh hưởng riêng của EAR, kiến trúc, thời lượng hoặc số lần cập nhật. So A_seq với C_seq kiểm lợi ích cách hướng dẫn EEG trong cấu hình mới; không chứng minh mọi cách dùng EEG đều thất bại.

Các nhóm người đã được xem trong nghiên cứu trước và bước kiểm ảnh. Đây là lần thử thăm dò lại trên bộ cũ, không phải một bộ kiểm tra độc lập hoàn toàn mới. Không được thay ngưỡng theo test rồi báo lại như kết quả chưa từng đụng tới; nếu dùng test để tìm lỗi/định hướng lần sau, phải ghi rõ và có phương án đánh giá độc lập phù hợp. [E16]

## 9. Kết quả: hệ thống yếu ở hành vi cụ thể nào?

**Macro-F1** là trung bình điểm F1 của hai nhóm; F1 kết hợp khả năng tìm đúng mẫu của một nhóm và mức đúng của các dự đoán thuộc nhóm đó. Thang 0–1, cao hơn tốt hơn; 0,361 không có nghĩa đúng 36,1% mọi đoạn. **Độ đúng cân bằng** là trung bình tỷ lệ nhận đúng nhóm thấp và nhóm cao; luôn đoán một nhóm cho 50% khi tập chấm có đủ hai nhóm.

**Nhận ra cao** đo tỷ lệ các đoạn mang nhãn cao được dự đoán cao. **Nhầm thấp → cao** đo tỷ lệ các đoạn nhãn thấp bị gọi cao; không phải số lần phát còi mỗi giờ.

| Mô hình | Macro-F1 | Độ đúng cân bằng | Nhận ra cao | Nhầm thấp → cao |
|---|---:|---:|---:|---:|
| A, ảnh ban đầu | 0,527 | 56,4% | 39,8% | 27,0% |
| C, ảnh học thêm EEG | 0,513 | 56,1% | 30,9% | 18,7% |
| B, chỉ EEG 5 giây | 0,571 | 57,8% | 42,1% | 26,5% |
| A_seq, chuỗi mắt | 0,361 | 45,1% | 12,4% | 22,2% |
| C_seq, chuỗi mắt học thêm EEG | 0,366 | 45,7% | 12,9% | 21,5% |
| B_seq, EEG gộp 30 giây | 0,601 | 60,3% | 54,3% | 33,6% |

Đây là trung bình chỉ số từng lần chạy: A/C có sáu kết quả, B có ba. Chúng dùng lại cùng người nên không phải sáu hoặc ba thí nghiệm dân số độc lập. Số lượng và cách gộp EEG khác nhau cũng ngăn kết luận đơn giản rằng lấy 30 giây luôn tốt hơn. Nguồn [E10], [E11]; đã đối chiếu lại với bảng dự đoán trong [E15].

**Dấu hiệu rõ nhất:** mỗi A_seq và C_seq có 4/6 lần chạy đoán toàn bộ đoạn test là thấp. Ví dụ lượt 0, seed 11: 106 đoạn nhãn thấp đều gọi thấp; 72 đoạn nhãn cao cũng đều gọi thấp. Tỷ lệ nhận ra cao là **0/72 = 0%**, nhầm thấp thành cao là **0/106 = 0%**, độ đúng cân bằng là **(100% + 0%)/2 = 50%**. Không báo nhầm ở lượt này không phải thành tích cảnh báo tốt: mô hình không nhận ra đoạn cao nào. [E11], [E15]

Lượt còn lại có dự đoán cao nhưng sai nhiều, kéo trung bình cân bằng dưới 50%. Theo trung bình các lượt, cứ 100 đoạn mang nhãn cao, bản chuỗi chỉ nhận ra khoảng 12–13 đoạn. Gợi ý EEG làm Macro-F1 tăng trung bình khoảng 0,0055, tốt hơn ở hai cặp, bốn cặp còn lại không đổi quyết định. Chưa có bằng chứng lợi ích ổn định đủ dùng. [E11]

**Chưa xác định được nguyên nhân bằng kết quả này:** dự đoán toàn thấp ở ngưỡng đã chọn không chứng minh mạng trả cùng một xác suất cho mọi đoạn, không tự phân biệt thiếu học với quá học, và không chứng minh chỉ cần hạ ngưỡng là giải quyết được. Cần xem phân bố điểm, dữ liệu và hành vi ở nhóm học/validation; thay ngưỡng có thể đồng thời làm tăng báo nhầm.

## 10. Những nút thắt nào đã chắc, những nguyên nhân nào mới là nghi vấn?

### 10.1. Phân loại theo bằng chứng

**Một giới hạn có thể chắc chắn tồn tại nhưng chưa chắc là nguyên nhân gây giảm điểm.** Bảng này tách hai ý đó để tránh chọn cách sửa theo phỏng đoán.

**RAM** là bộ nhớ làm việc khi chương trình chạy, khác dung lượng tệp mô hình lưu trên đĩa.

| Khâu | Điều biết chắc, có bằng chứng | Điều chưa thể kết luận | Cần làm để phân biệt nguyên nhân |
|---|---|---|---|
| Ảnh camera → mặt → điểm | Hai thí nghiệm dùng tọa độ tự động có sẵn. Chưa tự chạy bộ tìm mặt/PFLD trên camera thật. [E02], [E03], [E05] | Chưa biết khâu tìm mặt hoặc điểm mặt trên P4 sẽ đủ chính xác/nhanh hay không. Đây là phần thiếu khi triển khai, không phải bộ tìm mặt trên P4 đã làm giảm điểm offline. | Chạy một khâu tìm mặt/điểm được chọn trên ảnh IR thật; đối chiếu với điểm đánh dấu đúng và đo tài nguyên. |
| Nhãn đích | KSS theo phiên, không có đáp án mở–đóng mắt/ngáp/ngủ từng mốc trong các tệp học đang dùng. [E01], [E02] | Không thể chấm chất lượng phát hiện sự kiện ngủ chỉ bằng KSS. Chưa chứng minh nhãn phiên là nguyên nhân duy nhất khiến EAR phân loại kém. | Tách bài toán đo mắt với bài toán dự đoán KSS. Muốn chấm sự kiện phải có nhãn sự kiện đúng loại. |
| Đo mắt/miệng/đầu | Chưa đo độ chính xác mắt trên toàn bộ video; có ảnh tay che miệng mà vẫn có tọa độ; miệng/đầu đã bị loại khỏi đầu vào. [E07], [E16] | Chưa biết bao nhiêu mẫu mắt sai; tỷ lệ có số 98,87% cho cả ba tỷ lệ hình học không phải tỷ lệ đo đúng 98,87%. | Kiểm ảnh/đoạn có nhãn mắt riêng, gồm mặt nghiêng, kính, nhòe, che khuất; kiểm riêng mỗi mắt và khi thiếu. |
| Lấy mẫu thời gian | 5 Hz, mỗi 0,2 giây; dùng ảnh quá khứ, chặn ảnh quá cũ. [E05], [E07] | Có thể bỏ qua biến đổi nhanh, nhưng chưa có số đo tỷ lệ bỏ sót. Không biết tăng Hz có đủ sửa điểm KSS hay không. | So với chuỗi gốc có nhãn sự kiện; đo sự kiện bỏ sót ở từng nhịp lấy mẫu. |
| Thông tin đưa vào mạng | Mới chỉ hai EAR và dấu thiếu; bỏ thông tin ảnh ngoài hai tỷ lệ đó. [E06], [E07] | Chưa biết EAR sạch có đủ phân biệt KSS giữa người khác nhau. Không được nói “có mắt/mũi/miệng trên đồ thị” là đã học tất cả chúng. | Thử đối chứng đơn giản từ thống kê EAR trên cùng đoạn/người; so với ảnh bằng cách kiểm soát thời lượng và tập chấm. |
| Mạng đọc thời gian | Hai tích chập bao phủ cục bộ tối đa 13 mốc rồi lấy trung bình toàn đoạn. [E06], [E15] | Đây là giới hạn khả năng biểu diễn thứ tự dài; chưa chứng minh thay mạng sẽ tăng điểm. | Chỉ thử mạng xử lý quan hệ dài hơn sau khi kiểm đầu vào; chọn bằng validation và so cùng dữ liệu/ngân sách rõ ràng. |
| Mức học và ngưỡng | Bản chuỗi có 48 cập nhật so với 264 ở bản ảnh; ngưỡng chọn ở validation. [E04], [E06], [E15] | Chưa xác định thiếu học, quá học hay ngưỡng không chuyển được sang người mới. | Ghi chỉ số trên nhóm học và validation theo vòng, xem phân bố điểm/ngưỡng và độ dao động theo người. Không sửa bằng test. |
| Đầu ra camera hiện tại | Nhận ra cao chỉ 12–13% trung bình; 4/6 lần chạy mỗi mạng đoán toàn thấp. [E11], [E15] | Chắc chắn cấu hình này chưa chứng minh cảnh báo hữu ích; chưa tách được nguyên nhân ở các khâu trước. | Xử lý và kiểm từng khâu trước khi chọn làm phương án cảnh báo. |
| EEG hướng dẫn | B_seq phân loại riêng tốt hơn hai mạng camera trong bảng này, nhưng C_seq chỉ tăng rất ít so với A_seq; B cũng học KSS. [E06], [E11] | Không được kết luận EEG không có thông tin; cũng không được coi điểm B là nhãn sinh lý đúng hoặc hứa camera sẽ hấp thụ được thông tin EEG. | Kiểm chất lượng EEG/đồng bộ, độ ổn định thầy OOF và cách hướng dẫn trên validation. Chỉ nghiên cứu sau khi có mốc camera đáng tin hơn. |
| Triển khai và cảnh báo | Xuất tệp và mô phỏng đã làm; chưa đo toàn hệ thống trên P4, chưa chấm cảnh báo liên tục. [E12] | Chưa có số RAM/tốc độ thật toàn luồng hoặc cảnh báo sai/giờ. Tệp mạng nhỏ không chứng minh cả hệ thống nhẹ. | Đo riêng camera, tìm mặt, điểm mặt, đặc trưng, mạng, bộ đệm và chương trình cảnh báo trên bo xác định. |

**Chỗ tắc về chất lượng đã quan sát** nằm ở đầu ra camera hiện tại: bỏ sót quá nhiều nhãn cao. **Chỗ thiếu chắc chắn để chạy camera thật** là khâu ảnh → mặt/điểm và việc đo trên bo. **Chỗ giới hạn chắc chắn về kết luận** là nhãn theo phiên và dữ liệu chỉ có 14 người. Còn nguyên nhân chính làm bản chuỗi kém hơn bản ảnh vẫn chưa được tách bằng thí nghiệm đối chứng.

### 10.2. Thứ tự xử lý được đề xuất, chưa thực hiện trong tài liệu này

Nếu triển khai **nhánh chuỗi trên camera thật**, luồng dự kiến là:

```text
Camera → đọc ảnh → bộ tìm mặt → cắt vùng mặt
       → mô hình tìm điểm mặt, có thể là một bản PFLD được chọn và kiểm
       → đổi tọa độ/thứ tự điểm đúng quy ước → tính EAR và kiểm chất lượng
       → bộ đệm đủ 30 giây → chuẩn hóa và dấu thiếu
       → A_seq hoặc C_seq đã học → softmax và ngưỡng
       → quy tắc cảnh báo theo thời gian hoặc báo không đủ dữ liệu
```

Đây là **đề xuất triển khai**, không phải chuỗi đã chạy trọn trên P4. Nếu chọn nhánh ảnh TinyCamera thì sau khi cắt mặt sẽ gom ảnh theo đầu vào của bản ảnh; không bắt buộc đi qua EAR và TinySequence.

| Thứ tự | Làm gì và vì sao? | Khi nào đi tiếp? | Nếu chưa đạt thì làm gì? |
|---:|---|---|---|
| 1 | Chốt đầu ra trước mắt là dự đoán KSS thấp/cao hay phát hiện mắt đóng/ngủ ngắn. Hai mục tiêu cần nhãn và cách chấm khác nhau. | Có định nghĩa đầu ra, đơn vị chấm và nguồn nhãn phù hợp. | Giới hạn tuyên bố ở KSS; chưa gọi kết quả là nhận diện sự kiện ngủ. |
| 2 | Kiểm khâu đo mắt trên ảnh/đoạn có nhãn đúng riêng, gồm tình huống khó; kiểm cả mẫu có số và thiếu. Vì đầu vào sai thì sửa mạng sau đó khó diễn giải. | Đã đo sai số/khả năng nhận đúng mở–đóng và tỷ lệ không đo được theo tình huống, đạt tiêu chí chốt trước. | Sửa/thay khâu điểm mặt, điều kiện chất lượng hoặc nhịp lấy mẫu, rồi kiểm lại phần đo. Chưa thêm MAR/góc đầu chưa xác minh. |
| 3 | Tạo đối chứng đặc trưng đơn giản trên cùng các đoạn 30 giây và cùng nhóm người. Ví dụ trung bình, độ biến thiên EAR; chỉ thêm thời lượng nhắm mắt khi đã có ngưỡng/nhãn kiểm chứng. | Có mốc camera dễ giải thích, được chọn bằng validation và chấm theo thiết kế đã định. | Nếu đo mắt tốt mà mốc vẫn yếu, xem lại tính phù hợp của đặc trưng với KSS trước khi tăng mạng. |
| 4 | So ảnh với chuỗi trên cùng khoảng thời gian hợp lệ; quy định rõ cách gom dự đoán ảnh và mức học của từng mạng. Kiểm số cập nhật, phân bố điểm và ngưỡng. | So sánh tách được các yếu tố muốn kiểm; kết quả ổn định theo người/lượt và qua đánh giá độc lập phù hợp. | Chưa quy toàn bộ giảm điểm cho CNN 1D hoặc 30 giây; sửa một yếu tố có căn cứ mỗi lần. |
| 5 | Chỉ sau đó kiểm lại EEG hướng dẫn có giúp camera hơn mốc hay không. | Lợi ích không chỉ do đổi ngưỡng/đánh đổi báo nhầm, xuất hiện ổn định trong thiết kế đánh giá. | Giữ A làm mốc; không chọn C chỉ vì tên có EEG. |
| 6 | Triển khai luồng ảnh trên bo xác định, đối chiếu đầu ra máy tính/bo và đo thời gian, RAM. Có thể làm thử kỹ thuật song song, nhưng kết luận chất lượng và tài nguyên cần bằng chứng riêng. | Toàn luồng chạy, đủ dữ liệu, đầu ra đúng, tài nguyên đáp ứng yêu cầu được chốt. | Tìm khâu tốn tài nguyên/sai số thật để sửa; không suy số RAM từ dung lượng tệp. |
| 7 | Chấm quy tắc cảnh báo trên video liên tục, có tình huống mất mặt và không đủ lịch sử. | Có số cảnh báo sai theo giờ và mức bỏ sót theo nhãn phù hợp; chỉ đo trễ sự kiện khi có mốc sự kiện đúng. | Sửa chính sách cảnh báo/đầu vào rồi đánh giá lại; điểm phân loại từng đoạn không thay thế bước này. |

Các tiêu chí chấp nhận cần được xác định theo mục đích sử dụng **trước khi xem kết quả của lượt kiểm dùng để quyết định**. Tài liệu này không tự đặt một ngưỡng phần trăm rồi coi đó là chuẩn đã được công nhận. Mốc 50% độ đúng cân bằng chỉ là đối chứng toán học, vượt mốc này chưa có nghĩa đủ tốt để cảnh báo.

## 11. Phần nào đã kiểm, phần nào vẫn chưa biết?

Đã đọc lại mã chuẩn bị ảnh, mã trích chuỗi, hai mã huấn luyện, cấu hình và kết quả. Script [kiểm bằng chứng](../outputs/pipeline_explained/check_evidence.py) chỉ đọc các tệp đã lưu, đối chiếu từng quyết định với xác suất/ngưỡng, dựng lại ma trận đúng/sai, kiểm trung bình chỉ số và sự tách người, tính số lần cập nhật và vùng thời gian của các tầng. Kết quả nằm ở [evidence_checked.json](../outputs/pipeline_explained/evidence_checked.json), có mã SHA-256 nhận diện các tệp đã đọc. **Không chạy lại huấn luyện hoặc tạo một kết quả chất lượng mới.**

Bộ kiểm của lần thử chuỗi đã lưu mười kiểm tra thành công, gồm công thức, thứ tự/thời gian, chuẩn hóa, người không giao nhau, gợi ý OOF và tính lại chỉ số. Các kiểm tra mã xác nhận một số hành vi chương trình; không thay thế nhãn mắt thật hay kiểm trên người/camera mới. [E14]

Hai lưu ý khi đọc bằng chứng cũ:

- `pilot_review.json` là ghi chú kiểm thử ban đầu, còn câu nhắc EAR và MAR. Quyết định phạm vi **sau đó nhưng trước huấn luyện** trong `scope_review_before_training.json`, cấu hình cuối và mã đầu vào thống nhất chỉ dùng hai EAR. Không dùng câu ghi chú ban đầu làm bằng chứng rằng mô hình cuối có học MAR. [E07], [E17]
- `legacy_audit.json` ghi 76/3.000 mẫu chọn ảnh tương lai trong **bản đồ thị cũ của phiên 1-1**, không phải kết luận rằng 76 mẫu đó đều thuộc dữ liệu huấn luyện ảnh hoặc rằng kết quả ảnh đã được sửa. Nhánh chuỗi mới dùng ảnh quá khứ. Số kiểm phần cứng là bản ghi ngày 26/10/2026, không phải một lần kiểm cổng mới ngày 27/10. [E05], [E12], [E17]

Sơ đồ được tạo bằng skill Archify. Bằng chứng kiểm tệp, kiểm trên trình duyệt và kiểm hình ảnh được ghi riêng trong [biên bản sơ đồ](../outputs/pipeline_explained/diagram_receipt.json); các kiểm tra này chỉ áp dụng cho sơ đồ, không chứng minh mô hình dự đoán tốt.

## 12. Bằng chứng để mở kiểm lại từng kết luận

Các mã [E..] trong tài liệu chỉ đến bảng này. Tên hàm/lớp giúp tìm đúng đoạn mã, tránh phải suy từ tên mô hình hoặc tên tệp kết quả.

| Mã | Mở ở đâu? | Chứng minh điều gì / đọc phần nào? |
|---|---|---|
| E01 | [README gốc DROZY](../data/DROZY/README.md) | Các mục KSS, Facial shape annotations, Timestamps, PSG; phân biệt điểm tự động và thủ công. |
| E02 | [audit_data.py](../audit_data.py) | `main`, `session_data`: đường dẫn `annotations-auto`, quy tắc nhãn, ánh xạ khung hình và Cam-Sync. |
| E03 | [prepare.py](../prepare.py), [models.py](../models.py) | `crop_face`, `eeg_features`, `main`, `TinyCamera`: đọc/cắt ảnh, 25 số EEG, kiến trúc CNN 2D. |
| E04 | [train.py](../train.py) | `teacher`, `train_camera`, `probabilities`, `main`: logistic ở nhánh EEG, khởi tạo mạng, mục tiêu A/C, OOF, softmax/ngưỡng, vòng học và thiết bị CPU. |
| E05 | [sequence_features.py](../sequence_features.py) | `extract_camera`, `past_indices`, `geometry`, `pose`, `build_sequences`: nguồn điểm, lấy ảnh quá khứ, công thức, lọc và gom 30 giây; `extract_eeg` tính EEG đồng bộ. |
| E06 | [sequence_train.py](../sequence_train.py) | `TinySequence`, `fit_normalizer`, `transform_camera`, `fit_camera`, `probabilities`, `main`: bốn kênh, CNN 1D, trung bình theo thời gian, Linear, mục tiêu học và ngưỡng. |
| E07 | [sequence_config.json](../sequence_config.json), [quyết định trước khi học](../outputs/sequence_extension/scope_review_before_training.json) | `camera_features`, `mouth_use`, `pose_use`, 5 Hz/30 giây, 12 vòng, lô 64; ảnh che miệng và phạm vi hai EAR. |
| E08 | [audit.log](../outputs/audit.log), [audit_summary.json](../outputs/audit_summary.json), [sessions.csv](../outputs/sessions.csv) | Số phiên, nhãn, lý do loại và các số đo đồng bộ thực đã lưu. |
| E09 | [chuẩn bị bản ảnh](../outputs/prepare.json), [chuẩn bị bản chuỗi](../outputs/sequence_extension/prepare_summary.json), [đoạn bị loại](../outputs/sequence_extension/rejected_windows.csv) | Số người/đoạn, phân bố nhãn, hình dạng đầu vào và lý do không giữ đoạn. |
| E10 | [tổng hợp bản ảnh](../outputs/training/summary.json), [từng lần chạy bản ảnh](../outputs/training/results.csv) | Chất lượng A/B/C ban đầu và chênh lệch C–A. |
| E11 | [tổng hợp bản chuỗi](../outputs/sequence_extension/training/summary.json), [từng lần chạy bản chuỗi](../outputs/sequence_extension/training/results.csv) | Chất lượng A_seq/B_seq/C_seq; ma trận từng lần; trường hợp toàn thấp. |
| E12 | [mô phỏng/xuất bản chuỗi](../outputs/sequence_extension/deployment/results.json), [kiểm phần cứng ngày 26/10](../outputs/sequence_extension/hardware_audit.json), [hợp đồng đầu vào–đầu ra C_seq](../outputs/sequence_extension/deployment/C_seq_inference_contract.json) | 858 tham số; đã xuất/mô phỏng CPU; `board_tested=false`, các số RAM/tốc độ bo để trống, `requires_eeg=false`. |
| E13 | [môi trường bản ảnh](../outputs/training/environment.json), [môi trường bản chuỗi](../outputs/sequence_extension/environment.json) | Thiết bị CPU, phiên bản môi trường; thời gian tổng bản chuỗi để trống vì lỗi ghi môi trường ban đầu, không suy đoán lại. |
| E14 | [mã kiểm chuỗi](../sequence_verify.py), [kết quả kiểm chuỗi](../outputs/sequence_extension/verification.json), [người được học/giữ ngoài thầy](../outputs/sequence_extension/training/teacher_oof_fold0.json) | Phạm vi mười phép kiểm; xác nhận chia người, chuẩn hóa và OOF theo thiết kế. |
| E15 | [bằng chứng đã tính lại](../outputs/pipeline_explained/evidence_checked.json), [script đối chiếu](../outputs/pipeline_explained/check_evidence.py), [chia dữ liệu ảnh](../outputs/training/splits.json), [chia dữ liệu chuỗi](../outputs/sequence_extension/training/splits.json) | Đối chiếu dự đoán với kết quả; 264/48 cập nhật; 13 mốc bao phủ; 4/6 lần toàn thấp cho mỗi mạng. |
| E16 | [báo cáo thí nghiệm 09](09_thi_nghiem_chuoi_dac_trung.md), [điểm từng mẫu để xem](../outputs/sequence_extension/feature_timeline.html), [bảng chất lượng theo phiên](../outputs/sequence_extension/session_quality.csv) | Ví dụ thật 72,8 giây, ảnh kiểm tra, so hai cấu hình và phạm vi đánh giá thăm dò. |
| E17 | [ghi chú kiểm ảnh ban đầu](../outputs/sequence_extension/pilot_review.json), [kiểm đồ thị cũ](../outputs/sequence_extension/legacy_audit.json) | Nguồn hai lưu ý về thứ tự quyết định phạm vi và 76 mẫu chọn ảnh tương lai trong đồ thị cũ. |

Nguồn kiến thức bên ngoài được dẫn ngay tại phần giải thích: bài báo PFLD gốc, tài liệu chính thức PyTorch và scikit-learn. Chúng giải thích chức năng thuật toán, không thay bằng chứng về mô hình hay tốc độ trong repo này.


---

Cập nhật ngày **05/11/2026 (UTC+7)**: đọc [kế hoạch hợp nhất mắt–miệng, DMD và các nhánh thực hiện](18_ke_hoach_hop_nhat_mat_mieng_du_lieu_20261105.md). Bản mới đối chiếu kết quả đã có, ưu tiên kiểm miệng song song với mắt, kiểm DMD trước và thực hiện các nhánh không cần nhãn mới. Phần nội dung phía trên là hồ sơ tại ngày viết, được giữ nguyên. Công cụ chấm đã được đóng gói theo bàn giao 05/11; protocol và các gói A/B đang dùng giữ nguyên.
