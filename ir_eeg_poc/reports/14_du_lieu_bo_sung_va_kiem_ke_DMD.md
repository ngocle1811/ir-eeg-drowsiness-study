# Dữ liệu bổ sung: tải gì, dùng vào đâu và DMD trên máy có phù hợp không?

Kiểm tra nguồn và tệp cục bộ ngày **28/10/2026**, UTC+7. Đi cùng [kế hoạch nghiên cứu và so sánh công bằng](13_ke_hoach_nghien_cuu_va_so_sanh_cong_bang.md).

## 1. Chọn dữ liệu theo việc cần học, không chỉ theo số lượng

**Ưu tiên trước mắt: dùng DMD đang có để học/kiểm tra hành vi mắt–miệng, lấy MRL Eye cho ảnh mắt hồng ngoại, tiếp tục dùng DROZY cho cặp video–EEG và KSS.** Chỉ mở một nguồn EEG bổ sung trong đợt đầu, thay vì tải tất cả.

Ba tầng dữ liệu khác nhau:

| Tầng | Ví dụ nhãn | Dùng làm gì trong dự án? |
|---|---|---|
| Hình ảnh/hành vi | Mắt đóng, đang chớp, ngáp, che miệng | Dạy bộ nhận dấu hiệu từ camera |
| Mức buồn ngủ/tỉnh táo | KSS, tỷ lệ thời gian mắt đóng, thời gian phản ứng | Mỗi loại là một mục tiêu riêng; không đổi qua lại tùy ý |
| Giai đoạn giấc ngủ | Thức, các giai đoạn ngủ do chuyên gia chấm | Học kiến thức EEG/giấc ngủ tham khảo; khác KSS lái xe |

Tiền huấn luyện (pretraining) là học từ công việc/nguồn khác trước. Học tiếp (fine-tuning) là cập nhật mô hình cho công việc của mình. Ví dụ học “mắt đóng” bằng MRL trước, rồi học “KSS cao” bằng DROZY; hai lần học không cần và không được giả vờ có cùng nhãn.

**14 người đủ để kiểm tra ý tưởng ban đầu, chưa đủ cơ sở khẳng định dùng tốt rộng rãi.** Hàng nghìn đoạn của cùng 14 người vẫn lặp lại đặc điểm người và điều kiện ghi. Thêm người và thêm điều kiện camera mục tiêu thường hữu ích hơn chỉ cắt thêm đoạn chồng nhau. Mức hữu ích thực phải được đo, không bảo đảm chỉ cần tăng số người là điểm tăng.

## 2. Tôi đã kiểm tra gì trong Downloads?

Đã đọc danh mục toàn bộ các gói `dmd-*.tar.gz` tại `C:\Users\ADMIN\Downloads` bằng chế độ đọc tuần tự; phân tích tệp JSON nhãn bên trong, không giải nén video ra ổ đĩa.

| Nhóm | Gói nén | Dung lượng nén, GB thập phân | Khóa người theo đường dẫn | Video mặt | Tệp JSON |
|---|---:|---:|---:|---:|---:|
| Drowsiness — hành vi liên quan buồn ngủ | 10 | 11,09 | 10 | 13 | 13 |
| Gaze — hướng nhìn, kèm nội dung khác | 9 | 12,79 | 9 | 10 | 20 |
| Tổng | 19 | 23,88 | **12 khóa người khác nhau** | 23 | 33 |

Một số người xuất hiện ở cả hai nhóm; một gói có thể có nhiều lần ghi. Vì thế không cộng 10+9 thành 19 người, cũng không coi 23 video mặt là 23 người. Tổng kiểm kê có 79 tệp video gồm mặt, thân, tay và ảnh ghép; không dùng các góc quay của cùng buổi như các quan sát người độc lập.

**Kết quả đọc gói:** 19/19 đi đến cuối mà mã kiểm kê không báo lỗi; 33 JSON đọc được. Đây là kiểm tra cấu trúc gói và nhãn, **chưa phải xác nhận mọi video giải mã đủ, nhãn khớp hình hay chất lượng học tốt**.

### 2.1. Bản DMD bạn đang có là RGB, không phải IR

Các video thực có tên `*_rgb_face.mp4`, `*_rgb_body.mp4`, một số `*_rgb_hands.mp4`, và `*_rgb_mosaic.avi`. Không có tệp video IR/depth hoặc tệp tín hiệu EEG trong danh mục 19 gói đã đọc.

RGB là ảnh màu ba kênh đỏ–lục–lam; IR là hồng ngoại; depth là ảnh khoảng cách. Chuyển RGB sang xám chỉ bỏ thông tin màu, không tạo ảnh có đặc tính cảm biến hồng ngoại.

Bài DMD ban đầu mô tả nhiều loại camera, nhưng **trang chính thức hiện thông báo đã bỏ nội dung IR, depth và mô phỏng khỏi bản công khai, đồng thời rút một số người do thay đổi giấy phép**. Do đó không nên mặc định có thể tải đầy đủ bản gốc 37 người/41 giờ của bài báo hiện nay. [Thông báo DMD hiện tại](https://dmd.vicomtech.org/), [bài DMD gốc](https://arxiv.org/abs/2008.12085).

### 2.2. Nhãn drowsiness thực tế gồm những gì?

Các loại hành động đã đọc được trong JSON:

| Trường nhãn | Cách hiểu | Có thể dùng để học gì? |
|---|---|---|
| `eyes_state/open`, `eyes_state/close` | Mắt mở/đóng | Bộ nhận trạng thái mắt |
| `eyes_state/opening`, `eyes_state/closing` | Mắt đang mở/đang đóng | Trạng thái chuyển tiếp; cần quy tắc riêng |
| `eyes_state/undefined` | Không xác định | Bỏ khỏi nhãn mắt chắc chắn hoặc dùng để nghiên cứu độ tin cậy |
| `blinks/blinking` | Đoạn chớp mắt | Nhận hành vi theo thời gian |
| `yawning/Yawning with hand` | Ngáp có tay | Hành vi ngáp và tình huống che miệng |
| `yawning/Yawning without hand` | Ngáp không có tay | Hành vi ngáp |

Nhãn đi kèm khoảng chỉ số khung. Không thấy loại nhãn KSS trong các trường `actions` đã kiểm kê. Không được gán mọi khung trong gói có chữ “drowsiness” thành lớp buồn ngủ cao; ngay trong một video có cả các khoảng mắt mở và mắt đóng.

Nhóm gaze có nhãn vùng nhìn, chớp mắt, và một số tệp nhãn tay/chuyển quyền điều khiển. Nhìn lệch khỏi phía trước là hành vi hướng nhìn, không tự đồng nghĩa buồn ngủ. Dùng nó sau để kiểm tra quay đầu, mất vùng mắt hoặc học tác vụ phụ, không trộn trực tiếp làm KSS.

### 2.3. Cách dùng ngay, theo đúng mức bằng chứng

**Dùng được cho bước phụ; chưa đủ để thay bộ dữ liệu KSS/EEG.** Quy trình đề xuất:

1. Chỉ chọn `rgb_face` và nhãn tương ứng trước. Không bắt đầu bằng toàn bộ body/hands/mosaic vì tăng khối lượng xử lý mà chưa phục vụ câu hỏi chính.
2. Chia theo khóa người toàn cục, ví dụ `DMD/gA/5`. Gaze và drowsiness của người đó đi cùng nhóm. Kiểm tra lại tài liệu nguồn để thống nhất định danh nếu các bản phát hành đổi tên.
3. Giải mã video, kiểm số khung với nhãn; xác nhận chỉ số bắt đầu 0 hay 1 và điểm cuối khoảng có bao gồm hay không bằng tài liệu/đối chiếu ảnh. Không đoán mặc định rồi học.
4. Kiểm đồng bộ theo camera. Ví dụ JSON của gA/5 có `frame_shift` khác nhau giữa mặt/thân/tay; không dùng một chỉ số khung giống nhau cho mọi camera mà bỏ qua dịch khung. Lượt kiểm kê này chỉ đọc metadata, chưa xác minh phép đổi chỉ số bằng video.
5. Xem một tập mẫu cân bằng mở/đóng/chuyển tiếp/che khuất ở từng người; thêm các đoạn liên tục quanh chớp/ngáp để kiểm ranh giới, không chỉ xem ảnh đẹp. Sửa bộ đọc nếu nhãn lệch.
6. Học trạng thái mắt hoặc biểu diễn miệng với nhãn DMD; chuyển sang DROZY và ảnh OV5647 để đo lại. Ghi rõ đây là chuyển từ RGB sang ảnh mục tiêu khác loại, có thể không giúp hoặc làm kém đi.
7. Nếu học thêm DMD giúp, cả bản camera có và không hướng dẫn EEG phải được dùng cùng lợi ích này trong phép thử EEG.

Nguồn kiểm kê: [JSON chi tiết](../outputs/research_plan_20261028/dmd_inventory.json), [số tổng](../outputs/research_plan_20261028/local_facts.json), [mã đọc gói](../outputs/research_plan_20261028/inspect_dmd.py). Không tải hình người tham gia lên dịch vụ bên ngoài trong lượt kiểm kê này.

## 3. Các nguồn camera nên cân nhắc

Các link sau là trang tải hoặc trang chính thức dẫn đến dữ liệu. “Có trang tải” không có nghĩa lượt này đã tải thành công toàn bộ tệp; một số trang chậm hoặc cần cấp quyền. Không dùng bản sao không rõ người/nhãn chỉ để lấy con số lớn.

### A. MRL Eye — ưu tiên tải đầu tiên cho bộ nhận mắt

- **Link:** [trang MRL Eye và liên kết tải của tác giả](https://mrl.cs.vsb.cz/eyedataset.html).
- **Có gì:** 84.898 ảnh mắt hồng ngoại từ 37 người; nhãn mở/đóng, kính, phản xạ, ánh sáng và cảm biến.
- **Dùng:** học/kiểm tra CNN nhận mắt mở–đóng; đánh giá riêng kính và ảnh phản xạ.
- **Không dùng thay:** video diễn biến liên tục, nhãn KSS hay EEG. Không nối các ảnh rời thành một chuỗi thời gian giả.
- **Cách đưa vào:** chia người trước khi học; tiền huấn luyện bộ mắt, rồi kiểm trên DROZY/camera thật. Giữ tập kiểm mắt riêng, không dùng nó để chọn cả ngưỡng và báo kết quả cuối.
- **Truy cập:** trang tác giả công bố liên kết tải; lượt này đọc được nội dung qua chỉ mục tìm kiếm nhưng mở trực tiếp có lúc hết thời gian. Chưa thử tải gói. Xem điều khoản đi kèm trước sử dụng/chia sẻ.

### B. DMD — tận dụng bản hiện có, không tải lại toàn bộ

- **Link:** [trang DMD](https://dmd.vicomtech.org/), [dịch vụ tải phần drowsiness](https://opendatasets.vicomtech.org/di21-dmd-dataset-drowsiness/99e2fbd7).
- **Dùng:** mắt, ngáp, che miệng và tình huống hướng nhìn như mục 2; ưu tiên video mặt.
- **Truy cập:** cổng tải dùng JavaScript; có thể cần thao tác biểu mẫu. 19 gói hiện có đã được kiểm kê, không cần tải trùng.
- **Điều khoản nguồn:** trang hiện ghi chỉ dùng học thuật và giấy phép CC BY-NC-ND 4.0; không coi quyền tải là quyền phát hành lại video đã sửa hoặc dùng thương mại. Đây là điều kiện nguồn công bố, không phải xác nhận pháp lý cho mọi cách dùng mô hình.

### C. UTA-RLDD — bổ sung người và diễn biến, nhưng là RGB

- **Link:** [trang tác giả UTA-RLDD](https://sites.google.com/view/utarldd/home); [thư mục Google Drive do trang tác giả dẫn](https://drive.google.com/drive/folders/1d_QwgpMXnLY_FmLYXDn7TLcw0D-svXEl).
- **Có gì:** 60 người, 180 video RGB, ba mức alertness/low vigilance/drowsiness; khoảng 30 giờ, dung lượng công bố 111,3 GB.
- **Dùng:** học biểu diễn khuôn mặt theo thời gian hoặc đánh giá riêng theo nhãn UTA.
- **Giới hạn:** ba mức UTA không tự trở thành KSS 1–5/7–9 của DROZY; không có cặp EEG để dùng như dữ liệu ghép của dự án.
- **Cách đưa vào:** thử một phần người cho bước kiểm kỹ thuật trước khi tải toàn bộ; học tác vụ UTA rồi thay phần phân loại và học tiếp trên DROZY. Báo điểm UTA và DROZY riêng.
- **Truy cập:** trang chính thức dẫn trực tiếp Drive; lượt này chưa tải tệp. Trang có giới hạn về những khuôn mặt được phép xuất bản; không mặc định ảnh nào cũng được đưa vào báo cáo công khai.

### D. FatigueView — nguồn dự phòng cho video và dấu hiệu theo thời gian

- **Link:** [kho của tác giả](https://github.com/FatigueView/fatigueview), [thư mục dữ liệu được công bố](https://github.com/FatigueView/fatigueview/tree/main/dataset).
- **Dùng:** tham khảo video, JSON nhãn và các mốc phương pháp về mắt/ngáp/chuyển động đầu.
- **Giới hạn:** README nói nhãn còn được công bố từng phần khi được cấp phép. Không mặc định toàn bộ quy mô trong bài báo đã tải được; phải kiểm kê phần thực nhận, loại camera, người và nhãn trước.
- **Ưu tiên:** sau MRL và DMD. Không cần thêm nguồn chỉ để tăng số tên dataset khi chưa đo được lợi ích của hai nguồn đầu.

## 4. Nguồn EEG: tải được gì và nó giúp camera bằng cách nào?

**EEG ngoài chỉ giúp camera gián tiếp nếu không có video mặt đồng bộ.** Cách hợp lệ là học một bộ biểu diễn EEG từ nguồn ngoài, học tiếp trên EEG + KSS của những người train trong DROZY, rồi tạo gợi ý cho camera trên cặp EEG–video DROZY thật.

Không ghép EEG người A của bộ khác với video người B của DROZY chỉ vì cùng nhãn “mệt”. Hai mẫu đó không ghi cùng trạng thái tại cùng thời điểm. Tên là “multimodal” — nhiều loại tín hiệu — cũng không bảo đảm video mặt được cấp tải.

### E. MPD-DF — nguồn EEG mới đáng khảo sát trước

- **Link tải:** [dữ liệu gốc và bảng hỏi trên Figshare](https://doi.org/10.6084/m9.figshare.28455737). Nguồn xác nhận: [bài Scientific Data 2026](https://www.nature.com/articles/s41597-026-06634-4), [mã xử lý của tác giả](https://github.com/ljyTota/MPD-DF).
- **Có gì:** 50 người trong nhiệm vụ lái xe mô phỏng; EEG 32 kênh, các tín hiệu sinh lý khác và nhãn chuyên gia. Một kênh là một chuỗi tín hiệu từ cấu hình điện cực đo cụ thể.
- **Dùng:** kiểm tra/học trước mô hình EEG về mệt mỏi; sau đó học tiếp nhãn KSS DROZY. Giữ mốc năng lượng + logistic để so với EEGNet.
- **Giới hạn rất quan trọng:** bài báo nói **video khuôn mặt không công khai**. Nó không trực tiếp tăng số cặp camera–EEG công khai. Nhãn chuyên gia cũng không được coi đồng nhất với KSS tự báo.
- **Truy cập:** bài báo xác nhận Figshare công khai, CC BY 4.0; link DOI lấy từ tài liệu tham khảo chính thức. Chưa tải/đọc thử tệp trong lượt này.

### F. SEED-VIG — phù hợp nghiên cứu mức tỉnh táo, khác nhãn KSS

- **Link:** [bộ sưu tập chính thức SEED](https://bcmi.sjtu.edu.cn/home/seed/), [mô tả SEED-VIG](https://bcmi.sjtu.edu.cn/home/seed/seed-vig.html), [trang đăng ký tải](https://bcmi.sjtu.edu.cn/home/seed/downloads.html).
- **Có gì được nguồn chính thức xác nhận:** EEG liên quan nhiệm vụ lái xe mô phỏng, mức tỉnh táo gắn nhãn bằng PERCLOS từ thiết bị theo dõi mắt. Không nhầm **SEED-VIG** với **SEED/SEED-V** chủ yếu về cảm xúc.
- **Dùng:** học liên hệ EEG với đại lượng tỉnh táo của nguồn; chuyển bộ biểu diễn sang DROZY sau khi thống nhất kênh và tiền xử lý.
- **Giới hạn:** PERCLOS là đại lượng mắt theo thời gian, không phải thang KSS. Không mặc định gói tải có video mặt phù hợp hoặc tín hiệu thô đủ kênh chỉ vì thí nghiệm có eye tracker.
- **Truy cập:** theo quy trình đăng ký/giấy phép của BCMI; không phải cam kết tải ngay. Trang mô tả/tải gặp hết thời gian trong lượt tra cứu, trang tổng và giấy phép có bằng chứng nguồn. Phải kiểm tra cấu trúc bản được cấp trước thiết kế mạng.

### G. EEG sustained-attention driving — nguồn công khai theo thời gian phản ứng

- **Link:** [bản gốc Figshare](https://doi.org/10.6084/m9.figshare.6427334.v5), [bản xử lý sẵn](https://doi.org/10.6084/m9.figshare.7666055.v3), [bài mô tả của tác giả](https://pmc.ncbi.nlm.nih.gov/articles/PMC6472414/), [bản NEMAR có hướng dẫn tải](https://www.nemar.org/dataset/nm000275).
- **Có gì:** 27 người, 62 phiên, EEG nhiều kênh và sự kiện lệch làn/phản ứng điều khiển.
- **Dùng:** học EEG gắn với thời gian phản ứng; so khả năng chuyển mô hình giữa người. Thời gian phản ứng là khoảng từ sự kiện đến bắt đầu phản ứng, không phải nhãn KSS có sẵn.
- **Giới hạn:** thí nghiệm có theo dõi người lái không đồng nghĩa video mặt nằm trong gói công khai. Không dùng như cặp EEG–camera nếu chưa có đủ dữ liệu/đồng bộ được phát hành.
- **Truy cập:** có nguồn tải công khai và bản chuyển định dạng NEMAR. Hai link DOI được bản NEMAR dẫn; công cụ web không mở được DOI trực tiếp trong lượt này, chưa kiểm tải file. Chọn một phiên thử trước; không cộng bản gốc và bản xử lý sẵn thành hai nhóm người mới.

### H. SEED-VLA và SEED-VRW — để nghiên cứu thay đổi điều kiện ghi

- **Link:** [mô tả và đường tải chính thức](https://bcmi.sjtu.edu.cn/home/seed/seed-VLA.html).
- **Có gì:** EEG điện cực khô trong phòng thí nghiệm và tình huống thực; nguồn công bố EEG cùng nhãn tỉnh táo từ theo dõi mắt.
- **Dùng:** nghiên cứu mô hình EEG thay đổi ra sao giữa điều kiện ghi. Ưu tiên sau khi một bộ EEG đã đọc/học được.
- **Giới hạn:** cấu hình điện cực khô khác DROZY; số tệp không tự đồng nghĩa số người độc lập. Không giả định có video mặt từ nội dung EEG+PERCLOS được mô tả.
- **Truy cập:** theo đường tải và điều khoản BCMI; chưa tải trong lượt này.

### I. Sleep-EDF Expanded — dễ tiếp cận, nhưng xa bài toán hơn

- **Link:** [PhysioNet Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/).
- **Có gì:** bản ghi giấc ngủ với EEG và nhãn giai đoạn ngủ; tệp công khai theo giấy phép ghi ở trang.
- **Dùng:** học cách xử lý EEG hoặc tiền huấn luyện biểu diễn giấc ngủ có đối chứng.
- **Giới hạn:** người ngủ ban đêm khác người đang làm nhiệm vụ tỉnh táo; cặp điện cực đo khác các kênh DROZY. Không đổi “thức/ngủ” thành KSS thấp/cao rồi gộp dữ liệu; không coi có video mặt đồng bộ.
- **Ưu tiên:** thấp hơn các nguồn liên quan lái xe/tỉnh táo ở trên.

### J. S³VE/SACD — có liên quan trực tiếp EEG → IR, nhưng chưa phù hợp tải đầu tiên

- **Link:** [kho SACD của tác giả và các đường tải](https://github.com/SPIresearch/SACD).
- **Có gì trong hướng dẫn tải:** EEG, **đặc trưng video hồng ngoại**, nhãn và trọng số đã học; cần tác giả duyệt và cấp mã tải Baidu.
- **Dùng:** nghiên cứu phương pháp truyền kiến thức giữa EEG và video cho giai đoạn ngủ.
- **Giới hạn:** “đặc trưng video” là dãy số đã trích, không mặc định là video gốc để huấn luyện lại bộ tìm mắt hoặc đổi vùng cắt. Nhãn giai đoạn ngủ khác KSS. Có quyền truy cập nguồn chưa được xác nhận trong lượt này.
- **Ưu tiên:** sau khi bộ camera và quy trình đối chứng EEG trong DROZY đã ổn. Không cần chờ S³VE để bắt đầu kế hoạch.

## 5. Dùng dữ liệu mới mà không phá phép so sánh

### 5.1. Một bảng chỉ mục chung, nhưng giữ loại nhãn riêng

Mỗi bản ghi cần tối thiểu: nguồn, phiên bản, người, phiên, loại camera/tín hiệu, đường dẫn, dấu thời gian, tên nhãn gốc, giá trị nhãn, khoảng thời gian nhãn có hiệu lực, có EEG không, cách đồng bộ, trạng thái chất lượng và nhóm train/validation/test. Train là phần học; validation là phần chọn cách làm; test là phần chấm sau khi chọn xong.

Giữ cột riêng cho nhãn KSS, mắt đóng, ngáp, PERCLOS, thời gian phản ứng và giai đoạn ngủ. Thiếu nhãn là thiếu, không điền 0 để giả thành bình thường. Giữ cả thông tin hành vi được diễn theo hướng dẫn nếu nguồn có, vì biểu hiện diễn không bảo đảm giống buồn ngủ tự nhiên.

### 5.2. Ba nhánh học được phép

| Nguồn | Cách dùng | So công bằng thế nào? |
|---|---|---|
| Video/ảnh có nhãn hành vi, không EEG | Học bộ nhận mắt/miệng hoặc tác vụ phụ | Cùng nguồn/nhãn/khởi tạo cho cặp camera có và không EEG; đo riêng lợi ích học ngoài |
| EEG không video | Học trước teacher EEG, học tiếp trên DROZY train | So teacher học từ đầu với teacher học ngoài trên cùng người/nhãn DROZY |
| Video–EEG ghép thật | Học hướng dẫn camera bằng teacher ngoài nhóm học | Mỗi cặp phải đúng người/phiên/thời gian; không ghép chéo bộ bằng tên lớp |

Với dữ liệu camera không EEG nhưng có nhãn KSS phù hợp trong tương lai, cả A và C học từ nhãn; chỉ tính phần loss hướng dẫn EEG tại mẫu có cặp EEG thật. Loss là hàm phạt dự đoán sai. Code hiện tại chưa hỗ trợ đầy đủ nhánh dữ liệu thiếu EEG này, cần viết bộ đọc và quy tắc học mới.

### 5.3. Những khác biệt EEG phải xử lý trước khi ghép nguồn

Kiểm vị trí điện cực, cách lấy tín hiệu tham chiếu, đơn vị, tần suất lấy mẫu, bộ lọc, nhiễu mắt/cơ và ý nghĩa nhãn. Ví dụ 200 Hz là 200 điểm tín hiệu trong một giây, khác 5 khung ảnh/giây của camera. Không đưa hai nguồn có thang volt và microvolt vào như cùng đơn vị.

Nếu chỉ có một số kênh chung, định nghĩa bộ kênh chung và huấn luyện lại nhất quán, hoặc học bộ chuyển đổi được kiểm riêng. Không điền kênh thiếu bằng 0 rồi gọi là tín hiệu thật. Một kênh đo hiệu điện thế giữa hai điện cực không nhất thiết tương đương một kênh cùng tên ở nguồn có tham chiếu khác.

Nếu nguồn chỉ cấp đặc trưng đã trích, kiểm xem đặc trưng đó có đủ để dùng với mô hình dự kiến không. Không tuyên bố đã tiền huấn luyện mạng đọc EEG thô từ một gói chỉ có năng lượng theo dải tần.

### 5.4. Không cộng điểm từ các loại nhãn khác nhau

Điểm mắt đóng trên MRL, điểm ngáp trên DMD, điểm ba mức UTA và điểm KSS DROZY là các kết quả riêng. Không lấy trung bình chúng để tạo một “độ chính xác buồn ngủ chung”. Mức tăng có ích cuối cùng phải xuất hiện ở bài toán mục tiêu trên người/điều kiện phù hợp.

Nếu dùng một nguồn để chọn mô hình/tiền huấn luyện, nguồn ấy không đồng thời là kiểm tra độc lập chuyển miền cho chính mô hình đó. Muốn kiểm tra nguồn chưa gặp, giữ toàn bộ nguồn hoặc một nhóm người riêng không dùng học/chọn.

## 6. Thứ tự tải và công việc cụ thể đề xuất

| Thứ tự | Việc | Điều kiện dừng/đi tiếp |
|---|---|---|
| 1 | Dùng 10 gói DMD drowsiness hiện có; kiểm bộ đọc trên một video rồi phủ các người | Nhãn/khung khớp mới trích vùng mắt/miệng hàng loạt; không tải lại |
| 2 | Tải MRL Eye và tạo chia người riêng | Chạy bộ nhận mắt, kiểm kính/IR mục tiêu trước khi tải thêm camera dataset |
| 3 | Chọn một trong MPD-DF, SEED-VIG, EEG sustained-attention | Đọc một phiên, kiểm nhãn/kênh trước; nguồn bị chặn thì thử nguồn công khai thay thế |
| 4 | Thử nhỏ camera OV5647 với người chưa thuộc nhóm test cuối | Ảnh rõ và thời gian ổn thì mới thu lớn; không thu hàng chục giờ trước kiểm kỹ thuật |
| 5 | Chỉ khi cần thêm biểu diễn video: UTA-RLDD hoặc FatigueView | Có đối chứng “không học nguồn ngoài” và ngân sách dung lượng/thời gian cụ thể |
| 6 | SEED-VLA/VRW, Sleep-EDF, S³VE | Mở khi câu hỏi nghiên cứu yêu cầu; không phải điều kiện bắt buộc để hoàn thành nguyên mẫu |

**Dữ liệu tự thu bằng camera mục tiêu vẫn cần thiết:** nguồn công khai giúp học đặc trưng nhưng không trả lời đầy đủ mô hình có hoạt động với ống kính, khoảng cách, ánh sáng và người sử dụng của bạn không. Dùng nhóm thử nhỏ để sửa kỹ thuật; giữ người kiểm tra cuối riêng từ đầu.

## 7. Mức xác minh của tài liệu này

Link được truy từ trang tác giả, kho tác giả hoặc bài dữ liệu gốc. Một số trang được xác nhận qua nội dung chỉ mục tìm kiếm trong khi mở trực tiếp hết thời gian; tôi đã ghi giới hạn ở từng nguồn. Chưa gửi đơn xin quyền truy cập, chưa gửi email cho tác giả, chưa tải bộ mới và chưa xác nhận tốc độ tải.

Riêng DMD cục bộ đã kiểm kê tên tệp và JSON, là bằng chứng mạnh hơn suy từ tên gói. Bước tiếp theo vẫn cần giải mã video và đối chiếu nhãn trên ảnh trước khi dùng huấn luyện. Các hướng học và thứ tự ưu tiên ở đây là đề xuất nghiên cứu dựa trên độ phù hợp dữ liệu, không phải kết quả thử mới.
