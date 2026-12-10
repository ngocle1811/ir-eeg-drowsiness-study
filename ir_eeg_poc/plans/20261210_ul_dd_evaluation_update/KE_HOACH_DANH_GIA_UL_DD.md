# Kế hoạch UL-DD: kiểm chứng phương án được chọn cho đồ án

Cập nhật **10/12/2026**, múi giờ Asia/Bangkok. **Đã thu gọn phạm vi; chưa chốt phương án cuối, chưa huấn luyện, chưa dự đoán hoặc chấm UL-DD.**

## Việc làm trước mắt

**Chọn một cách cải thiện có căn cứ trên dữ liệu phát triển → so với phương pháp Massoz trong cùng bài toán → khóa phương án và các bản đối chiếu cần thiết → kiểm dữ liệu mới có đúng đáp án → mới đánh giá độc lập.**

1. Dùng kết luận kiểm chứng từ chat **“Đánh giá hướng dự báo buồn ngủ”** để hoàn tất căn cứ lựa chọn. Khi rà soát để sửa kế hoạch này, chat vẫn đang làm việc; chưa có báo cáo kết luận cuối trong thư mục tiền so sánh.
2. Chỉ chọn **một phương án cải thiện chính** để đưa vào đồ án. Báo cáo chẩn đoán là căn cứ chọn và giải thích giới hạn, không phải danh sách phương pháp phải chạy lại trên bộ mới.
3. Giữ bản trước cải thiện và bản đối chiếu Massoz phù hợp. Có thể gộp hai vai trò nếu chúng là cùng một phương pháp. Không chọn cấu hình thắng bằng kết quả UL-DD.
4. Kiểm gói UL-DD được cấp có nhãn đúng cho mục tiêu đã chọn. Nếu mục tiêu vẫn là phản ứng PVT tương lai mà gói không có dữ liệu phản ứng tương ứng, **UL-DD chưa kiểm chứng trực tiếp được đóng góp đó**; không tự chuyển sang KSS để dùng được bộ dữ liệu.
5. Hiện chỉ sửa kế hoạch và kiểm tài liệu. Huấn luyện, chọn lại ngưỡng, xuất mô hình bằng cách học lại, trích video, dự đoán và chấm điểm đều là bước về sau, chưa thực hiện.

Bản này thay phạm vi UL-DD đã đề xuất trước đó trong [kế hoạch ngày 05/12](../20261205_new_people_validation/PLAN.txt) và bản cập nhật rộng đầu ngày 10/12. **Bỏ mặc định so KSS K1–K0, Phong 8 phút và các nhánh dự báo bổ sung.** [protocol_draft.json](protocol_draft.json) đã đồng bộ theo phạm vi này, vẫn chưa khóa để chạy.

## 1. Chọn phần đáng đưa vào đồ án

Nguồn chính là [báo cáo căn cứ camera 36 số](../../outputs/forecast36_diagnosis_20261210_run01/BAO_CAO_CAN_CU.md). Các kết quả dưới đây đều thuộc DROZY đã dùng phát triển, không phải UL-DD:

| Cách làm đã thử | Phát hiện khoảng chậm | Báo nhầm ở khoảng không chậm | Điều rút ra để chọn đóng góp |
|---|---|---|---|
| Camera 10 số | 19/47 | 42/170 | Bản tham chiếu có thể dùng nếu đóng góp là đổi cách biểu diễn camera |
| Camera 36 số | 24/47 | 30/170 | Có tín hiệu cải thiện so với 10 số, nhưng chưa đủ tự chốt là phương án cuối |
| Chỉ 6 số mắt | 24/47 | 31/170 | Chưa chứng minh cần cả 36 số; cần đối chứng này nếu tuyên bố thêm các nhóm đặc trưng mang lại lợi ích |

“Đặc trưng” là một số đo hoặc số tóm tắt rút từ video. Ví dụ 36 số là đầu vào của một mô hình, không phải 36 người. “24/47” nghĩa là phát hiện 24 trong 47 khoảng có phản ứng chậm.

Báo cáo còn cho thấy lợi ích học từ thầy chưa ổn định, kết quả nhạy với thành phần phiên và khả năng phát hiện **mới chuyển chậm** còn hạn chế. EEG là điện não; một mô hình học với hướng dẫn EEG có kết quả cao hơn ở một dòng chưa chứng minh EEG tạo cải thiện ổn định. **Không tự chọn camera 36 số, RBF hoặc học từ EEG chỉ vì một chỉ số cao.** RBF là một cách giúp mô hình học quan hệ phi tuyến giữa các số đầu vào.

Trước khi chốt, cần trả lời được bốn câu:

- Cải thiện cụ thể là gì: đổi đặc trưng, đổi cách học, hay một thay đổi khác?
- So với bản nào để biết chính thay đổi đó có ích?
- Kết quả có đánh đổi bằng nhiều báo nhầm, ít thời điểm có dự đoán hoặc điều kiện đầu vào thuận lợi hơn không?
- Những kiểm tra đồng bộ, dùng đúng quá khứ và tách người còn điểm nào chưa giải quyết?

Chỉ giữ một câu trả lời chính cho đồ án. Nếu chưa có phương án đủ căn cứ thì ghi **chưa chọn được**, hoàn tất kiểm chứng trên dữ liệu phát triển; không dùng UL-DD để thử nhiều cách cho đến khi có một cách thắng. Những phân tích chẩn đoán cần thiết có thể để phụ lục, không cần chuyển hết sang dữ liệu mới.

## 2. Nhóm so sánh tối thiểu, chưa gán cấu hình cuối

| Vai trò | Dùng để trả lời | Trạng thái |
|---|---|---|
| **Phương án chính** | Cách cải thiện được chọn có hiệu quả thế nào? | Chưa chốt; chỉ chọn một |
| **Bản trước cải thiện** | Thay đổi đề xuất có giúp hơn chính bản gốc của nó không? | Chốt cùng phương án chính |
| **Bản đối chiếu Massoz** | Phương án được chọn so với cách trong bài báo khi cùng điều kiện ra sao? | Chưa hoàn tất thiết kế điều chỉnh công bằng |

Đây là ba **vai trò**, không bắt buộc ba mô hình khác nhau. Nếu cải thiện trực tiếp phương pháp Massoz thì bản trước cải thiện chính là bản Massoz. Nếu cải thiện camera của dự án thì cần giữ bản camera trước cải thiện, bên cạnh đối chiếu bài báo.

Chỉ thêm bản kiểm tra phụ khi cần cho đúng lời khẳng định đã chọn:

- Nếu đóng góp là bộ đặc trưng 36 số, giữ đối chứng 6 số mắt để kiểm việc thêm các nhóm còn lại có cần thiết không.
- Nếu đóng góp là học từ EEG, giữ bản cùng kiến trúc không thầy và bản hướng dẫn bị xáo ghép phù hợp; thiết kế đối chứng trên dữ liệu phát triển trước. Không mở lại mọi thầy và mọi tỷ trọng.
- Nếu tuyên bố dự báo **chuyển trạng thái**, cần kiểm riêng các khoảng trước đó chưa chậm và căn cứ loại trừ việc chỉ tận dụng bối cảnh phiên. Điểm tổng trên mọi khoảng chưa đủ chứng minh điều này.

Danh sách chính xác, lý do từng đối chứng và phép so chính phải được ghi trước khi xem kết quả cuối. Các nhánh khác trong báo cáo chỉ là hồ sơ tham khảo, không tự thành nhiệm vụ UL-DD.

### So với Massoz thế nào cho đúng?

Bài được người dùng chọn là [Massoz 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6165048/). Hồ sơ đang thực hiện ở [thư mục kiểm chứng trước so sánh](../../outputs/massoz_precomparison_audit_20261210_run01/); [phạm vi](../../outputs/massoz_precomparison_audit_20261210_run01/scope.json) ghi rõ chưa huấn luyện. [Phiên bản mã đã lưu](../../outputs/massoz_precomparison_audit_20261210_run01/massoz_source_version.json) trỏ đến commit `1b17171090311f7171d0ac37f9e9081700fb1d07`.

Phải phân biệt:

- **Kết quả bài gốc:** dùng trình bày bối cảnh với đúng dữ liệu, đích đo và cách chia của bài. Không đặt cạnh tỷ lệ dự báo của dự án rồi khẳng định hơn nếu điều kiện khác nhau.
- **Bản đối chiếu cùng bài toán:** ghi rõ phần giữ từ Massoz và phần điều chỉnh về đầu vào, đích dự báo, khoảng quan sát, cách chia người, cách chọn ngưỡng và chỉ số. Nếu có điều chỉnh thì gọi đúng là bản điều chỉnh, không gọi tái lập nguyên kết quả bài.

Trong phép so chính, các phương pháp phải dùng cùng nhóm người đánh giá, cùng mốc đích, cùng thông tin được phép có trước thời điểm dự báo và cùng quy tắc chọn ngưỡng từ dữ liệu phát triển. Điều kiện lấy nền cá nhân, thời gian quan sát và phần dữ liệu thiếu phải công bố. Chênh lệch kỹ thuật không thể làm tương đương phải được nêu trước khi chấm.

Lần đọc hiện tại xác nhận kiểm chứng A/B đã đối chiếu tập học, ngưỡng và mốc chấm chung; đối chứng C còn giới hạn về thành phần người/phiên. Đây là **tiến độ kiểm chứng**, chưa phải quyết định chọn mô hình hoặc kết quả so Massoz. Kế hoạch này không sửa hồ sơ hay điều khiển chat đang chạy.

## 3. UL-DD kiểm được điều gì?

**KSS** (Karolinska Sleepiness Scale) là điểm buồn ngủ 1–9 do chính người tham gia tự báo. **PVT** (Psychomotor Vigilance Test) là bài bấm nút theo kích thích, đo thời gian phản ứng. **O** là mức biểu hiện do người xem video đánh giá theo hướng dẫn của dự án. Ba loại đáp án này không thay thế nhau.

[Bản mô tả công khai đã lưu](public_source_snapshot.json), lấy từ [hồ sơ UL-DD trên Zenodo](https://zenodo.org/records/17978727), mô tả 19 người, KSS mỗi 4 phút và các kênh video/sinh trắc. Các số đó mô tả kho, chưa phải số người hoặc số mốc dùng được tại máy. Metadata, tức thông tin mô tả kho, chưa liệt kê PVT; **chưa kiểm gói thực nên không khẳng định chắc chắn gói được cấp thiếu PVT**. Người dùng đã báo được cấp quyền; không cần xin lại.

| Mục tiêu | Đáp án cần có | Vai trò UL-DD trong phạm vi hiện tại |
|---|---|---|
| **PVT trong tương lai**, như báo cáo 36 số | Từng kích thích/lần bấm, thời gian phản ứng và đồng bộ với camera | Chỉ chấm nếu xác minh được dữ liệu tương thích; đây là điều kiện chính nếu tiếp tục mục tiêu hiện nay |
| **KSS tại lần hỏi** | Điểm thật, mốc hỏi/trả lời và ý nghĩa thời gian của câu hỏi; mô hình có đích KSS phù hợp | Có thể kiểm phân loại KSS tại các mốc đo, nhưng là mục tiêu riêng; **không tự mở trong lượt này** |
| **O tương lai** | Nhãn người chấm O0/O1/O2 đúng hướng dẫn, đúng ô thời gian, giữ vùng chưa xem/chưa rõ | Đã từng học trên DROZY, nhưng chưa được chọn đưa sang UL-DD; KSS không thay O |
| **KSS tương lai** | Nhãn KSS lặp phù hợp và thiết kế/mô hình dự báo tương ứng | **Chưa học; ngoài phạm vi hiện tại**, không thêm vì UL-DD có KSS |
| Sự kiện mắt tương lai | Mốc sự kiện và các khoảng không có sự kiện đã được xem đủ | Không tự mở; chỉ xét nếu đây thực sự là đóng góp được chọn sau này |

Nếu sau này chọn riêng mục tiêu KSS, phải khóa lại phương án và đối chứng cho đúng mục tiêu đó trên dữ liệu phát triển trước. Không dùng nguyên trọng số dự báo PVT rồi gọi đầu ra là phân loại KSS.

Ví dụ kiểm KSS tại phút 8: dùng camera trước lúc hỏi và đối chiếu điểm tự báo tại lần hỏi đó. Quan sát 120 giây trước câu hỏi **không có nghĩa báo trước 120 giây**. KSS cách 4 phút không cho đáp án liên tục từng giây, không định vị chính xác lúc bắt đầu buồn ngủ và không thay nhãn PVT trong 30–60 giây tới.

Nếu UL-DD chỉ đủ KSS mà phương án được chọn cần PVT: ghi **chưa phù hợp để xác nhận trực tiếp mục tiêu dự báo đã chọn**. Khi ấy cần nguồn người mới có PVT tương thích hoặc một kế hoạch thu dữ liệu riêng về sau. Không tự tạo dự án KSS mới, chấm lại O hoặc thay loại phản ứng chỉ để dùng UL-DD.

## 4. Giữ đúng đích dự báo đang xét

Đích hiện nay lấy từ báo cáo 36 số, chưa tự đổi sau lượt thu gọn:

- Tại thời điểm `t`, đầu vào chỉ được đọc dữ liệu trước `t`.
- Đích là phản ứng PVT trong **[t+30, t+60)**: kích thích từ `t+30`, phản ứng hoàn tất trước `t+60`.
- Nhãn chậm khi trung bình phản ứng **≥450 mili giây**, có ít nhất **3 phản ứng hợp lệ**, mỗi phản ứng **≥100 mili giây**.
- Ví dụ xuất dự báo ở giây 120: đáp án thuộc giây 150 đến trước giây 180. Mô hình nguồn đọc 120 giây quá khứ; đó là độ dài quan sát, còn khoảng 30–60 giây mới là khoảng dự báo.
- “Mới chuyển chậm” là nhóm có trung bình PVT quá khứ ở `[t−60,t)` dưới 450 mili giây và đích tương lai chậm, với phản ứng quá khứ đủ điều kiện. Đây không phải xác định giây bắt đầu ngủ sinh lý.

Không xóa phản ứng dài vì làm nhãn khó, không thay PVT bằng KSS hoặc phản ứng phanh khác nhiệm vụ. Nếu kiểm chứng đang chạy buộc phải sửa định nghĩa, phải nêu lý do, sửa trước khi khóa và đánh giá lại trên dữ liệu phát triển; không chọn định nghĩa bằng kết quả UL-DD.

Nếu phương án cuối là học trò camera có thầy, lúc kiểm người mới vẫn có thể chỉ cần camera làm đầu vào. PVT cần để tạo đáp án; EEG không tự trở thành cảm biến bắt buộc ở người mới. Mô hình dùng PVT thật lúc dự báo là một hệ có đầu vào khác, không dùng để chứng minh hệ chỉ camera đã được cải thiện.

## 5. Trình tự và điều kiện đi tiếp

| Bước | Việc làm và lý do | Điều kiện đi tiếp; nếu chưa đạt | Trạng thái |
|---|---|---|---|
| 0. Thu gọn kế hoạch | Chỉ một đóng góp chính và các bản đối chiếu cần thiết | Tài liệu và giao thức thống nhất phạm vi | Đã cập nhật |
| 1. Hoàn tất căn cứ trên dữ liệu phát triển | Tiếp nhận kết luận kiểm chứng và thiết kế Massoz; chọn điều muốn chứng minh | Nếu chưa có cải thiện đủ căn cứ, chưa chốt phương án | Đang chờ kết luận từ hồ sơ riêng |
| 2. Chốt phương án và đối chứng | Ghi cấu hình, mục tiêu, phép so, đầu vào và lý do chọn; hoàn tất so công bằng trên dữ liệu phát triển | Nếu cần học thêm hoặc xuất bản cuối bằng học lại, để lượt thực hiện sau; chưa chạy lúc này | Chưa chốt |
| 3. Kiểm gói UL-DD | Kiểm phiên bản kho, người/phiên, kênh video, nhãn đúng loại và thời gian | Không đủ nhãn cho mục tiêu đã chọn thì dừng phép chấm đó; không tự mở mục tiêu khác | Chưa có đường dẫn gói trong chat |
| 4. Kiểm kỹ thuật và khóa | Tách người kỹ thuật; kiểm trích, đồng bộ, lấy nền; khóa mô hình/ngưỡng, mã, mốc và cách chấm | Thiếu bản xuất hoặc còn lỗi thì chưa dự đoán nhóm cuối | Chưa làm |
| 5. Kiểm độc lập | Chỉ chạy nhóm phương pháp đã khóa; lưu điểm trước khi ghép đáp án | Báo đủ kết quả và dữ liệu thiếu; không đổi phương án theo điểm bộ mới | Chưa chạy |
| 6. Viết kết quả cho đồ án | So cải thiện với bản gốc và Massoz; nêu giới hạn xác nhận | Kết quả không cải thiện cũng phải giữ; không mở lại lưới trên nhóm cuối | Chưa có kết quả UL-DD |

Kiểm danh mục và loại nhãn ở bước 3 có thể làm song song với bước 1–2 khi có gói; đó không phải quyền dùng kết quả UL-DD để chọn mô hình.

Quy tắc khóa trước đánh giá:

1. Mọi phiên, góc quay và đoạn của cùng một người đi cùng nhóm. Kiểm lịch sử sử dụng để biết người nào đã tham gia phát triển; chưa xác minh thì chưa tuyên bố độc lập hoàn toàn.
2. Đề xuất giữ 2 người cho kiểm kỹ thuật, chưa chọn ai. Xếp mã người theo SHA-256 của `ULDD-20261210-technical-v1|<mã người>`, lấy hai mã đầu trước khi xem điểm đúng/sai. SHA-256 ở đây tạo thứ tự cố định. Nếu nhận đủ 19 người thì còn tối đa 17 người chấm cuối, chưa bảo đảm đủ cỡ mẫu. Nhóm kỹ thuật không nhập lại nhóm cuối sau khi đã dùng sửa quy trình.
3. Chốt kênh camera, điều kiện chất lượng, lấy nền và thời gian quan sát theo **phương án được chọn**. Không mặc định bê quy tắc của nhánh KSS sang mô hình PVT. Mốc chuẩn cá nhân chỉ dùng camera quá khứ theo công thức khóa trước; không chọn phiên theo nhãn “tỉnh” hoặc dùng phiên tương lai.
4. Bản xuất cuối, ngưỡng và mã bộ trích phải có dấu kiểm nội dung tệp; không lấy mô hình của một lượt giữ người ngoài có điểm đẹp làm bản triển khai. Nếu cần học lại để xuất, hiện chỉ ghi việc còn thiếu.
5. Ngưỡng chọn từ dữ liệu phát triển. Không chỉnh ngưỡng trên nhãn nhóm cuối để ép báo nhầm bằng nhau. Lưu điểm, quyết định, lý do thiếu và phiên bản trước khi ghép đáp án.
6. Nếu dùng nhãn UL-DD để học hoặc điều chỉnh về sau thì đó là thiết kế khác, phải tách người phát triển/đánh giá từ trước và công bố việc thích nghi. Chưa đưa thiết kế đó vào lịch hiện tại.

## 6. Cách báo cáo cho nhóm phương pháp đã khóa

**Phép so chính:** phương án được chọn trừ bản trước cải thiện. Phép so với Massoz là đối chiếu bài báo riêng nếu không trùng bản gốc; ghi rõ vai trò trước chấm, không đổi vai trò vì kết quả thuận lợi.

- So trên cùng người và cùng mốc đủ điều kiện cho cặp phương pháp. Đồng thời báo độ phủ, tức tỷ lệ mốc tạo được đầu vào và dự đoán hợp lệ, trên toàn bộ mốc đủ nhãn/thời gian; không giấu mốc bị mất.
- Báo số phát hiện/bỏ sót chậm, số báo nhầm/nhận đúng không chậm, tỷ lệ theo từng người và kết quả mới chuyển chậm. Không coi hàng nghìn cửa sổ là hàng nghìn người.
- Đề xuất chỉ số chính là **BA cân theo người**: trung bình tỷ lệ phát hiện chậm của các người có nhãn chậm, trung bình tỷ lệ nhận đúng không chậm của các người có nhãn không chậm, rồi lấy trung bình hai giá trị. Người chỉ có một lớp vẫn đóng góp phần quan sát được. Cần khóa chỉ số trước chấm; chưa tính trong lượt này.
- Kèm BA gộp theo mốc để đối chiếu báo cáo nguồn và **AUC**, chỉ số xếp hạng hai lớp. AUC 0,67 không có nghĩa phát hiện đúng 67% sự kiện. Số đo ở các điều kiện khác nhau không tự so ngang được.
- Ước lượng khoảng bất định 95% bằng 10.000 lần lấy mẫu lại nguyên người, giữ mọi phiên/mốc của họ; dùng cùng lượt lấy mẫu cho các phương pháp. Giá trị khởi tạo `20261210` chỉ giúp lặp lại phép tính. Báo lượt thiếu một lớp và giới hạn do ít người; bước này không học lại mô hình.
- Nếu có nhiều kết luận thống kê ngoài phép so chính, khóa nhóm phép so và cách điều chỉnh trước chấm. Không thử hết rồi chỉ báo dòng có lợi.
- Khoảng chênh chứa 0 nghĩa là chưa phân biệt chắc chắn, không chứng minh tương đương. Mức tăng phải đọc cùng báo nhầm, độ phủ và sự khác nhau giữa người.
- Nếu chấm phiên dài hơn dữ liệu nguồn, báo riêng phần 0–10 phút và sau 10 phút nếu có dữ liệu. Không giả định mô hình đã được xác nhận trên cả phiên dài.
- Tỷ lệ báo nhầm trên cửa sổ PVT không tự chuyển thành cảnh báo mỗi giờ. KSS thưa cũng không cho phép tính báo nhầm thật mỗi giờ hay thời điểm bắt đầu buồn ngủ.

## 7. Các hướng giữ để tham khảo, không lên lịch UL-DD

| Hướng đã có trong kế hoạch rộng | Trạng thái sau thu gọn |
|---|---|
| KSS K0/K1: 120 giây cố định và học cửa sổ trượt | Đã có bản xuất, nhưng không còn là phép so chính mặc định |
| Phong K2/K3: 8 phút không/có thầy | Không còn phép so phụ mặc định |
| Các thầy, RBF, tỷ trọng, cách xáo, EEG 120 giây và thay nhãn trong báo cáo chẩn đoán | Dùng giúp chọn/giải thích; chỉ giữ đối chứng liên quan trực tiếp đến đóng góp được chọn |
| O tương lai và sự kiện mắt | Đã có thử nghiệm riêng; không tự đưa sang bộ mới |
| KSS tương lai | Chưa học; ngoài phạm vi, không phải công việc còn thiếu của lượt này |

Nguồn trạng thái: [KSS cửa sổ trượt](../../outputs/kss_rolling_runtime_20261209_run01/KET_QUA_VA_CACH_DUNG.md), [Phong quan sát dài](../../outputs/phong_long_context_20261209_side01/KET_LUAN_DE_XUAT.md), [O và nhãn mắt](../../outputs/forecast120_label_rescue_20261209_run02/BAO_CAO_KET_QUA.md). O do người quan sát chấm khác KSS do người trong video tự báo; dùng O hỗ trợ một mô hình PVT cũng không biến nó thành mô hình KSS tương lai.

## 8. Tệp kế hoạch và bằng chứng

- [protocol_draft.json](protocol_draft.json): phạm vi, các vai trò chưa gán cấu hình, điều kiện nhãn và các bước chưa thực hiện. Mọi nhánh đều chưa được bật chạy.
- [source_evidence.json](source_evidence.json): dấu kiểm nguồn giữ nguyên, phạm vi sửa và kết quả kiểm tài liệu.
- [public_source_snapshot.json](public_source_snapshot.json): thông tin UL-DD công khai đã lưu; không phải danh mục gói đã nhận.

Các tệp thực hiện như `method_selection.json`, `data_inventory.json`, `participant_split.json`, `label_contract.json`, `model_registry_locked.json`, `protocol_locked.json`, dự đoán và báo cáo UL-DD **chưa được tạo**. Không điền giả mô hình đã chọn, PVT đã có hoặc đủ 19 người để đi tiếp.
