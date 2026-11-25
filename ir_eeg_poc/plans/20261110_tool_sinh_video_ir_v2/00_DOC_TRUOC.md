# Phương án tool sinh video tham chiếu IR — bản 2

Ngày 10/11/2026 (UTC+7). Người dùng xác nhận dùng **Gemini Omni 1.2 Flash trong Google Flow**. Đây là gói thiết kế để giao Codex xây tool, chưa phải tool đã chạy và chưa có video mới được sinh.

**Cập nhật phần cứng từ người dùng:** camera đích là **OV5647 NoIR**, chưa có video quay từ camera này. Chưa biết hãng module, ống kính, đèn IR, bộ lọc bổ sung hay cấu hình xử lý ảnh. Không cần chờ những thông tin này để viết phần mềm cục bộ; cần có trước khi chốt rằng dữ liệu sinh giống camera đích.

## Việc làm trước mắt

1. Giao [PROMPT_XAY_TOOL.md](PROMPT_XAY_TOOL.md) cho Codex trong `D:\test_cam`.
2. Làm phần chạy cục bộ trước: đọc hàng đợi, trích ảnh thật, ghép prompt, nhập video, xem/duyệt và xuất danh mục. Không cần khóa API để làm phần này.
3. Giữ Omni 1.2 Flash đang dùng. Tạo nhánh điều khiển Flow để tận dụng credit hiện có, đồng thời thiết kế chỗ cắm Gemini API để thay đường gửi mà không đổi dữ liệu.
4. Thử 8 clip so cách tạo, sau đó mới chạy lô 12 clip có đối chứng. Hai lô tách nhau: tối đa 20 đầu ra dự kiến trước thử lại, không phải 20 video đã có.
5. Làm 02 và 03 song song với phần chuẩn bị 04. Chỉ đưa video sinh vào học sau khi đã duyệt và kiểm đúng ảnh đầu vào mô hình ở 05.

**Lựa chọn đề xuất:** video thật → ảnh tham chiếu + hồ sơ camera → prompt động tác → Omni trong Flow → kiểm kỹ thuật → AI nhận xét → người duyệt → đề xuất nhóm dữ liệu. Dùng API đánh giá là tùy chọn, tách riêng đường sinh. Skill giúp Codex làm đúng quy trình; chương trình chịu trách nhiệm hàng đợi, tệp và khôi phục tiến độ.

## 01–04 đang ở đâu?

Trạng thái mới đọc từ `../20261110_canh_bao_som/TASK_STATUS.csv` và `../../outputs/early_warning_01_20261110_run03/KET_QUA.md`:

| Kế hoạch | Đã có / việc tiếp theo | Có cần chờ xong để xây 04? |
|---|---|---|
| 01 — kiểm kê nhãn | Đã hoàn tất kiểm kê, còn thiếu dữ liệu; `training_ready=false`. Có 34 ô cần xem, tổng 170 giây mục tiêu, chưa cộng thời gian xem bối cảnh. | Không làm lại. Dùng kết quả và danh sách người/nguồn đã xác lập. |
| 02 — công cụ duyệt | Chưa hoàn thành; cần lưu nhận xét, mốc đề xuất và quyết định thật ổn định. | Xây song song; 04 tái dùng cách lưu/duyệt, không tự coi AI là người chấm. |
| 03 — người thật và chất lượng | Chưa hoàn thành; cần thêm người và ảnh từ camera đích. | Chuẩn bị 04 song song, cập nhật tham chiếu khi có dữ liệu mới. Không thay phần thiếu O2 thật bằng video sinh. |
| 04 — sinh và duyệt | Bản này sửa thiết kế, chưa thực thi sinh. | Xây công cụ và chạy cục bộ ngay; sinh từ nguồn đủ điều kiện và mở rộng sau lô thử. |

Không cần hoàn tất hết 03 mới viết tool. Trước khi dùng ảnh thật làm đầu vào dịch vụ phải biết nguồn, phạm vi được dùng, nhóm người và quyền gửi ảnh đó. Trước huấn luyện cần thêm kiểm của 05; việc có nhiều clip sinh không tự làm `training_ready` thành true.

## Phương án nào phù hợp hơn?

| Phương án | Điểm mạnh | Giới hạn | Quyết định |
|---|---|---|---|
| Chỉ prompt mô tả IR | Không cần ảnh tải lên | Khó giữ độ sáng, kích thước mặt, góc và nền sát nguồn | Làm đối chứng nhỏ, không mặc định là đường chính |
| Ảnh thật làm khung đầu hoặc tham chiếu | Giữ bố cục và đặc điểm hình ảnh tốt hơn về mặt thiết kế | Vẫn có thể sai mí mắt/chuyển động; không bảo đảm giữ danh tính | Đường chính cần kiểm bằng lô so sánh |
| Ảnh + video động tác ngắn | Bổ sung nhịp chuyển động mà ảnh tĩnh không có | Tốn chuẩn bị; có thể sao chép nhân vật/động tác không mong muốn | Thử thêm chỉ khi đường dùng ảnh chưa đạt |
| Biến đổi có kiểm soát trên video thật | Rẻ, biết chính xác đã làm thay đổi gì | Không tạo được người/sự kiện sinh lý mới; chỉ mô phỏng lỗi đã định nghĩa | Dùng cho nén, giảm kích thước, mất khung và rung giả lập |
| Thu từ camera IR đích | Kiểm trực tiếp cảm biến, kính, ánh sáng và chuyển động | Cần phần cứng và người tham gia | Là nguồn quyết định độ phù hợp cuối cùng |

Đây là đánh giá thiết kế, chưa có số chứng minh đường dùng ảnh thắng trên dữ liệu của bạn. Cần đo **chi phí trên clip dùng được**, tỷ lệ đúng động tác, giữ phong cách camera và số phút người phải xem lại.

## Trích ảnh thật như thế nào?

Không chụp cả cửa sổ trình phát. Giải mã video và lưu khung PNG ở kích thước nguồn, không tăng nét, không đổi sáng. Ghi tệp nguồn, mã băm SHA-256 (mã kiểm tra nội dung tệp), số thứ tự khung, thời gian trình chiếu và thời gian thí nghiệm nếu có ánh xạ.

Kho đang có là `../../data/DROZY/videos_i8/`. README của dữ liệu mô tả video cường độ hồng ngoại gần (NIR — near-infrared) đã mã hóa 8-bit, từ Kinect v2. Đây không phải ảnh nhiệt đo nhiệt độ. Trong ảnh đã xem, nền tối, vùng mặt/thân sáng hơn; không giống cảnh cabin màu ban ngày ở prompt cũ. Chưa xác nhận camera phần cứng đích giống Kinect.

**OV5647 NoIR cần hồ sơ riêng.** NoIR nghĩa là không có bộ lọc chặn hồng ngoại; camera có thể thu cả ánh sáng nhìn thấy và hồng ngoại. Trong tối cần nguồn chiếu phù hợp, không tự nhìn rõ chỉ nhờ tên NoIR. Ảnh đầu ra có thể có màu/sắc ám tùy ánh sáng và xử lý cân bằng trắng, không mặc định là ảnh xám như DROZY. Tool phải có `appearance_mode=drozy_nir_proxy|ov5647_noir_measured`, `channel_policy=preserve_source|pipeline_grayscale`, cùng thông số ánh sáng/đèn/ống kính/phơi sáng/cân bằng trắng nếu biết. Chuyển sang xám để đưa vào mô hình là một bước xử lý có phiên bản, không phải bằng chứng về cảm biến. [Tài liệu camera Raspberry Pi](https://www.raspberrypi.com/documentation/accessories/camera.html), [cấu hình xử lý ảnh NoIR](https://www.raspberrypi.com/documentation/accessories/camera-software.html).

Khi camera sẵn sàng, đề xuất thu 6 đoạn × 20 giây = 120 giây mỗi người: ba điều kiện thực có thể tạo (ánh sáng thường; ít sáng với đèn IR; ánh sáng hỗn hợp) × hai góc lắp dự định. Mỗi đoạn có mắt mở/chớp, nhìn xuống/quay đầu và vài cử động miệng bình thường; không yêu cầu cố buồn ngủ. Nếu không có đèn/góc thứ hai thì ghi thiếu, không giả vờ đã thu đủ. Thu thêm kính nếu sẽ dùng thực tế. Đây là lô hiệu chỉnh hình ảnh ban đầu, không phải số người đủ chứng minh mô hình. Giữ video gốc và metadata; đo lại kích thước mắt, độ nhòe, phản xạ và dải sáng. Chưa thu thì lô sinh chỉ mang nhãn `drozy_nir_proxy`, chưa mang `ov5647_matched`.

Với DROZY, giây MP4 có thể khác giây thí nghiệm. Ví dụ báo cáo 01: khung cuối S01 ở 633,067 giây MP4 tương ứng 599,950 giây nguồn. Tool phải dùng bản đồ thời gian, không thay bằng số khung chia tốc độ khung danh nghĩa. Ảnh tham chiếu không tự có nhãn mắt chỉ vì được trích từ một đoạn O0/O1/O2.

Mỗi hồ sơ camera nên có: kích thước và tỷ lệ khung; kích thước mặt/mắt trong ảnh; hướng máy; độ sáng mặt so với nền; vùng cháy sáng; bóng; phản xạ kính; độ nhòe; cách cắt ảnh đưa vào mô hình. Thông số chưa biết, gồm bước sóng đèn 850/940 nm, phải để trống. Không suy bước sóng từ ảnh xám.

Tách ba vai trò tham chiếu: **bố cục/ánh sáng**, **nhân vật**, **động tác**. Nếu lấy ảnh người thật làm khung đầu thì coi mọi clip phái sinh cùng nhóm người đó; câu prompt “nhân vật hư cấu” không xóa quan hệ nguồn. Kể cả dùng ảnh để tham khảo phong cách, vẫn lưu quan hệ nguồn và áp dụng chia nhóm bảo thủ. Có nhiều người nguồn thì giữ cả tập nguồn; không trộn người học và người giữ lại.

Ảnh trích minh họa trong `reference_demo/` chỉ dùng kiểm cục bộ, chưa xác nhận quyền tải lên dịch vụ, chưa duyệt làm tham chiếu sinh. Chưa có video từ đúng camera đích được xác nhận trong lượt này. Không dùng bộ kiểm tra cuối hoặc người được giữ lại trong lượt chia đang chạy để chọn prompt/ảnh.

## Sửa thư viện 240 yêu cầu ra sao?

Giữ bản cũ làm lịch sử. [SCENARIOS_IR_V2.csv](SCENARIOS_IR_V2.csv) là bảng ưu tiên mới: **40 tình huống cũ được rà lại + 4 tình huống IR/chất lượng bổ sung**, mỗi dòng có cách tạo, đối chứng và điều kiện duyệt. Không nhân máy móc 44 × 6.

- Giữ nhóm mắt, miệng, đầu và các cặp dễ nhầm. Bắt đầu E01/E05, H03/H07, M02/M05.
- Thay sáu cấu hình trộn sẵn giới/tuổi/góc/ánh sáng bằng hồ sơ camera và nhóm tham chiếu độc lập. Hai hồ sơ đầu chỉ là vị trí chờ điền dữ liệu thật, không giả định đã có hai camera/người hợp lệ.
- Q04: kính tối trong ánh sáng thường không bảo đảm che mắt trong NIR; quyết định từ video IR thật.
- Q05: thay “phòng tối” bằng mức tín hiệu IR thấp đã quan sát; phòng tối vẫn có thể nhìn rõ nếu đèn IR hoạt động.
- Q06 và I01–I03: lóa, bóng hoặc thay đổi phơi sáng phải có nguồn chứng minh trên camera đích; không mặc định mọi cam IR cùng phản ứng.
- Q08/Q10/I04: ưu tiên biến đổi bằng mã để mô phỏng rung, giảm chi tiết và lỗi luồng hình; luôn đánh dấu giả lập. Không nhờ AI vẽ mới lỗi truyền khung.
- H08/C04 giữ ở lượt sau: mô phỏng chuyển động/chạy thử công cụ, không là dữ liệu chứng minh buồn ngủ hay dự báo sớm.

Một video có thể dùng cho mắt nhưng không dùng cho miệng. Đề xuất nhóm theo từng vùng/thời đoạn. Nếu yêu cầu nhắm 1 giây nhưng quan sát chỉ chớp nhanh, giữ prompt gốc, đề xuất chuyển nhóm và để yêu cầu nhắm 1 giây vẫn thiếu. Nhãn quan sát cần duyệt, không lấy trực tiếp từ prompt.

## Lô thử và tiêu chí đi tiếp

**Lô A — 8 đầu ra:** E01 và E05 × 2 đường (chỉ chữ / một ảnh tham chiếu) × 2 lần tạo mỗi ô. Cùng hồ sơ camera, cùng thời lượng 8 giây, 720p và model. Đường chỉ chữ nhận mô tả hồ sơ, không nhận ảnh. Hai lần sinh chỉ là thăm dò độ biến thiên; không phải hai người độc lập. Thứ tự so sánh xen kẽ, người duyệt không xem tên phương pháp trước khi chấm nếu có thể. Không ép cùng seed (số khởi tạo ngẫu nhiên) nếu dịch vụ không hỗ trợ.

Chấm riêng từng clip: đúng động tác; giữ bố cục/tông sáng; giải phẫu; độ đọc được mắt/miệng sau đúng phép cắt; chuyển động và mốc đo được. Không lấy tổng điểm đẹp để bù lỗi động tác. Chọn đường có đủ cả E01/E05 hợp lệ, không lỗi nghiêm trọng, và chi phí/thời gian duyệt phù hợp. Nếu cả hai không đạt, sửa tham chiếu/prompt rồi thử lại có giới hạn; chưa sinh tiếp lô B. Nếu chỉ một đường đạt, chọn đường đó; nếu ngang nhau thì ưu tiên ít chi phí và ít thao tác hơn. Tám clip không chứng minh độ tin cậy thống kê.

**Lô B — 12 đầu ra:** sáu hành động trên × hai nhóm tham chiếu hợp lệ, dùng đường đã chọn ở A. Không trộn A vào B để báo số lượng đẹp. Chỉ mở rộng khi mỗi nhóm có đủ ba cặp đối chứng đã duyệt, không còn lỗi nghiêm trọng, và ảnh đầu vào mô hình vẫn phù hợp. Nếu thiếu cặp, bổ sung đúng ô thiếu. Người dùng duyệt toàn bộ lô A/B; AI chỉ đề xuất. Sau này muốn tự duyệt phải đo riêng độ đúng/sai trên tập người duyệt và vẫn lấy mẫu kiểm, không dựa vào điểm tự tin của AI.

## Chi phí tham khảo tại ngày 10/11/2026

Theo [bảng credit Flow](https://support.google.com/flow/answer/16526234?hl=en), Omni Flash 1.2 ở 720p, tối đa 10 giây, dùng 3 credit/giây. Theo [công bố Google](https://blog.google/innovation-and-ai/technology/developers-tools/introducing-gemini-omni-1-2-flash/), API 720p khoảng 0,07 USD/giây đầu ra. Hai loại thanh toán tách riêng; không mặc định credit Flow đổi thành tiền API.

| Số đầu ra, mỗi clip 8 giây/720p | Flow, 24 credit/clip | API, khoảng 0,56 USD/clip |
|---|---:|---:|
| A: 8 | 192 | 4,48 USD |
| B: 12 | 288 | 6,72 USD |
| A+B: 20 | 480 | 11,20 USD |
| Nếu mỗi đầu ra có thêm một lần thử lại: tối đa 40 | 960 | 22,40 USD |

Đây là ước lượng số đầu ra tính phí, không phải bảo đảm 20 clip đạt. Chưa tính ảnh tham chiếu tạo thêm, đầu vào API, AI chấm, lưu trữ, thuế hoặc thay đổi giá. Một yêu cầu trả hai video có thể tốn hai lần sinh; đặt số đầu ra mong muốn bằng 1 và đọc báo giá thật trước chạy. Không đổi sang 15 giây chỉ vì model hỗ trợ: ở 720p Flow, 15 giây hiện là 60 credit, so với 24 cho 8 giây. Nâng độ phân giải không chứng minh khôi phục được chi tiết mí mắt đã thiếu.

Ví dụ giả định tỷ lệ đạt p=60%: 12 clip đạt cần kỳ vọng 12/0,6=20 lần sinh, tức 480 credit hoặc khoảng 11,20 USD đầu ra. Đây là dự toán với p giả định, không phải kết quả đã đo. Tool phải hiển thị cả chi phí đã dùng, đang giữ chỗ và còn lại; hết trần thì dừng, không vòng lặp sửa/sinh vô hạn.

## Bộ bàn giao

- `PROMPT_XAY_TOOL.md`: prompt đầy đủ để Codex triển khai.
- `SCENARIOS_IR_V2.csv` / `.json`: 44 tình huống đã rà lại, chưa phải nhãn.
- [DANH_SACH_VIDEO.md](DANH_SACH_VIDEO.md): cùng danh sách ở dạng bảng dễ đọc.
- `QUEUE_PILOT_20.csv`: 8 yêu cầu so đường sinh + 12 yêu cầu có đối chứng, đang chờ tham chiếu/quyết định.
- `PROMPT_VIDEO_IR_TEMPLATE.txt` và `prompts_pilot/`: mẫu prompt và 12 prompt có biến cần điền; chưa sẵn sàng gửi khi còn `{{...}}`.
- `reference_demo/`: khung PNG trích nguyên kích thước và sổ nguồn cục bộ; không gửi ra ngoài.
- `verification.json`: kiểm cấu trúc gói, số lượng và dấu băm nguồn; không là kiểm chất lượng video sinh.

Nguồn tính năng: [cách tạo video và gắn tham chiếu trong Flow](https://support.google.com/flow/answer/16353334?hl=en), [Omni 1.2 Flash](https://blog.google/innovation-and-ai/technology/developers-tools/introducing-gemini-omni-1-2-flash/), [giá/credit Flow](https://support.google.com/flow/answer/16526234?hl=en). Tính năng model không bảo đảm tài khoản/giao diện/API có cùng mọi lựa chọn. Khi xây adapter phải kiểm khả năng đang có; chưa xác minh endpoint API cụ thể trong gói thiết kế này.

## Từ cần hiểu

- **API:** cách chương trình gửi yêu cầu trực tiếp đến dịch vụ. **Adapter:** phần mã nối chương trình với một dịch vụ hoặc trình duyệt.
- **Skill:** hướng dẫn và tài nguyên để Codex thực hiện một việc theo quy trình; không tự là chương trình chạy nền.
- **Pilot/lô thử:** chạy ít mẫu để tìm lỗi quy trình trước khi mở rộng; không là cỡ mẫu đủ chứng minh chất lượng mô hình.
- **Prompt:** câu lệnh gửi AI. **Manifest/danh mục:** bảng liên kết tệp, nguồn, mốc và trạng thái; không mặc định là bảng nhãn đã duyệt.
- **O2:** mức biểu hiện mạnh do người quan sát chấm theo hướng dẫn hiện hành. **KSS:** thang buồn ngủ người tham gia tự báo; không suy từ video sinh.
- **Khung hình/frame:** một ảnh trong video. **Timestamp:** mốc thời gian của ảnh/sự kiện; giây của tệp phát và giây thí nghiệm có thể khác nhau.
- **Proxy:** nguồn thay thế để thử bước kỹ thuật, chưa chứng minh giống thiết bị đích. **Credit:** đơn vị sử dụng trong Flow, không phải số USD.

## Kết quả xem minh họa

Đã xem bốn ảnh trích ở `reference_demo/CONTACT_LOCAL_ONLY.png`: ảnh giữ nền tối, tương phản vùng mặt/thân và hình dạng nguồn; hai ảnh mỗi phiên chỉ cách nhau khoảng một giây. Phiên S06 có tư thế đầu ngẩng, không nên tự chọn làm khung đầu cho mọi động tác. Đây là minh họa trích ảnh và ánh xạ thời gian, chưa phải bộ tham chiếu đã được duyệt hoặc đủ đa dạng. Tool cần tìm thêm ứng viên đúng tư thế và kiểm mắt/miệng trước dùng.
