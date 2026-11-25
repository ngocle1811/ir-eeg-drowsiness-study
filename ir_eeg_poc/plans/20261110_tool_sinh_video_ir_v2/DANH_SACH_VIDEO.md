# Danh sách tình huống đã rà lại

P0: lô đầu; P1: lượt sau nếu thiếu; P2: theo lỗi thực; P3: hoãn. Không sinh toàn bộ bảng.

`generate_after_reference`: sinh sau có tham chiếu hợp lệ; `real_capture_first`: cần mẫu thật để xác định hiện tượng; `local_transform`: biến đổi có kiểm soát bằng mã; `defer`: để sau.

| Mã | Tình huống | Ưu tiên | Cách tạo | Quy tắc xem |
|---|---|---|---|---|
| E01 | Mắt mở, chớp tự nhiên | P0_pilot | generate_after_reference | Mắt mở/chớp thường, đối chứng cho E05–E07. |
| E02 | Một lần chớp ngắn | P1_next | generate_after_reference | Không kéo một chớp thường thành nhắm kéo dài. |
| E03 | Chớp liên tiếp | P1_next | generate_after_reference | Kiểm số lần và mở lại giữa các lần; không suy buồn ngủ. |
| E04 | Khép và mở chậm | P1_next | generate_after_reference | Diễn biến mí chậm, chưa phải KSS. |
| E05 | Một lần nhắm khoảng một giây | P0_pilot | generate_after_reference | Mốc thực do video quyết định; đối chiếu E01/E02. |
| E06 | Một lần nhắm khoảng hai giây | P1_next | generate_after_reference | Nhắm lâu mà không rũ đầu. |
| E07 | Hai lần nhắm có mở lại | P2_as_needed | generate_after_reference | Không nối hai sự kiện thành một. |
| E08 | Mắt mở hẹp | P1_next | generate_after_reference | Phân biệt mở hẹp và khép, có thể không rõ sau thu nhỏ. |
| E09 | Nheo mắt | P1_next | generate_after_reference | Nheo khác nhắm; quan sát từng mắt. |
| E10 | Nháy một mắt | P2_as_needed | generate_after_reference | Cần xác minh bên thực; không mặc định cả hai khép. |
| M01 | Há miệng ngắn | P2_as_needed | generate_after_reference | Há đơn thuần đối chứng ngáp. |
| M02 | Nói bình thường | P0_pilot | generate_after_reference | Nói không mặc định ngáp. |
| M03 | Cười | P2_as_needed | generate_after_reference | Cười/nheo không mặc định ngáp/nhắm. |
| M04 | Nhai | P2_as_needed | generate_after_reference | Chuyển động hàm thường. |
| M05 | Diễn động tác giống ngáp | P0_pilot | generate_after_reference | Diễn giống ngáp, không chứng minh buồn ngủ thật. |
| M06 | Động tác giống ngáp khi đầu nghiêng | P2_as_needed | generate_after_reference | Ngáp ở góc khác; cần đối chứng nói cùng góc. |
| H01 | Quay trái, mắt mở | P1_next | generate_after_reference | Quay đầu bình thường, không gán gật. |
| H02 | Quay phải, mắt mở | P1_next | generate_after_reference | Đối chứng hướng ngược H01. |
| H03 | Hạ cằm nhìn xuống | P0_pilot | generate_after_reference | Hạ cằm không mặc định rũ. |
| H04 | Ngẩng lên | P2_as_needed | generate_after_reference | Ngẩng/góc camera không thành buồn ngủ. |
| H05 | Nghiêng đầu sang vai | P2_as_needed | generate_after_reference | Tách nghiêng với cúi. |
| H06 | Gật chủ động, mắt mở | P2_as_needed | generate_after_reference | Đối chứng gật có chủ ý; không đo nguyên nhân thật. |
| H07 | Hạ cằm đồng thời nhắm chủ động | P0_pilot | generate_after_reference | Kết hợp chuyển động và nhắm chưa xác nhận buồn ngủ. |
| H08 | Diễn chuyển động đầu rũ rồi nâng lại | P3_defer | defer | Giữ thử hình thái sau; không nhận là gật do buồn ngủ hoặc nhãn O2. |
| Q01 | Tay che mắt | P1_next | generate_after_reference | Trong lúc che: không quan sát, không nhắm mặc định. |
| Q02 | Tay che miệng | P2_as_needed | generate_after_reference | Mất quan sát miệng. |
| Q03 | Phản xạ kính dưới điều kiện IR đã quan sát | P1_next | real_capture_first | Kính và phản xạ phải có mẫu IR thật; không mặc định đốm lóa luôn xuất hiện hay che hết mắt. |
| Q04 | Kính làm giảm nhìn rõ mắt trên đúng camera NoIR | P2_as_needed | real_capture_first | Kính tối ngoài ánh sáng thường không bảo đảm đục với NIR. Chỉ gán mất quan sát khi video thật cho thấy. |
| Q05 | Tín hiệu IR thấp hoặc thiếu chiếu sáng hữu ích | P2_as_needed | real_capture_first | Thay phòng tối bằng tín hiệu ảnh đã đo. Phòng tối với đèn IR vẫn có thể cho mắt rõ. |
| Q06 | Nguồn sáng gây lệch phơi sáng/giảm nhìn rõ | P2_as_needed | real_capture_first | Chỉ dùng nếu nguồn camera đích có lỗi này; không suy từ ngược sáng RGB sang mọi NIR. |
| Q07 | Mặt ra khỏi khung một phần | P2_as_needed | generate_after_reference | Không có mắt trong ảnh không nghĩa là mắt nhắm. |
| Q08 | Rung ảnh giả lập có tham số | P2_as_needed | local_transform | Dùng dịch/chuyển khung có tọa độ, không gọi AI mặc định. Ghi biên crop và sai khác với rung vật lý. |
| Q09 | Quay đầu có nhòe chuyển động | P1_next | generate_after_reference | Nhòe khác nhắm. |
| Q10 | Mặt nhỏ/thiếu chi tiết ở ảnh đầu vào | P1_next | local_transform | Giảm kích thước có ghi phép biến đổi; không gọi đó là mô phỏng đầy đủ camera xa. Đo lại mắt sau crop. |
| C01 | Nói trong lúc một lần nhắm | P2_as_needed | generate_after_reference | Tách nhãn miệng và mắt độc lập. |
| C02 | Ngáp diễn cùng nhắm mắt | P2_as_needed | generate_after_reference | Hai biểu hiện có thể trùng thời gian, không tự là O2. |
| C03 | Quay đầu và chớp ngắn | P2_as_needed | generate_after_reference | Ca dễ bị nhầm do góc + chớp. |
| C04 | Chuỗi động tác diễn để kiểm công cụ | P3_defer | defer | Không dùng làm đáp án cảnh báo sớm/O2/KSS; không nối các clip rời thành diễn biến thật. |
| C05 | Nhắm ở cuối clip | P2_as_needed | generate_after_reference | Sự kiện chưa có kết thúc quan sát; không bịa offset. |
| C06 | Nhắm sẵn lúc bắt đầu rồi mở | P2_as_needed | generate_after_reference | Sự kiện thiếu bắt đầu; không dùng kiểm báo trước. |
| I01 | Vùng mặt/mi bị cháy sáng do điều kiện IR | P2_as_needed | real_capture_first | Dựa vùng cháy thật; vùng không còn chi tiết giữ unknown. Không coi mọi mặt sáng là cháy. |
| I02 | Bóng hoặc mặt tối một bên dưới nguồn IR | P2_as_needed | real_capture_first | Chấm khả năng nhìn từng mắt độc lập. Tách mắt bị khuất do góc và thiếu sáng. |
| I03 | Chuyển mức phơi sáng/sắc ảnh khi điều kiện đổi | P2_as_needed | real_capture_first | Chỉ khi có mẫu camera đích; tách sáng thay đổi và chuyển động mí, không gọi đổi sáng là chớp mắt. |
| I04 | Mất/lặp khung và giật luồng video giả lập | P2_as_needed | local_transform | Tạo theo thời gian bằng mã, giữ gap mask; không biến nội suy thành ảnh đã quan sát hoặc suy thời gian nhắm qua đoạn mất. |
