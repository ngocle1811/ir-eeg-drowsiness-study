# Bộ prompt sinh video — Dán từng clip, không sinh cả câu chuyện

Đã soạn **40 tình huống × 6 cấu hình = 240 prompt hoàn chỉnh**, chưa gửi dịch vụ. Đây là phạm vi bao phủ thực hành cho bài toán hiện tại, không tuyên bố bao phủ mọi tình huống lái xe có thể có. Prompt tiếng Anh, tiêu đề và hướng dẫn tiếng Việt. Các câu lệnh là nội dung tự soạn, không phải kết quả dịch vụ đã chạy.

## Dùng ngay

1. Mở [trang sao chép](XEM_KE_HOACH.html), chọn tình huống và cấu hình, bấm sao chép.
2. Trong Google Flow hoặc công cụ tương tự, chọn tạo **video**, dán một prompt, đặt khoảng 8 giây nếu được hỗ trợ. Nếu công cụ cho thời lượng khác, ghi thời lượng thực; không dùng con số yêu cầu làm mốc nhãn.
3. Giữ một cảnh liên tục, camera và giải phẫu ổn định. Có thể dùng ảnh tham chiếu nhân vật hư cấu nếu công cụ hỗ trợ. Với ảnh đầu vào đã xác định khung, ưu tiên mô tả động tác trong prompt và bảo đảm ảnh tham chiếu đúng cấu hình; không thêm chỉ dẫn trái nhau.
4. Tải bản gốc, đặt tên theo mã yêu cầu và số lần thử: `E05-V01_attempt01.mp4`. Giữ mọi lần sinh lại trong cùng nhóm nguồn và ghi quan hệ lần trước.
5. Đưa qua kiểm video và công cụ duyệt: bạn nhận xét, máy đề xuất mốc; chưa duyệt không đưa vào học.

Google hướng dẫn Flow có các cách tạo từ văn bản, ảnh tham chiếu và khung đầu/cuối; tùy mô hình/tài khoản mà tính năng khác nhau. Kiểm lựa chọn đang hiện trong giao diện thay vì giả định mọi cấu hình có sẵn. [Hướng dẫn Flow](https://support.google.com/flow/answer/16353334?hl=en). Hướng dẫn Veo nhấn mạnh việc nêu rõ chủ thể, hành động, khung hình và ánh sáng; các prompt ở đây triển khai các thành phần đó cho cảnh quan sát. [Hướng dẫn Veo](https://deepmind.google/models/veo/prompt-guide/).

## Lô đầu và mở rộng

[Lô thử 12](LO_THU_12.md) gồm E01/E05, H03/H07, M02/M05 ở V01/V02: mở–nhắm; hạ cằm mắt mở–nhắm; nói–ngáp diễn. Chỉ khi clip có thể duyệt được mới mở rộng. Không cần sinh toàn bộ 240 ngay; chọn lỗi cần bù. Số lượng này là thư viện, không là bằng chứng cỡ mẫu đủ.

Lượt sau ghép các đối chứng trong cùng nhân vật/góc. Khi thay kính/ánh sáng/camera hãy giữ cả hai trạng thái, không chỉ làm ca dương khó hơn ca âm. Bộ 40×6 đã lặp mọi tình huống ở mọi cấu hình; có thể thêm biến thể nếu kiểm thực phát hiện khoảng trống. Giữ mã phiên bản mới.

## Các tình huống

| Mã | Nhóm | Tình huống | Cần kiểm sau sinh |
|---|---|---|---|
| E01 | Mắt | Mắt mở, chớp tự nhiên | Mắt mở/chớp thường, đối chứng cho E05–E07. |
| E02 | Mắt | Một lần chớp ngắn | Không kéo một chớp thường thành nhắm kéo dài. |
| E03 | Mắt | Chớp liên tiếp | Kiểm số lần và mở lại giữa các lần; không suy buồn ngủ. |
| E04 | Mắt | Khép và mở chậm | Diễn biến mí chậm, chưa phải KSS. |
| E05 | Mắt | Một lần nhắm khoảng một giây | Mốc thực do video quyết định; đối chiếu E01/E02. |
| E06 | Mắt | Một lần nhắm khoảng hai giây | Nhắm lâu mà không rũ đầu. |
| E07 | Mắt | Hai lần nhắm có mở lại | Không nối hai sự kiện thành một. |
| E08 | Mắt | Mắt mở hẹp | Phân biệt mở hẹp và khép, có thể không rõ sau thu nhỏ. |
| E09 | Mắt | Nheo mắt | Nheo khác nhắm; quan sát từng mắt. |
| E10 | Mắt | Nháy một mắt | Cần xác minh bên thực; không mặc định cả hai khép. |
| M01 | Miệng | Há miệng ngắn | Há đơn thuần đối chứng ngáp. |
| M02 | Miệng | Nói bình thường | Nói không mặc định ngáp. |
| M03 | Miệng | Cười | Cười/nheo không mặc định ngáp/nhắm. |
| M04 | Miệng | Nhai | Chuyển động hàm thường. |
| M05 | Miệng | Diễn động tác giống ngáp | Diễn giống ngáp, không chứng minh buồn ngủ thật. |
| M06 | Miệng | Động tác giống ngáp khi đầu nghiêng | Ngáp ở góc khác; cần đối chứng nói cùng góc. |
| H01 | Đầu | Quay trái, mắt mở | Quay đầu bình thường, không gán gật. |
| H02 | Đầu | Quay phải, mắt mở | Đối chứng hướng ngược H01. |
| H03 | Đầu | Hạ cằm nhìn xuống | Hạ cằm không mặc định rũ. |
| H04 | Đầu | Ngẩng lên | Ngẩng/góc camera không thành buồn ngủ. |
| H05 | Đầu | Nghiêng đầu sang vai | Tách nghiêng với cúi. |
| H06 | Đầu | Gật chủ động, mắt mở | Đối chứng gật có chủ ý; không đo nguyên nhân thật. |
| H07 | Đầu | Hạ cằm đồng thời nhắm chủ động | Kết hợp chuyển động và nhắm chưa xác nhận buồn ngủ. |
| H08 | Đầu | Diễn chuyển động đầu rũ rồi nâng lại | Chỉ hình thái mô phỏng; không là mẫu gật buồn ngủ thật. |
| Q01 | Chất lượng | Tay che mắt | Trong lúc che: không quan sát, không nhắm mặc định. |
| Q02 | Chất lượng | Tay che miệng | Mất quan sát miệng. |
| Q03 | Chất lượng | Phản xạ kính | Lóa làm khó nhìn khác nhắm. |
| Q04 | Chất lượng | Kính tối che mắt | Không cấp nhãn mắt chắc chắn qua kính tối. |
| Q05 | Chất lượng | Ánh sáng rất yếu | Giảm sáng làm mất thông tin. |
| Q06 | Chất lượng | Ngược sáng | Kiểm chất lượng, không ép đoán trạng thái. |
| Q07 | Chất lượng | Mặt ra khỏi khung một phần | Không có mắt trong ảnh không nghĩa là mắt nhắm. |
| Q08 | Chất lượng | Camera rung nhẹ, đầu ổn định | Chuyển động ảnh do camera, không gật đầu. |
| Q09 | Chất lượng | Quay đầu có nhòe chuyển động | Nhòe khác nhắm. |
| Q10 | Chất lượng | Khuôn mặt nhỏ trong khung | Ảnh mô hình có thể không đủ chi tiết dù video đẹp. |
| C01 | Kết hợp | Nói trong lúc một lần nhắm | Tách nhãn miệng và mắt độc lập. |
| C02 | Kết hợp | Ngáp diễn cùng nhắm mắt | Hai biểu hiện có thể trùng thời gian, không tự là O2. |
| C03 | Kết hợp | Quay đầu và chớp ngắn | Ca dễ bị nhầm do góc + chớp. |
| C04 | Kết hợp | Chuỗi diễn mở rồi nhắm lặp | Chỉ kiểm kỹ thuật diễn biến, không nhãn dự báo KSS/O2 thật. |
| C05 | Kết hợp | Nhắm ở cuối clip | Sự kiện chưa có kết thúc quan sát; không bịa offset. |
| C06 | Kết hợp | Nhắm sẵn lúc bắt đầu rồi mở | Sự kiện thiếu bắt đầu; không dùng kiểm báo trước. |


## Sáu cấu hình

| Cấu hình | Nhân vật hư cấu | Camera | Ánh sáng |
|---|---|---|---|
| V01 | fictional adult woman, medium skin tone, short dark hair, no glasses | front-facing fixed camera approximately at eye level | even soft illumination |
| V02 | fictional middle-aged man, light skin tone, wavy hair, no glasses | fixed camera about 25 degrees to the person’s left | even soft illumination |
| V03 | fictional older woman, dark skin tone, short gray hair, clear-lens glasses | fixed camera about 25 degrees to the person’s right | even soft illumination with limited glare |
| V04 | fictional younger adult man, dark skin tone, short hair, clear-lens glasses | fixed camera about 15 degrees below eye level | even soft illumination with limited glare |
| V05 | fictional middle-aged woman, light skin tone, tied-back dark hair, no glasses | fixed camera about 15 degrees above eye level | dim but usable illumination |
| V06 | fictional older man, medium skin tone, gray hair, no glasses | fixed camera about 45 degrees to the person’s right | even soft illumination |


Đây là sáu cấu hình hư cấu phục vụ biến thiên hình ảnh, không phải sáu người thật được thu hoặc bảo đảm đại diện dân số. Text không bảo đảm giữ nguyên nhân vật giữa clip. Nếu danh tính trôi, ghi lỗi; nhóm nguồn bảo thủ vẫn giữ mọi clip dùng cùng tham chiếu/nhân vật ở một phía chia dữ liệu.

Các tình huống Q03/Q04 thay điều kiện kính trong cấu hình; Q05/Q06 thay điều kiện sáng; Q08 là ngoại lệ camera rung; Q10 là ngoại lệ mặt nhỏ. Không để các phần của prompt mâu thuẫn nhau.

## Những gì KHÔNG được tự ghi thành nhãn

- Không lấy “close for one second” làm bắt đầu/kết thúc thật. Đo từ video sau sinh bằng dấu thời gian khung.
- Không lấy lời yêu cầu “mắt mở” làm nhãn cho thời gian mắt bị che. Vùng không nhìn rõ giữ không quan sát.
- H08 chỉ mô phỏng hình thái đầu rũ, không là bằng chứng ngủ thật. C04 chỉ chuỗi diễn để thử công cụ, không chuỗi KSS/O thật. C05/C06 giữ sự kiện thiếu cuối/đầu; không bịa mốc ngoài file.
- Không sinh hoặc điền KSS thật. Không tự đổi mọi nhắm/ngáp thành O2. Nhãn biểu hiện sinh nếu duyệt vẫn mang nguồn tổng hợp, tách khỏi nhãn sinh lý.
- Không ghép 8 clip khác nhau thành một phút rồi gọi là diễn biến buồn ngủ tự nhiên. Nếu nối dài liên tục trong công cụ, giữ dòng nguồn, kiểm đường nối, và vẫn chỉ coi chuỗi là mô phỏng.
- Phong cách ảnh xám/IR-like không phải camera hồng ngoại thật. Không dùng sửa nét để thêm chi tiết mắt giả rồi coi như quan sát.

## Nhãn và sổ theo dõi

`GENERATION_QUEUE_240.csv` là hàng đợi yêu cầu. `templates/generation_ledger.csv` lưu từng lần sinh; `templates/clip_review.csv` lưu kết quả sau xem. Các ô nhãn đều để trống ban đầu. Người duyệt thực, mốc thực và quyền dùng nguồn phải được ghi theo dữ liệu thật, không điền sẵn “đạt”.

Giữ chất lượng ảnh gốc và ảnh cắt riêng. Có thể giữ phần hợp lệ của clip khi đã xác định khoảng; báo tỷ lệ thời gian bị loại, không ghi cả clip đạt. So thật với thật+sinh trên người thật giữ lại mới biết nguồn sinh có ích hay không.

## Bản văn bản đầy đủ theo tình huống

Dưới đây là 40 prompt cấu hình V01 để dán ngay. Năm cấu hình còn lại đều có văn bản đầy đủ trong `prompts/`, CSV và trang sao chép. Muốn một AI khác quản lý toàn bộ trường hợp, dùng [prompt tổng hợp](PROMPT_TONG_HOP_CHO_AI.txt) kèm hàng đợi CSV.

### E01 — Mắt mở, chớp tự nhiên

Lưu ý: Mắt mở/chớp thường, đối chứng cho E05–E07.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Keep the eyes visibly open most of the time with one or two ordinary brief blinks. Mouth relaxed, head steady. No sustained closure.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### E02 — Một lần chớp ngắn

Lưu ý: Không kéo một chớp thường thành nhắm kéo dài.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Keep the eyes open; make one brief natural bilateral blink near the middle, then immediately reopen. Do not hold the eyelids shut. Mouth relaxed.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### E03 — Chớp liên tiếp

Lưu ý: Kiểm số lần và mở lại giữa các lần; không suy buồn ngủ.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Start with eyes open; make three brief blinks separated by clearly visible reopenings in the middle portion, then remain open. Keep the head steady.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### E04 — Khép và mở chậm

Lưu ý: Diễn biến mí chậm, chưa phải KSS.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Begin with open eyes. In the middle portion slowly lower both upper eyelids, briefly close them, then slowly reopen. End with visibly open eyes.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### E05 — Một lần nhắm khoảng một giây

Lưu ý: Mốc thực do video quyết định; đối chiếu E01/E02.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Begin and end with eyes open. In the middle portion intentionally close both eyes for roughly one second and reopen fully. Head stays steady, mouth relaxed.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### E06 — Một lần nhắm khoảng hai giây

Lưu ý: Nhắm lâu mà không rũ đầu.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Begin with open eyes, intentionally close both eyes for roughly two seconds in the middle, then reopen and remain open. Do not move the head downward.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### E07 — Hai lần nhắm có mở lại

Lưu ý: Không nối hai sự kiện thành một.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Start open; show two distinct sustained bilateral eye closures with a clear open-eye interval between them; finish open. Fit the sequence naturally within the actual clip length.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### E08 — Mắt mở hẹp

Lưu ý: Phân biệt mở hẹp và khép, có thể không rõ sau thu nhỏ.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Keep both eyes partially open with a narrow but visible gap throughout most of the shot. Finish with a wider opening. Do not fully close them for a sustained interval.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### E09 — Nheo mắt

Lưu ý: Nheo khác nhắm; quan sát từng mắt.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Show a brief deliberate squint with cheeks and eyelids tightening while a visible eye opening remains, then relax. No prolonged full closure.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### E10 — Nháy một mắt

Lưu ý: Cần xác minh bên thực; không mặc định cả hai khép.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Deliberately close only the person’s anatomical left eye once while the right stays open, then reopen. Maintain consistent anatomy and do not mirror the shot.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### M01 — Há miệng ngắn

Lưu ý: Há đơn thuần đối chứng ngáp.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: With eyes normally open, briefly open the mouth and close it again in a compact deliberate motion. No prolonged mouth stretch. Head steady.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### M02 — Nói bình thường

Lưu ý: Nói không mặc định ngáp.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Visibly articulate a short ordinary sentence at a natural pace, with varied lip shapes and normal brief blinks. No broad sustained mouth opening. Audio is optional and will not be used as a label.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### M03 — Cười

Lưu ý: Cười/nheo không mặc định ngáp/nhắm.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Smile and briefly laugh with natural mouth and cheek movement, then relax. The eyes may narrow naturally. Avoid any sustained yawn-like stretch.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### M04 — Nhai

Lưu ý: Chuyển động hàm thường.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Make subtle natural chewing motions with mostly closed lips, then stop. Keep eyes ordinarily open and head steady. No food item is required.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### M05 — Diễn động tác giống ngáp

Lưu ý: Diễn giống ngáp, không chứng minh buồn ngủ thật.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Perform one staged yawn-like motion: gradually open and stretch the mouth, briefly hold, then close and relax. Keep the head approximately steady. Eye behavior should remain anatomically natural.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### M06 — Động tác giống ngáp khi đầu nghiêng

Lưu ý: Ngáp ở góc khác; cần đối chứng nói cùng góc.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: With the head slightly turned to one side, perform one gradual yawn-like opening, hold, and closure of the mouth. Keep the mouth visible, with no camera move.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### H01 — Quay trái, mắt mở

Lưu ý: Quay đầu bình thường, không gán gật.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Start facing forward. Deliberately turn the head toward the person’s left as if checking a side mirror, pause, and return. Keep eyes open except ordinary short blinks.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### H02 — Quay phải, mắt mở

Lưu ý: Đối chứng hướng ngược H01.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Start facing forward. Deliberately turn the head toward the person’s right as if checking a side mirror, pause, and return. Keep eyes ordinarily open.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### H03 — Hạ cằm nhìn xuống

Lưu ý: Hạ cằm không mặc định rũ.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: With eyes visibly open, deliberately lower the chin and look at an imaginary dashboard, then return to the original position. Motion is controlled and purposeful.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### H04 — Ngẩng lên

Lưu ý: Ngẩng/góc camera không thành buồn ngủ.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Deliberately raise the chin and look upward briefly, then return. Keep the eyelids ordinarily open except brief natural blinks.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### H05 — Nghiêng đầu sang vai

Lưu ý: Tách nghiêng với cúi.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Gently tilt the head toward one shoulder, then return upright, while eyes stay open. This is a sideways tilt, not a forward head drop.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### H06 — Gật chủ động, mắt mở

Lưu ý: Đối chứng gật có chủ ý; không đo nguyên nhân thật.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Make one deliberate acknowledgment nod, down and back up, while keeping eyes visibly open. The movement is controlled rather than a staged loss of posture.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### H07 — Hạ cằm đồng thời nhắm chủ động

Lưu ý: Kết hợp chuyển động và nhắm chưa xác nhận buồn ngủ.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Make a controlled downward chin movement while intentionally closing both eyes briefly, then reopen and return upright. Do not portray loss of consciousness.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### H08 — Diễn chuyển động đầu rũ rồi nâng lại

Lưu ý: Chỉ hình thái mô phỏng; không là mẫu gật buồn ngủ thật.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Stage a slow forward head dip followed by a recovery to upright, with a visible eye closure during the dip. This is an acted movement in a simulator, not a claim of actual drowsiness or loss of consciousness.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### Q01 — Tay che mắt

Lưu ý: Trong lúc che: không quan sát, không nhắm mặc định.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Start with eyes open. Move one hand in front of the eyes so visibility is briefly blocked, then remove it. Preserve natural hand anatomy. Do not change the hidden eye state to satisfy any label.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### Q02 — Tay che miệng

Lưu ý: Mất quan sát miệng.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Begin with a relaxed face. Briefly place a hand across the mouth, then remove it. Keep the visible eyes open with ordinary blinks.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### Q03 — Phản xạ kính

Lưu ý: Lóa làm khó nhìn khác nhắm.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Use clear-lens glasses with a moving environmental reflection that briefly obscures part of one lens while the eyes are otherwise open. Keep the camera fixed and anatomy stable.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### Q04 — Kính tối che mắt

Lưu ý: Không cấp nhãn mắt chắc chắn qua kính tối.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Wear dark opaque sunglasses throughout the shot. Make a small normal head turn. The eyes should not be artificially visible through opaque lenses.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### Q05 — Ánh sáng rất yếu

Lưu ý: Giảm sáng làm mất thông tin.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Keep eyes open with ordinary short blinks while the illumination becomes dimmer and then returns, without any cut. Some frames may not reveal eyelid detail.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### Q06 — Ngược sáng

Lưu ý: Kiểm chất lượng, không ép đoán trạng thái.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Keep the same person with eyes ordinarily open against a brighter background, with reduced facial detail. Maintain consistent exposure without cinematic effects.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### Q07 — Mặt ra khỏi khung một phần

Lưu ý: Không có mắt trong ảnh không nghĩa là mắt nhắm.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Lean sideways enough that part of the face briefly leaves the fixed camera frame, then return. Do not reframe or track the face automatically.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### Q08 — Camera rung nhẹ, đầu ổn định

Lưu ý: Chuyển động ảnh do camera, không gật đầu.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Keep the head essentially steady and eyes open while the mounted camera undergoes a small brief vibration, then stabilizes. This is the one intended camera-motion challenge.
Only the small camera vibration described below is allowed. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### Q09 — Quay đầu có nhòe chuyển động

Lưu ý: Nhòe khác nhắm.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Make a natural brisk side-to-side head check that briefly causes realistic motion blur, then return to a sharp still pose with open eyes. No slow motion or invented sharp details during blur.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### Q10 — Khuôn mặt nhỏ trong khung

Lưu ý: Ảnh mô hình có thể không đủ chi tiết dù video đẹp.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Use a wider fixed upper-body view with a smaller face in the frame, as required for this visibility challenge. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Use a wider fixed view so the same head is smaller in the image but still present. Keep eyes ordinarily open with natural blinks. Do not zoom in later or sharpen the eyes artificially.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### C01 — Nói trong lúc một lần nhắm

Lưu ý: Tách nhãn miệng và mắt độc lập.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Articulate ordinary speech and include one intentional eye closure lasting roughly one second, then reopen. No yawn-like mouth stretch and no downward head dip.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### C02 — Ngáp diễn cùng nhắm mắt

Lưu ý: Hai biểu hiện có thể trùng thời gian, không tự là O2.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Stage one gradual yawn-like mouth stretch with a brief eye closure near the peak, then reopen the eyes and relax the mouth. Head remains approximately steady.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### C03 — Quay đầu và chớp ngắn

Lưu ý: Ca dễ bị nhầm do góc + chớp.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Perform a normal mirror-check head turn with one ordinary short blink during the turn, then return forward with eyes open. No sustained closure.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### C04 — Chuỗi diễn mở rồi nhắm lặp

Lưu ý: Chỉ kiểm kỹ thuật diễn biến, không nhãn dự báo KSS/O2 thật.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: In one continuous shot, start with ordinary open eyes, then make two staged slower closures separated by clear reopenings toward the latter part. This is an acted sequence, not a validated progression of sleepiness.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### C05 — Nhắm ở cuối clip

Lưu ý: Sự kiện chưa có kết thúc quan sát; không bịa offset.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Keep eyes open for most of the shot and start an intentional closure near the end, allowing the video to end while the eyes are still closed. Do not force a reopening.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```

### C06 — Nhắm sẵn lúc bắt đầu rồi mở

Lưu ý: Sự kiện thiếu bắt đầu; không dùng kiểm báo trước.

```text
Generate ONE continuous realistic observation video, approximately 8 seconds long or the closest supported duration. This is a staged data-collection scene in a stationary driving simulator; no vehicle is moving on a public road.
Subject: one fictional adult woman, medium skin tone, short dark hair, no glasses. The person is entirely fictional and stays anatomically and visually consistent within this clip. Camera: front-facing fixed camera approximately at eye level. Frame the head and upper shoulders, keeping the eyes and mouth visible whenever the specified action permits. Lighting: even soft illumination, except for any explicit lighting challenge in the action below.
Action: Begin the shot with both eyes already closed, then reopen naturally and remain open. Do not show a fabricated onset before the beginning of the shot.
The camera remains completely fixed throughout. Natural real-time motion. No cuts, transitions, dramatic editing, zoom, beauty filter, or slow motion. Preserve consistent eyelids, pupils, lips, teeth and hands. Avoid added text, clocks or visible diagnostic scores. Any unavoidable provider watermark must remain outside the face if possible. Audio is irrelevant to this visual task.
The action is a requested visible movement only. Do not display or claim a KSS score, O0/O1/O2 label, actual sleepiness, or a physiological diagnosis. Timing and eye/mouth states will be checked from the resulting video, not assumed from this prompt.
```
