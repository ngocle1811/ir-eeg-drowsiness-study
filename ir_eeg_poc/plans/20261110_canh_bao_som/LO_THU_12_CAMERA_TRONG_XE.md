# Lô thử camera trong xe

Dán **một khối tiếng Anh** cho mỗi lần tạo video. Thử trước **E01-V02-CABIN01** và **E05-V02-CABIN01**. Hai prompt dùng cùng kiểu ánh sáng và góc máy để so cảnh chớp mắt thường với cảnh nhắm lâu hơn.

Lô này dùng hai cấu hình hình ảnh thử nghiệm. V01 mô phỏng ánh sáng ban ngày qua cửa xe. V02 mô phỏng camera lệch bên trái trong cabin thiếu sáng. Cả hai là phong cách video màu. Nếu camera đích là hồng ngoại, cần đối chiếu riêng với hình ảnh từ thiết bị thật.

Khi xem clip, để ý mặt có quá lớn trong khung không, ánh sáng có giống nguồn sáng trong cabin không, nhân vật có nhìn chằm chằm vào ống kính không, và còn nhìn rõ động tác của mí mắt hoặc môi không. Nếu đã có clip từ prompt cũ, so cùng mã tình huống và cấu hình. Đo thời gian động tác từ clip nhận được.

Nếu dùng ảnh tham chiếu trong Flow, chọn ảnh được phép dùng, có bố cục và ánh sáng gần camera đích. Dùng cùng ảnh tham chiếu cho hai clip đối chứng để giảm khác biệt ngoài động tác cần kiểm. [Hướng dẫn tham chiếu trong Flow](https://support.google.com/flow/answer/16353334?hl=en).

Ghi hậu tố `CABIN01` khi lưu clip để truy ra câu lệnh đã dùng. Các biến thể từ cùng nhân vật hoặc ảnh tham chiếu thuộc cùng nhóm dữ liệu.

## E01-V01-CABIN01 · Mắt mở, chớp tự nhiên

```text
One continuous clip, around 8 seconds, with the look of ordinary footage from a compact driver-facing camera inside a parked everyday car. One fictional adult woman, medium skin tone, short dark hair, no glasses sits in the driver's seat in casual clothes. Camera mounted near the middle of the dashboard at approximately eye height. Diffuse daylight enters through the side windows and casts soft, uneven shadows.

Show the head, shoulders, and a little of the seat and cabin in one static view. Use practical in-car framing, with the face slightly off-center, natural skin texture, ordinary colors, and modest detail. The eyelids and mouth remain readable whenever visible. Keep the camera mount and exposure steady. Use real-time motion, with no cuts, zoom, studio lighting, portrait blur, or skin smoothing.

Look generally ahead with open eyes, one or two naturally timed brief blinks, and a small relaxed adjustment in the seat. Keep the mouth relaxed. The eyes reopen promptly after each blink. Keep the movement small and naturally timed. The person attends to the windshield or instrument panel, without posing for the camera.
```

## E01-V02-CABIN01 · Mắt mở, chớp tự nhiên

```text
One continuous clip, around 8 seconds, with the look of ordinary footage from a compact driver-facing camera inside a parked everyday car. One fictional middle-aged man, light skin tone, wavy hair, no glasses sits in the driver's seat in casual clothes. Camera mounted on the dashboard about 25 degrees to the driver’s left. Dim light from one side of the cabin casts soft shadows. Preserve enough detail to see the eyelids and lips.

Show the head, shoulders, and a little of the seat and cabin in one static view. Use practical in-car framing, with the face slightly off-center, natural skin texture, ordinary colors, and modest detail. The eyelids and mouth remain readable whenever visible. Keep the camera mount and exposure steady. Use real-time motion, with no cuts, zoom, studio lighting, portrait blur, or skin smoothing.

Look generally ahead with open eyes, one or two naturally timed brief blinks, and a small relaxed adjustment in the seat. Keep the mouth relaxed. The eyes reopen promptly after each blink. Keep the movement small and naturally timed. The person attends to the windshield or instrument panel, without posing for the camera.
```

## E05-V01-CABIN01 · Một lần nhắm khoảng một giây

```text
One continuous clip, around 8 seconds, with the look of ordinary footage from a compact driver-facing camera inside a parked everyday car. One fictional adult woman, medium skin tone, short dark hair, no glasses sits in the driver's seat in casual clothes. Camera mounted near the middle of the dashboard at approximately eye height. Diffuse daylight enters through the side windows and casts soft, uneven shadows.

Show the head, shoulders, and a little of the seat and cabin in one static view. Use practical in-car framing, with the face slightly off-center, natural skin texture, ordinary colors, and modest detail. The eyelids and mouth remain readable whenever visible. Keep the camera mount and exposure steady. Use real-time motion, with no cuts, zoom, studio lighting, portrait blur, or skin smoothing.

Look generally ahead with eyes open, briefly close both eyes for roughly one second during the clip, then reopen naturally. Keep the mouth relaxed and avoid an exaggerated head dip. Keep the movement small and naturally timed. The person attends to the windshield or instrument panel, without posing for the camera.
```

## E05-V02-CABIN01 · Một lần nhắm khoảng một giây

```text
One continuous clip, around 8 seconds, with the look of ordinary footage from a compact driver-facing camera inside a parked everyday car. One fictional middle-aged man, light skin tone, wavy hair, no glasses sits in the driver's seat in casual clothes. Camera mounted on the dashboard about 25 degrees to the driver’s left. Dim light from one side of the cabin casts soft shadows. Preserve enough detail to see the eyelids and lips.

Show the head, shoulders, and a little of the seat and cabin in one static view. Use practical in-car framing, with the face slightly off-center, natural skin texture, ordinary colors, and modest detail. The eyelids and mouth remain readable whenever visible. Keep the camera mount and exposure steady. Use real-time motion, with no cuts, zoom, studio lighting, portrait blur, or skin smoothing.

Look generally ahead with eyes open, briefly close both eyes for roughly one second during the clip, then reopen naturally. Keep the mouth relaxed and avoid an exaggerated head dip. Keep the movement small and naturally timed. The person attends to the windshield or instrument panel, without posing for the camera.
```

## M02-V01-CABIN01 · Nói bình thường

```text
One continuous clip, around 8 seconds, with the look of ordinary footage from a compact driver-facing camera inside a parked everyday car. One fictional adult woman, medium skin tone, short dark hair, no glasses sits in the driver's seat in casual clothes. Camera mounted near the middle of the dashboard at approximately eye height. Diffuse daylight enters through the side windows and casts soft, uneven shadows.

Show the head, shoulders, and a little of the seat and cabin in one static view. Use practical in-car framing, with the face slightly off-center, natural skin texture, ordinary colors, and modest detail. The eyelids and mouth remain readable whenever visible. Keep the camera mount and exposure steady. Use real-time motion, with no cuts, zoom, studio lighting, portrait blur, or skin smoothing.

Speak a short ordinary sentence to someone off-camera, with small uneven lip and jaw movements and natural pauses. Look generally ahead. Keep mouth openings brief as in ordinary speech. Keep the movement small and naturally timed. The person attends to the windshield or instrument panel, without posing for the camera.
```

## M02-V02-CABIN01 · Nói bình thường

```text
One continuous clip, around 8 seconds, with the look of ordinary footage from a compact driver-facing camera inside a parked everyday car. One fictional middle-aged man, light skin tone, wavy hair, no glasses sits in the driver's seat in casual clothes. Camera mounted on the dashboard about 25 degrees to the driver’s left. Dim light from one side of the cabin casts soft shadows. Preserve enough detail to see the eyelids and lips.

Show the head, shoulders, and a little of the seat and cabin in one static view. Use practical in-car framing, with the face slightly off-center, natural skin texture, ordinary colors, and modest detail. The eyelids and mouth remain readable whenever visible. Keep the camera mount and exposure steady. Use real-time motion, with no cuts, zoom, studio lighting, portrait blur, or skin smoothing.

Speak a short ordinary sentence to someone off-camera, with small uneven lip and jaw movements and natural pauses. Look generally ahead. Keep mouth openings brief as in ordinary speech. Keep the movement small and naturally timed. The person attends to the windshield or instrument panel, without posing for the camera.
```

## M05-V01-CABIN01 · Diễn động tác giống ngáp

```text
One continuous clip, around 8 seconds, with the look of ordinary footage from a compact driver-facing camera inside a parked everyday car. One fictional adult woman, medium skin tone, short dark hair, no glasses sits in the driver's seat in casual clothes. Camera mounted near the middle of the dashboard at approximately eye height. Diffuse daylight enters through the side windows and casts soft, uneven shadows.

Show the head, shoulders, and a little of the seat and cabin in one static view. Use practical in-car framing, with the face slightly off-center, natural skin texture, ordinary colors, and modest detail. The eyelids and mouth remain readable whenever visible. Keep the camera mount and exposure steady. Use real-time motion, with no cuts, zoom, studio lighting, portrait blur, or skin smoothing.

Look generally ahead, then show one understated yawn-like mouth movement. Gradually open the mouth, pause briefly, close it and relax. Let the cheeks and eyelids move naturally. Keep the movement small and naturally timed. The person attends to the windshield or instrument panel, without posing for the camera.
```

## M05-V02-CABIN01 · Diễn động tác giống ngáp

```text
One continuous clip, around 8 seconds, with the look of ordinary footage from a compact driver-facing camera inside a parked everyday car. One fictional middle-aged man, light skin tone, wavy hair, no glasses sits in the driver's seat in casual clothes. Camera mounted on the dashboard about 25 degrees to the driver’s left. Dim light from one side of the cabin casts soft shadows. Preserve enough detail to see the eyelids and lips.

Show the head, shoulders, and a little of the seat and cabin in one static view. Use practical in-car framing, with the face slightly off-center, natural skin texture, ordinary colors, and modest detail. The eyelids and mouth remain readable whenever visible. Keep the camera mount and exposure steady. Use real-time motion, with no cuts, zoom, studio lighting, portrait blur, or skin smoothing.

Look generally ahead, then show one understated yawn-like mouth movement. Gradually open the mouth, pause briefly, close it and relax. Let the cheeks and eyelids move naturally. Keep the movement small and naturally timed. The person attends to the windshield or instrument panel, without posing for the camera.
```

## H03-V01-CABIN01 · Hạ cằm nhìn xuống

```text
One continuous clip, around 8 seconds, with the look of ordinary footage from a compact driver-facing camera inside a parked everyday car. One fictional adult woman, medium skin tone, short dark hair, no glasses sits in the driver's seat in casual clothes. Camera mounted near the middle of the dashboard at approximately eye height. Diffuse daylight enters through the side windows and casts soft, uneven shadows.

Show the head, shoulders, and a little of the seat and cabin in one static view. Use practical in-car framing, with the face slightly off-center, natural skin texture, ordinary colors, and modest detail. The eyelids and mouth remain readable whenever visible. Keep the camera mount and exposure steady. Use real-time motion, with no cuts, zoom, studio lighting, portrait blur, or skin smoothing.

Make a quick, everyday glance down at the instrument panel, lowering the chin slightly, then look ahead again. Keep the eyelids open during the downward glance. Keep the movement small and naturally timed. The person attends to the windshield or instrument panel, without posing for the camera.
```

## H03-V02-CABIN01 · Hạ cằm nhìn xuống

```text
One continuous clip, around 8 seconds, with the look of ordinary footage from a compact driver-facing camera inside a parked everyday car. One fictional middle-aged man, light skin tone, wavy hair, no glasses sits in the driver's seat in casual clothes. Camera mounted on the dashboard about 25 degrees to the driver’s left. Dim light from one side of the cabin casts soft shadows. Preserve enough detail to see the eyelids and lips.

Show the head, shoulders, and a little of the seat and cabin in one static view. Use practical in-car framing, with the face slightly off-center, natural skin texture, ordinary colors, and modest detail. The eyelids and mouth remain readable whenever visible. Keep the camera mount and exposure steady. Use real-time motion, with no cuts, zoom, studio lighting, portrait blur, or skin smoothing.

Make a quick, everyday glance down at the instrument panel, lowering the chin slightly, then look ahead again. Keep the eyelids open during the downward glance. Keep the movement small and naturally timed. The person attends to the windshield or instrument panel, without posing for the camera.
```

## H07-V01-CABIN01 · Hạ cằm đồng thời nhắm chủ động

```text
One continuous clip, around 8 seconds, with the look of ordinary footage from a compact driver-facing camera inside a parked everyday car. One fictional adult woman, medium skin tone, short dark hair, no glasses sits in the driver's seat in casual clothes. Camera mounted near the middle of the dashboard at approximately eye height. Diffuse daylight enters through the side windows and casts soft, uneven shadows.

Show the head, shoulders, and a little of the seat and cabin in one static view. Use practical in-car framing, with the face slightly off-center, natural skin texture, ordinary colors, and modest detail. The eyelids and mouth remain readable whenever visible. Keep the camera mount and exposure steady. Use real-time motion, with no cuts, zoom, studio lighting, portrait blur, or skin smoothing.

Make a small controlled downward glance toward the instrument panel. Briefly close both eyes during the downward movement, then reopen and return to looking ahead. Keep the movement small and naturally timed. The person attends to the windshield or instrument panel, without posing for the camera.
```

## H07-V02-CABIN01 · Hạ cằm đồng thời nhắm chủ động

```text
One continuous clip, around 8 seconds, with the look of ordinary footage from a compact driver-facing camera inside a parked everyday car. One fictional middle-aged man, light skin tone, wavy hair, no glasses sits in the driver's seat in casual clothes. Camera mounted on the dashboard about 25 degrees to the driver’s left. Dim light from one side of the cabin casts soft shadows. Preserve enough detail to see the eyelids and lips.

Show the head, shoulders, and a little of the seat and cabin in one static view. Use practical in-car framing, with the face slightly off-center, natural skin texture, ordinary colors, and modest detail. The eyelids and mouth remain readable whenever visible. Keep the camera mount and exposure steady. Use real-time motion, with no cuts, zoom, studio lighting, portrait blur, or skin smoothing.

Make a small controlled downward glance toward the instrument panel. Briefly close both eyes during the downward movement, then reopen and return to looking ahead. Keep the movement small and naturally timed. The person attends to the windshield or instrument panel, without posing for the camera.
```
