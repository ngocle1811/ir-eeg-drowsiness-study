"""Report the two recovery stages and replay their concrete outputs."""
import csv
import html
import json
import shutil
from collections import Counter

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from playwright.sync_api import sync_playwright

from . import face_eye_recovery_20261115 as experiment

OUT = experiment.OUT
ARM_NAMES = {
    'matched_baseline': 'Ảnh thật + ảnh sinh giảm chi tiết, cơ bản',
    'hard_50pct': 'Biến đổi ảnh khó, 50% ảnh sinh mỗi lượt học',
    'hard_25pct': 'Biến đổi ảnh khó, 25% ảnh sinh mỗi lượt học'
}


def font(size=20):
    return ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', size)


def write_csv(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def metric_line(name, item):
    missing = item['closed_missing'] + item['open_missing']
    return f"| {name} | {item['closed_correct']}/{item['closed_total']} | {item['open_false_alarm']}/{item['open_total']} | {missing}/{item['frames']} |"


def markdown_table(rows):
    return '\n'.join(['| Cấu hình | Đúng ca nhắm | Báo nhắm nhầm | Thiếu kết quả |',
                      '|---|---:|---:|---:|'] + [metric_line(name, item) for name, item in rows])


def report():
    protocol = experiment.read(OUT / 'protocol.json')
    selected_detector = experiment.read(OUT / 'selected_detector.json')
    development = experiment.read(OUT / 'detector_development_metrics.json')
    coordinate = experiment.read(OUT / 'detector_evaluation.json')
    face_reader = experiment.read(OUT / 'detector_reader_metrics.json')
    old_metrics = experiment.read(experiment.SYNTHETIC / 'metrics.json')
    metrics = experiment.read(OUT / 'reader_metrics.json')
    selections = {row['split']: row for row in experiment.read(OUT / 'reader_selections.json')}
    real = experiment.read(OUT / 'real_samples.json')
    predictions = experiment.read(OUT / 'reader_predictions.json')
    preparation = experiment.read(OUT / 'real_preparation_summary.json')
    old_stage = old_metrics['original_fold0']['real_plus_synthetic_matched']
    recovered_stage = face_reader['original_fold0']['real_plus_synthetic_matched']
    step1_rows = [('Trước, ngưỡng tìm mặt 0,90', old_stage),
                  ('Sau, ngưỡng tìm mặt đã chọn 0,85, cùng trọng số bộ đọc', recovered_stage)]
    chosen_metrics = {split: metrics[split][decision['selected_arm']] for split, decision in selections.items()}
    experiment.save('decision.json', dict(
        complete=True, detector_threshold=selected_detector['threshold'],
        detector_selected_from_people=[3, 10], coordinate_evaluation_total=159,
        coordinate_evaluation_faces=coordinate['predicted'], real_state_pairs=87,
        real_state_valid=sum(row['status'] == 'ok' for row in real),
        classifier_selection_by_split={split: row['selected_arm'] for split, row in selections.items()},
        selected_classifier_metrics=chosen_metrics,
        hard_augmentation_primary_closed_recall_improved=True,
        hard_augmentation_person11_false_alarms_increased=True,
        independent_final_test=False, synthetic_label_origin='synthetic_machine_observed',
        new_human_labels=0, application_model_changes=False))
    detector_table = ['| Ngưỡng | Mặt khớp vị trí /103 | Một mặt sai vị trí | Thiếu | Nhiều ứng viên |', '|---:|---:|---:|---:|---:|']
    for item in development:
        detector_table.append(f"| {item['threshold']:.2f} | {item['correct_single']}/103 | {item['wrong_single']} | {item['missing']} | {item['multiple']} |")
    selection_table = ['| Nhóm đánh giá | Người dùng để chọn cấu hình | Cấu hình được chọn | Đúng nhắm ở nhóm đánh giá | Báo nhầm |', '|---|---|---|---:|---:|']
    for split, label in [('original_fold0', 'Người 3,8,10,14'), ('person11', 'Người 11')]:
        decision = selections[split]
        item = chosen_metrics[split]
        selection_table.append(f"| {label} | {','.join(map(str, decision['validation_people']))} | {ARM_NAMES[decision['selected_arm']]} | {item['closed_correct']}/{item['closed_total']} | {item['open_false_alarm']}/{item['open_total']} |")
    focus = []
    for person in [8, 10, 14, 11]:
        focus.append(next(row for row in real if row['subject_id'] == person and row['label'] == 1))
    source_lookup = {row['id']: row for row in real}
    false_ids = sorted({row['id'] for row in predictions if row['stage'] == 'evaluation' and row['label'] == 'open'
                        and row['score'] is not None and row['score'] >= .5})
    focus.extend(source_lookup[frame_id] for frame_id in false_ids)
    image_cards = []
    (OUT / 'cards').mkdir(exist_ok=True)
    for source in focus:
        split = 'person11' if source['subject_id'] == 11 else 'original_fold0'
        canvas = Image.new('RGB', (1120, 390), '#101c2f')
        draw = ImageDraw.Draw(canvas)
        source_label = 'nhắm' if source['label'] else 'mở'
        draw.text((16, 10), f"{source['id']} · nhãn tay cũ {source_label}", fill='white', font=font(24))
        image = Image.open(source['image']).convert('RGB')
        overlay = ImageDraw.Draw(image)
        if len(source['faces']) == 1:
            x, y, width, height = source['faces'][0][:4]
            overlay.rectangle((x, y, x + width, y + height), outline='#47e0df', width=1)
            for box in source['boxes']:
                overlay.rectangle(box, outline='#ffdb6c', width=1)
        image = ImageOps.contain(image, (370, 290), Image.Resampling.NEAREST)
        canvas.paste(image, (16 + (370 - image.width) // 2, 66))
        previous_input = 'có ảnh mắt' if source['previous_status'] == 'ok' else 'thiếu ảnh mắt'
        current_input = 'có ảnh mắt' if source['status'] == 'ok' else 'thiếu ảnh mắt'
        draw.text((410, 58), f"{previous_input} → {current_input}", fill='#a9d6eb', font=font(19))
        for index, arm in enumerate(experiment.ARMS):
            row = next(row for row in predictions if row['split'] == split and row['stage'] == 'evaluation' and row['arm'] == arm and row['id'] == source['id'])
            score = row['score']
            state = 'thiếu' if score is None else 'NHẮM' if score >= .5 else 'MỞ'
            name = 'Cơ bản' if arm == 'matched_baseline' else 'Ảnh khó, 50% sinh' if arm == 'hard_50pct' else 'Ảnh khó, 25% sinh'
            y = 112 + index * 76
            draw.text((410, y), name, font=font(20), fill='#d7e6f7')
            draw.text((410, y + 29), f'{state} · điểm {score:.3f}' if score is not None else state,
                      font=font(23), fill='#ffdc6f' if score is not None and score >= .5 else '#e1efff')
        if source['status'] == 'ok':
            index = next(index for index, row in enumerate(real) if row['id'] == source['id'])
            pair = np.concatenate(np.load(OUT / 'real_pairs_uint8.npy')[index], axis=1)
            canvas.paste(Image.fromarray(pair).convert('RGB').resize((256, 64), Image.Resampling.NEAREST), (840, 112))
        path = f'cards/{source["id"]}.png'
        canvas.save(OUT / path)
        image_cards.append(dict(id=source['id'], image=path, split=split,
                                selected_arm=selections[split]['selected_arm']))
    experiment.save('cards/index.json', image_cards)
    # Show augmentation on training people to make the transformed inputs reviewable.
    raw = np.load(OUT / 'real_pairs_uint8.npy').astype(np.float32) / 255
    training_examples = [row for row in real if row['subject_id'] in [2, 4, 6, 7] and row['status'] == 'ok'][:8]
    sheet = Image.new('RGB', (1000, 8 * 112), '#101c2f')
    draw = ImageDraw.Draw(sheet)
    audit = []
    for line, row in enumerate(training_examples):
        index = next(index for index, item in enumerate(real) if item['id'] == row['id'])
        pair = raw[index]
        rng = np.random.default_rng(20261115 + line)
        draw.text((8, line * 112 + 5), f"{row['id']} · {'nhắm' if row['label'] else 'mở'}", fill='white', font=font(17))
        for column in range(4):
            transformed = pair if column == 0 else experiment.augment_pair(pair, rng)
            pixels = np.rint(np.concatenate(transformed, axis=1) * 255).astype(np.uint8)
            sheet.paste(Image.fromarray(pixels).convert('RGB').resize((224, 56), Image.Resampling.NEAREST), (8 + column * 248, line * 112 + 34))
            audit.append(dict(id=row['id'], variation=column, label=row['label'], finite=bool(np.isfinite(transformed).all()),
                              minimum=float(transformed.min()), maximum=float(transformed.max())))
    sheet.save(OUT / 'BIEN_DOI_ANH_HOC.png')
    experiment.save('augmentation_audit.json', audit)
    write_csv('DU_DOAN_MO_NHAM.csv', predictions)
    write_csv('TIM_MAT_87_KHUNG.csv', [dict(id=row['id'], subject_id=row['subject_id'], label=row['label'],
        previous_status=row['previous_status'], status=row['status'], face_count=row['face_count'], boxes=row['boxes']) for row in real])
    text = f"""# Kết quả khôi phục mặt và thử ảnh mắt khó

Đã chạy hai bước theo thứ tự. Ngưỡng tìm mặt được chọn là **0,85** từ103 ảnh phát triển. Cấu hình này cho đầu vào hợp lệ ở **159/159 ảnh tọa độ giữ riêng** và **86/87 ảnh nhãn mở/nhắm cũ**.

Sau đó đã học36 mô hình bộ đọc ảnh theo ba cấu hình và hai cách chia người. **Cấu hình chọn bằng nhóm phát triển** đạt **2/3 ca nhắm,1/27 báo nhầm** ở nhóm người3,8,10,14 và **1/1 ca nhắm,1/8 báo nhầm** ở người11.

Hai cấu hình biến đổi ảnh khó nhận **3/3 ca nhắm** ở nhóm người3,8,10,14, với **1/27 ca mở báo nhầm**. Ở người11, các cấu hình này tăng báo nhầm so với cấu hình cơ bản. Bảng kết quả của mọi cấu hình được trình bày để xem tác dụng và mức thay đổi theo từng người.

## Bước tìm mặt

Nhóm phát triển gồm người3,10 với103 ảnh có68 điểm mặt do người đánh dấu. Chọn ngưỡng tìm được nhiều mặt khớp vị trí nhất, số mặt sai vị trí tối đa bằng mức của ngưỡng0,90. Khi các mức có cùng kết quả, chọn ngưỡng cao hơn.

{chr(10).join(detector_table)}

Mặt khớp vị trí được kiểm bằng hộp bao68 điểm nhãn tay, mức trùng diện tích tối thiểu0,30 và điều kiện trung điểm mắt cùng mũi nằm trong hộp mặt dự đoán. Đây là phép kiểm vị trí được dựng từ nhãn tọa độ. Mỗi ảnh cần đúng một ứng viên mặt.

Trên159 ảnh giữ riêng của người2,4,11, cấu hình được chọn khôi phục4 ảnh từng mất mặt. Có0 ảnh mới mất kết quả và0 trường hợp một mặt sai vị trí theo điều kiện kiểm trên. Sai số bốn khóe mắt trung bình trên159 ảnh là **{coordinate['mean_corner_error_px']:.3f} điểm ảnh nguồn**. Ở lượt trước, sai số0,821px được tính trên155 ảnh có đầu vào.

Trên87 ảnh nhãn mở/nhắm, số ảnh hợp lệ tăng72 →86. Khung còn thiếu là6-3/0. Trong14 khung được khôi phục có ảnh nhắm **14-3/17018**. Điểm mặt của ảnh này khoảng0,865, nằm trên ngưỡng mới.

## Đo riêng tác dụng của tìm mặt bằng trọng số bộ đọc đã lưu

Nhóm người3,8,10,14 có30 ảnh thật, gồm3 nhắm và27 mở. Bộ đọc đã học thêm ảnh sinh giảm chi tiết được chạy lại với cùng trọng số.

{markdown_table(step1_rows)}

Ảnh nhắm người14 chuyển từ thiếu đầu vào sang được nhận là nhắm với điểm0,507. Mức này sát ngưỡng phân loại0,5. Các trọng số học lại ở bước sau được đánh giá riêng.

Người11 vẫn đạt1/1 ca nhắm,0/8 báo nhầm và0/9 thiếu khi dùng trọng số đã học thêm ảnh sinh của lượt trước.

## Bước thử bộ đọc với ảnh khó

Tập học gồm ảnh thật có nhãn tay cũ và321 cặp ảnh sinh đã được trợ lý quan sát ở lượt trước, gồm255 mở và66 nhắm. Mỗi bước học có32 cặp. Kiến trúc bộ đọc gồm954 tham số và được học300 bước ở mỗi lần khởi tạo11,29,47. Điểm cuối là trung bình cả ba lần.

Ba cấu hình dùng cùng lượt lấy ảnh thật, cùng khởi tạo và cùng chuẩn hóa từ ảnh thật thuộc nhóm học. Cấu hình cơ bản có50% ảnh sinh trong mỗi bước. Hai cấu hình ảnh khó dùng50% hoặc25% ảnh sinh.

Với cấu hình ảnh khó,70% cặp ảnh được xoay trong khoảng±8 độ, dịch tối đa1,5 điểm ảnh ngang và1 điểm ảnh dọc trên ảnh32×16, thay đổi độ tương phản và độ sáng. Có thêm các mức giảm chi tiết16×8,20×10,24×12,32×16 cùng độ mờ nhẹ và nhiễu nhỏ. Nhãn được kế thừa từ khung nguồn đã có.

### Nhóm người3,8,10,14

{markdown_table([(ARM_NAMES[arm], item) for arm, item in metrics['original_fold0'].items()])}

Ca người8 tăng điểm nhắm từ0,387 ở cấu hình cơ bản lên0,597 ở cấu hình ảnh khó50% sinh và0,738 ở cấu hình ảnh khó25% sinh. Ca người14 tương ứng có điểm0,507,0,686,0,792. Người10 được nhận đúng ở cả ba cấu hình. Người3 có9 ảnh mở trong nhóm kiểm.

### Người11

{markdown_table([(ARM_NAMES[arm], item) for arm, item in metrics['person11'].items()])}

Cấu hình cơ bản giữ kết quả1/1 nhắm và0/8 báo nhầm. Ảnh khó50% sinh tăng báo nhầm lên1/8. Ảnh khó25% sinh tăng lên2/8. Các lượt khởi tạo riêng và điểm từng ảnh nằm trong `reader_metrics.json` và `DU_DOAN_MO_NHAM.csv`.

## Chọn cấu hình bằng nhóm phát triển

Việc chọn bộ đọc được thực hiện theo từng cách chia người. Với nhóm kiểm3,8,10,14, dùng người11 để chọn cấu hình. Với nhóm kiểm11, dùng người8,10 để chọn cấu hình. Mỗi nhóm chọn nằm ngoài nhóm học ở lượt chọn, rồi mô hình được học lại trên toàn bộ nhóm học ngoài những người đánh giá.

Quy tắc cho phép số báo nhầm tối đa bằng cấu hình cơ bản, ưu tiên nhận thêm ca nhắm, sau đó ưu tiên ít báo nhầm và cấu hình đơn giản hơn.

{chr(10).join(selection_table)}

Người11 dùng để chọn cấu hình cho nhóm30 ảnh có1 ca nhắm và8 ca mở. Ở lượt chọn này, cấu hình cơ bản có0 báo nhầm, ảnh khó50% có1 báo nhầm và ảnh khó25% có2 báo nhầm. Vì vậy, cấu hình cơ bản được chọn, và đạt2/3 ca nhắm trên nhóm30 ảnh. Cấu hình ảnh khó đạt3/3 trên nhóm kiểm được lưu để đối chiếu.

Người8,10 dùng để chọn cấu hình cho người11 có2 ca nhắm và10 ca mở. Ảnh khó50% sinh được chọn với2/2 nhắm,0/10 báo nhầm ở nhóm chọn. Trên người11, cấu hình này đạt1/1 nhắm và1/8 báo nhầm. Tập chọn nhỏ tạo ra sự khác nhau giữa kết quả ở nhóm chọn và nhóm kiểm.

## Phạm vi của kết quả

Các nhóm và khung lỗi đã được xem trong quá trình phát triển trước đây. Đây là đợt thử chẩn đoán có giữ riêng người ở từng phép học bộ đọc. Bộ định vị vùng mắt trước đây đã dùng nhãn tọa độ của một số người trong nhóm3,8,10,14. Người11 nằm ngoài nhóm học/chọn định vị và ngoài nguồn tham chiếu sinh2,4,6.

Những nhãn cặp mắt của ảnh sinh có nguồn quan sát của trợ lý, với321 ảnh chứng cứ đã lưu từ lượt trước. Nhãn ảnh thật và nhận xét người dùng về video được dùng theo bản bàn giao hiện có.

Kết quả bước tìm mặt cho thấy mức khôi phục rõ trên các bộ đã đo. Biến đổi ảnh khó giúp các ca người8 và14, đồng thời tạo thêm báo nhầm ở người11. Nhóm chọn chỉ có1–2 ca nhắm cho mỗi cách chia. Các bảng theo từng cấu hình giúp kiểm tiếp mức ổn định trên tập ảnh khác.

## Tệp bàn giao

- `XEM_KET_QUA.html` hiển thị các bảng và ảnh của ca8,10,14,11.
- `BIEN_DOI_ANH_HOC.png` cho xem ảnh trước và sau biến đổi trên người thuộc nhóm học.
- `TIM_MAT_87_KHUNG.csv` ghi trạng thái tìm mặt trước/sau.
- `DU_DOAN_MO_NHAM.csv` ghi kết quả ở nhóm chọn và nhóm đánh giá.
- `selected_detector.json` và `reader_selections.json` ghi cách chọn cấu hình.
- `models` chứa36 bộ trọng số đã học, kèm mô tả nhóm người và chuẩn hóa.
- `verification.json` ghi kết quả kiểm dữ liệu, tọa độ, nhóm người và chạy lại trọng số.
- `CHAY_LAI.ps1` chạy các bước trong một thư mục kết quả mới.
"""
    (OUT / 'KET_QUA_DE_DOC.md').write_text(text, encoding='utf-8')
    def html_table(rows):
        content = ''.join(f"<tr><td>{html.escape(name)}</td><td>{item['closed_correct']}/{item['closed_total']}</td><td>{item['open_false_alarm']}/{item['open_total']}</td><td>{item['closed_missing']+item['open_missing']}/{item['frames']}</td></tr>" for name, item in rows)
        return '<div class="table"><table><thead><tr><th>Cấu hình</th><th>Đúng nhắm</th><th>Báo nhầm</th><th>Thiếu</th></tr></thead><tbody>' + content + '</tbody></table></div>'
    cards = ''.join(f"<article><h3>{row['id']}</h3><p>Cấu hình chọn bằng nhóm phát triển là {ARM_NAMES[row['selected_arm']]}.</p><a href='{row['image']}'>Mở ảnh lớn</a><img src='{row['image']}' alt='Ảnh và điểm đọc mắt {row['id']}'></article>" for row in image_cards)
    body = f"""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Khôi phục mặt và thử ảnh mắt khó</title><style>*{{box-sizing:border-box}}body{{margin:0;background:#0a1422;color:#e1edfb;font:17px/1.6 'Segoe UI',sans-serif}}main{{max-width:1150px;margin:auto;padding:24px}}h1{{font-size:32px;line-height:1.2}}a{{color:#6edfdc}}.note{{padding:18px;background:#162c43;border-left:4px solid #62ded6}}.table{{overflow-x:auto}}table{{width:100%;min-width:670px;border-collapse:collapse}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #2b4159}}article{{padding:16px;background:#102137;border-radius:10px;margin:24px 0}}img{{display:block;width:100%;height:auto;margin-top:12px}}@media(max-width:600px){{main{{padding:14px}}h1{{font-size:26px}}}}</style><main>
<h1>Khôi phục mặt và thử ảnh mắt khó</h1><p class="note">Ngưỡng0,85 được chọn trên103 ảnh phát triển, khôi phục đủ159/159 ảnh tọa độ giữ riêng và86/87 ảnh nhãn mở/nhắm. Cấu hình bộ đọc chọn bằng nhóm phát triển đạt2/3 nhắm,1/27 báo nhầm ở nhóm3,8,10,14 và1/1 nhắm,1/8 báo nhầm ở người11. Các nhánh ảnh khó đạt3/3 ở nhóm30 ảnh và tăng báo nhầm ở người11.</p>
<p><a href="KET_QUA_DE_DOC.md">Báo cáo đầy đủ</a> · <a href="TIM_MAT_87_KHUNG.csv">Tìm mặt87 khung</a> · <a href="DU_DOAN_MO_NHAM.csv">Điểm mở/nhắm</a> · <a href="reader_selections.json">Chọn bằng nhóm phát triển</a> · <a href="verification.json">Kiểm tra</a></p>
<h2>Đo riêng bước tìm mặt</h2><p>Cùng trọng số bộ đọc đã học thêm ảnh sinh của lượt trước, trên người3,8,10,14. Số ảnh thiếu giảm6 →0. Ảnh nhắm người14 được nhận ở điểm0,507, sát ngưỡng0,5.</p>{html_table(step1_rows)}
<h2>Học bộ đọc với ảnh khó, nhóm3,8,10,14</h2>{html_table([(ARM_NAMES[arm], item) for arm, item in metrics['original_fold0'].items()])}
<h2>Học bộ đọc với ảnh khó, người11</h2>{html_table([(ARM_NAMES[arm], item) for arm, item in metrics['person11'].items()])}
<h2>Cấu hình được chọn từ nhóm phát triển</h2><p>Nhóm30 ảnh chọn cấu hình cơ bản bằng9 ảnh của người11, rồi đạt2/3 nhắm và1/27 báo nhầm. Nhóm người11 chọn ảnh khó50% sinh bằng12 ảnh của người8,10, rồi đạt1/1 nhắm và1/8 báo nhầm. Mỗi nhóm chọn chỉ có1–2 ảnh nhắm.</p>
<p>Điểm nhắm dùng ngưỡng0,5. Các khung đã xuất hiện trong các lượt phát triển trước. Nhãn khung sinh có nguồn quan sát của trợ lý.</p>{cards}
<h2>Ảnh học trước và sau biến đổi</h2><p>Cột đầu là ảnh gốc. Ba cột sau minh họa biến đổi ngẫu nhiên. Các ảnh minh họa lấy từ những người thuộc tập học.</p><a href="BIEN_DOI_ANH_HOC.png">Mở ảnh biến đổi lớn</a><img src="BIEN_DOI_ANH_HOC.png" alt="Ảnh học và ba bản biến đổi"></main></html>"""
    (OUT / 'XEM_KET_QUA.html').write_text(body, encoding='utf-8')
    replay = r'''param([Parameter(Mandatory=$true)][string]$Destination)
$ErrorActionPreference='Stop'
$workspace='D:\test_cam'
$python=Join-Path $workspace 'ir_eeg_poc\.venv\Scripts\python.exe'
if(Test-Path -LiteralPath $Destination){throw 'Choose a new output directory.'}
$env:FACE_EYE_RECOVERY_OUT=[System.IO.Path]::GetFullPath($Destination)
Set-Location -LiteralPath $workspace
foreach($stage in @('freeze','select_detector','evaluate_detector','train_readers')){
    & $python -m ir_eeg_poc.tools.face_eye_recovery_20261115 $stage
    if($LASTEXITCODE -ne 0){throw "Failed at $stage"}
}
& $python -m ir_eeg_poc.tools.report_face_eye_recovery_20261115
if($LASTEXITCODE -ne 0){throw 'Report verification failed.'}
'''
    (OUT / 'CHAY_LAI.ps1').write_text(replay, encoding='utf-8-sig')


def verify():
    checks = []
    save = experiment.save
    save('verification.json', dict(status='running', passed=False))
    def check(name, condition):
        checks.append(dict(name=name, passed=bool(condition)))
        if not condition:
            raise AssertionError(name)
    check('protocol matches its pre-run lock', experiment.sha(OUT / 'protocol.json') == experiment.read(OUT / 'protocol_lock.json')['protocol_sha256'])
    protected = experiment.read(OUT / 'protected_before.json')
    check('previous artifacts and weights preserved', all(experiment.sha(path) == digest for path, digest in protected.items()))
    for name, digest in experiment.read(OUT / 'data_lock.json').items():
        check('data hash ' + name, experiment.sha(OUT / name) == digest)
    development = experiment.read(OUT / 'detector_development_details.json')
    check('threshold selection people3and10 only', {row['subject_id'] for row in development} == {3, 10} and len(development) == 618)
    summary = experiment.read(OUT / 'detector_development_metrics.json')
    baseline = next(row for row in summary if row['threshold'] == .9)
    eligible = [row for row in summary if row['wrong_single'] <= baseline['wrong_single']]
    best = max(eligible, key=lambda row: (row['correct_single'], row['threshold']))
    check('selected threshold recomputed', best['threshold'] == experiment.read(OUT / 'selected_detector.json')['threshold'] == .85)
    eval_coordinates = experiment.read(OUT / 'detector_evaluation_details.json')
    check('159 evaluation frames all have one matched face', len(eval_coordinates) == 159 and all(row['face_count'] == 1 and row['location_matches'] for row in eval_coordinates))
    rows = experiment.read(OUT / 'real_samples.json')
    check('87real labels retained,86usable', len(rows) == 87 and sum(row['status'] == 'ok' for row in rows) == 86 and all(row['subject_id'] != 1 for row in rows))
    old_rows = experiment.read(experiment.SYNTHETIC / 'real_samples.json')
    old_pixels = np.load(experiment.SYNTHETIC / 'real_pairs_uint8.npy')
    pixels = np.load(OUT / 'real_pairs_uint8.npy')
    check('all previously valid real pixels match', all(np.array_equal(old_pixels[index], pixels[index]) for index, row in enumerate(old_rows) if row['status'] == 'ok'))
    check('real labels and source images preserved', all(old['id'] == new['id'] and old['label'] == new['label'] and old['image_sha256'] == new['image_sha256'] for old, new in zip(old_rows, rows)))
    check('only6-3frame0missing', [row['id'] for row in rows if row['status'] != 'ok'] == ['6-3_000000'])
    session = experiment.create_localizer()
    for frame_id in ['14-3_017018', '8-1_008505', '11-1_008502']:
        index = next(index for index, row in enumerate(rows) if row['id'] == frame_id)
        row = rows[index]
        gray = cv2.cvtColor(cv2.imread(row['image']), cv2.COLOR_BGR2GRAY)
        pair, boxes, corners, status = experiment.crop_from_face(session, gray, row['faces'][0])
        check('crop replay ' + frame_id, status == row['status'] and boxes == row['boxes'] and np.array_equal(pair, pixels[index]))
    runs = experiment.read(OUT / 'reader_runs.json')
    check('36fits with300updates and954params', len(runs) == 36 and all(row['history'][-1]['update'] == 300 and row['parameters'] == 954 for row in runs))
    protocol = experiment.read(OUT / 'protocol.json')
    for row in runs:
        split = next(split for split in protocol['splits'] if split['name'] == row['split'])
        blocked = split['evaluation_people'] + (split['validation_people'] if row['stage'] == 'validation' else [])
        check('person disjoint ' + row['checkpoint'], not set(row['training_people']) & set(blocked) and not set(row['evaluation_people']) & set(row['training_people']) and not set(map(str, blocked)) & set(row['synthetic_source_subjects']))
        check('weight hash ' + row['checkpoint'], experiment.sha(OUT / 'models' / row['checkpoint']) == row['checkpoint_sha256'])
    for split in protocol['splits']:
        for stage in ['validation', 'evaluation']:
            for seed in [11, 29, 47]:
                group = [row for row in runs if row['split'] == split['name'] and row['stage'] == stage and row['seed'] == seed]
                check('paired fitting ' + str((split['name'], stage, seed)), len(group) == 3 and len({(row['initial_hash'], row['real_draw_hash'], row['normalizer']['mean'], row['normalizer']['std']) for row in group}) == 1)
    selections = experiment.read(OUT / 'reader_selections.json')
    for choice in selections:
        values = choice['validation_metrics']
        allowed = [arm for arm in experiment.ARMS if values[arm]['open_false_alarm'] <= values['matched_baseline']['open_false_alarm']]
        best_arm = max(allowed, key=lambda arm: (values[arm]['closed_correct'] / values[arm]['closed_total'], -values[arm]['open_false_alarm'], -experiment.ARMS.index(arm)))
        check('reader choice uses validation ' + choice['split'], choice['selected_arm'] == best_arm)
    raw = pixels.astype(np.float32) / 255
    lookup = {row['id']: index for index, row in enumerate(rows)}
    predictions = experiment.read(OUT / 'reader_predictions.json')
    model_type = experiment.architecture()
    torch.set_num_threads(2)
    maximum_error = 0.
    for split in protocol['splits']:
        for stage in ['validation', 'evaluation']:
            for arm in experiment.ARMS:
                selected = [row for row in predictions if row['split'] == split['name'] and row['stage'] == stage and row['arm'] == arm]
                indices = [lookup[row['id']] for row in selected]
                scores = []
                for seed in [11, 29, 47]:
                    checkpoint = torch.load(OUT / f'models/{split["name"]}_{stage}_{arm}_seed{seed}.pt', map_location='cpu', weights_only=False)
                    check('checkpoint protocol ' + str((split['name'], stage, arm, seed)), checkpoint['protocol_sha256'] == experiment.sha(OUT / 'protocol.json'))
                    model = model_type()
                    model.load_state_dict(checkpoint['state_dict'])
                    model.eval()
                    norm = checkpoint['info']['normalizer']
                    with torch.inference_mode():
                        scores.append(model(torch.from_numpy((raw[indices] - norm['mean']) / norm['std'])).softmax(-1)[:, 1].numpy())
                for row, score in zip(selected, np.mean(scores, axis=0)):
                    if row['score'] is not None:
                        maximum_error = max(maximum_error, abs(float(score) - row['score']))
                if stage == 'evaluation':
                    actual = experiment.geometry.state_metrics(selected, 'score')
                    stored = experiment.read(OUT / 'reader_metrics.json')[split['name']][arm]
                    check('state metrics recomputed ' + split['name'] + arm, all(stored[key] == value for key, value in actual.items()))
    check('all saved reader predictions replay', maximum_error < 1e-6)
    for row in experiment.read(OUT / 'augmentation_audit.json'):
        check('augmentation finite range ' + str((row['id'], row['variation'])), row['finite'] and 0 <= row['minimum'] <= row['maximum'] <= 1)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='chrome', headless=True)
        page = browser.new_page(viewport=dict(width=1440, height=1000))
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto((OUT / 'XEM_KET_QUA.html').as_uri())
        page.wait_for_function('Array.from(document.images).every(image=>image.complete&&image.naturalWidth>0)')
        check('all report images loaded', page.locator('img').count() == len(experiment.read(OUT / 'cards/index.json')) + 1)
        links = page.locator('a').evaluate_all('links=>links.map(link=>link.getAttribute("href"))')
        check('all report links exist', all((OUT / path).exists() for path in links))
        page.screenshot(path=str(OUT / 'report_desktop.png'), full_page=True)
        page.set_viewport_size(dict(width=390, height=844))
        check('mobile page fits', page.evaluate('document.documentElement.scrollWidth<=innerWidth'))
        page.screenshot(path=str(OUT / 'report_mobile.png'), full_page=True)
        check('report JavaScript errors', not errors)
        browser.close()
    save('verification.json', dict(passed=True, checks=len(checks), details=checks,
        maximum_model_replay_error=maximum_error, protected_files=len(protected), new_human_labels=0))
    snapshot = OUT / 'delivered_code'
    snapshot.mkdir(exist_ok=True)
    for name in ['face_eye_recovery_20261115.py', 'report_face_eye_recovery_20261115.py']:
        shutil.copyfile(experiment.ROOT / 'tools' / name, snapshot / name)
    files = ['KET_QUA_DE_DOC.md', 'XEM_KET_QUA.html', 'TIM_MAT_87_KHUNG.csv', 'DU_DOAN_MO_NHAM.csv',
             'selected_detector.json', 'reader_selections.json', 'reader_metrics.json', 'decision.json', 'verification.json', 'CHAY_LAI.ps1']
    save('delivery_manifest.json', dict(complete=True, files={name: experiment.sha(OUT / name) for name in files},
        models={row['checkpoint']: row['checkpoint_sha256'] for row in runs}))
    print('VERIFIED', len(checks), 'checks', flush=True)


if __name__ == '__main__':
    report()
    verify()
