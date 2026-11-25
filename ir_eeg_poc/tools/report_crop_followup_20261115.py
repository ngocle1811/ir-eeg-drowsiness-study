"""Vietnamese report and verifiable delivery for the completed crop follow-up."""
import argparse
import csv
import html
import json
import platform
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from . import crop_adapter_20261115 as base

OUT=base.OUT
ADAPT=OUT/'classifier_adaptation'
DLIB=OUT/'dlib68'


def font(size=20):
    return ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',size)


def result_text(score):
    return 'thiếu kết quả' if score is None else f"{'NHẮM' if score>=.5 else 'MỞ'} · điểm {score:.3f}"


def summary_rows():
    g=base.read(OUT/'metrics.json')['held_out_people'];p=base.read(ADAPT/'metrics.json');c=base.read(ADAPT/'crossfit/metrics.json')['focus_people_24'];d=base.read(DLIB/'metrics.json')['held_out_people']
    final=base.read(DLIB/'classifier_adaptation/metrics.json')['focus_people_24']
    rows=[('PFLD 68 + bộ đọc cũ',g['PFLD_E4A_rule_score']),('YuNet + bộ đọc cũ',g['raw_yunet_score']),
        ('Hiệu chỉnh vùng cắt + bộ đọc cũ',g['calibrated_score']),('Hiệu chỉnh + học lại, giữ riêng cả 3 người',p['calibrated_primary']),
        ('YuNet + học lại theo nhóm người cũ',c['raw_YuNet']),('Hiệu chỉnh + học lại theo nhóm người cũ',c['calibrated_primary']),
        ('dlib 68 + HOG + bộ đọc cũ',d['hog_primary']),('dlib 68 + hộp YuNet (phụ)',d['yunet_box_diagnostic']),
        ('dlib 68 + HOG + bộ đọc học đúng vùng cắt',final['dlib_HOG']),
        ('Tham chiếu E4A đã lưu + bộ đọc cũ',g['cached_E4A_score']),('Đối chứng E4A + học theo nhóm người cũ',c['E4A_control'])]
    return rows


def full48_rows():
    g=base.read(OUT/'metrics.json')['all_historical'];d=base.read(DLIB/'metrics.json')['all_historical']
    new=base.read(DLIB/'classifier_adaptation/metrics.json')['historical_48']['dlib_HOG']
    elg=base.read(base.ROOT/'outputs/elg_eye_20261115_run01/metrics.json')['ELG']
    side=next(r for r in elg if r['arm']=='pfld68_corners_diagnostic' and r['branch']=='raw_classifier')
    elg_row=dict(closed_total=5,closed_correct=side['closed_correct'],open_total=43,open_false_alarm=side['open_false_closed'],closed_missing=side['closed_missing'],open_missing=side['open_missing'],frames=48)
    return [('PFLD 68 + bộ đọc cũ',g['PFLD_E4A_rule_score']),('YuNet + bộ đọc cũ',g['raw_yunet_score']),
        ('ELG dùng khóe PFLD (kết quả đợt trước)',elg_row),('Hiệu chỉnh vùng cắt + bộ đọc cũ',g['calibrated_score']),
        ('dlib 68 HOG + bộ đọc cũ',d['hog_primary']),('dlib 68 HOG + bộ đọc học đúng vùng cắt',new),
        ('Tham chiếu E4A đã lưu + bộ đọc cũ',g['cached_E4A_score'])]


def table_md(rows):
    lines=['| Cách chạy | Nhận đúng nhắm | Báo nhắm nhầm | Thiếu kết quả |','|---|---:|---:|---:|']
    for name,m in rows:lines.append(f"| {name} | {m['closed_correct']}/{m['closed_total']} | {m['open_false_alarm']}/{m['open_total']} | {m['closed_missing']+m['open_missing']}/{m['frames']} |")
    return '\n'.join(lines)


def assets():
    rows=base.read(OUT/'comparison.json');cross={(r['source_id'],r['frame_index'],r['arm']):r for r in base.read(ADAPT/'crossfit/predictions.json')}
    dlib={(r['source_id'],r['frame_index'],r['arm']):r for r in base.read(DLIB/'comparison.json') if r['kind']=='historical_or_context'}
    refs={(r['key'],r['frame_index']):r for r in base.read(ADAPT/'collected.json')}
    final={(r['source_id'],r['frame_index']):r for r in base.read(DLIB/'classifier_adaptation/predictions.json') if r['arm']=='dlib_HOG'}
    manual={(r['source_id'],r['frame_index']):r for r in base.read(DLIB/'manual_samples.json')}
    folder=OUT/'cards';folder.mkdir(exist_ok=True)
    combined=[]
    for r in rows:
        key=r['source_id'],r['frame_index'];dr=dlib[(*key,'hog_primary')];cr=cross.get((*key,'calibrated_primary'))
        im=Image.new('RGB',(1120,440),'#101b2c');draw=ImageDraw.Draw(im)
        label=({'closed':'nhắm','open':'mở'}[r['label']] if r['historical_exact_label'] else 'chưa có nhãn mở/nhắm cho khung')
        draw.text((18,12),f"{key[0]} · khung {key[1]} · nhãn: {label}",font=font(24),fill='#edf4ff')
        source=Image.open(OUT/r['image']).convert('RGB');sd=ImageDraw.Draw(source)
        for boxes,color in [(r['raw_yunet_boxes'],'#32c9ff'),(r['calibrated_boxes'],'#ffd35b'),(dr['boxes'],'#ff6bbe')]:
            for box in boxes:sd.rectangle(box,outline=color,width=1)
        if key in refs:
            for box in refs[key]['reference_boxes']:sd.rectangle(box,outline='#56df9b',width=1)
        if key in manual:
            for x,y in np.asarray(manual[key]['manual_points'])[36:48]:sd.ellipse([x-1,y-1,x+1,y+1],fill='#ffffff')
        source=source.resize((384,318),Image.Resampling.NEAREST);im.paste(source,(18,62))
        draw.text((18,388),'Xanh: YuNet · vàng: hiệu chỉnh · hồng: dlib',font=font(16),fill='#c6d2e3')
        draw.text((18,412),'Lục: E4A tham chiếu · trắng: điểm tay nếu có',font=font(16),fill='#c6d2e3')
        entries=[('YuNet / bộ đọc cũ',r['raw_yunet_score'],'raw_yunet'),
            ('Hiệu chỉnh / bộ đọc cũ',r['calibrated_score'],'calibrated'),
            ('dlib68 HOG / bộ đọc cũ',dr['score'],'dlib_hog_primary'),
            ('dlib68 HOG / học đúng vùng cắt',final.get(key,{}).get('score'),'dlib_hog_primary')]
        for j,(name,score,tag) in enumerate(entries):
            y=60+j*90
            draw.text((428,y),name,font=font(18),fill='#d8e4f5')
            draw.text((428,y+27),result_text(score),font=font(20),fill='#ffd35b' if score is not None and score>=.5 else '#eaf3ff')
            p=OUT/f'crops/{key[0]}_{key[1]}_{tag}.png'
            if p.exists():im.paste(Image.open(p).convert('RGB').resize((256,64),Image.Resampling.NEAREST),(835,y))
        card=f'cards/{key[0]}_{key[1]}.png';im.save(OUT/card)
        combined.append(dict(source_id=key[0],frame_index=key[1],subject_id=r['subject_id'],role=r['role'],label=r['label'],label_scope=r['label_scope'],
            historical_exact_label=r['historical_exact_label'],evaluation_partition=r['evaluation_partition'],source_seconds=r['source_seconds'],
            raw_yunet_score=r['raw_yunet_score'],geometry_calibrated_score=r['calibrated_score'],crossfit_calibrated_score=cr['score'] if cr else None,
            crossfit_raw_score=cross.get((*key,'raw_YuNet'),{}).get('score'),dlib68_hog_score=dr['score'],dlib68_hog_status=dr['status'],
            dlib68_hog_adapted_score=final.get(key,{}).get('score'),
            cached_E4A_reference_score=r.get('cached_E4A_score'),card=card,manual_coordinates_available=key in manual))
    base.save('combined_comparison.json',combined)
    with (OUT/'SO_SANH_TONG_HOP.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(combined[0]));w.writeheader();w.writerows(combined)
    focus=[r for r in combined if r['role']=='focus']
    sheet=Image.new('RGB',(1120,440*len(focus)))
    for i,r in enumerate(focus):sheet.paste(Image.open(OUT/r['card']),(0,440*i))
    sheet.save(OUT/'NAM_CA_KHO.png')
    # Ground truth example already in the historical closed set; keep classification and geometry distinct.
    example=next(r for r in manual.values() if r['source_id']=='4-2' and r['frame_index']==0)
    gt=np.asarray(example['manual_points'])
    base.save('focus_manual_ground_truth_example.json',dict(source_id='4-2',frame_index=0,manual_index=example['manual_index'],
        manual_corner_spans_px=[float(np.linalg.norm(gt[a]-gt[z])) for a,z in [(36,39),(42,45)]],
        dlib68=next((r for r in base.read(DLIB/'manual_coordinate_errors.json') if r['source_id']=='4-2' and r['frame_index']==0),None),
        pfld68=next((r for r in base.read(DLIB/'manual_pfld68_errors.json') if r['source_id']=='4-2' and r['frame_index']==0),None)))


def documents():
    rows=summary_rows();m=base.read(DLIB/'metrics.json');a=m['manual_coordinates'];common=a['common_detected_frames']
    counts=base.read(ADAPT/'eligibility_after_face_detection.json');model=base.read(OUT/'adapter.json')
    runtime=base.read(DLIB/'runtime_summary.json');speed=runtime['historical_48_hog_plus_landmark_ms']
    final=base.read(DLIB/'classifier_adaptation/metrics.json');best_new=final['focus_people_24']['dlib_HOG'];baseline=base.read(OUT/'metrics.json')['held_out_people']['raw_yunet_score']
    deploy=best_new['closed_correct']>baseline['closed_correct'] and best_new['open_false_alarm']<=baseline['open_false_alarm'] and best_new['open_missing']<=baseline['open_missing']
    decision=dict(experiment_complete=True,production_change=False,new_human_labels=0,
        crop_only_recommended=False,scarce_classifier_retraining_recommended=False,
        dlib68_adapted_small_set_improves_over_raw_yunet=deploy,dlib68_recommended_for_production=False,
        independent_test=False,manual_point_audit_frames=a['manual_frames'],all_attempts_retained=True)
    base.save('decision.json',decision)
    outcome=(f"dlib 68 với bộ tìm mặt HOG và bộ đọc đã học đúng vùng cắt nhận {best_new['closed_correct']}/5 ca nhắm, báo nhắm nhầm {best_new['open_false_alarm']}/19 ca mở, thiếu {best_new['closed_missing']+best_new['open_missing']}/24 khung." )
    text=f"""# Kết quả bước cải thiện tiếp theo

Đã chạy hiệu chỉnh vùng cắt, huấn luyện lại bộ đọc ảnh với đối chứng, và thử thêm dlib 68 điểm. {outcome}

**Cải thiện đo được:** điểm mắt gần nhãn tay hơn khoảng21% trên cùng155 khung; bộ tìm mặt HOG có kết quả đủ48 khung nhãn cũ, thay vì thiếu6 khung của YuNet. **Chưa giải quyết được:** vẫn bỏ sót3/5 ca nhắm khó. Không có một nhánh thắng mọi tiêu chí.

**Chưa thay mô hình đang sử dụng.** Các kết quả dưới đây là phép chẩn đoán trên dữ liệu cũ đã được xem trước, chưa phải bằng chứng dùng ổn định trên camera mới.

YuNet là bộ tìm mặt và5 điểm thô; PFLD và dlib dự đoán các điểm trên mặt, trong đó có mắt; ELG là bộ dự đoán điểm chuyên vùng mắt. Bộ đọc ảnh mắt nhận hai ảnh mắt đã cắt và trả điểm mở/nhắm, không tự đo độ chính xác vị trí mí.

## Việc đã làm và kết quả so sánh

Cùng 24 khung từ người 2, 4, 11: **5 nhắm, 19 mở**, đều có nhãn cặp mắt do người duyệt trước đây. Đây là nhóm chính vì cả phần hiệu chỉnh vùng cắt lẫn bộ đọc ảnh đều không học từ người đang được dự đoán. Mọi nhánh giữ ngưỡng điểm nhắm **0,5**; điểm 0–1 không phải xác suất đã được kiểm chuẩn.

{table_md(rows)}

## So lại toàn bộ48 khung nhãn cũ, cùng mẫu số với đợt ELG

{table_md(full48_rows())}

Phép học lại dlib có dự đoán tách người ở cả48 khung. Với nhánh hiệu chỉnh vùng cắt, chỉ24 khung chính tách người hoàn toàn ở cả hai thành phần;24 khung còn lại thuộc người đã dùng để học hình học, nên chỉ là đối chiếu bổ sung. dlib học đúng vùng cắt có2/5 nhắm,2/43 báo nhầm và0/48 thiếu: giảm thiếu kết quả, nhưng nhận ít ca nhắm hơn nhánh ELG phụ3/5 của đợt trước.

“Thiếu” được giữ trong mẫu số, không biến thành dự đoán mở. Hai dòng E4A là tham chiếu ngoại tuyến dùng tọa độ đã lưu; chúng không phải mô hình mới chạy được từ camera.

## Hiệu chỉnh vùng cắt đã học gì?

Đã lấy 240 khung không có nhãn trạng thái mắt từ người 6, 7, 9, 12, 13. YuNet tìm được đúng một mặt ở **161 khung**; 79 khung còn lại bị loại khỏi việc học quy tắc cắt, được ghi lại đầy đủ. Dùng tọa độ tự động có sẵn làm tham chiếu vị trí/kích thước vùng mắt, không coi là điểm mí do người đánh dấu.

Thử hai quy tắc nhỏ: độ lệch trung bình cố định và hồi quy theo tư thế mặt. Chọn bằng cách lần lượt giữ riêng từng người trong nhóm học, đo sai số vùng cắt trên người đó; không dùng điểm mở/nhắm để chọn. Quy tắc được chọn là **{model['kind']}**: sai số quy đổi {model['selection_scores']['constant']:.4f}, so với {model['selection_scores']['ridge_alpha10']:.4f} của hồi quy (nhỏ hơn tốt hơn; đây không phải số điểm ảnh hay độ chính xác phân loại).

Khi giữ bộ đọc ảnh cũ, nhận nhắm tăng 1/5 → 3/5 nhưng báo nhầm tăng 3/19 → 6/19. **Đổi hình học vùng cắt đơn thuần chưa đạt yêu cầu.**

## Huấn luyện lại đã giúp đến đâu?

Lần giữ riêng cả ba người 2,4,11 có 63 cặp nhãn tay ứng viên để học từ người khác: 60 mở,3 nhắm. Sau khi yêu cầu có mặt và đủ hai vùng mắt, chỉ còn **{counts['eligible_open']} mở, {counts['eligible_closed']} nhắm**; ảnh nhắm người14 mất mặt. Không dùng 114 khung thừa hưởng nhãn từ sự kiện nhắm của người4, vì chúng khác loại nhãn và người4 đang nằm trong nhóm đánh giá.

Huấn luyện 3 nhánh trên cùng ảnh hợp lệ: E4A đối chứng, YuNet, và vùng đã hiệu chỉnh. Mỗi nhánh dùng cùng kiến trúc nhỏ, cùng khởi tạo và lượt lấy ảnh, 300 bước cập nhật, 3 lần khởi tạo 11/29/47; lấy trung bình cả ba, không chọn lần đẹp nhất. Kết quả nhánh hiệu chỉnh chỉ đạt 2/5 nhắm,2/19 báo nhầm.

Đã chạy tiếp đúng các nhóm người cũ để tận dụng thêm nhãn: nhóm 0 giữ người3,8,10,14; nhóm1 giữ người2,6,11 (người1 loại khỏi toàn bộ việc học mới); nhóm2 giữ người4,5,7,9,12,13. Với từng người, bộ đọc ảnh chưa học ảnh của người đó. Mỗi nhóm có 4–5 ảnh nhắm hợp lệ để học. Nhánh hiệu chỉnh vẫn 2/5 nhắm,2/19 báo nhầm. Đối chứng E4A đạt4/5 và0/19, cho thấy việc học lại ít nhãn chưa giải quyết lệch vùng mắt.

Tổng cộng đã huấn luyện **45 mô hình nhỏ** theo các cấu hình cố định (9 lượt kiểm người trong nhóm học,9 mô hình giữ riêng ba người,27 mô hình chia nhóm cũ); lưu36 bộ trọng số cuối. Có dao động giữa các lần khởi tạo; xem bảng từng lần trong `classifier_adaptation/*metrics.json`. Không điều chỉnh ngưỡng theo 5 ca khó.

## Lượt cuối: học bộ đọc ảnh cho chính vùng dlib

Do điểm dlib gần nhãn tay hơn nhưng bộ đọc cũ không nhận được ca nhắm nào, đã huấn luyện thêm bộ đọc cho vùng cắt dlib, cùng ngân sách300 bước và3 lần khởi tạo. HOG tìm được mặt trên đủ87 ảnh nhãn cặp mắt cũ (đã loại người1); vì thế không mất ảnh nhắm người14 như khi dùng YuNet. Mỗi nhóm giữ riêng người có5–6 ảnh nhắm để học, so với4–5 ảnh của YuNet.

Có đối chứng E4A học trên đúng cùng ảnh và cùng lượt lấy mẫu. Lượt này thêm18 mô hình nhỏ, nâng tổng cả đợt lên **63 lượt huấn luyện,54 bộ trọng số cuối được lưu**. Không học tọa độ dlib từ159 khung nhãn tay và không dùng nhãn sự kiện thừa hưởng.

Kết quả nhánh dlib đã học vùng cắt: **2/5 nhắm,0/19 báo nhầm,0/24 thiếu** ở nhóm chính; **2/5 nhắm,2/43 báo nhầm,0/48 thiếu** trên toàn bộ48 khung cũ. Chỉ nhận được4-2/0 và4-2/4146; vẫn bỏ sót11-1/8502 và cả hai khung nhắm của2-1. Trên toàn87 cặp nhãn tay cũ, kết quả là **4/8 nhắm,3/79 báo nhầm,0/87 thiếu**; mọi dự đoán bộ đọc đều tách người.

Đây là các bộ trọng số để đánh giá theo nhóm người, chưa phải một mô hình triển khai cuối đã kiểm trên camera mới. Phép thử dừng ở ngân sách cố định này; không hạ ngưỡng để cứu5 ca đã biết và không chọn lần khởi tạo đẹp nhất.

## Lần này đã đo được vị trí mắt bằng nhãn tay

Đã tìm thấy bộ tọa độ gốc trong `data/DROZY/annotations-manual`, khớp **159/159 khung** của người2,4,11 với video bằng đủ ngày/giờ/phút/giây/mili giây. Không ghép theo khung gần nhất. Có đúng **một khung trùng** bộ nhãn mở/nhắm cũ:4-2/0; 158 khung còn lại chỉ có tọa độ, không được tự gán nhắm/mở.

Đo khoảng cách giữa điểm dự đoán và điểm người đánh dấu ở **12 điểm quanh hai mắt**, tính bằng điểm ảnh của ảnh nguồn512×424:

- dlib68 tìm được một mặt trên **{a['detected_frames']}/{a['manual_frames']} khung**, thiếu{a['missing']}; sai số trung bình trên các khung có kết quả **{a['mean_eye_point_error_px']:.3f} điểm ảnh**.
- PFLD68 với YuNet có kết quả trên **{a['pfld68']['frames']}/{a['manual_frames']} khung**, thiếu{a['pfld68']['missing']}; sai số trung bình có điều kiện **{a['pfld68']['mean_eye_point_error_px']:.3f} điểm ảnh**.
- So trên **cùng {common['frames']} khung mà cả hai đều có kết quả**: PFLD68 **{common['pfld68_mean_eye_error_px']:.3f}**, dlib68 **{common['dlib68_mean_eye_error_px']:.3f} điểm ảnh**. Việc không tìm thấy mặt được báo riêng, không tính là sai số0.
- Chiều rộng mắt theo hai khóe **do người đánh dấu** có trung vị **{a['manual_corner_span_px']['median']:.2f} điểm ảnh**, khoảng phân vị10–90 là {a['manual_corner_span_px']['p10']:.2f}–{a['manual_corner_span_px']['p90']:.2f}. Đây là phép đo thật trên318 mắt trong bộ này, khác với chiều rộng ước tính từ PFLD trước đó.

Khung4-2/0 có chiều rộng hai mắt theo nhãn tay khoảng9,10 và9,95 điểm ảnh. Với mắt nhỏ như vậy, lệch2–3 điểm ảnh là đáng kể. Tuy nhiên chưa thể quy mọi lỗi cho độ phân giải; vị trí vùng cắt, mô hình và khác biệt ảnh hồng ngoại cùng ảnh hưởng.

So sánh này đo cả nhánh PFLD+YuNet và dlib+HOG, dùng hai bộ tìm mặt khác nhau; chưa tách được mức đóng góp của riêng bộ dự đoán điểm. Nhãn tay là thước đối chiếu có sẵn, vẫn có sai khác của người đánh dấu; chưa có phép đo lặp giữa nhiều người đánh dấu trên bộ này.

dlib68 chạy với **HOG** (bộ tìm mặt bằng đặc trưng hướng đường biên), vì tác giả cho biết mô hình cần hộp mặt theo cách này. Nhánh phụ dùng lại hộp YuNet để đo ảnh hưởng của hộp mặt. Không huấn luyện dlib68 trên159 khung nhãn tay.

Tệp mô hình dlib nặng **{runtime['model_file_bytes']/1000000:.1f} MB**. Trên48 ảnh nguồn512×424, thời gian tìm mặt cộng dự đoán điểm có trung vị **{speed['median']:.1f} mili giây/khung**, phân vị95 là **{speed['p95']:.1f} mili giây/khung** (95% số lượt đo không vượt mức đó). Chưa tính đọc video, bộ đọc ảnh mắt và camera; đây là đo khảo sát trênCPU máy này, chưa phải đo trên bo mạch đích. Vì thế nhánh này hiện phù hợp làm đối chứng trên máy tính, chưa thể coi là lời giải gọn để đưa thẳng lên bo mạch.

## Kết luận thực hành

{outcome} Đọc kết quả nhận mở/nhắm cùng sai số điểm và số khung mất kết quả ở trên; không dùng một con số thay cho cả ba việc.

Hiệu chỉnh hình học và học lại từ vài ảnh nhắm chưa đủ để thay bộ đang dùng. dlib68 có tiến bộ về sai số điểm và giảm khung thiếu, nhưng vẫn bỏ sót3/5 ca nhắm. Chưa được chứng minh trên chuỗi video dài, dữ liệu camera đích hoặc phần cứng đích. Cần thêm nhãn mở/nhắm ở nhiều người và nhãn điểm mí khớp camera đích để quyết định mô hình cuối. Bộ159 khung nhãn tay nay đã sẵn sàng dùng làm thước đo tọa độ; không cần bắt đầu từ việc tự vẽ lại toàn bộ dữ liệu.

## Xem và chạy lại

- `SO_SANH_TRUOC_SAU.html`: lọc5 ca khó,24 khung chính,48 khung cũ và khung ngữ cảnh; xem vùng mắt cùng điểm nhắm.
- `NAM_CA_KHO.png`: ảnh ghép5 ca khó, phóng bằng láng giềng gần nhất, không tạo thêm chi tiết.
- `SO_SANH_TONG_HOP.csv`: kết quả81 khung với phạm vi nhãn rõ ràng.
- `dlib68/manual_coordinate_errors.json`, `manual_common_frame_errors.json`: sai số tọa độ từng khung.
- `CHAY_LAI.ps1`: chạy lại trong thư mục mới; không ghi đè kết quả cũ.
- `verification.json`: kiểm tra dữ liệu, nhóm người, trọng số, nhãn và báo cáo.

Nguồn: [Định dạng dữ liệu DROZY](https://www.drozy.uliege.be/); [bài báo mô tả cách tạo tọa độ tự động chuyên từng người](https://orbi.uliege.be/bitstream/2268/191620/1/2016_WACV-copyrighted.pdf); [mô hình dlib và yêu cầu hộp mặt](https://github.com/davisking/dlib-models). Tham chiếu E4A dùng tọa độ tự động có sẵn; bài báo mô tả bộ bám điểm học theo từng người từ nhãn tay, nên không coi mức4/5 của E4A là kết quả của một mô hình tổng quát chưa biết người. Tác giả dlib lưu ý giới hạn dùng thương mại từ dữ liệu huấn luyện iBUG; lần này chỉ thử nghiệm nghiên cứu cục bộ.
"""
    (OUT/'KET_LUAN_DE_DOC.md').write_text(text,encoding='utf-8')
    combined=base.read(OUT/'combined_comparison.json')
    tr=''.join(f"<tr><td>{html.escape(name)}</td><td>{s['closed_correct']}/{s['closed_total']}</td><td>{s['open_false_alarm']}/{s['open_total']}</td><td>{s['closed_missing']+s['open_missing']}/{s['frames']}</td></tr>" for name,s in rows)
    tr48=''.join(f"<tr><td>{html.escape(name)}</td><td>{s['closed_correct']}/{s['closed_total']}</td><td>{s['open_false_alarm']}/{s['open_total']}</td><td>{s['closed_missing']+s['open_missing']}/{s['frames']}</td></tr>" for name,s in full48_rows())
    cards=[]
    for r in sorted(combined,key=lambda x:(x['role']!='focus',x['source_id'],x['frame_index'])):
        scope='nhãn cặp mắt do người duyệt' if r['historical_exact_label'] else 'ngữ cảnh; không chấm đúng/sai mở–nhắm'
        cards.append(f"<article data-focus='{int(r['role']=='focus')}' data-hist='{int(r['historical_exact_label'])}' data-held='{int(r['historical_exact_label'] and r['evaluation_partition']=='held_out_people')}'><h3>{r['source_id']} · khung {r['frame_index']}</h3><p>{scope} · thời gian nguồn {r['source_seconds'] if r['source_seconds'] is not None else 'không có'} giây · <a href='{r['card']}'>Mở ảnh lớn</a></p><img src='{r['card']}' alt='Vùng mắt và kết quả khung {r['source_id']} {r['frame_index']}' loading='lazy'></article>")
    body=f"""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>So sánh các bước cải thiện mắt IR</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#0a1321;color:#dfebfc;font:17px/1.6 'Segoe UI',sans-serif}}main{{max-width:1200px;margin:auto;padding:24px}}h1{{line-height:1.2;font-size:34px}}h2{{font-size:24px}}a{{color:#68d6ff}}.note{{background:#14253a;padding:18px;border-left:4px solid #ffd35b}}.table{{overflow-x:auto}}table{{border-collapse:collapse;min-width:680px;width:100%}}th,td{{padding:10px;border-bottom:1px solid #314156;text-align:left}}select{{padding:10px;font:inherit;background:#172a43;color:white;max-width:100%}}article{{background:#101d2e;padding:16px;margin:24px 0;border:1px solid #293c54;border-radius:12px}}article img{{width:100%;height:auto;display:block}}article h3{{margin:0}}[hidden]{{display:none!important}}.muted{{color:#a8bed6}}@media(max-width:600px){{main{{padding:14px}}h1{{font-size:27px}}article{{padding:8px}}}}</style>
<main><p class="muted">DROZY · thử nghiệm cục bộ · 15/11/2026</p><h1>Đã thử hiệu chỉnh vùng mắt và học lại bộ đọc ảnh</h1><p class="note">{html.escape(outcome)} Kết quả là phép chẩn đoán trên bộ cũ; chưa thay mô hình đang dùng. Nhận đúng mở/nhắm và bám đúng điểm mí là hai phép đo riêng.</p>
<p><a href="KET_LUAN_DE_DOC.md">Đọc kết luận đầy đủ</a> · <a href="SO_SANH_TONG_HOP.csv">Bảng số liệu</a> · <a href="NAM_CA_KHO.png">Ảnh5 ca khó</a> · <a href="dlib68/manual_common_frame_errors.json">Sai số so trên cùng khung</a> · <a href="verification.json">Kiểm tra</a></p>
<h2>So sánh trên cùng24 khung giữ riêng</h2><p>5 nhắm,19 mở từ người2,4,11. Thiếu kết quả giữ trong mẫu số. E4A là tham chiếu ngoại tuyến. Các phép thử đều được giữ lại, gồm cả kết quả không tốt.</p><div class="table"><table><thead><tr><th>Cách chạy</th><th>Đúng nhắm</th><th>Báo nhắm nhầm</th><th>Thiếu</th></tr></thead><tbody>{tr}</tbody></table></div>
<h2>So với đợt ELG trên cùng48 khung cũ</h2><div class="table"><table><thead><tr><th>Cách chạy</th><th>Đúng nhắm</th><th>Báo nhắm nhầm</th><th>Thiếu</th></tr></thead><tbody>{tr48}</tbody></table></div><p>Nhánh dlib học đúng vùng cắt giảm khung thiếu xuống0/48, nhưng vẫn bỏ sót3/5 ca nhắm; không thắng nhánh ELG phụ về số ca nhắm nhận được. Chưa thay mô hình đang dùng.</p>
<h2>Đo điểm mắt với159 khung có tọa độ do người đánh dấu</h2><p>Khớp đúng thời điểm159/159; một khung trùng4-2/0. Không tự gán nhãn mở/nhắm cho158 khung còn lại. Trên cùng{common['frames']} khung có kết quả ở cả hai: sai số PFLD68 {common['pfld68_mean_eye_error_px']:.3f}, dlib68 {common['dlib68_mean_eye_error_px']:.3f} điểm ảnh nguồn. Số khung thiếu được báo riêng trong kết luận.</p>
<h2>Xem từng khung</h2><p>Ảnh mắt được phóng bằng cách giữ ô điểm ảnh; hình phóng không bổ sung chi tiết. Điểm nhắm từ0–1, ngưỡng0,5; không phải xác suất đã kiểm chuẩn. Ở khung ngữ cảnh, dòng “học theo nhóm” có thể thiếu vì không nằm trong bộ nhãn dùng cho phép huấn luyện này.</p>
<label for="scope">Nhóm hiển thị: </label><select id="scope"><option value="focus">5 ca nhắm khó</option><option value="held">24 khung nhóm giữ riêng</option><option value="hist">48 khung nhãn cũ</option><option value="context">33 khung ngữ cảnh</option><option value="all">Tất cả81 khung</option></select><p id="count"></p>{''.join(cards)}
<script>const s=document.querySelector('#scope');function filter(){{let n=0;document.querySelectorAll('article').forEach(a=>{{let show=s.value==='all'||s.value==='context'&&a.dataset.hist==='0'||['focus','held','hist'].includes(s.value)&&a.dataset[s.value]==='1';a.hidden=!show;if(show)n++}});document.querySelector('#count').textContent=`Đang xem ${{n}} khung`;}}s.addEventListener('change',filter);filter();</script></main></html>"""
    (OUT/'SO_SANH_TRUOC_SAU.html').write_text(body,encoding='utf-8')


def finalize():
    protected=base.read(OUT/'protected_before.json');checks={p:base.sha(p)==h for p,h in protected.items()}
    base.save('protected_verification.json',dict(files=len(checks),unchanged=all(checks.values()),checks=checks,new_human_labels=0));assert all(checks.values())
    folder=OUT/'delivered_code';folder.mkdir(exist_ok=True)
    names=['crop_adapter_20261115.py','crop_classifier_adapt_20261115.py','dlib68_followup_20261115.py','dlib_classifier_adapt_20261115.py','report_crop_followup_20261115.py','verify_crop_followup_20261115.py']
    snapshots={}
    for name in names:
        p=ROOT_TOOLS/name;shutil.copyfile(p,folder/name);snapshots[name]=base.sha(p)
    base.save('delivered_code/manifest.json',snapshots)
    base.save('environment.json',dict(python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__,
        main_environment=str(base.ROOT/'.venv'),dlib_environment=str(base.ROOT/'.venv_elg')))
    base.save('execution_notes.json',dict(
        collector_video_rate_correction='Initial classifier collector assumed30fps; stopped before training; fixed to exact stream rate15or30 and reran. All87 reconstructed E4A crops match cached pixels exactly.',
        eligibility='Initial expected-positive assertion3 corrected to minimum2 after documented loss of subject14 face; budget/threshold untouched.',
        model_download='Slow dlib.net download interrupted; official author GitHub mirror used. Partial file kept separately; actual full weight SHA recorded.',
        original_sources_untouched=True,production_model_replacement=False))
    ps=r'''param([Parameter(Mandatory=$true)][string]$Destination)
$ErrorActionPreference='Stop'
$workspace='D:\test_cam'
$main=Join-Path $workspace 'ir_eeg_poc\.venv\Scripts\python.exe'
$elg=Join-Path $workspace 'ir_eeg_poc\.venv_elg\Scripts\python.exe'
if(Test-Path -LiteralPath $Destination){throw 'Use a new, empty destination path.'}
$env:CROP_ADAPTER_OUT=[System.IO.Path]::GetFullPath($Destination)
Set-Location -LiteralPath $workspace
function Run-Step([string]$py,[string]$module,[string]$stage){ & $py -m $module $stage; if($LASTEXITCODE -ne 0){throw "Failed: $module $stage"}}
foreach($stage in @('freeze','collect','fit','evaluate')){Run-Step $main 'ir_eeg_poc.tools.crop_adapter_20261115' $stage}
foreach($stage in @('freeze','collect','train','crossfit')){Run-Step $main 'ir_eeg_poc.tools.crop_classifier_adapt_20261115' $stage}
# Reuse the already downloaded, SHA-verified weights. No new training of dlib.
$original=Join-Path $PSScriptRoot 'dlib68'
$target=Join-Path $env:CROP_ADAPTER_OUT 'dlib68'
New-Item -ItemType Directory -Path $target | Out-Null
foreach($name in @('protocol.json','model_manifest.json','shape_predictor_68_face_landmarks.dat')){Copy-Item -LiteralPath (Join-Path $original $name) -Destination (Join-Path $target $name)}
Run-Step $main 'ir_eeg_poc.tools.dlib68_followup_20261115' 'prepare'
Run-Step $main 'ir_eeg_poc.tools.dlib68_followup_20261115' 'baseline'
Run-Step $elg 'ir_eeg_poc.tools.dlib68_followup_20261115' 'infer'
Run-Step $main 'ir_eeg_poc.tools.dlib68_followup_20261115' 'evaluate'
Run-Step $main 'ir_eeg_poc.tools.dlib68_followup_20261115' 'runtime'
Run-Step $main 'ir_eeg_poc.tools.dlib_classifier_adapt_20261115' 'freeze'
Run-Step $elg 'ir_eeg_poc.tools.dlib68_followup_20261115' 'infer_classifier'
Run-Step $main 'ir_eeg_poc.tools.dlib_classifier_adapt_20261115' 'run'
foreach($stage in @('assets','documents','finalize')){Run-Step $main 'ir_eeg_poc.tools.report_crop_followup_20261115' $stage}
& $main -m ir_eeg_poc.tools.verify_crop_followup_20261115
if($LASTEXITCODE -ne 0){throw 'Verification failed'}
'''
    (OUT/'CHAY_LAI.ps1').write_text(ps,encoding='utf-8-sig')


ROOT_TOOLS=base.ROOT/'tools'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['assets','documents','finalize']);a=p.parse_args();globals()[a.stage]()
