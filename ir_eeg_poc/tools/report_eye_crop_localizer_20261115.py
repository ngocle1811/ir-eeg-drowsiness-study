"""Readable local report for the fixed-budget manual IR eye crop experiment."""
import argparse
import csv
import html
import json
import platform
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps

from . import eye_crop_localizer_20261115 as core

OUT=core.OUT


def font(size=20):return ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',size)
def state(score):return 'thiếu kết quả' if score is None else f"{'NHẮM' if score>=.5 else 'MỞ'} · điểm {score:.3f}"


def comparison_rows(scope):
    old=core.read(core.PREV/'metrics.json')['all_historical' if scope=='historical_48' else 'held_out_people']
    new=core.read(OUT/'state_metrics.json')[scope]
    result=[('PFLD 68 + bộ đọc cũ',old['PFLD_E4A_rule_score']),('YuNet + bộ đọc cũ',old['raw_yunet_score']),
        ('Hiệu chỉnh hình học đợt trước',old['calibrated_score']),('Vị trí trung bình từ cùng nhãn tay',new['manual_mean']),
        ('Mô hình đọc ảnh định vị mắt mới',new['cnn_ensemble'])]
    if scope=='historical_48':
        elg=core.read(core.ROOT/'outputs/elg_eye_20261115_run01/metrics.json')['ELG']
        side=next(r for r in elg if r['arm']=='pfld68_corners_diagnostic' and r['branch']=='raw_classifier')
        result.insert(2,('ELG dùng khóe PFLD (đợt trước)',dict(frames=48,closed_total=5,closed_correct=side['closed_correct'],open_total=43,
            open_false_alarm=side['open_false_closed'],closed_missing=side['closed_missing'],open_missing=side['open_missing'])))
    d=core.read(core.PREV/'dlib68/classifier_adaptation/metrics.json')[scope if scope=='historical_48' else 'focus_people_24']['dlib_HOG']
    result.append(('dlib68 + bộ đọc học lại (đợt trước)',d))
    result.append(('E4A: tọa độ có sẵn, đối chiếu ngoại tuyến',old['cached_E4A_score']))
    return result


def table_md(rows):
    t=['| Cách chạy | Đúng ca nhắm | Báo nhắm nhầm | Thiếu kết quả |','|---|---:|---:|---:|']
    for name,m in rows:t.append(f"| {name} | {m['closed_correct']}/{m['closed_total']} | {m['open_false_alarm']}/{m['open_total']} | {m['closed_missing']+m['open_missing']}/{m['frames']} |")
    return '\n'.join(t)


def assets():
    rows=core.read(OUT/'state_predictions.json');manual={(r['source_id'],r.get('frame_index')):r for r in core.read(OUT/'samples.json') if r['split']=='evaluation'}
    (OUT/'cards').mkdir(exist_ok=True);combined=[]
    for r in rows:
        key=r['source_id'],r['frame_index'];im=Image.new('RGB',(1120,440),'#0e1b2d');d=ImageDraw.Draw(im)
        label={'closed':'nhắm','open':'mở'}[r['label']] if r['historical_exact_label'] else 'chưa có nhãn mở/nhắm chính xác cho khung'
        d.text((16,10),f'{key[0]} · khung {key[1]} · nhãn: {label}',font=font(23),fill='#eaf3ff')
        photo=Image.open(OUT/r['image']).convert('RGB');draw=ImageDraw.Draw(photo)
        for arm,color in [('manual_mean','#ffce53'),('cnn_ensemble','#43dce8')]:
            for box in r['localizer'][arm]['boxes']:draw.rectangle(box,outline=color,width=1)
            corners=r['localizer'][arm]['corners']
            if corners is not None:
                for x,y in np.asarray(corners).reshape(-1,2):draw.ellipse((x-1,y-1,x+1,y+1),fill=color)
        if key in manual:
            gt=np.asarray(manual[key]['manual_points'])
            for _,group,_ in core.EYES:
                for x,y in gt[list(group)]:draw.ellipse((x-1,y-1,x+1,y+1),fill='white')
        if r['face'] is not None:
            x,y,w,h=r['face'][:4];iw,ih=photo.size
            region=(max(0,int(x-.25*w)),max(0,int(y-.15*h)),min(iw,int(x+1.25*w)),min(ih,int(y+1.15*h)))
            photo=photo.crop(region)
        photo=ImageOps.contain(photo,(384,310),Image.Resampling.NEAREST);im.paste(photo,(16+(384-photo.width)//2,62+(310-photo.height)//2))
        d.text((16,385),'Vàng: vị trí trung bình · lam: mô hình mới',font=font(16),fill='#bbcee2')
        d.text((16,410),'Trắng: khóe mắt nhãn tay nếu có đúng khung',font=font(16),fill='#bbcee2')
        for tag in ['raw_yunet','cached_E4A']:
            src=core.PREV/f'crops/{key[0]}_{key[1]}_{tag}.png'
            if src.exists():
                dest=OUT/f'crops/{key[0]}_{key[1]}_{tag}.png';dest.parent.mkdir(exist_ok=True);shutil.copyfile(src,dest)
        entries=[('YuNet / bộ đọc cũ',r['raw_yunet_score'],'raw_yunet'),
            ('Vị trí trung bình / cùng bộ đọc',r['localizer']['manual_mean']['score'],'manual_mean'),
            ('Mô hình định vị mới / cùng bộ đọc',r['localizer']['cnn_ensemble']['score'],'cnn_ensemble'),
            ('E4A / tọa độ có sẵn để đối chiếu',r.get('cached_E4A_score'),'cached_E4A')]
        for j,(name,score,tag) in enumerate(entries):
            y=60+j*90;d.text((420,y),name,font=font(18),fill='#cfdef1');d.text((420,y+29),state(score),font=font(20),fill='#ffd45e' if score is not None and score>=.5 else '#eaf3ff')
            p=OUT/f'crops/{key[0]}_{key[1]}_{tag}.png'
            if p.exists():im.paste(Image.open(p).convert('RGB').resize((256,64),Image.Resampling.NEAREST),(842,y))
        card=f'cards/{key[0]}_{key[1]}.png';im.save(OUT/card)
        combined.append(dict(source_id=key[0],frame_index=key[1],subject_id=r['subject_id'],role=r['role'],label=r['label'],label_scope=r['label_scope'],
            historical_exact_label=r['historical_exact_label'],localizer_person_disjoint=r['historical_exact_label'] and int(r['subject_id']) in [2,4,11],
            source_seconds=r['source_seconds'],image=r['image'],image_sha256=r['image_sha256'],raw_yunet_score=r['raw_yunet_score'],
            mean_score=r['localizer']['manual_mean']['score'],cnn_score=r['localizer']['cnn_ensemble']['score'],cnn_status=r['localizer']['cnn_ensemble']['status'],
            mean_boxes=r['localizer']['manual_mean']['boxes'],cnn_boxes=r['localizer']['cnn_ensemble']['boxes'],
            cached_E4A_reference_score=r.get('cached_E4A_score'),card=card))
    core.save('combined_comparison.json',combined)
    write_csv('SO_SANH_81_KHUNG.csv',combined)
    focus=[r for r in combined if r['role']=='focus'];sheet=Image.new('RGB',(1120,440*len(focus)))
    for i,r in enumerate(focus):sheet.paste(Image.open(OUT/r['card']),(0,i*440))
    sheet.save(OUT/'NAM_CA_KHO.png')
    geometry=core.read(OUT/'manual_geometry_predictions.json')
    records=[]
    for r in geometry:
        if r['split']!='evaluation':continue
        g=r['geometry'];records.append(dict(id=r['id'],source_id=r['source_id'],frame_index=r['frame_index'],subject_id=r['subject_id'],arm=r['arm'],status=r['status'],
            corner_error_px=g['corner_error_px'] if g else None,center_error_px=g['center_error_px'] if g else None,
            span_abs_error_px=g['span_abs_error_px'] if g else None,crop_iou=g['crop_iou'] if g else None))
    write_csv('SAI_SO_159_KHUNG.csv',records)
    # Keep visible examples with highest evaluation error; no selection/training follows.
    byid={r['id']:r for r in core.read(OUT/'samples.json')};others={(r['id'],r['arm']):r for r in geometry}
    worst=sorted([r for r in geometry if r['split']=='evaluation' and r['arm']=='cnn_ensemble' and r['geometry'] is not None],key=lambda r:r['geometry']['corner_error_px'],reverse=True)[:8]
    (OUT/'manual_audit').mkdir(exist_ok=True);audit=[]
    for r in worst:
        sample=byid[r['id']];pic=Image.open(OUT/sample['image']).convert('RGB');dr=ImageDraw.Draw(pic)
        for arm,color in [('manual_mean','#ffd35b'),('cnn_ensemble','#32e1ed')]:
            for q in np.asarray(others[r['id'],arm]['geometry']['corners']):
                dr.line([tuple(q[0]),tuple(q[1])],fill=color,width=1)
                for x,y in q:dr.ellipse((x-1,y-1,x+1,y+1),fill=color)
        gt=np.asarray(sample['manual_points'])
        for _,group,_ in core.EYES:
            for x,y in gt[list(group)]:dr.rectangle((x-1,y-1,x+1,y+1),outline='white')
        face=sample['face'];x,y,w,h=face[:4];pic=pic.crop((max(0,int(x-.1*w)),max(0,int(y-.1*h)),min(512,int(x+1.1*w)),min(424,int(y+1.1*h))))
        canvas=Image.new('RGB',(600,480),'#101d2e');dd=ImageDraw.Draw(canvas)
        dd.text((12,8),f"{sample['source_id']} · khung {sample['frame_index']}",font=font(23),fill='white')
        dd.text((12,40),f"Sai số4 khóe: {r['geometry']['corner_error_px']:.3f} điểm ảnh",font=font(19),fill='#d8e8ff')
        pic=ImageOps.contain(pic,(570,350),Image.Resampling.NEAREST);canvas.paste(pic,((600-pic.width)//2,80))
        dd.text((12,445),'Trắng: nhãn tay · lam: mô hình mới · vàng: trung bình',font=font(17),fill='#c6d8ee')
        path=f'manual_audit/{sample["id"]}.png';canvas.save(OUT/path);audit.append(dict(id=r['id'],source_id=sample['source_id'],frame_index=sample['frame_index'],corner_error_px=r['geometry']['corner_error_px'],image=path))
    core.save('manual_audit/index.json',audit)


def write_csv(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})


def documents():
    gm=core.read(OUT/'manual_geometry_metrics.json');common=gm['evaluation_common_yunet_frames'];cnn=common['cnn_ensemble'];mean=common['manual_mean'];states=core.read(OUT/'state_metrics.json');m=states['historical_48']['cnn_ensemble'];held=states['focus_people_24']['cnn_ensemble']
    prep=core.read(OUT/'preparation_summary.json');train=core.read(OUT/'training_complete.json');bench=core.read(OUT/'benchmark.json')
    raw=core.read(core.PREV/'metrics.json')['all_historical']['raw_yunet_score'];geometry_better=cnn['corner_error_px']['mean']<mean['corner_error_px']['mean']
    state_better=m['closed_correct']>raw['closed_correct'] and m['open_false_alarm']<=raw['open_false_alarm'] and m['closed_missing']+m['open_missing']<=raw['closed_missing']+raw['open_missing']
    reduction=100*(1-cnn['corner_error_px']['mean']/mean['corner_error_px']['mean'])
    conclusion=('Đạt tiêu chí cải thiện so với YuNet cũ trên bộ chẩn đoán này.' if geometry_better and state_better else 'Chưa đạt đồng thời tiêu chí vị trí vùng cắt và nhận nhắm/mở đã khóa trước khi học.')
    core.save('decision.json',dict(complete=True,manual_corner_geometry_improved=geometry_better,old_yunet_state_criteria_met=state_better,
        combined_criteria_met=geometry_better and state_better,production_replacement=False,independent_final_test=False,
        manual_geometry_scope='4corners/frame,not12lidpoints',new_eye_state_labels=0,new_manual_point_labels=0))
    focus=[r for r in core.read(OUT/'combined_comparison.json') if r['role']=='focus'];focustable=['| Khung nhắm có nhãn cũ | Điểm bộ đọc sau cắt mới | Kết quả |','|---|---:|---|']
    for r in focus:focustable.append(f"| {r['source_id']}/{r['frame_index']} | {r['cnn_score']:.4f} | {'nhắm' if r['cnn_score']>=.5 else 'mở — bỏ sót'} |" if r['cnn_score'] is not None else f"| {r['source_id']}/{r['frame_index']} | — | thiếu |")
    geometry_lines=['| Cách định vị | Khung có kết quả /159 | Sai số4 khóe trên cùng155 khung, điểm ảnh | Sai số tâm mắt | Sai số chiều rộng | Độ trùng vùng cắt |','|---|---:|---:|---:|---:|---:|']
    names={'manual_mean':'Vị trí trung bình từ cùng nhãn tay','cnn_ensemble':'Mô hình định vị mới, trung bình3 lần','PFLD68_YuNet':'PFLD68 + YuNet, dùng lại kết quả cũ','dlib68_HOG':'dlib68 + HOG, dùng lại kết quả cũ'}
    for arm,name in names.items():
        x=common[arm];coverage=gm['evaluation'][arm]['valid'];geometry_lines.append(f"| {name} | {coverage}/159 | {x['corner_error_px']['mean']:.3f} | {x['center_error_px']['mean']:.3f} | {x['span_abs_error_px']['mean']:.3f} | {x['crop_iou']['mean']:.3f} |")
    selected='; '.join(f"lần {x['seed']}: bước{x['selected_update']}, sai số nhóm chọn{x['selected_selection_corner_error_px']:.3f}px" for x in train['models'])
    text=f"""# Kết quả học định vị vùng mắt từ ảnh IR và nhãn tọa độ tay

**Đã chạy xong:** mô hình định vị vùng mắt đọc nội dung ảnh hồng ngoại, được học bằng tọa độ do người đánh dấu trong DROZY. Giữ nguyên bộ đọc mở/nhắm cũ trong toàn bộ phép so sánh.

**Kết quả chính:** sai số4 khóe mắt trên cùng155 khung giữ riêng từ **{mean['corner_error_px']['mean']:.3f} xuống {cnn['corner_error_px']['mean']:.3f} điểm ảnh**, thay đổi {reduction:.1f}% theo hướng giảm. Sau khi cắt bằng mô hình mới, bộ đọc nhận **{m['closed_correct']}/5 ca nhắm**, báo nhắm nhầm **{m['open_false_alarm']}/43 ca mở**, thiếu **{m['closed_missing']+m['open_missing']}/48 khung**. {conclusion}

Chưa thay mô hình đang dùng. Bộ48 khung và159 khung đã được xem trong các đợt nghiên cứu trước; đây là kiểm tra chẩn đoán, chưa phải kiểm tra cuối trên camera đích.

## So sánh nhận mở/nhắm trên cùng48 khung cũ

{table_md(comparison_rows('historical_48'))}

“Thiếu” vẫn giữ trong mẫu số. Cả5 ca nhắm đều từ người2,4,11 không dùng để học hoặc chọn phiên bản mô hình định vị. Trong43 ca mở,24 khung thuộc những người đã tham gia học định vị; vì vậy bảng48 là bảng đối chiếu đầy đủ, không xem cả48 là dữ liệu độc lập với mô hình mới.

## Nhóm chính tách người ở cả định vị và bộ đọc:24 khung

{table_md(comparison_rows('focus_people_24'))}

Nhóm này gồm5 nhắm,19 mở từ người2,4,11. Kết quả mô hình mới là{held['closed_correct']}/5 nhắm,{held['open_false_alarm']}/19 báo nhầm,{held['closed_missing']+held['open_missing']}/24 thiếu. Bộ đọc cũ dùng đúng nhóm trọng số chưa học người đang được dự đoán; mô hình định vị mới cũng chưa học người đó.

## Năm ca nhắm khó

{chr(10).join(focustable)}

Điểm nằm trong khoảng0–1; từ0,5 trở lên gọi là nhắm. Điểm này chưa được kiểm chuẩn để hiểu là xác suất đúng. Không hạ ngưỡng theo năm ca khó và không học bộ đọc mở/nhắm thêm lần nữa.

## Định vị đã thay đổi đến đâu?

{chr(10).join(geometry_lines)}

Đo **bốn khóe mắt mỗi ảnh**: hai khóe của mỗi mắt, khoảng cách Euclid đến nhãn tay trên ảnh nguồn512×424. Sai số tâm là khoảng cách giữa trung điểm hai khóe dự đoán và trung điểm nhãn tay; sai số chiều rộng là chênh lệch tuyệt đối độ dài đoạn nối hai khóe. Độ trùng vùng cắt (IoU, intersection over union) là diện tích giao chia diện tích hợp của hai hình chữ nhật, từ0–1; cao hơn tốt hơn. Các sai số khoảng cách nhỏ hơn tốt hơn.

So trên cùng155 khung mà YuNet có mặt để tránh lợi thế từ việc bỏ khung khó. dlib vẫn có159/159 khung, còn các nhánh dùng YuNet thiếu4/159. **Các con số này không phải sai số12 điểm mí 2,72/2,14px của đợt trước**: lần này chỉ đo bốn khóe, đúng nhiệm vụ cắt ảnh. Mô hình mới chưa xuất đường mí và chưa dùng để đo độ mở bằng tỉ số khoảng cách giữa các điểm mí.

## Dữ liệu và cách giữ riêng người

Đã đối chiếu đúng thời điểm bằng ngày/giờ/phút/giây/mili giây cho **659/659 ảnh nhãn tay**. Không ghép theo thời điểm gần nhất; không dùng nhãn tọa độ tự động làm mục tiêu học.

| Vai trò | Người | Có nhãn tay | YuNet có đúng một mặt | Mất mặt, vẫn ghi lại |
|---|---|---:|---:|---:|
| Học vị trí mắt |5,6,7,8,9,12,13,14|397|{prep['by_split']['fit']['ok']}|{prep['by_split']['fit']['not_exactly_one_face']}|
| Chọn phiên bản trọng số |3,10|103|{prep['by_split']['selection']['ok']}|{prep['by_split']['selection']['not_exactly_one_face']}|
| Đánh giá giữ riêng |2,4,11|159|{prep['by_split']['evaluation']['ok']}|{prep['by_split']['evaluation']['not_exactly_one_face']}|

Người1 loại khỏi toàn bộ việc học định vị mới. Trọng số bộ đọc ảnh cũ giữ nguyên; một số bộ đọc cũ từng học người1 trong thí nghiệm gốc. Không tạo nhãn mở/nhắm từ tọa độ và không dùng nhãn sự kiện nhắm thừa hưởng làm nhãn ảnh.

## Mô hình mới học gì, khác phép hiệu chỉnh cũ ra sao?

YuNet tìm mặt và vị trí mắt thô. Quanh mỗi vị trí đó, lấy vùng ảnh rộng1,25 lần khoảng cách hai mắt, cao0,75 lần khoảng cách đó; đưa về80×48 điểm ảnh. Mô hình đọc vùng ảnh này và dự đoán hai khóe mắt. Từ hai khóe, áp đúng quy tắc E4A để cắt ảnh32×16 cho bộ đọc cũ.

Mô hình là mạng tích chập nhỏ (CNN, convolutional neural network), **{bench['model_parameters_each']:,} tham số** cho mỗi lần học; mạng dùng chung cho hai mắt. Phóng vùng ảnh lên80×48 giúp thống nhất đầu vào, không tạo thêm chi tiết mí thật.

Đối chứng lấy trung bình vị trí khóe từ cùng nhãn tay của nhóm học, cho mỗi người trọng số bằng nhau. Đây khác quy tắc độ lệch từ tọa độ tự động đã thử trước: phép thử hiện tại tách riêng lợi ích của đọc nội dung ảnh so với trung bình nhãn tay.

Học3 lần với số khởi tạo11,29,47, mỗi lần2000 bước cập nhật; mỗi bước16 ảnh, cả hai mắt. Khi học, dịch/đổi cỡ/xoay vùng lấy ảnh trong giới hạn nhỏ, biến đổi tọa độ nhãn tương ứng; thay đổi độ sáng nhẹ. Những biến đổi này không tự tạo ảnh nhắm và không đổi nhãn trạng thái mắt.

Cứ100 bước đo sai số khóe theo điểm ảnh trên người3,10, tính hai người ngang trọng số; giữ phiên bản thấp nhất, kể cả mốc chưa học. Đã chọn: **{selected}**. Dự đoán cuối lấy trung bình cả3 bộ trọng số; không chọn lần đẹp nhất trên nhóm159 hoặc48.

## E4A tham chiếu cần hiểu thế nào?

Dòng E4A trong bảng dùng **tọa độ68 điểm đã có sẵn** của DROZY để cắt ảnh, sau đó bộ đọc cũ tính điểm. Đây là đối chiếu ngoại tuyến, chưa phải một mô hình mới tự tạo được các tọa độ ấy từ camera. Không dùng nhãn mở/nhắm để trả lời thay bộ đọc. Không coi mức4/5 ở năm ca cũ là độ chính xác80% trên dữ liệu nói chung, hoặc là giới hạn tốt nhất có thể đạt.

## Chi phí chạy và giới hạn

Ba tệp trọng số mới có tổng khoảng{sum(bench['checkpoint_bytes'])/1000000:.2f}MB. Trên CPU máy này, chuẩn bị hai vùng ảnh, chạy cả3 mô hình, đổi tọa độ và cắt ảnh cho bộ đọc mất trung vị **{bench['median_ms']:.2f} mili giây/cặp**, phân vị95 **{bench['p95_ms']:.2f} mili giây/cặp** qua100 lượt đo sau10 lượt làm nóng. Chưa tính YuNet, đọc video, bộ đọc mở/nhắm hoặc camera; chưa đo trên bo mạch đích.

Mất mặt ở YuNet vẫn là mất kết quả, không được lấy tọa độ tham chiếu hay dlib bù vào. Sai số nhãn tay và ảnh mắt nhỏ vẫn còn; giảm sai số khóe không tự bảo đảm đường mí đúng hoặc nhận nhắm chính xác.

**Quyết định:** {conclusion} Chỉ nên dùng đây làm nhánh thử nghiệm cho bước kiểm tiếp trên người/camera chưa dùng để phát triển. Giữ nguyên mô hình đang dùng và giữ lại mọi kết quả cũ.

## Tệp bàn giao

- `SO_SANH_TRUOC_SAU.html`: ảnh từng ca, bộ lọc5/24/48/81 khung, so sánh các cách cắt; có8 ảnh tọa độ sai nhiều nhất để soi lỗi.
- `SO_SANH_81_KHUNG.csv`: điểm mở/nhắm và phạm vi nhãn;33 khung ngữ cảnh không chấm đúng/sai trạng thái.
- `SAI_SO_159_KHUNG.csv`: sai số từng khung và từng nhánh; khung thiếu để trống, không gán sai số0.
- `manual_geometry_metrics.json`, `state_metrics.json`, `training_complete.json`: số liệu và lịch sử chọn trọng số.
- `models/seed11.pt`, `seed29.pt`, `seed47.pt`: đủ ba mô hình, có dấu kiểm tra tệp.
- `eye_crop_ensemble.onnx`, `onnx_export.json`: bản gộp ba mô hình để chạy suy luận bằng ONNX Runtime; có tên/kích thước đầu vào và cách đổi tọa độ. Đã so với PyTorch trên573 ảnh nhãn tay có đầu vào và kiểm cùng vùng cắt ở81 khung cũ/ngữ cảnh; không chứa bộ đọc mở/nhắm.
- `CHAY_LAI.ps1`: chạy lại trong thư mục mới; không ghi đè kết quả trước.
- `verification.json`: kiểm tra chia người, nhãn, tọa độ, trọng số và giao diện.
"""
    (OUT/'KET_LUAN_DE_DOC.md').write_text(text,encoding='utf-8')
    def html_table(scope):
        return '<div class="table"><table><thead><tr><th>Cách chạy</th><th>Đúng nhắm</th><th>Báo nhắm nhầm</th><th>Thiếu</th></tr></thead><tbody>'+''.join(f"<tr><td>{html.escape(name)}</td><td>{x['closed_correct']}/{x['closed_total']}</td><td>{x['open_false_alarm']}/{x['open_total']}</td><td>{x['closed_missing']+x['open_missing']}/{x['frames']}</td></tr>" for name,x in comparison_rows(scope))+'</tbody></table></div>'
    cards=[]
    for r in sorted(core.read(OUT/'combined_comparison.json'),key=lambda r:(r['role']!='focus',r['source_id'],r['frame_index'])):
        scope='nhãn cặp mắt do người duyệt' if r['historical_exact_label'] else 'ngữ cảnh; không chấm đúng/sai mở–nhắm'
        cards.append(f"<article data-focus='{int(r['role']=='focus')}' data-held='{int(r['localizer_person_disjoint'])}' data-hist='{int(r['historical_exact_label'])}'><h3>{r['source_id']} · khung{r['frame_index']}</h3><p>{scope} · <a href='{r['card']}'>Mở ảnh lớn</a> · <a href='{r['image']}'>Ảnh nguồn</a></p><img src='{r['card']}' alt='So sánh vùng mắt {r['source_id']} {r['frame_index']}' loading='lazy'></article>")
    audit=''.join(f"<figure><a href='{r['image']}'><img src='{r['image']}' loading='lazy' alt='Kiểm tọa độ {r['id']}'></a><figcaption>{r['source_id']}/{r['frame_index']} · {r['corner_error_px']:.3f} điểm ảnh</figcaption></figure>" for r in core.read(OUT/'manual_audit/index.json'))
    body=f"""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Học định vị vùng mắt từ ảnh IR</title><style>*{{box-sizing:border-box}}body{{margin:0;background:#091422;color:#e0edfc;font:17px/1.6 'Segoe UI',sans-serif}}main{{max-width:1200px;margin:auto;padding:24px}}h1{{font-size:34px;line-height:1.25}}h2{{font-size:24px}}a{{color:#61d9ef}}.note{{background:#142940;padding:18px;border-left:4px solid #53e0de}}.muted{{color:#afc3da}}.table{{overflow-x:auto}}table{{border-collapse:collapse;min-width:680px;width:100%}}td,th{{padding:10px;border-bottom:1px solid #2d425a;text-align:left}}select{{font:inherit;padding:9px;background:#1a2f48;color:white;max-width:100%}}article{{background:#101f32;border:1px solid #2d425a;border-radius:12px;padding:14px;margin:24px 0}}article h3{{margin:0}}article img{{display:block;width:100%;height:auto}}[hidden]{{display:none!important}}.audit{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}}figure{{margin:0;padding:10px;background:#101f32}}figure img{{width:100%;height:auto}}.scroll-hint{{font-size:14px;color:#afc3da}}@media(max-width:600px){{main{{padding:14px}}h1{{font-size:27px}}.audit{{grid-template-columns:1fr}}article{{padding:8px}}}}</style>
<main><p class="muted">DROZY · 15/11/2026 · thử nghiệm cục bộ, không thay mô hình đang dùng</p><h1>Định vị vùng mắt bằng ảnh hồng ngoại và nhãn tọa độ tay</h1><p class="note">Sai số bốn khóe trên cùng155 khung: vị trí trung bình {mean['corner_error_px']['mean']:.3f} → mô hình mới {cnn['corner_error_px']['mean']:.3f} điểm ảnh. Bộ đọc cũ sau cắt mới nhận {m['closed_correct']}/5 ca nhắm, báo nhầm {m['open_false_alarm']}/43 ca mở, thiếu {m['closed_missing']+m['open_missing']}/48. {conclusion}</p>
<p><a href="KET_LUAN_DE_DOC.md">Kết luận đầy đủ</a> · <a href="SO_SANH_81_KHUNG.csv">Bảng81 khung</a> · <a href="SAI_SO_159_KHUNG.csv">Sai số159 khung</a> · <a href="NAM_CA_KHO.png">Ảnh5 ca khó</a> · <a href="verification.json">Kiểm tra</a></p>
<h2>So trên cùng48 khung cũ</h2><p>5 nhắm,43 mở;24 khung thuộc người chưa dùng để học/chọn phiên bản định vị. Các khung còn lại là đối chiếu bổ sung. Cả48 đã được xem trong các đợt trước, chưa là phép kiểm cuối độc lập.</p><p class="scroll-hint">Trên màn hình hẹp, vuốt ngang bảng để xem đủ cột.</p>{html_table('historical_48')}
<h2>Nhóm24 khung tách người hoàn toàn</h2><p>Người2,4,11:5 nhắm,19 mở. Bộ đọc mở/nhắm giữ nguyên trọng số, cách chuẩn hóa và ngưỡng0,5. Mô hình định vị cũng chưa học người này.</p>{html_table('focus_people_24')}
<h2>Đo vùng mắt bằng tọa độ người đánh dấu</h2><p>659 ảnh khớp đúng thời điểm. Đầu vào hợp lệ:318/397 ảnh học,100/103 ảnh chọn phiên bản,155/159 ảnh đánh giá. Bốn ảnh đánh giá mất mặt vẫn được ghi là thiếu. Sai số bốn khóe của mô hình mới {cnn['corner_error_px']['mean']:.3f}px; sai số tâm {cnn['center_error_px']['mean']:.3f}px; sai số chiều rộng {cnn['span_abs_error_px']['mean']:.3f}px; độ trùng vùng cắt {cnn['crop_iou']['mean']:.3f}.</p><p>Đây là bốn khóe mắt, không phải12 điểm mí của đợt trước. Mô hình này hướng dẫn cắt ảnh mắt; chưa dự đoán đường mí. Phóng ảnh không bổ sung chi tiết thật.</p>
<h2>E4A là mốc đối chiếu ngoại tuyến</h2><p>E4A dùng tọa độ68 điểm có sẵn trong DROZY để cắt ảnh, rồi cùng bộ đọc cũ dự đoán mở/nhắm. Không phải mô hình mới đã chạy nhận điểm từ camera. Mô hình định vị lần này chỉ học tọa độ do người đánh dấu; không dùng tọa độ tự động làm mục tiêu.</p>
<h2>Xem từng khung</h2><p>Vàng: vị trí trung bình từ nhãn tay; lam: mô hình mới; trắng: nhãn tay nếu có đúng khung. Điểm nhắm0–1, ngưỡng0,5; chưa phải xác suất đúng đã kiểm chuẩn.</p><label for="scope">Nhóm: </label><select id="scope"><option value="focus">5 ca nhắm khó</option><option value="held">24 khung tách người</option><option value="hist">48 khung nhãn cũ</option><option value="context">33 khung ngữ cảnh</option><option value="all">Tất cả81 khung</option></select><p id="count"></p>{''.join(cards)}
<h2>Tám khung đánh giá có sai số khóe cao nhất</h2><p>Chỉ dùng để soi lỗi sau đánh giá; không chọn lại trọng số hay điều chỉnh mô hình theo các ảnh này. Ảnh có tọa độ không tự được gán nhãn mở/nhắm.</p><div class="audit">{audit}</div>
<script>let s=document.querySelector('#scope');function filter(){{let n=0;document.querySelectorAll('article').forEach(a=>{{let show=s.value==='all'||s.value==='context'&&a.dataset.hist==='0'||['focus','held','hist'].includes(s.value)&&a.dataset[s.value]==='1';a.hidden=!show;if(show)n++}});document.querySelector('#count').textContent=`Đang xem ${{n}} khung`;}}s.addEventListener('change',filter);filter();</script></main></html>"""
    (OUT/'SO_SANH_TRUOC_SAU.html').write_text(body,encoding='utf-8')


def finalize():
    protected=core.read(OUT/'protected_before.json');check={p:core.sha(p)==h for p,h in protected.items()};assert all(check.values())
    core.save('protected_verification.json',dict(files=len(check),unchanged=True,checks=check,new_eye_state_labels=0,new_manual_point_labels=0))
    names=['eye_crop_localizer_20261115.py','report_eye_crop_localizer_20261115.py','verify_eye_crop_localizer_20261115.py']
    folder=OUT/'delivered_code';folder.mkdir(exist_ok=True)
    for n in names:shutil.copyfile(core.ROOT/'tools'/n,folder/n)
    core.save('delivered_code/manifest.json',{n:core.sha(folder/n) for n in names})
    pip=subprocess.run([str(core.ROOT/'.venv/Scripts/python.exe'),'-m','pip','freeze'],capture_output=True,text=True,check=True)
    (OUT/'requirements-lock.txt').write_text(pip.stdout,encoding='utf-8')
    core.save('environment.json',dict(python=platform.python_version(),torch=core.torch.__version__,opencv=cv2.__version__,numpy=np.__version__,cpu_threads=2))
    ps=r'''param([Parameter(Mandatory=$true)][string]$Destination)
$ErrorActionPreference='Stop'
$workspace='D:\test_cam'
$python=Join-Path $workspace 'ir_eeg_poc\.venv\Scripts\python.exe'
if(Test-Path -LiteralPath $Destination){throw 'Use a new destination directory.'}
$env:EYE_CROP_LOCALIZER_OUT=[System.IO.Path]::GetFullPath($Destination)
Set-Location -LiteralPath $workspace
function Run-Step([string]$module,[string]$stage){ & $python -m $module $stage; if($LASTEXITCODE -ne 0){throw "Failed: $module $stage"}}
foreach($stage in @('freeze','prepare','train','evaluate','benchmark','export')){Run-Step 'ir_eeg_poc.tools.eye_crop_localizer_20261115' $stage}
foreach($stage in @('assets','documents','finalize')){Run-Step 'ir_eeg_poc.tools.report_eye_crop_localizer_20261115' $stage}
& $python -m ir_eeg_poc.tools.verify_eye_crop_localizer_20261115
if($LASTEXITCODE -ne 0){throw 'Verification failed.'}
'''
    (OUT/'CHAY_LAI.ps1').write_text(ps,encoding='utf-8-sig')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['assets','documents','finalize']);a=p.parse_args();globals()[a.stage]()
