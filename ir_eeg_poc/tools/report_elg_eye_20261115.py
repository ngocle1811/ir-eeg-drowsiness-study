"""Standalone evidence gallery; all visual opinions remain machine opinions."""
import argparse
import html
import shutil
import csv
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from .run_elg_eye_20261115 import ROOT,BASE,RESEARCH,OLD,OUT,FOCUS,read,write,sha


def eye_points(r,kind):
    if kind in ('old68','new98'):
        m=r['baseline'][kind]
        if m['status']!='ok':return []
        p=np.array(m['variants']['base']['points'])
        return [p[36:42],p[42:48]] if kind=='old68' else [p[60:68],p[68:76]]
    m=r['arms'][kind]
    return [np.array(e['points'])[:8] for e in m['variants']['base']['eyes']] if m['status']=='ok' else []


KINDS=[('source','Ảnh nguồn','#000000'),('old68','PFLD 68','#e77900'),('new98','PFLD 98','#0074c7'),
       ('dlib5_primary','ELG + Dlib 5','#00875a'),('pfld68_corners_diagnostic','ELG + khóe PFLD','#9b3caa')]


def assets():
    rows=read(OUT/'predictions.json');tiles=[];open_tiles=[];pose_tiles=[]
    for r in rows:
        sid,i=r['source_id'],r['frame_index'];tag=f'{sid}_{i}';im=Image.open(OUT/r['image']).convert('RGB')
        arrays=[p for k,_,_ in KINDS[1:] for p in eye_points(r,k)]
        if arrays:
            pts=np.concatenate(arrays);lo=pts.min(axis=0)-[10,10];hi=pts.max(axis=0)+[10,10]
            region=[max(0,int(lo[0])),max(0,int(lo[1])),min(im.width,int(hi[0])+1),min(im.height,int(hi[1])+1)]
        else:region=[0,0,im.width,im.height]
        panels=[]
        for kind,title,color in KINDS:
            crop=im.crop(region);scale=6;crop=crop.resize((crop.width*scale,crop.height*scale),Image.Resampling.NEAREST)
            d=ImageDraw.Draw(crop)
            for p in eye_points(r,kind) if kind!='source' else []:
                coords=[((x-region[0])*scale,(y-region[1])*scale) for x,y in p]
                d.line(coords+[coords[0]],fill=color,width=2)
                for x,y in coords:d.ellipse((x-2,y-2,x+2,y+2),fill=color)
            path=OUT/f'assets/{tag}_{kind}_overlay.png';crop.save(path);panels.append(crop)
        tile=Image.new('RGB',(1600,245),'white');d=ImageDraw.Draw(tile)
        d.text((6,4),f'{sid}/{i}   source {r["source_seconds"]:.3f}s   label={r.get("label")}',fill='black')
        for j,(panel,(kind,title,color)) in enumerate(zip(panels,KINDS)):
            d.text((j*320+5,25),title.encode('ascii','replace').decode(),fill=color)
            panel=panel.copy();panel.thumbnail((310,195));tile.paste(panel,(j*320,45))
        if (sid,i) in FOCUS:tiles.append(tile)
        if r['role']=='labelled_control' and sid in ('11-1','2-1','4-2','7-2') and len(open_tiles)<8:open_tiles.append(tile)
        if r['role']=='unlabelled_pose_context':pose_tiles.append(tile)
        if (sid,i) in FOCUS:
            for arm in ['dlib5_primary','pfld68_corners_diagnostic']:
                if r['arms'][arm]['status']!='ok':continue
                for j,e in enumerate(r['arms'][arm]['variants']['base']['eyes']):
                    eye=Image.open(OUT/e['normalized_image']).convert('RGB').resize((600,360),Image.Resampling.NEAREST)
                    dd=ImageDraw.Draw(eye)
                    for n,(x,y) in enumerate(e['raw_points'][:8]):
                        dd.ellipse((x*10-3,y*10-3,x*10+3,y*10+3),fill='#00c080');dd.text((x*10+4,y*10-14),str(n),fill='#ff7b00')
                    eye.save(OUT/f'assets/{tag}_{arm}_eye{j}_numbered.png')
        full=im.copy();dd=ImageDraw.Draw(full)
        for arm,color in [('dlib5_primary','#00875a'),('pfld68_corners_diagnostic','#9b3caa')]:
            if r['arms'][arm]['status']!='ok':continue
            for e in r['arms'][arm]['variants']['base']['eyes']:
                inverse=np.array(e['preprocessing']['eye_to_source']);poly=np.array([[0,0,1],[60,0,1],[60,36,1],[0,36,1]])@inverse.T
                dd.line([tuple(v[:2]) for v in poly]+[tuple(poly[0,:2])],fill=color,width=1)
        full.save(OUT/f'assets/{tag}_crop_context.png')
    for name,ts in [('focus_contact',tiles),('open_contact',open_tiles),('pose_contact',pose_tiles)]:
        page=Image.new('RGB',(1600,245*len(ts)),'white')
        for j,t in enumerate(ts):page.paste(t,(0,j*245))
        page.save(OUT/f'{name}.png')
    print('Created overlays and contact sheets',flush=True)


def finalize():
    rows=read(OUT/'predictions.json');classified=read(OUT/'classification_results.json')
    lookup={(r['source_id'],r['frame_index'],r['arm']):r for r in classified}
    notes=read(OUT/'machine_observations.json')['cases'];decision=read(OUT/'decision.json');metrics=read(OUT/'metrics.json')
    bench=read(OUT/'benchmark.json');resolution=read(OUT/'resolution_probe.json');allnotes={}
    esc=html.escape
    def state(x):return {'open':'mở','closed':'nhắm','unknown':'thiếu/chưa chấm',None:'chưa có nhãn'}.get(x,x)
    def note_for(r):
        tag=f'{r["source_id"]}_{r["frame_index"]}'
        if tag in notes:return notes[tag]
        if r['arms']['dlib5_primary']['status']!='ok':return dict(comparison='thiếu mặt ở đầu vào chung',note='Không tìm thấy mặt theo kết quả YuNet đã lưu. Hai nhánh ELG không được chạy và ca này vẫn nằm trong mẫu số; không coi thiếu kết quả là mắt mở.')
        if r.get('label_record'):
            a=lookup[r['source_id'],r['frame_index'],'dlib5_primary'];b=lookup[r['source_id'],r['frame_index'],'pfld68_corners_diagnostic']
            text=f'Nhãn lịch sử: {state(r["label"])}. Bộ đọc ảnh mắt giữ nguyên cho {state(a["image_classifier_state"])} với ELG + Dlib 5, và {state(b["image_classifier_state"])} với ELG + khóe PFLD. '
            text+='Cặp điểm '+('đạt' if a['original_eyelid_usable'] else 'không đạt')+' điều kiện phản hồi mí của demo gốc ở nhánh chính. Đây là đối chiếu kết quả bằng mã; chưa chấm sai số tọa độ từng điểm theo nhãn người.'
            return dict(comparison='đối chiếu tự động; chưa chấm thị giác từng điểm',note=text)
        if r['label']=='closed':return dict(comparison='hai ảnh trong sự kiện nhắm cũ, chấm bổ sung riêng',note='Khung này nằm trong sự kiện nhắm cũ đã được người dùng chấp nhận, với biên thời gian đề xuất từ máy. Không cộng vào bảng 48 khung và không coi là một người/sự kiện độc lập mới. Kết quả bổ sung có trong accepted_event_supplement.json.')
        return dict(comparison='ảnh quan sát, chưa có nhãn khung',note='Chỉ dùng để xem thay đổi điểm theo chuyển động/tư thế. Chưa có nhãn mở/nhắm cho đúng khung; không suy trạng thái từ hình đa giác hoặc độ mở của mô hình. Không cộng vào số đúng/sai.')
    def model_box(r,arm):
        model=r['arms'][arm];v=model['variants']['base'];c=lookup[r['source_id'],r['frame_index'],arm]
        usable=v['pair_original_eyelid_usable'];score=c['image_classifier_score']
        text='chưa chấm ảnh quan sát' if score is None else f'{score:.3f} → {state(c["image_classifier_state"])}'
        raw=''.join(f'<img src="{e["normalized_image"]}" alt="Ảnh mắt xám chuẩn hóa {arm}">' for e in v['eyes'])
        cls=''.join(f'<img class="classifier" src="{p}" alt="Ảnh cho bộ đọc mắt {arm}">' for p in c.get('classifier_images',[]))
        gaps=' / '.join(f'{x:.2f}' for x in c['predicted_lid_gaps_source_px'])
        return f'<div class="modelbox"><b>{"ELG + Dlib 5 (nhánh chính)" if arm=="dlib5_primary" else "ELG + khóe PFLD (đối chiếu)"}</b><p>Tỷ lệ độ mở riêng: {c["native_ratio"]:.3f}; khe dự đoán: {gaps} điểm ảnh nguồn. Không phải số đo mí thật.</p><p class="{"good" if usable else "bad"}">Phản hồi mí nhỏ nhất: {c["min_eyelid_response"]:.3f} · {"đạt" if usable else "không đạt"} điều kiện demo gốc &gt; 0,75.</p><p>Ảnh 60 × 36 sau chuẩn hóa:</p><div class="eyeinputs">{raw}</div><p>Bộ đọc ảnh mắt cố định: {text}.</p><div class="eyeinputs">{cls}</div><p class="meta">{esc(c.get("crop_status",""))}</p></div>'
    def card(r):
        sid,i=r['source_id'],r['frame_index'];tag=f'{sid}_{i}';note=note_for(r);allnotes[tag]=note
        group='focus' if (sid,i) in FOCUS else ('open' if r['role']=='labelled_control' else 'context')
        if r['arms']['dlib5_primary']['status']!='ok':
            body=f'<p class="bad">Thiếu mặt ở đầu vào. Giữ trong mẫu số.</p><img class="full" src="{r["image"]}" alt="Ảnh nguồn không có phát hiện mặt">'
        else:
            first=[x for x in KINDS if x[0] in ['source','old68','dlib5_primary']]
            second=[x for x in KINDS if x[0] in ['new98','pfld68_corners_diagnostic']]
            def figures(items):return ''.join(f'<figure><figcaption style="color:{color}">{esc(title)}</figcaption><img src="assets/{tag}_{kind}_overlay.png" alt="{esc(title)} {tag}"></figure>' for kind,title,color in items)
            body=f'<div class="panels">{figures(first)}</div><details><summary>Xem thêm PFLD 98 và ELG dùng khóe PFLD</summary><div class="panels two">{figures(second)}</div></details><div class="modelboxes">{model_box(r,"dlib5_primary")}{model_box(r,"pfld68_corners_diagnostic")}</div><details><summary>Ảnh đầy đủ và vùng cắt đầu vào</summary><img class="full" src="assets/{tag}_crop_context.png" alt="Vùng cắt hai mắt trên ảnh nguồn"><p>Xanh lá: căn bằng Dlib 5. Tím: căn bằng khóe PFLD cũ. Khung cắt chỉ là vị trí lấy ảnh, không phải nhãn mí.</p></details>'
        labeltype='nhãn lịch sử đúng khung' if r.get('label_record') else ('sự kiện cũ' if r['label']=='closed' else 'chưa có nhãn khung')
        return f'<article id="case-{tag}" data-group="{group}"><h2>{esc(sid)} / khung {i} <span class="badge">{state(r["label"])}</span></h2><p class="meta">{r["source_seconds"]:.3f} giây nguồn · {labeltype} · {esc(r["box_origin"])}</p>{body}<p><b>Nhận xét máy: {esc(note["comparison"])}</b></p><p class="note">{esc(note["note"])}</p><p class="meta">Chưa phải xác nhận hoặc nhãn mới của người dùng.</p></article>'
    focusrows=[next(r for r in rows if (r['source_id'],r['frame_index'])==key) for key in FOCUS]
    rest=[r for r in rows if (r['source_id'],r['frame_index']) not in FOCUS]
    rest.sort(key=lambda r:(0 if r['role']=='labelled_control' else 1,r['source_id'],r['frame_index']))
    cards=''.join(card(r) for r in focusrows+rest)
    table=[]
    for x in metrics['PFLD_baseline']:
        table.append(f'<tr><td>{"PFLD 68" if x["model"]=="old68" else "PFLD 98"}</td><td>{x["closed_correct"]}/{x["closed_total"]}</td><td>{x["open_false_closed"]}/{x["open_total"]}</td><td>{x["missing"]}/{x["labelled"]}</td></tr>')
    for x in metrics['ELG']:
        if x['branch']!='raw_classifier':continue
        table.append(f'<tr><td>{"ELG + Dlib 5 — nhánh chính" if x["arm"]=="dlib5_primary" else "ELG + khóe PFLD — đối chiếu"}</td><td>{x["closed_correct"]}/{x["closed_total"]}</td><td>{x["open_false_closed"]}/{x["open_total"]}</td><td>{x["missing"]}/{x["total"]}</td></tr>')
    stats=bench['stats']
    rtable=''.join(f'<tr><td>{title}</td><td>{stats[key]["median_ms"]:.2f}</td><td>{stats[key]["p95_ms"]:.2f}</td></tr>' for key,title in [('dlib5_ms','Tìm hai khóe bằng Dlib 5'),('prepare_two_eyes_ms','Chuẩn bị hai ảnh mắt'),('model_two_eyes_ms','ELG, hai mắt một lượt'),('total_ms','Tổng bước từ hộp mặt đã có đến điểm')])
    resolution_frames=[]
    for r in resolution['frames']:
        blocks=[]
        for name,title in [('native60x36','Ảnh mắt chuẩn ban đầu'),('down20x12_then_up','Cùng ảnh giảm còn 20 × 12 rồi phóng lại')]:
            blocks.append('<div><b>'+title+'</b><div class="eyeinputs">'+''.join(f'<img src="{e["image"]}" alt="{title}">' for e in r['variants'][name])+'</div></div>')
        resolution_frames.append(f'<div class="resolutioncase"><p>{esc(r["source_id"])} / {r["frame_index"]} · điểm đổi trung bình {r["mean_lid_point_change_source_px"]:.2f} điểm ảnh nguồn</p><div class="modelboxes">{"".join(blocks)}</div></div>')
    doc=f'''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Thử ELG trên ảnh mắt — 15/11/2026</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#eef2f5;color:#1a2c38;font:16px/1.6 system-ui,Segoe UI,sans-serif}}main{{max-width:1320px;margin:auto;padding:24px}}header,section,article{{background:white;border:1px solid #d5dfe7;border-radius:14px;padding:24px;margin-bottom:22px}}h1{{font-size:30px;line-height:1.25;margin:0 0 14px}}h2{{font-size:22px;margin:0 0 10px}}.lead{{font-size:19px}}a{{color:#006795}}.meta{{font-size:13px;color:#596d7e;overflow-wrap:anywhere}}.badge{{font-size:13px;background:#e6f0f5;padding:4px 8px;border-radius:12px}}.table{{overflow:auto}}table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;border-bottom:1px solid #dce4ea;text-align:left}}.panels{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}}.panels.two,.modelboxes{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}}figure{{margin:0;background:#f2f5f7;border-radius:8px;padding:10px}}figcaption{{font-weight:650}}figure img{{width:100%;height:185px;object-fit:contain;image-rendering:pixelated}}details{{margin:14px 0}}summary{{cursor:pointer;color:#006795}}.modelbox{{background:#f4f7fa;padding:14px;border-radius:8px;margin-top:15px}}.eyeinputs{{display:flex;flex-wrap:wrap;gap:10px}}.eyeinputs img{{width:180px;max-width:46%;height:auto;image-rendering:pixelated}}.bad{{background:#fff0dc;padding:8px;border-radius:6px}}.good{{background:#e3f5ed;padding:8px;border-radius:6px}}.note{{background:#eaf3f8;border-left:4px solid #478eae;padding:14px}}.full{{max-width:100%;width:512px}}nav{{position:relative;top:0;background:#eef2f5ed;padding:10px 0;display:flex;gap:8px;flex-wrap:wrap;z-index:2}}button{{padding:10px 14px;border:1px solid #a8bdca;border-radius:7px;background:white;cursor:pointer}}button.active{{background:#155e75;color:white}}[hidden]{{display:none!important}}.resolutioncase{{border-top:1px solid #ddd;padding:12px 0}}@media(max-width:700px){{main{{padding:10px}}header,section,article{{padding:16px}}h1{{font-size:24px}}.panels,.panels.two,.modelboxes{{grid-template-columns:1fr}}figure img{{height:auto;max-height:230px}}}}
</style><main><header><p class="meta">THỬ NGHIỆM ĐÃ CHẠY · 15/11/2026 · 81 ảnh cố định · Không thêm nhãn người</p><h1>ELG có sửa được điểm mí trên ảnh của bạn?</h1><p class="lead">{esc(decision['opening'])}</p><p>{esc(decision['recommendation'])}</p><p><a href="KET_LUAN_DE_DOC.md">Kết luận dễ đọc</a> · <a href="comparison.csv">Bảng từng ảnh</a> · <a href="CHI_TIET_KIEM_TRA.md">Bằng chứng kỹ thuật</a> · <a href="HUONG_DAN_CHAY_LAI.md">Mã và lệnh chạy lại</a></p></header>
<section><h2>Giữ nguyên bộ đọc ảnh mắt, chỉ thay nguồn điểm/cách căn ảnh</h2><p>Đây là bộ phân loại ảnh mắt với ngưỡng 0,5. EAR, tỷ lệ độ mở từ điểm mí, là phép đo riêng và chưa được đặt ngưỡng phân loại. Dlib 5 là mô hình tìm hai khóe để căn ảnh mắt theo ví dụ gốc ELG.</p><div class="table"><table><tr><th>Nhánh</th><th>Đúng khung nhắm</th><th>Báo nhắm nhầm / khung mở</th><th>Thiếu kết quả</th></tr>{''.join(table)}</table></div><p>48 nhãn lịch sử = 5 nhắm + 43 mở. Cả sáu ca thiếu mặt vẫn trong mẫu số. Nhánh chính ELG còn bốn ca mở không tạo được ảnh cắt hợp lệ; nhánh đối chiếu còn một ca nhắm không tạo được ảnh cắt hợp lệ. Không gộp thiếu kết quả thành mở.</p><p class="bad"><b>Điểm mí chưa đáng tin trên năm ca nhắm.</b> Cả năm cặp đều không đạt điều kiện phản hồi mí của demo ELG gốc. Nếu giữ điều kiện đó, nhánh chính thiếu/chưa dùng được ở 47/48 khung; nhánh đối chiếu 43/48. Không thể gọi giảm số báo nhầm sau khi bỏ gần hết ảnh là đã cải thiện.</p><p>31 ảnh chưa có nhãn khung và hai ảnh trong sự kiện nhắm cũ được trình bày riêng. Chưa có bộ chấm độc lập hoặc tọa độ mí chuẩn do người gán.</p></section>
<section><h2>Thời gian chạy trên máy tính</h2><p>24 lượt làm nóng rồi 120 lượt đo, cỡ lô hai mắt cùng một khung, CPU hai luồng tính. Đơn vị mili giây mỗi cặp mắt. Phân vị 95 là mức mà 95% lượt đo không chậm hơn.</p><div class="table"><table><tr><th>Công đoạn</th><th>Trung vị</th><th>Phân vị 95</th></tr>{rtable}</table></div><p>Bộ nhớ đỉnh toàn tiến trình khoảng {bench['memory_after_measurement']['peak_working_set_bytes']/1048576:.1f} MiB, gồm Python, TensorFlow, Dlib và ảnh. Chưa gồm camera, giải mã video, YuNet và bộ đọc ảnh. Chưa đo bo đích; không so trực tiếp với số tốc độ PFLD của lượt cũ.</p></section>
<section><h2>Độ phân giải có phải nguyên nhân duy nhất?</h2><p>Thử thêm trên cùng mười ảnh tổng hợp: giảm ảnh mắt 60 × 36 còn 20 × 12 rồi phóng lại trước chuẩn hóa. Điểm mí thay đổi trung vị {resolution['median_prediction_change_source_px']:.2f} điểm ảnh nguồn. Điều kiện phản hồi mí vẫn đạt ở 6/10 cặp trong cả hai cấu hình. Đây là kiểm độ nhạy thực hiện sau kết quả chính, chưa có điểm mí chuẩn để chấm đúng/sai, và chưa chứng minh độ phân giải là nguyên nhân duy nhất.</p><details><summary>Xem mười cặp ảnh của phép kiểm độ phân giải</summary>{''.join(resolution_frames)}</details></section>
<nav aria-label="Lọc ca"><button class="active" data-filter="focus">5 ca nhắm trọng tâm</button><button data-filter="open">43 khung mở</button><button data-filter="context">33 ảnh quan sát</button><button data-filter="all">Tất cả 81 ảnh</button></nav><p id="count"></p><p>Cam: PFLD 68. Xanh lá: ELG căn bằng Dlib 5. Xanh lam và tím nằm trong phần mở rộng. Ảnh phóng bằng lặp điểm ảnh để dễ xem, không sinh thêm chi tiết. Số độ mở của các hệ điểm khác nhau không được xếp hạng đúng/sai chỉ theo lớn/nhỏ. Phản hồi mí là cường độ phản ứng của mô hình, chưa phải xác suất điểm đúng.</p>{cards}<footer>Nhận xét là của máy, không thay nhãn người dùng. Không huấn luyện, không ép điểm khép, không làm mượt để che lỗi, không suy tốc độ ESP từ máy tính.</footer></main>
<script>function filter(x){{let n=0;document.querySelectorAll('article').forEach(a=>{{a.hidden=x!=='all'&&a.dataset.group!==x;if(!a.hidden)n++;}});document.querySelectorAll('[data-filter]').forEach(b=>b.classList.toggle('active',b.dataset.filter===x));document.getElementById('count').textContent='Đang hiển thị '+n+' ảnh.';}}document.querySelectorAll('[data-filter]').forEach(b=>b.onclick=()=>filter(b.dataset.filter));filter('focus');</script></html>'''
    (OUT/'SO_SANH_TRUOC_SAU.html').write_text(doc,encoding='utf-8')
    write(OUT/'all_machine_notes.json',dict(reviewer_type='machine',human_confirmed=False,cases=allnotes))
    for row in classified:
        note=allnotes[f'{row["source_id"]}_{row["frame_index"]}'];row.update(machine_note=note['note'],machine_comparison=note['comparison'])
        original=next(r for r in rows if r['source_id']==row['source_id'] and r['frame_index']==row['frame_index'])
        for kind in ['old68','new98']:
            base=original['baseline'][kind].get('variants',{}).get('base',{})
            row[kind+'_classifier_state']=base.get('image_classifier_state','unknown');row[kind+'_classifier_score']=base.get('image_classifier_score')
    from .evaluate_elg_eye_20261115 import csvwrite
    csvwrite(OUT/'comparison.csv',classified)
    target=OUT/'delivered_code';target.mkdir(exist_ok=True)
    files=['elg_eye_reference.py','elg_tf_runner.py','run_elg_eye_20261115.py','infer_elg_eye_20261115.py','evaluate_elg_eye_20261115.py','benchmark_elg_eye_20261115.py','probe_elg_resolution_20261115.py','report_elg_eye_20261115.py','test_elg_eye_reference.py','verify_elg_eye_20261115.py']
    for name in files:shutil.copy2(ROOT/'tools'/name,target/name)
    write(OUT/'delivered_code_manifest.json',{p.name:sha(p) for p in target.iterdir()})
    protected=read(OUT/'protected_hashes.json');assert all(sha(p)==value for p,value in protected.items())
    write(OUT/'protected_verification.json',dict(unchanged=True,files=len(protected),new_human_labels=0))
    print('Standalone comparison written; historical files unchanged',flush=True)


def documents():
    m=read(OUT/'metrics.json');bench=read(OUT/'benchmark.json');s=bench['stats'];probe=read(OUT/'resolution_probe.json')
    raw=[x for x in m['ELG'] if x['branch']=='raw_classifier']
    gated=[x for x in m['ELG'] if x['branch']=='with_original_eyelid_gate']
    table='\n'.join(f'| {name} | {a}/{n} | {b}/{o} | {c}/48 |' for name,a,n,b,o,c in [
        ('PFLD 68',0,5,1,43,6),('PFLD 98',1,5,4,43,6)]+[
        ('ELG + Dlib 5 — nhánh chính' if x['arm']=='dlib5_primary' else 'ELG + khóe PFLD — đối chiếu',x['closed_correct'],x['closed_total'],x['open_false_closed'],x['open_total'],x['missing']) for x in raw])
    text=f'''# Kết luận sau khi thử ELG

**Đã chạy ELG bằng trọng số thật và kiểm đầu ra trùng phép tính gốc. ELG bản này chưa sửa được lỗi điểm mí trên các ca mắt nhắm hồng ngoại; chưa nên thay PFLD bằng nó.**

Lần thực hiện ngày 15/11/2026: dùng lại đúng 81 ảnh nguồn của lượt PFLD, không đổi nhãn cũ. Đã thử hai cách căn vùng mắt, mỗi cách có bảy thay đổi nhỏ của vùng cắt; không chọn cấu hình đẹp nhất cho từng ảnh.

## Kết quả cần quyết định

Giữ nguyên bộ đọc ảnh mắt, nhóm trọng số và ngưỡng 0,5:

| Nhánh | Nhận đúng khung nhắm | Báo nhắm nhầm / khung mở | Thiếu kết quả |
|---|---:|---:|---:|
{table}

**Các số này thuộc bộ phân loại đọc ảnh mắt, không phải phân loại bằng EAR**, tỷ lệ độ mở tính từ điểm mí. ELG thay cả nguồn điểm và cách căn ảnh; không quy mọi khác biệt chỉ cho kiến trúc mạng.

Ở nhánh chính, sáu khung mở thiếu mặt từ đầu, thêm bốn khung mở không cắt được ảnh hợp lệ theo quy tắc cố định. Nhánh đối chiếu có thêm một khung nhắm không cắt được ảnh hợp lệ. Giữ nguyên tất cả trong mẫu số; không coi thiếu kết quả là mở.

## Điểm mí có thực sự tốt hơn?

Máy đã xem ảnh năm ca trọng tâm: có mắt hẹp hơn hoặc gần đường mí hơn, nhưng mắt còn lại thường tạo vòng lớn, lệch xuống da dưới mắt hoặc méo hình. **Chưa có ca nào cải thiện đủ tin cậy cho cả cặp mắt.** Đây là nhận xét máy, chưa có tọa độ mí do người gán để đo sai số vị trí.

Mã demo ELG gốc yêu cầu phản hồi của cả tám điểm mí lớn hơn 0,75 để sử dụng hình mí. Phản hồi này là cường độ đầu ra, chưa phải xác suất đúng đã được kiểm. Cả năm cặp nhắm đều không đạt điều kiện đó. Nếu giữ điều kiện này, nhánh chính thiếu/chưa dùng được ở **{gated[0]['missing']}/48** khung; nhánh đối chiếu **{gated[1]['missing']}/48**. Không thể dùng việc bỏ gần hết ảnh để tuyên bố giảm báo nhầm thành công.

## Đã kiểm gì để tránh kết luận nhầm?

- Cả **568 biến** cần cho phần đặt điểm được nạp trùng trọng số gốc. Trên **150 cặp đầu vào thực tế** của hai nhánh, đầu ra cách gọi tách riêng trùng phép tính lưu trong tệp mô hình: chênh tọa độ lớn nhất bằng **0**.
- Cách cắt ảnh, lật bên mắt, chuẩn hóa và đổi tọa độ đã được kiểm với mã gốc; bảy kiểm tra phép tính đã đạt. Không ép mí khép hoặc làm mượt điểm.
- Thử giảm chi tiết trên cùng mười ảnh tổng hợp làm điểm đổi trung vị **{probe['median_prediction_change_source_px']:.2f} điểm ảnh nguồn**. Điều kiện phản hồi vẫn đạt ở 6/10 cặp trong cả hai cấu hình. Đây là kiểm phụ sau kết quả chính, **chưa chứng minh độ phân giải là nguyên nhân duy nhất**.

## Chi phí chạy và quyết định tiếp theo

Trên máy tính này, ELG xử lý **hai mắt cùng một lượt** mất trung vị **{s['model_two_eyes_ms']['median_ms']:.2f} ms**, phân vị 95 là **{s['model_two_eyes_ms']['p95_ms']:.2f} ms** — nghĩa là 95% lượt đo không chậm hơn mức đó. Tính thêm tìm khóe, chuẩn bị ảnh và đổi tọa độ: trung vị **{s['total_ms']['median_ms']:.2f} ms/khung**. Chưa gồm camera, giải mã video, YuNet, bộ đọc ảnh và chưa đo bo đích.

**Dừng hướng thay bằng ELG nguyên trạng.** Ưu tiên tiếp theo là một nhóm nhỏ có ảnh mắt rõ hơn và nhãn mí phù hợp để tách vấn đề thiếu chi tiết khỏi vấn đề mô hình chưa thích nghi với ảnh hồng ngoại/nhắm/cúi. Nếu phải giữ camera hiện tại, cần thiết kế phép thích nghi hoặc học có nhãn phù hợp, tách người học và người chấm. Chưa tự bắt đầu huấn luyện hay đổi phần cứng.

Mức hoàn thành: **đã xong thử nghiệm chẩn đoán trên máy; chưa sửa được lỗi, chưa kiểm độc lập, chưa đạt trên bo**.

Mở [ảnh trước/sau và nhận xét từng ca](SO_SANH_TRUOC_SAU.html), [bảng từng ảnh](comparison.csv), [bằng chứng kỹ thuật](CHI_TIET_KIEM_TRA.md) hoặc [cách chạy lại](HUONG_DAN_CHAY_LAI.md).
'''
    (OUT/'KET_LUAN_DE_DOC.md').write_text(text,encoding='utf-8')
    text=f'''# Bằng chứng kỹ thuật và giới hạn

## Phạm vi đã chạy

Dùng lại 81 PNG lấy trực tiếp từ video và đã kiểm thời gian nguồn ở lượt PFLD trước. Xác minh từng ảnh bằng SHA-256, mã nhận diện nội dung tệp. Có 48 khung nhãn lịch sử (5 nhắm, 43 mở), 31 khung chưa có nhãn và hai khung trong một sự kiện nhắm cũ đã được duyệt. Nhãn buồn ngủ, nhận xét cả đoạn và ảnh lân cận không thay nhãn mở/nhắm từng khung. Không xử lý thêm người 1 vốn để riêng.

Mười ảnh lân cận dùng hộp mặt cố định của ca trọng tâm như lượt trước; trường `box_origin` giữ rõ nguồn. Chúng chỉ phục vụ quan sát chuyển động. Sáu khung thiếu mặt tiếp tục thiếu ở cả hai nhánh, không chạy bộ tìm mặt mới để làm thay đổi bộ đối chiếu.

Danh sách mẫu và cấu hình đã khóa trước khi xem dự đoán: `sample_manifest.json`, `run_config.json`. Mỗi nhánh chạy ở 75 ảnh có mặt × 7 vùng cắt = 525 lượt cho cặp hai mắt. Tổng hai nhánh **1.050 lượt cặp mắt / 2.100 ảnh mắt**, chưa kể kiểm kỹ thuật và đo thời gian. Toàn bộ điểm 18 điểm/mắt, phép đổi tọa độ và phản hồi lưu trong `predictions.json`. Bản đồ đầu ra và ảnh số học gốc ở 150 cấu hình nền lưu trong `heatmaps/*.npz`.

## Nguồn và môi trường

ELG: [swook/GazeML](https://github.com/swook/GazeML/tree/27f4e780c6720bf10735dc08597af9d895f14491), phiên bản `27f4e780c6720bf10735dc08597af9d895f14491`. Gói `ELG_i60x36_f60x36_n32_m2.zip` lấy từ máy chủ tác giả, SHA-256 `53ab95c56884e196e6a096641be3380eeb39736483c41b9a492e4d27588e2b90`. Dấu mốc lưu `4672654` là tên bước lưu, không gọi là số vòng học. Mã có giấy phép MIT; gói tải không kèm điều khoản trọng số riêng. Dlib 5 lấy từ [dlib.net](https://dlib.net/files/shape_predictor_5_face_landmarks.dat.bz2); dấu tệp nằm trong `model_manifest.json`.

Tạo môi trường riêng `ir_eeg_poc/.venv_elg`, Python 3.11, TensorFlow Intel 2.15.1, OpenCV 4.10.0.84 và dlib-bin 19.24.6. Không đổi môi trường `.venv` đang dùng cho PFLD/bộ đọc ảnh. `requirements-elg-lock.txt` giữ toàn bộ phiên bản thư viện.

## Chạy mô hình gốc, không tự viết lại mạng

Tệp `.meta` chứa cả hàng chờ dữ liệu, phép học và phần suy luận. Nhập nguyên tệp bằng lớp tương thích TensorFlow gặp lỗi kích thước ở nhánh đạo hàm không dùng; vì vậy chỉ trích phần dẫn tới bản đồ điểm mí, thay hàng chờ bằng đầu vào hai mắt. Không thay cấu trúc lớp tích chập hoặc chuyển trọng số sang mạng khác.

Nạp **568 biến cần thiết**, so trực tiếp từng mảng với tệp gốc và tất cả trùng. Nhánh bán kính nhãn cầu không chạy vì không tham gia xác định vị trí mí. Hàm chuyển bản đồ thành tọa độ được thực thi từ mã gốc, giữ hệ số 100 và bù tâm điểm ảnh +0,5.

Kiểm với đồ thị lưu gốc ở cùng cỡ lô hai mắt: các hằng kích thước lô 32 trong phần xuất tọa độ được đổi thành 2 cho phép đối chiếu, không đổi phép tính tọa độ. Ba ảnh số học thăm dò (dải sáng, nhiễu, ảnh phẳng) cho chênh 0. Trên **150 cấu hình nền thực tế**, chênh bản đồ và tọa độ cũng 0 (`model_technical_probe.json`, `graph_equivalence_on_real_inputs.json`). Đây là tương đương phần mềm trong cùng thiết lập, không phải bằng chứng điểm đúng giải phẫu.

Mã gốc dùng thống kê mức sáng/đặc trưng của cỡ lô hiện tại khi chuẩn hóa trong mạng. Giữ hai mắt của cùng khung, không trộn ảnh tương lai. Kiểm phụ thay lô 2 thành 32 bằng cách lặp cùng cặp cho thấy ảnh phẳng có thể đổi dự đoán tới 4,35 điểm ảnh đầu vào, trong khi dải sáng/nhiễu đổi nhỏ hơn. Đây là độ nhạy số học khi đổi thiết lập, không phải phép đối chiếu cùng thiết lập bị lỗi; không dùng ảnh phẳng để gán nhãn. Giữ kết quả này trong báo cáo thay vì coi mô hình bất biến với cỡ lô.

## Hai cách căn mắt được chốt trước

1. **Dlib 5 — nhánh chính:** dùng cùng hộp YuNet cũ, chỉ thêm bộ dự đoán năm điểm để lấy hai khóe mỗi mắt. Dùng nhóm (2,3,lật) và (0,1,không lật) đúng mã GazeML. Dlib ở đây không tìm mặt mới; hộp mặt giữa hai cách giữ nguyên. Nhánh này tránh lấy khóe từ PFLD đang lỗi, nhưng bản thân Dlib vẫn có thể sai.
2. **Khóe PFLD 68 — đối chiếu:** lấy (36,39,lật) và (42,45,không lật). Đây là nhánh phụ thuộc đầu ra PFLD; kết quả tốt hơn ở nhánh này không được gọi là sửa độc lập.

Ảnh mắt rộng bằng 1,5 lần khoảng hai khóe; xoay đường hai khóe ngang, đưa về 60 × 36, nền viền đen, lật bên mắt theo mã gốc. Cân bằng mức sáng ảnh xám rồi đưa số về [-1,1]. Đọc từ PNG ảnh nguồn, không phóng tiếp ảnh mắt 32 × 16 đã thu nhỏ. Không dùng làm mượt khóe theo chuỗi thời gian để che sai lệch.

`test_elg_eye_reference.py` thực thi trực tiếp hai hàm chuẩn bị ảnh từ nguồn đã khóa để đối chiếu ảnh, phép đổi tọa độ và thứ tự lật. Bảy kiểm tra phép tính đã đạt. Phép đổi điểm lật dùng `x = 60 - x` theo quy ước tâm điểm ảnh của mã gốc; không âm thầm đổi thành `59 - x`.

Thử thêm sáu thay đổi chung: dịch trái/phải/lên/xuống 2% **bề rộng vùng mắt**, cạnh vùng cắt 95%/105%. Đơn vị này khác phép thử hộp toàn mặt của PFLD, nên không xếp hạng trực tiếp hai độ nhạy. Không chọn vùng cắt tốt nhất từng ảnh. Trên năm ca, trung vị độ dịch điểm do đổi vùng mắt là 0,532 điểm ảnh nguồn ở nhánh Dlib và 1,119 ở nhánh khóe PFLD (`crop_sensitivity.json/csv`).

## Độ mở, bộ đọc ảnh và điều kiện dùng điểm

ELG có tám điểm mí chỉ số 0–7. Hai khóe là 0/4, các cặp mí đối ứng là (1,7), (2,6), (3,5). Độ mở mô tả = trung bình ba khoảng cách / bề ngang hai khóe. Công thức có kiểm hình học và bất biến theo xoay/đổi tỷ lệ. Đây không phải xác suất; không dùng chỉ số 68/98 của mạng khác cho ELG. Chưa có tọa độ tham chiếu người gán nên không báo sai số vị trí hay tỷ lệ bám mí đúng.

Trong nhánh chính, tỷ lệ lớn nhất hai mắt ở năm khung nhắm nằm 0,343–0,539, ở 37 khung mở có mặt là 0,290–0,750; chồng lấp mạnh. Nhánh phụ cũng chồng lấp. Không chọn ngưỡng rồi báo thành tích trên năm ca (`descriptive_geometry.json`).

Bộ đọc ảnh mắt giữ nguyên nhánh A, ba mô hình 11/29/47 cùng nhóm kiểm theo người, chuẩn hóa và ngưỡng 0,5. Dùng cùng quy tắc E4A: tâm hai khóe, hộp tỷ lệ 2:1, ảnh xám 32 × 16, nội suy tuyến tính; kiểm đủ tám điểm mí ELG nằm trong hộp. Thứ tự ảnh mắt giữ từ bên phải màn hình rồi bên trái như lượt trước. Nhánh này là phép chẩn đoán tác động điểm lên ảnh cắt; bộ phân loại chưa được học lại cho ảnh cắt ELG.

| Nhánh | Nhận đúng khung nhắm | Báo nhắm nhầm / khung mở | Thiếu kết quả |
|---|---:|---:|---:|
{table}

Bốn ca mở phát sinh thiếu ảnh cắt ở nhánh chính: 2-2/8949, 4-3/4165, 4-3/8437, 7-2/4176. Ca nhắm thiếu ảnh cắt ở nhánh phụ: 2-1/2. Đều do điểm nằm ngoài hộp cố định, không âm thầm mở hộp để đạt kết quả. Mọi ca có thể kiểm lại ở `comparison.csv`.

Mã demo gốc dùng mọi phản hồi cực đại của tám bản đồ mí >0,75 để cho phép hiển thị hình mí. Lưu điều kiện này nguyên trạng, không hạ ngưỡng sau khi xem kết quả. Phản hồi không phải xác suất đúng đã hiệu chỉnh. Trước điều kiện này vẫn lưu điểm thô và chấm bộ đọc ảnh để chẩn đoán; sau điều kiện này báo số chưa dùng được đầy đủ: **{gated[0]['missing']}/48** ở nhánh chính, **{gated[1]['missing']}/48** ở nhánh phụ. Cả năm ca nhắm không đạt ở cả hai nhánh. Không gọi phần còn lại là đã được người duyệt chất lượng.

Hai ảnh 4206 và 4217 trong sự kiện nhắm cũ của người 4 cho bộ đọc ảnh đúng 1/2 ở nhánh chính và 2/2 ở nhánh phụ (`accepted_event_supplement.json`). Hai ảnh nằm trong cùng sự kiện, cùng người đã có trong nhóm trọng tâm: không độc lập, không cộng vào bảng 48. Không đủ nhãn biên sự kiện hoặc đoạn mở để chấm thời điểm hay báo nhầm mỗi giờ.

## Phép kiểm phụ về độ phân giải

Thực hiện **sau khi đã có kết quả chính**, ghi rõ trong `resolution_probe_contract.json`. Dùng toàn bộ mười khung tổng hợp quan sát đã khóa trước; không tạo nhãn mới. Giữ nội dung và mô hình, so ảnh mắt gốc 60 × 36 với ảnh hạ 20 × 12 rồi phóng lại trước chuẩn hóa. Do vùng cắt bằng 1,5 bề ngang mắt, cấu hình giảm tương ứng khoảng 13,3 điểm ảnh cho khoảng hai khóe trong ảnh được mô phỏng; không phải số đo mí thật của camera.

Điểm dự đoán đổi trung vị **{probe['median_prediction_change_source_px']:.3f} điểm ảnh nguồn**. Trung vị phản hồi nhỏ nhất của cặp đổi từ khoảng 0,790 xuống 0,774; số cặp đạt điều kiện gốc vẫn **6/10 ở cả hai cấu hình**. Chưa có tọa độ chuẩn để gọi thay đổi đó là sai số tăng. Kết quả này **không chứng minh độ phân giải là nguyên nhân duy nhất** của lỗi DROZY; nguồn ảnh, dữ liệu học, tư thế, vùng cắt và hình dạng lúc nhắm vẫn có thể tham gia. Cũng không chứng minh cứ đổi camera hoặc tăng kích thước mạng là sửa được.

## Thời gian và bộ nhớ

Môi trường riêng CPU, hai luồng trong mạng và một luồng giữa phép tính; hai mắt cùng một khung. Mỗi lượt đo gồm trả bản đồ và điểm. Làm nóng 24 lượt rồi đo 120 lượt trên cùng 12 ảnh cố định. Chạy riêng sau khi các phép suy luận/chấm khác hoàn tất. Ứng dụng nền và tần số CPU không được khóa.

| Công đoạn | Trung vị ms/khung | Phân vị 95 ms/khung |
|---|---:|---:|
| Dlib 5 | {s['dlib5_ms']['median_ms']:.3f} | {s['dlib5_ms']['p95_ms']:.3f} |
| Chuẩn bị hai mắt | {s['prepare_two_eyes_ms']['median_ms']:.3f} | {s['prepare_two_eyes_ms']['p95_ms']:.3f} |
| ELG cho cặp hai mắt | {s['model_two_eyes_ms']['median_ms']:.3f} | {s['model_two_eyes_ms']['p95_ms']:.3f} |
| Tổng tới điểm nguồn | {s['total_ms']['median_ms']:.3f} | {s['total_ms']['p95_ms']:.3f} |

Phân vị 95 là mức mà 95% lượt đo không chậm hơn. Bộ nhớ đỉnh toàn tiến trình **{bench['memory_after_measurement']['peak_working_set_bytes']/1048576:.1f} MiB**, gồm TensorFlow/Python/Dlib/ảnh, không phải bộ nhớ riêng trọng số. MiB = 1.048.576 byte. Chưa gồm camera, giải mã, tìm mặt YuNet, bộ phân loại ảnh mắt hoặc giao diện. Không so trực tiếp tỷ lệ tốc độ với lượt PFLD khác môi trường/thời điểm; chưa đo bo đích.

## Kết luận thực nghiệm

Đã xác minh có thể chạy checkpoint được chọn; không có bằng chứng lỗi do viết lại mạng hoặc đổi sai tọa độ trong phần đã kiểm. Kết quả âm về khả năng dùng ELG nguyên trạng trên năm ca nhắm: điểm còn lệch/méo, điều kiện phản hồi đều không đạt, nhánh đọc ảnh tăng báo nhầm hoặc mất kết quả. Trên một số ảnh tổng hợp rõ hơn có tín hiệu bám mắt tốt hơn, nhưng không chuyển thành nhãn người hoặc thành tích trên ảnh thật.

Quyết định: chưa thay mô hình. Cần ảnh rõ hơn/nhãn mí nhỏ có mục tiêu để tách nguyên nhân, hoặc thiết kế phép thích nghi dữ liệu hồng ngoại nếu giữ camera. Không khởi chạy huấn luyện, sinh dữ liệu trả phí hoặc triển khai. Mẫu đã xem và dùng nghiên cứu trước nên chỉ là chẩn đoán, chưa có bộ chấm độc lập. Không biến nhận xét máy thành xác nhận người dùng.
'''
    (OUT/'CHI_TIET_KIEM_TRA.md').write_text(text,encoding='utf-8')
    print('Readable conclusion and technical report written',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['assets','documents','finalize']);a=p.parse_args();globals()[a.phase]()


if __name__=='__main__':main()
