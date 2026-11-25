"""Build evidence images and readable comparison from immutable predictions."""
import html
import json
import shutil
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .run_pfld_fix_20261114 import OUT, OLD, ROOT, FOCUS, read, write, sha, csvwrite, csvread


def eye_region(r):
    p=np.concatenate([np.array(r['models']['old68']['variants']['base']['points'])[36:48],
                      np.array(r['models']['new98']['variants']['base']['points'])[60:76]])
    lo=p.min(axis=0)-[12,12];hi=p.max(axis=0)+[12,12]
    return [max(0,int(lo[0])),max(0,int(lo[1])),min(r['shape'][1],int(hi[0])+1),min(r['shape'][0],int(hi[1])+1)]


def visual(r,kind=None,numbered=False):
    im=Image.open(OUT/r['image']).convert('RGB')
    if r['models']['old68']['status']!='ok':return im
    region=eye_region(r)
    # Context is defined once from old points and shared between all three panels.
    crop=im.crop(region);scale=6;crop=crop.resize((crop.width*scale,crop.height*scale),Image.Resampling.NEAREST)
    if kind:
        d=ImageDraw.Draw(crop)
        points=r['models'][kind]['variants']['base']['points']
        groups=[range(36,42),range(42,48)] if kind=='old68' else [range(60,68),range(68,76)]
        color='#ef7800' if kind=='old68' else '#0074cf'
        for g in groups:
            pts=[((points[i][0]-region[0])*scale,(points[i][1]-region[1])*scale) for i in g]
            d.line(pts+[pts[0]],fill=color,width=2)
            for i,(x,y) in zip(g,pts):
                d.ellipse((x-2,y-2,x+2,y+2),fill=color)
                if numbered:d.text((x+3,y-12),str(i),fill=color)
    return crop


def assets(rows):
    contacts=[]
    for r in rows:
        sid,i=r['source_id'],r['frame_index'];key=f'{sid}_{i}'
        imgs=[]
        for kind,name in [(None,'source_eye'),('old68','old68_overlay'),('new98','new98_overlay')]:
            img=visual(r,kind)
            img.save(OUT/f'assets/{key}_{name}.png');imgs.append(img)
        if (sid,i) in FOCUS or r['role']=='unlabelled_pose_context':
            tile=Image.new('RGB',(1200,230),'white');d=ImageDraw.Draw(tile)
            d.text((8,5),f'{sid}/{i}  t={r["source_seconds"]:.3f}s  label={r.get("label")}',fill='black')
            for j,(im,name) in enumerate(zip(imgs,['SOURCE (same pixels)','OLD 68','NEW 98'])):
                d.text((j*400+5,25),name,fill='black');im.thumbnail((390,190));tile.paste(im,(j*400,42))
            contacts.append((r,tile))
        if (sid,i) in FOCUS:
            visual(r,'new98',True).save(OUT/f'assets/{key}_new98_numbered.png')
    for name,pairs in [('focus_contact',[(r,im) for r,im in contacts if (r['source_id'],r['frame_index']) in FOCUS]),
                       ('pose_contact',[(r,im) for r,im in contacts if r['role']=='unlabelled_pose_context'])]:
        page=Image.new('RGB',(1200,230*len(pairs)),'white')
        for j,(_,im) in enumerate(pairs):page.paste(im,(0,230*j))
        page.save(OUT/f'{name}.png')


def measurements(rows):
    output=[]
    for kind in ('old68','new98'):
        for label in ('closed','open'):
            group=[r for r in rows if r['role'] in ('focus','labelled_control') and r['label']==label and r['models'][kind]['status']=='ok']
            vals=[max(r['models'][kind]['variants']['base']['geometry']['ear_common6']) for r in group]
            output.append(dict(model=kind,label=label,available=len(vals),common6_min=min(vals),common6_median=float(np.median(vals)),common6_max=max(vals),
                note='Descriptive distribution, no fitted threshold or coordinate truth.'))
    temporal=[]
    for sid,i in FOCUS:
        group=sorted([r for r in rows if r['source_id']==sid and abs(r['frame_index']-i)<=2],key=lambda r:r['frame_index'])
        for kind in ('old68','new98'):
            valid=[r for r in group if r['models'][kind]['status']=='ok'];idx=list(range(36,48)) if kind=='old68' else list(range(60,76))
            pp=[np.array(r['models'][kind]['variants']['base']['points'])[idx] for r in valid]
            steps=[float(np.linalg.norm(b-a,axis=1).mean()) for a,b in zip(pp,pp[1:])]
            ears=[max(r['models'][kind]['variants']['base']['geometry']['ear_common6']) for r in valid]
            temporal.append(dict(source_id=sid,focus_frame=i,model=kind,frames=[r['frame_index'] for r in valid],
                source_seconds=[r['source_seconds'] for r in valid],max_adjacent_mean_point_motion_source_px=max(steps) if steps else None,
                common6_ratio_range=max(ears)-min(ears),box_origins=list({r['box_origin'] for r in valid}),
                interpretation='Raw short-term movement; includes real face movement and cached detector-box changes where applicable, not ground-truth jitter error. Neighbour labels unknown.'))
    write(OUT/'descriptive_geometry.json',output);write(OUT/'temporal_variation.json',temporal)
    csvwrite(OUT/'temporal_variation.csv',temporal)
    return output


def main():
    rows=read(OUT/'predictions.json');assets(rows);dist=measurements(rows)
    print(json.dumps(dict(distributions=dist,focus=[dict(source=r['source_id'],frame=r['frame_index'],
        models={k:dict(geometry=m['variants']['base']['geometry'],sensitivity=m['sensitivity'],score=m['variants']['base']['image_classifier_score'])
                for k,m in r['models'].items()}) for r in rows if (r['source_id'],r['frame_index']) in FOCUS]),ensure_ascii=False),flush=True)


def finalize():
    rows=read(OUT/'predictions.json');metrics=read(OUT/'metrics.json');notes=read(OUT/'machine_observations.json')
    b68=read(OUT/'benchmark_old68.json');b98=read(OUT/'benchmark_new98.json')
    esc=html.escape
    generated_notes={}
    def state(s):return {'closed':'nhắm','open':'mở','unknown':'thiếu/chưa chấm',None:'chưa rõ'}.get(s,s)
    def card(r):
        sid,i=r['source_id'],r['frame_index'];key=f'{sid}_{i}';focus=(sid,i) in FOCUS
        label=state(r['label']);scope='nhãn cặp mắt lịch sử' if r.get('label_record') else ('sự kiện cũ được duyệt' if r['label']=='closed' else 'chưa có nhãn khung')
        if r['models']['old68']['status']!='ok':
            body=f'<p class="warning">Không tìm thấy mặt ở cả hai nhánh do dùng cùng kết quả YuNet đã lưu. Ảnh vẫn nằm trong mẫu số; không coi là mắt mở.</p><img class="full" src="{r["image"]}" alt="Ảnh nguồn thiếu phát hiện mặt">'
            note='Thiếu kết quả ở bộ tìm mặt, chưa đến bước so PFLD. Chưa thể nói mô hình 98 điểm giải quyết ca này.'
            category='không đủ kết quả'
        else:
            base={k:r['models'][k]['variants']['base'] for k in ('old68','new98')}
            panels=[]
            for name,title in [('source_eye','Ảnh nguồn vùng mắt'),('old68_overlay','68 điểm hiện tại'),('new98_overlay','98 điểm thử nghiệm')]:
                panels.append(f'<figure><figcaption>{title}</figcaption><img src="assets/{key}_{name}.png" alt="{title} {key}"></figure>')
            cells=[]
            for kind in ('old68','new98'):
                v=base[kind];g=v['geometry'];imgs=''.join(f'<img class="eye" src="{p}" alt="Ảnh mắt đầu vào {kind}">' for p in v['eye_images'])
                score=v['image_classifier_score'];scoretext='chưa chấm ở ảnh quan sát' if score is None else f'{score:.3f} → {state(v["image_classifier_state"])}'
                cells.append(f'<div><b>{"68" if kind=="old68" else "98"} điểm</b><p>Độ mở theo 6 điểm quy đổi: {max(g["ear_common6"]):.3f}. Khe dự đoán trên ảnh 112: {g["gap_input_px"][0]:.2f} / {g["gap_input_px"][1]:.2f} điểm ảnh.</p><p>Bộ đọc ảnh mắt: {scoretext}</p>{imgs}</div>')
            note=notes.get(key,{}).get('note')
            if not note:
                if r.get('label_record'):
                    a=base['old68']['image_classifier_state'];b=base['new98']['image_classifier_state']
                    note=f'Nhãn cũ là {label}. Giữ nguyên bộ đọc ảnh mắt: bản 68 cho {state(a)}, bản 98 cho {state(b)}. Đây là kết quả của ảnh cắt và bộ phân loại; chưa đo sai số tọa độ mí. '
                    if a!=b:note+='Có thay đổi quyết định; cần phân biệt lợi ích trên ca nhắm với lỗi mới trên ca mở.'
                    else:note+='Quyết định phân loại không đổi; hình và số đo vẫn có thể khác.'
                else:
                    note='Ảnh quan sát chuyển động/tư thế. Chưa có nhãn mở/nhắm độc lập cho đúng khung này; không dùng hình dáng điểm hoặc kết quả máy để tự sinh nhãn. Các biến động tọa độ được lưu riêng, có thể gồm chuyển động thật của đầu.'
            category=notes.get(key,{}).get('comparison','chưa kết luận thị giác từng điểm')
            body=f'<div class="panels">{"".join(panels)}</div><div class="numbers">{"".join(cells)}</div><details><summary>Ảnh nguồn đầy đủ và ảnh mặt 112 × 112</summary><div class="inputs"><img src="{r["image"]}" alt="Ảnh nguồn đầy đủ"><img src="{base["old68"]["face_input"]}" alt="Ảnh mặt 68"><img src="{base["new98"]["face_input"]}" alt="Ảnh mặt 98"></div></details><p class="category">Nhận xét máy: {esc(category)}</p>'
        group='focus' if focus else ('open' if r['role']=='labelled_control' else 'context')
        generated_notes[key]=dict(note=note,comparison=category)
        return f'<article id="case-{key}" data-group="{group}"><h2>{esc(sid)} / khung {i} <span class="badge">{label}</span></h2><p class="meta">{r["source_seconds"]:.3f} giây nguồn · {scope} · {esc(r["box_origin"])}</p>{body}<p class="note"><b>Nhận xét máy, chưa phải xác nhận mới của người dùng:</b> {esc(note)}</p></article>'
    focusrows=[next(r for r in rows if (r['source_id'],r['frame_index'])==k) for k in FOCUS]
    rest=[r for r in rows if (r['source_id'],r['frame_index']) not in FOCUS]
    rest.sort(key=lambda r:(0 if r['role']=='labelled_control' else 1,r['source_id'],r['frame_index']))
    metricrows=''.join(f'<tr><td>{"68 hiện tại" if m["model"]=="old68" else "98 thử nghiệm"}</td><td>{m["closed_correct"]}/{m["closed_total"]}</td><td>{m["open_false_closed"]}/{m["open_total"]}</td><td>{m["missing"]}/{m["labelled"]}</td></tr>' for m in metrics['image_classifier'])
    benchrows=''.join(f'<tr><td>{name}</td><td>{b["preparation"]["median_ms"]:.2f} / {b["preparation"]["p95_ms"]:.2f}</td><td>{b["inference"]["median_ms"]:.2f} / {b["inference"]["p95_ms"]:.2f}</td><td>{b["face_stage_total"]["median_ms"]:.2f} / {b["face_stage_total"]["p95_ms"]:.2f}</td></tr>' for name,b in [('68',b68),('98',b98)])
    conclusion=read(OUT/'decision.json')
    if (OUT/'benchmark_old68_first_pass.json').exists():
        first=read(OUT/'benchmark_old68_first_pass.json')['inference']['median_ms']
        runtime_note=f'Thời gian bản 68 chưa ổn định: lượt dài đầu có trung vị {first:.2f} ms, lượt lặp là {b68["inference"]["median_ms"]:.2f} ms, trong khi kiểm ngắn khoảng 36–38 ms. Chưa xác định nguyên nhân chênh lệch; không dùng tỷ lệ tốc độ này làm cam kết hiệu năng hay tiêu chí chuyển mô hình.'
    else:
        runtime_note='Đây là thời gian quan sát của lượt chạy lại. Lần đầu từng có biến động mạnh ở bản 68; chưa kiểm soát ứng dụng nền hoặc tần số CPU, không dùng một lượt đo làm cam kết hiệu năng.'
    doc=f'''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>So sánh PFLD 68 / 98 — 14/11/2026</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#edf1f5;color:#182537;font:16px/1.6 system-ui,Segoe UI,sans-serif}}main{{max-width:1280px;margin:auto;padding:24px}}header,article,section{{background:white;border:1px solid #d6dfe8;border-radius:14px;padding:24px;margin:0 0 22px}}h1{{font-size:30px;line-height:1.25;margin:0 0 14px}}h2{{font-size:21px;margin:0 0 8px}}a{{color:#075a9c}}.lead{{font-size:19px;max-width:1000px}}.meta{{font-size:13px;color:#516278;overflow-wrap:anywhere}}.badge{{font-size:13px;background:#e7eff8;padding:4px 9px;border-radius:12px}}.panels{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}}figure{{margin:0;background:#f3f5f7;padding:10px;border-radius:8px}}figcaption{{font-weight:600;margin:0 0 8px}}figure img{{width:100%;height:190px;object-fit:contain;image-rendering:pixelated}}.numbers{{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:15px}}.numbers>div{{padding:12px;background:#f5f8fb;border-radius:8px}}.eye{{width:128px;height:64px;image-rendering:pixelated;margin:0 8px 0 0;max-width:46%}}.note{{padding:14px;border-left:4px solid #507da8;background:#edf4fa}}.warning{{background:#fff1da;padding:12px}}.inputs{{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-top:15px}}.inputs img:first-child{{width:45%;max-width:512px}}.inputs img{{width:112px;image-rendering:pixelated}}.full{{max-width:100%}}.category{{font-weight:600}}.table{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:15px}}th,td{{padding:10px;border-bottom:1px solid #dce4ed;text-align:left}}nav{{position:sticky;top:0;background:#edf1f5ee;padding:10px 0;z-index:2;display:flex;gap:8px;flex-wrap:wrap}}button{{background:white;border:1px solid #aab9c9;border-radius:7px;padding:10px 14px;cursor:pointer}}button.active{{background:#174b79;color:white}}details{{margin-top:14px}}summary{{cursor:pointer}}[hidden]{{display:none!important}}@media(max-width:700px){{main{{padding:10px}}header,article,section{{padding:16px}}h1{{font-size:24px}}.panels,.numbers{{grid-template-columns:1fr}}figure img{{height:auto;max-height:220px}}.inputs img:first-child{{width:100%}}}}
</style><main><header><p class="meta">THỬ NGHIỆM CHẨN ĐOÁN · 14/11/2026 · 81 ảnh · Không có nhãn người dùng mới</p><h1>Điểm mí: bản 68 hiện tại và bản 98 thử nghiệm</h1><p class="lead">{esc(conclusion['opening'])}</p><p>{esc(conclusion['recommendation'])}</p><p><a href="KET_LUAN_DE_DOC.md">Kết luận dễ đọc</a> · <a href="comparison.csv">Bảng từng ảnh</a> · <a href="model_manifest.json">Nguồn mô hình</a> · <a href="HUONG_DAN_CHAY_LAI.md">Chạy lại</a></p></header>
<section><h2>Bộ đọc ảnh mắt được giữ nguyên</h2><p>Con số dưới đây thuộc bộ phân loại đọc ảnh mắt cắt theo PFLD. Tỷ lệ độ mở mắt (EAR) là một phép đo hình học riêng; chưa đặt ngưỡng EAR để báo đúng/sai.</p><div class="table"><table><tr><th>Bản điểm</th><th>Đúng khung nhắm</th><th>Báo nhắm nhầm trên khung mở</th><th>Thiếu kết quả</th></tr>{metricrows}</table></div><p>48 nhãn lịch sử = 5 nhắm + 43 mở; sáu khung mở thiếu mặt vẫn nằm trong mẫu số. 31 ảnh chưa có nhãn khung và hai ảnh thuộc sự kiện nhắm cũ được trình bày riêng, không cộng vào bảng 48. Chưa có tập chấm độc lập.</p></section>
<section><h2>Thời gian trên cùng máy tính</h2><p>Mỗi ô: trung vị / mức phân vị 95, đơn vị mili giây mỗi ảnh. Phân vị 95 nghĩa là 95% lượt đo chạy không chậm hơn mức đó. 24 lượt làm nóng rồi 120 lượt đo, từng mô hình chạy riêng.</p><div class="table"><table><tr><th>Bản</th><th>Chuẩn bị ảnh</th><th>Mô hình</th><th>Tổng bước mặt → điểm</th></tr>{benchrows}</table></div><p class="warning">{esc(runtime_note)}</p><p>Chưa gồm camera, giải mã video, YuNet hay bộ đọc ảnh mắt. Chưa đo trên bo đích; không suy tốc độ ESP từ bảng này. Bộ nhớ và kích thước tệp có trong báo cáo chi tiết.</p></section>
<nav aria-label="Lọc ảnh"><button class="active" data-filter="focus">5 ca trọng tâm</button><button data-filter="open">43 khung mở</button><button data-filter="context">Ảnh quan sát</button><button data-filter="all">Tất cả 81 ảnh</button></nav>
<p id="count"></p><p>Cam = điểm cũ; xanh = điểm mới. Vùng mắt phóng bằng cách lặp điểm ảnh để nhìn rõ, không tạo thêm chi tiết. Số khe dự đoán là phép đo từ điểm máy, chưa phải khe mí được người đo. <b>Vị trí lấy mẫu mí của hai hệ khác nhau: không xếp hạng độ đúng chỉ vì EAR hay khe trung bình của một bản nhỏ hơn.</b></p>
{''.join(card(r) for r in focusrows+rest)}<footer>Không ép mí khép, không sửa nhãn lịch sử, không gán độ tin cậy cho mô hình không xuất độ tin cậy. Mã nguồn, tọa độ mọi cấu hình và dấu nhận diện tệp SHA-256 được bàn giao cùng báo cáo.</footer></main>
<script>function filter(x){{let n=0;document.querySelectorAll('article').forEach(a=>{{a.hidden=x!=='all'&&a.dataset.group!==x;if(!a.hidden)n++;}});document.querySelectorAll('button[data-filter]').forEach(b=>b.classList.toggle('active',b.dataset.filter===x));document.getElementById('count').textContent='Đang hiển thị '+n+' ảnh.';}}document.querySelectorAll('button[data-filter]').forEach(b=>b.onclick=()=>filter(b.dataset.filter));filter('focus');</script></html>'''
    (OUT/'SO_SANH_TRUOC_SAU.html').write_text(doc,encoding='utf-8')
    comparisons=csvread(OUT/'comparison.csv')
    for r in comparisons:
        n=generated_notes[f'{r["source_id"]}_{r["frame_index"]}']
        r.update(machine_visual_comparison=n.get('comparison','not_visually_graded'),machine_note=n.get('note','See prewritten per-case diagnostic note in HTML; classification results are not coordinate truth.'),human_confirmed_new=False)
    csvwrite(OUT/'comparison.csv',comparisons)
    write(OUT/'all_machine_notes.json',dict(reviewer_type='machine',human_confirmed=False,frames=generated_notes))
    delivered=OUT/'delivered_code';delivered.mkdir(exist_ok=True)
    for name in ['run_pfld_fix_20261114.py','report_pfld_fix_20261114.py','test_pfld_fix_20261114.py']:
        shutil.copy2(ROOT/'tools'/name,delivered/name)
    write(OUT/'delivered_code_manifest.json',{p.name:sha(p) for p in delivered.iterdir()})
    protected=read(OUT/'protected_hashes.json')
    assert all(sha(p)==v for p,v in protected.items())
    write(OUT/'protected_verification.json',dict(files=len(protected),unchanged=True,new_human_labels=0))
    print('HTML and protected-file verification complete',flush=True)


def replay_documentation():
    """Fresh replay numbers; original visual judgements remain explicitly attributed."""
    metrics=read(OUT/'metrics.json')['image_classifier']
    table='\n'.join(f'| {m["model"]} | {m["closed_correct"]}/{m["closed_total"]} | {m["open_false_closed"]}/{m["open_total"]} | {m["missing"]}/{m["labelled"]} |' for m in metrics)
    text='# Kết quả chạy lại\n\n'+read(OUT/'decision.json')['opening']+'\n\n| Bản | Đúng nhắm | Báo nhắm nhầm | Thiếu |\n|---|---:|---:|---:|\n'+table+'\n\nĐây là bộ đọc ảnh mắt cố định; chưa đặt ngưỡng EAR. Nhận xét thị giác được kế thừa từ lần đầu đúng cùng ảnh và mô hình, không phải nhãn mới. Xem machine_observations_origin.json.\n\n[Ảnh so sánh](SO_SANH_TRUOC_SAU.html) · [Chi tiết lần đầu](CHI_TIET_LAN_DAU.md).\n'
    (OUT/'KET_LUAN_DE_DOC.md').write_text(text,encoding='utf-8')
    timings={k:read(OUT/f'benchmark_{k}.json') for k in ('old68','new98')}
    text='# Kiểm tra của lần chạy lại\n\nCác số trong tệp này thuộc lượt mới; tài liệu CHI_TIET_LAN_DAU.md là bằng chứng lịch sử. Không dùng số tốc độ lịch sử thay kết quả mới.\n\n'
    for k,b in timings.items():text+=f'- {k}: mô hình trung vị {b["inference"]["median_ms"]:.3f} ms/ảnh, phân vị 95 {b["inference"]["p95_ms"]:.3f} ms/ảnh; bộ nhớ đỉnh tiến trình {b["memory_after_measurement"]["peak_working_set_bytes"]/1048576:.1f} MiB.\n'
    text+='\nChưa đo bo đích. So sánh chất lượng chỉ là chẩn đoán trên các ảnh lịch sử, chưa có bộ chấm độc lập. Tọa độ và kiểm tái tạo nằm trong các JSON của chính thư mục này.\n'
    (OUT/'CHI_TIET_KIEM_TRA.md').write_text(text,encoding='utf-8')


if __name__=='__main__':
    import sys
    if '--replay-finalize' in sys.argv:
        replay_documentation();finalize()
    elif '--finalize' in sys.argv:finalize()
    else:main()
