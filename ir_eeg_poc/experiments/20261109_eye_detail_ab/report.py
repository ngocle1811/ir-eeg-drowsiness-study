"""Read-only validation of the completed A/B run and Vietnamese review artifacts."""
import argparse
import html
import json
import shutil
import sqlite3
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

from run import ROOT, E4, OLD, JOIN, NEW, PROTOCOL, EyePair, read, save, sha, crop, metrics, table

def main(out):
    assert read(out/'complete.json')['models']==18
    rows=read(out/'samples.json');raw=np.load(out/'eye_pairs_uint8.npy')
    labels=read(OLD);refs=E4/'artifacts/review_samples.json'
    assert labels['fingerprint']==sha(refs)
    joins=read(JOIN);original=labels['records'];pair_count=0
    audit=ROOT/'outputs/e4a_human_ear_e30_audit_20261101'
    for i,r in enumerate(rows):
        if r['source']!='old':continue
        rr=[x for x in joins if x['sample_id']==r['id']]
        frame=cv2.imread(str(audit/rr[0]['raw_frame']),cv2.IMREAD_GRAYSCALE);assert frame is not None
        for j,side in enumerate(['left','right']):
            a=next(x for x in rr if x['eye']==side)
            assert a['frame_index_0based']==r['frame_index'] and a['subject']==r['subject']
            assert a['state']==original[r['id']][side+'_state']
            assert np.array_equal(crop(frame,a['box_xyxy']),raw[i,j])
        pair_count+=1
    # Confirm the frozen approved labels still equal the user's live decisions.
    db=ROOT/'outputs/assisted_review_20261108/work/assisted_decisions.sqlite3'
    conn=sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)
    try:
        latest={}
        for body, in conn.execute('SELECT body FROM history ORDER BY seq'):
            r=json.loads(body);latest[r['id']]=r
    finally:conn.close()
    current={k:r for k,r in latest.items() if r.get('kind')=='event' and r.get('status')=='confirmed' and r.get('type')=='eye_closed'}
    frozen={r['id']:r for r in read(NEW)['confirmed_events'] if r['type']=='eye_closed'}
    assert current==frozen
    predictions=read(out/'predictions.json');splits=read(out/'splits.json');runs=read(out/'runs.json')
    torch.set_num_threads(4)
    replay=[]
    for f in splits:
        tr=f['old_train'];te=f['test']
        assert not {rows[i]['subject'] for i in tr+f['new_train']}.intersection({rows[i]['subject'] for i in te})
        for seed in PROTOCOL['seeds']:
            pair=[]
            for arm in ['A','B']:
                path=out/f"fold{f['fold']}_{arm}_seed{seed}.pt"
                ck=torch.load(path,weights_only=False,map_location='cpu');model=EyePair();model.load_state_dict(ck['state_dict']);model.eval()
                info=ck['info'];norm=info['normalizer'];x=(raw[te].astype(np.float32)/255-norm['mean'])/norm['std']
                with torch.inference_mode():p=model(torch.from_numpy(x)).softmax(-1)[:,1].numpy()
                prev=[r for r in predictions if r['fold']==f['fold'] and r['arm']==arm and r['seed']==seed]
                assert [r['id'] for r in prev]==[rows[i]['id'] for i in te]
                assert np.array_equal(p,np.array([r['probability'] for r in prev],dtype=np.float32))
                assert metrics(np.array([r['label'] for r in prev]),p)==info['metrics']
                replay.append(dict(checkpoint=path.name,exact_replay=True))
                pair.append(info)
            assert pair[0]['initial_hash']==pair[1]['initial_hash'] and pair[0]['normalizer']==pair[1]['normalizer']
            if not f['new_train']:assert pair[0]['final_hash']==pair[1]['final_hash']
    protection=read(out/'source_hashes.json');assert all(sha(p)==v for p,v in protection.items())
    primary=[r for r in read(out/'metrics.json') if r['scope']=='primary_new_labels_available']
    keys=['closed_recall','open_false_positive_rate','balanced_accuracy','roc_auc']
    mean={arm:{k:float(np.mean([r[k] for r in primary if r['arm']==arm])) for k in keys} for arm in ['A','B']}
    # Resample people, retaining all their frames and all paired seeds together.
    p=[r for r in predictions if r['receives_new_labels']]
    ids=sorted({r['id'] for r in p});subjects=np.array([next(r['subject'] for r in p if r['id']==i) for i in ids])
    truth=np.array([next(r['label'] for r in p if r['id']==i) for i in ids])
    lookup={(r['seed'],r['arm'],r['id']):r['prediction'] for r in p}
    pred={arm:np.array([[lookup[s,arm,i] for i in ids] for s in PROTOCOL['seeds']]) for arm in ['A','B']}
    people=np.unique(subjects);rng=np.random.default_rng(20261109);diff=[];skipped=0
    def ba(y,x):return .5*((x[:,y==1]==1).mean(axis=1)+(x[:,y==0]==0).mean(axis=1)).mean()
    for _ in range(5000):
        chosen=rng.choice(people,len(people),replace=True)
        ii=np.concatenate([np.where(subjects==person)[0] for person in chosen]);y=truth[ii]
        if len(set(y))<2:skipped+=1;continue
        diff.append(float(ba(y,pred['B'][:,ii])-ba(y,pred['A'][:,ii])))
    interval=np.quantile(diff,[.025,.975]).tolist()
    summary=dict(primary_unique_people=len(people),primary_unique_pairs=len(ids),closed_pairs=int(truth.sum()),
        open_pairs=int(len(truth)-truth.sum()),mean_across_three_seeds=mean,
        balanced_accuracy_difference_pp=100*(mean['B']['balanced_accuracy']-mean['A']['balanced_accuracy']),
        exploratory_paired_subject_bootstrap=dict(replicates=5000,valid=len(diff),skipped_without_both_classes=skipped,
                                                 difference_95pct_interval_pp=[100*x for x in interval]),
        conclusion='No stable improvement established; small gain on average, one seed worse and false positives slightly higher.',
        no_sleepiness_or_nod_model_evaluated=True)
    save(out/'summary.json',summary)
    save(out/'verification.json',dict(passed=True,old_pairs_match_source_pixels=pair_count,old_labels_fingerprint_matches=True,
        approved_eye_events_match_live_user_decisions=True,subject_disjoint=True,exact_checkpoint_replays=replay,
        identical_pair_initialization_and_normalizers=True,no_new_data_control_identical=True,
        source_hashes_unchanged=True,cache_source_sha256={str(E4/'artifacts/eyes_uint8.npy'):sha(E4/'artifacts/eyes_uint8.npy'),
                                                     str(E4/'artifacts/eye_valid.npy'):sha(E4/'artifacts/eye_valid.npy')}))
    result_table='| Chỉ số trên 60 ảnh của 8 người | A: nhãn cũ | B: thêm nhãn mới |\n|---|---:|---:|\n'
    titles={'closed_recall':'Bắt đúng ảnh nhắm mắt (cao hơn tốt hơn)',
            'open_false_positive_rate':'Nhầm mắt mở thành nhắm (thấp hơn tốt hơn)',
            'balanced_accuracy':'Trung bình tỷ lệ đúng của hai lớp',
            'roc_auc':'Khả năng xếp ảnh nhắm cao hơn ảnh mở (AUROC)'}
    for k in keys:result_table+=f"| {titles[k]} | {mean['A'][k]*100:.2f}% | {mean['B'][k]*100:.2f}% |\n"
    seed_table='| Lần khởi tạo | A bắt đúng nhắm / 6 | B bắt đúng nhắm / 6 | A nhầm mở / 54 | B nhầm mở / 54 |\n|---|---:|---:|---:|---:|\n'
    for seed in PROTOCOL['seeds']:
        a=next(r for r in primary if r['arm']=='A' and r['seed']==seed);b=next(r for r in primary if r['arm']=='B' and r['seed']==seed)
        seed_table+=f"| {seed} | {a['tp']} | {b['tp']} | {a['fp']} | {b['fp']} |\n"
    report=f'''# Thử bổ sung nhãn nhắm mắt — 09/11/2026

**Đã huấn luyện và kiểm tra thật. Chưa thấy lợi ích ổn định để thay bản đang dùng.** Đây là phép thử nhận biết trạng thái cặp mắt từ ảnh; chưa phải huấn luyện lại mô hình mức buồn ngủ O0/O1/O2 hoặc KSS, cũng chưa phải bộ phát hiện gật/rũ đầu.

Mở [bảng ảnh trước/sau](XEM_KET_QUA.html) để xem từng trường hợp. 18 tệp `.pt` là trọng số đã huấn luyện: 3 nhóm người × 3 lần khởi tạo × 2 bản. Không thay mô hình đang dùng hay nhãn gốc.

{result_table}
Các tỷ lệ trên lấy trung bình của 3 lần khởi tạo ngẫu nhiên, gọi là **seed**. Cả ba lần đều kiểm tra cùng 60 ảnh, gồm 54 mở và **chỉ 6 nhắm**, của 8 người chưa được dùng để học trong lượt tương ứng. Không được tính thành 180 ảnh độc lập.

{seed_table}
Tăng trung bình {summary['balanced_accuracy_difference_pp']:.2f} **điểm phần trăm** về trung bình tỷ lệ đúng của hai lớp không đủ chứng minh tốt hơn. Khoảng ước lượng thăm dò 95% cho chênh lệch là {interval[0]*100:.2f} đến {interval[1]*100:.2f} điểm phần trăm, còn bao gồm cả kém đi. Cách ước lượng: lấy mẫu lại theo người, giữ các ảnh và các seed của mỗi người cùng nhau, 5.000 lượt; bỏ {skipped} lượt thiếu một lớp. Dữ liệu ít và đã được xem trong nghiên cứu trước, nên đây không phải chứng nhận trên tập kiểm tra cuối cùng mới hoàn toàn.

## Nhãn được dùng như thế nào

- A học từ các ảnh mở/nhắm cũ do bạn lưu: tổng kho 93 ảnh cặp mắt, 85 mở và 8 nhắm; mỗi lượt chỉ lấy người thuộc phần học.
- B dùng cùng ảnh cũ và nhãn của 38 đoạn nhắm mắt mới: 23 ở S04, 15 ở S05. **Hai phiên này đều là người số 4.** Lấy 3 ảnh gần vị trí 25%, 50%, 75% bên trong từng đoạn: 114 ảnh, không phải 114 sự kiện độc lập.
- Các ảnh mới thừa hưởng nhãn của khoảng do máy gợi ý và bạn chấp nhận; bạn không chấm độc lập từng ảnh. Giữ nhãn chung cặp mắt, không tự gán riêng mắt trái/phải vì nhãn bên mắt đang là “không rõ”.
- Không dùng đoạn trống, O0, KSS thấp, lời nhận xét “không buồn ngủ”, hoặc gợi ý gật đầu bị bác bỏ để suy ra mắt mở.
- Hai đoạn ngáp đã duyệt và 18 đoạn gật đầu bị bác bỏ chưa dùng để học mô hình này; chúng không phải nhãn mở/nhắm mắt.

## Cách so sánh công bằng

Giữ nguyên ba nhóm người từ thí nghiệm cũ. Tất cả phiên và ảnh của một người đi cùng nhau. Nhóm kiểm tra 0 và 1 có người số 4 trong phần học nên đo được tác dụng thêm nhãn. Nhóm 2 giữ người số 4 để kiểm tra: cả A/B đều không được dùng nhãn mới và phải cho kết quả giống hệt; kiểm tra này đã đạt. Các kết quả trên 93 ảnh cả ba nhóm có trong `metrics.csv`, nhưng bảng chính dùng 60 ảnh của hai nhóm thực sự có dữ liệu mới khi học.

Cả A/B có cùng mạng nơ-ron, trọng số ban đầu, chuẩn hóa ảnh từ nhóm học cũ, 300 bước cập nhật, mỗi bước 16 mở + 16 nhắm, và ngưỡng phân loại 0,5. A lấy 16 ảnh nhắm cũ; B lấy 8 cũ + 8 mới (chọn đều theo sự kiện rồi ảnh). Ngưỡng và ngân sách được khóa trước khi chạy; không chọn bản tốt nhất sau khi nhìn kết quả. Các điểm đầu ra không được coi là xác suất đã hiệu chỉnh theo tỷ lệ nhắm mắt ngoài thực tế, vì khi học đã cân bằng hai lớp.

Mạng dùng bộ trích đặc trưng ảnh nhỏ giống nhánh E4A, nhưng đầu ra phân loại cặp mắt riêng cho phép thử này. Đây **không phải** chạy lại trực tiếp mạng chuỗi E30 dự đoán mức buồn ngủ. Quy trình, nguồn và cách lấy ảnh ở `protocol_locked.json`, `source_hashes.json`, `samples.csv`, `splits.json`; dự đoán từng ảnh ở `predictions.csv`. Thời gian nguồn được đối chiếu với bảng ánh xạ, không lấy số giây hiển thị của MP4 thay thế. 6 ảnh mới đã so giải mã hai đường đọc; 93 cặp ảnh cũ so điểm ảnh nguồn; 18 trọng số chạy lại khớp dự đoán đã lưu.

## Việc cần làm tiếp và điều chưa biết

1. Giữ các nhãn vừa duyệt. Phép thử này chưa chứng minh thêm nhãn là vô ích; nó cho thấy thêm nhiều ảnh nhắm của chỉ một người chưa đem lại cải thiện ổn định ở cấu hình đã thử.
2. Bổ sung đoạn nhắm mắt **ở những người khác**, cùng các đoạn mở mắt/quay đầu/hạ cằm có nhãn mắt rõ. Bạn chỉ cần nhận xét hoặc duyệt đoạn; máy đề xuất mốc. Không yêu cầu bạn dừng chính xác từng khung.
3. Tách “không nhìn rõ mắt” khỏi “nhắm mắt”. Mẫu góc khó phải có nhãn trạng thái mắt và độ nhìn rõ; việc bác bỏ gật/rũ chỉ xác nhận không có hành vi ấy, không xác nhận mắt mở hay tỉnh táo.
4. Khi nhánh mắt có bằng chứng ổn định hơn, chạy cặp thí nghiệm cho **mức buồn ngủ**, giữ riêng nhãn hành vi mắt, nhãn quan sát O0/O1/O2 và điểm tự báo cáo KSS. Đánh giá cả bỏ sót và báo nhầm trên người/phiên khác. Hiện chưa đo lợi ích ở bước này, độ chính xác mốc sự kiện hoặc khả năng chịu góc quay mới.

Chưa triển khai thay bản đang dùng, không chạy thêm cấu hình để tìm riêng một con số đẹp. Bản kiểm tra mới độc lập trong tương lai phải được tách trước khi lựa chọn hoặc điều chỉnh mô hình.
'''
    (out/'KET_QUA.md').write_text(report,encoding='utf-8')
    # Visual evidence: old held-out samples only, enlarged without inventing detail.
    (out/'review_images').mkdir(exist_ok=True)
    records=[];html_rows=[]
    for sid in sorted({r['id'] for r in predictions}):
        i=next(i for i,r in enumerate(rows) if r['id']==sid);r=rows[i]
        pr=[x for x in predictions if x['id']==sid]
        av=[next(x['prediction'] for x in pr if x['arm']=='A' and x['seed']==s) for s in PROTOCOL['seeds']]
        bv=[next(x['prediction'] for x in pr if x['arm']=='B' and x['seed']==s) for s in PROTOCOL['seeds']]
        ae=sum(x!=r['label'] for x in av);be=sum(x!=r['label'] for x in bv)
        status='Tốt lên' if be<ae else 'Kém đi' if be>ae else 'Ngang nhau'
        in_primary=bool(pr[0]['receives_new_labels'])
        canvas=Image.new('RGB',(256,64),'white')
        for j in range(2):canvas.paste(Image.fromarray(raw[i,j]).resize((128,64),Image.Resampling.NEAREST).convert('RGB'),(j*128,0))
        filename=f'review_images/{sid}.png';canvas.save(out/filename)
        old=next(x for x in joins if x['sample_id']==sid)
        context_name=f'review_images/{sid}_context.png';shutil.copyfile(audit/old['overlay'],out/context_name)
        entry=dict(id=sid,subject=r['subject'],seconds=r['seconds'],label=r['label'],primary=in_primary,
                   A_wrong_out_of_3=ae,B_wrong_out_of_3=be,status=status,A_predictions=av,B_predictions=bv)
        records.append(entry)
        label='Nhắm' if r['label'] else 'Mở'
        html_rows.append(f'<tr data-status="{status}" data-primary="{int(in_primary)}"><td>{html.escape(sid)}<br>Người {r["subject"]} · {r["seconds"]:.3f}s<br>{"Đối chiếu chính" if in_primary else "Nhóm kiểm soát"}</td>'
                        f'<td><a href="{context_name}" target="_blank"><img src="{filename}" alt="Cặp mắt {sid}"></a><br><small>Bấm ảnh để xem khung có vùng mắt</small></td>'
                        f'<td>{label}</td><td>{ae}/3 sai<br><small>{", ".join("nhắm" if x else "mở" for x in av)}</small></td>'
                        f'<td>{be}/3 sai<br><small>{", ".join("nhắm" if x else "mở" for x in bv)}</small></td><td>{status}</td></tr>')
    table(out/'review_comparison.csv',records)
    save(out/'review_comparison.json',records)
    stats=''.join(f'<tr><td>{titles[k]}</td><td>{mean["A"][k]*100:.2f}%</td><td>{mean["B"][k]*100:.2f}%</td></tr>' for k in keys)
    page='''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>So sánh thêm nhãn mắt</title><style>body{font:16px/1.55 system-ui,sans-serif;color:#193341;background:#edf3f5;margin:0}main{max-width:1150px;margin:28px auto;padding:24px;background:white;border-radius:14px}h1{font-size:28px}.notice{background:#fff1ce;padding:16px;border-radius:8px}table{width:100%;border-collapse:collapse;margin:18px 0}th,td{text-align:left;padding:12px;border-bottom:1px solid #d5e1e6;vertical-align:middle}th{background:#e7f2f1}small{color:#536974}select,button{font:inherit;padding:9px;margin:8px 14px 8px 0}img{width:256px;height:64px;image-rendering:pixelated}tr[data-status="Kém đi"]{background:#fff2ef}tr[data-status="Tốt lên"]{background:#edf9f0}.scroll{overflow:auto}a{color:#066b68}</style>
<main><h1>Thêm nhãn nhắm mắt có giúp không?</h1><p class="notice"><b>Chưa có cải thiện ổn định.</b> Bản B bắt thêm một số ảnh nhắm nhưng cũng có trường hợp kém đi. Đây là thử nghiệm nhận biết mắt, chưa phải mức buồn ngủ hay gật đầu.</p>
<p>A: nhãn mắt cũ. B: nhãn cũ + 38 đoạn nhắm vừa duyệt của một người. Đối chiếu chính: <b>60 ảnh của 8 người, chỉ 6 ảnh nhắm</b>. Tỷ lệ là trung bình ba lần khởi tạo; không phải 180 ảnh độc lập.</p>
<table><thead><tr><th>Chỉ số</th><th>A</th><th>B</th></tr></thead><tbody>STATS</tbody></table>
<p><a href="KET_QUA.md">Báo cáo đầy đủ và giới hạn</a> · <a href="predictions.csv">Dự đoán từng ảnh</a> · <a href="samples.csv">Nguồn nhãn và mốc thời gian</a></p>
<h2>Kiểm tra từng trường hợp</h2><p>“Sai / 3” là số lần đoán sai trong ba lần khởi tạo 11, 29, 47. Ảnh phóng lớn giữ nguyên điểm ảnh. Không có nhãn mới nào của người được kiểm tra lọt vào phần học.</p>
<label>Kết quả <select id="status"><option>Tất cả</option><option>Tốt lên</option><option>Kém đi</option><option>Ngang nhau</option></select></label>
<label>Phạm vi <select id="scope"><option value="1">60 ảnh đối chiếu chính</option><option value="all">Tất cả 93 ảnh</option><option value="0">33 ảnh nhóm kiểm soát</option></select></label><span id="count"></span>
<div class="scroll"><table id="examples"><thead><tr><th>Ảnh nguồn</th><th>Hai vùng mắt</th><th>Nhãn của bạn</th><th>A</th><th>B</th><th>Thay đổi</th></tr></thead><tbody>ROWS</tbody></table></div></main>
<script>function filter(){let n=0;const status=document.querySelector('#status').value,scope=document.querySelector('#scope').value;for(const r of document.querySelectorAll('#examples tbody tr')){r.hidden=!((status==='Tất cả'||r.dataset.status===status)&&(scope==='all'||r.dataset.primary===scope));if(!r.hidden)n++}document.querySelector('#count').textContent=n+' ảnh'}document.querySelector('#status').addEventListener('change',filter);document.querySelector('#scope').addEventListener('change',filter);filter()</script></html>'''.replace('STATS',stats).replace('ROWS',''.join(html_rows))
    (out/'XEM_KET_QUA.html').write_text(page,encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.output)
