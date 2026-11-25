"""Integrate all agent trials and independently recount the saved predictions."""
import csv,json,shutil
from pathlib import Path
import numpy as np
from .prepare_eye_learning_20261116 import ROOT,read,write,table,sha

OUT=ROOT/'outputs/eye_alarm_20261117_run01'
DATA=ROOT/'outputs/eye_learning_20261117_run02/current_O_final'

def csvrows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))

def main():
    with np.load(DATA/'data.npz') as z:y=z['labels'];g=z['subjects'];ids=z['window_ids']
    allrows=[]
    def recount(name,rows,field,scope,seed=0):
        ix=[int(r['index']) for r in rows]
        expected=list(range(247)) if scope=='all247' else np.flatnonzero(np.isin(g,[7,9,11])).tolist()
        assert sorted(ix)==expected and len(set(ix))==len(ix)
        for r in rows:
            i=int(r['index']);assert int(r['label'])==y[i] and int(r['subject'])==g[i] and r['window_id']==ids[i]
        yy=np.array([int(r['label']) for r in rows]);aa=np.array([int(r[field]) for r in rows],bool)
        result=dict(model=name,scope=scope,seed=seed,n=len(rows),support=np.bincount(yy,minlength=3).tolist(),
            O2_missed=int(np.sum((yy==2)&~aa)),O1_missed=int(np.sum((yy==1)&~aa)),O0_falsealarm=int(np.sum((yy==0)&aa)))
        allrows.append(result);return result
    dr=csvrows(OUT/'decision/predictions.csv');dresult=read(OUT/'decision/results.json')
    for arm in ['champion_argmax','A_probability_sum','B_binary_logistic']:
        r=recount(arm,dr,arm,'all247');saved=next(x for x in dresult if x['arm']==arm)
        assert all(r[k]==saved[k] for k in ['O2_missed','O1_missed','O0_falsealarm'])
    tr=csvrows(OUT/'temporal/predictions.csv');tresults=read(OUT/'temporal/results.json')
    for arm in ['raw16_control','raw16_temporal28']:
        sub=[r for r in tr if r['model']==arm];saved=next(x for x in tresults if x['model']==arm)
        for field,key in [('alarm_argmax','alarm_from_argmax'),('alarm_sum_ge_0p5','alarm_sum_ge_0p5')]:
            r=recount(arm+'_'+field,sub,field,'all247')
            assert [r['O2_missed'],r['O1_missed'],r['O0_falsealarm']]==[saved[key]['O2_missed'],saved[key]['O1_missed'],saved[key]['O0_false_alarm']]
    r=recount('binary_temporal28',csvrows(OUT/'combined_astra/predictions.csv'),'alarm','all247')
    saved=read(OUT/'combined_astra/results.json');assert all(r[k]==saved[k] for k in ['O2_missed','O1_missed','O0_falsealarm'])
    sr=csvrows(OUT/'synthetic/predictions.csv')
    for x in sr:x['alarm']=int(x['prediction'])>0
    for arm in ['random_encoder','synthetic_pretrained_encoder']:
        for seed in [11,29,47]:
            sub=[r for r in sr if r['model']==arm and int(r['seed'])==seed]
            recount(arm,sub,'alarm','synthetic_eligible9',seed)
    write(OUT/'all_alarm_results.json',allrows);table(OUT/'all_alarm_results.csv',allrows)
    assert sha(DATA/'data.npz')==read(OUT/'evaluation_contract.json')['data_sha256']
    write(OUT/'astra_verification.json',dict(all_prediction_counts_recomputed=True,all_original_ids_labels_people_match=True,
        source_hash_unchanged=True,all247_vs_eligible9_kept_separate=True,
        reload_artifacts={'decision':12,'temporal':12,'synthetic':18,'combined_astra':6},
        synthetic_independent_reload=read(OUT/'synthetic/independent_reload_verification.json')['all_passed']))
    write(OUT/'agent_execution.json',dict(parent='Astra',agents=[
        dict(id='01a1e8b2-43cc-7752-b02d-874039d95cdb',name='Cicero',model='gpt-6.1-sol',direction='decision',status='completed'),
        dict(id='01a1e8b2-4452-77e0-b6b2-a0f09e31daa0',name='Meitner',model='gpt-6.1-sol',direction='temporal',status='usage_limit_after_code_and_results_written'),
        dict(id='01a1e8b2-44cb-7dc3-91aa-7adf26b4a80d',name='Linnaeus',model='gpt-6.1-sol',direction='synthetic',status='usage_limit_after_code_and_training_shards_written')],
        integration='Astra reviewed saved outputs, finalized synthetic summaries and independent18model replay, ran one binary+temporal composition and recounted all predictions. No unfinished training remains.'))
    lines=['# Astra tổng hợp lượt thử cảnh báo', '',
        '**Chưa nên gen thêm ngay, kể cả video 30 giây.** Bản đáng giữ cho quyết định cảnh báo vẫn dùng 16 thống kê EAR; học trực tiếp có/không cảnh báo giảm báo nhầm O0 từ 29/100 xuống 25/100, giữ bỏ sót O1 ở 26/65 và O2 ở 0/82. Bài toán O1 người 6 còn nguyên.', '',
        'EAR là tỷ lệ mở mắt tính từ điểm mí. Đầu vào 30 giây, nhãn O của 5 giây vừa kết thúc. Hai bộ quyết định riêng được so: chọn O0/O1/O2, hoặc có/không cảnh báo. Bộ nhị phân không tự cho mức O1 hay O2; nhãn O gốc vẫn giữ để đánh giá.', '',
        '| Phép thử trên cùng 247 đoạn | Bỏ sót O2 /82 | Bỏ sót O1 /65 | Báo nhầm O0 /100 |',
        '|---|---:|---:|---:|']
    chosen={'champion_argmax':'16 số, chọn lớp lớn nhất (mốc)',
        'A_probability_sum':'16 số, cộng điểm O1+O2',
        'B_binary_logistic':'16 số, học có/không cảnh báo',
        'raw16_temporal28_alarm_argmax':'28 số, chọn lớp lớn nhất',
        'raw16_temporal28_alarm_sum_ge_0p5':'28 số, cộng điểm O1+O2',
        'binary_temporal28':'Astra ghép 28 số với học có/không cảnh báo'}
    for r in allrows:
        if r['model'] in chosen:lines.append(f"|{chosen[r['model']]}|{r['O2_missed']}|{r['O1_missed']}|{r['O0_falsealarm']}|")
    lines+=['', 'Bản 16 số nhị phân sửa đúng 4 quyết định báo nhầm: 3 đoạn người 2 và 1 đoạn người 4. Không thêm lỗi cảnh báo trên 247 đoạn. Phép ghép tiếp theo của Astra đạt 26 báo nhầm, chưa hơn bản 16 số nhị phân có 25. Giữ cả kết quả âm tính; không chọn thêm ngưỡng từ các điểm này.', '',
        '**Nhánh ảnh và dữ liệu sinh:** đã chạy 18 lượt học O, gồm 2 cách × 3 người giữ riêng × 3 lần khởi tạo. Học trước bộ trích ảnh bằng 321 cặp mắt sinh có nhãn máy (255 mở, 66 nhắm), rồi học O bằng dữ liệu thật. Không gán nhãn O cho ảnh sinh.', '',
        'Chỉ kiểm được 9 đoạn của người 7/9/11, nhãn O0/O1/O2 = 1/2/6, vì nguồn của 8 clip sinh liên quan người 2/4/6. Đây là cùng 9 đoạn lặp qua ba khởi tạo; không phải 27 đoạn độc lập.', '',
        '| Khởi tạo | Ảnh chưa học trước: sót O2 /6; sót O1 /2; nhầm O0 /1 | Ảnh học trước bằng dữ liệu sinh: cùng thứ tự |',
        '|---|---|---|']
    for seed in [11,29,47]:
        rr=[next(r for r in allrows if r['model']==arm and r['seed']==seed) for arm in ['random_encoder','synthetic_pretrained_encoder']]
        cells=['; '.join(str(r[k]) for k in ['O2_missed','O1_missed','O0_falsealarm']) for r in rr]
        lines.append(f"|{seed}|{cells[0]}|{cells[1]}|")
    lines += ['', 'Học trước chưa cải thiện ổn định: 0/3 khởi tạo giảm lỗi mà không tăng loại lỗi khác; bỏ sót O1 tăng. Phép thử quá nhỏ để loại bỏ mọi cách dùng dữ liệu sinh, và chưa kiểm được lỗi người 6. Nhánh 16 số hiện không có lỗi cảnh báo trên 9 đoạn này.', '',
        '**Về gen video 30 giây:** 30 giây liên tục có ích cho thí nghiệm học trực tiếp diễn biến O, nếu đầu ra giữ ổn định nhân vật, bố cục và chuyển động; từng đoạn 5 giây cần được quan sát và gán nhãn phù hợp. Độ dài tăng không tự tạo thêm người độc lập hay sửa sai nhãn. Ghép hoặc lặp các clip 8 giây không tạo lịch sử thật. Khả năng tạo 30 giây liên tục của dịch vụ chưa được xác minh trong lượt này. Chưa gọi dịch vụ hay phát sinh chi phí.', '',
        '**Ba việc tiếp theo, theo thứ tự:**', '',
        '1. Giữ bộ quyết định 16 số nhị phân làm ứng viên cảnh báo; tiếp tục giữ bộ ba lớp để phân tích mức. Chưa triển khai vì chưa có kiểm độc lập.',
        '2. Tập trung O1 người 6 và O0 người 4: dùng nhận xét mắt có sẵn, bổ sung ví dụ thật O1/O0 ở nhiều người và xác nhận các đoạn chưa rõ. Không tự đổi O1 thành O0 chỉ vì mắt mở.',
        '3. Trước khi sinh thêm, tận dụng hai clip đã chấp nhận nội dung clip_513aec23f345 và clip_5389fb8966fa, nguồn người 2/4 không liên quan người 6. Chúng chưa có nhãn cặp mắt trong bộ đã học. Trợ lý có thể trích/đề xuất nhãn trước để người dùng chỉ sửa; sau đó kiểm riêng người 6. Chỉ tăng quy mô hoặc thử chuỗi sinh dài khi phép đối chứng nhỏ có lợi ích trên người thật.', '',
        '**Giới hạn:** sáu người và các cửa sổ chồng nhau đã dùng phát triển nhiều lần; 76/82 O2 thuộc người 4. 0/82 bỏ sót O2 chưa bảo đảm cho người mới. Đây là nhận diện mức hiện tại, chưa đo cảnh báo sớm, số đợt chuông hoặc báo nhầm mỗi giờ.', '',
        '**Thực thi:** một agent Sol bàn giao hoàn chỉnh; hai agent chạm hạn mức sau khi đã tạo mã/kết quả. Astra hoàn tất tổng hợp, kiểm nạp lại nhánh ảnh và chạy phép ghép cuối. Các tệp mô hình được kiểm nạp lại: 12 quyết định, 12 thời gian, 18 ảnh, 6 ghép. Astra đối chiếu lại mọi nhãn, mã đoạn và số lỗi từ CSV. Không còn phép học đang chờ.', '',
        'Mỗi thư mục decision/temporal/synthetic có KET_QUA.md, protocol.json, predictions.csv và mô hình. all_alarm_results.csv là bảng chung; evaluation_contract.json ghi tiêu chí. tools/alarm_combined_astra_20261117.py là phép ghép thêm; chương trình từ chối ghi đè thư mục cũ.', '']
    (OUT/'BAO_CAO_ASTRA.md').write_text('\n'.join(lines),'utf8')
    write(OUT/'decision.json',dict(recommend_generate_more_now=False,recommend_30s_generation_now=False,
        candidate='16 raw EAR statistics with binary alarm logistic',current_task='current-state alarm decision',
        baseline_errors_O2miss_O1miss_O0false=[0,26,29],candidate_errors=[0,26,25],
        O1_person6_problem_solved=False,independent_validation=False,synthetic_trial_n=9,
        next_reuse_clips=['clip_513aec23f345','clip_5389fb8966fa'],additional_generation_calls=0))
    snap=OUT/'source_snapshot';snap.mkdir(exist_ok=True)
    scripts=['alarm_decision_sol_20261117.py','alarm_temporal_sol_20261117.py','alarm_synthetic_sol_20261117.py',
        'alarm_combined_astra_20261117.py','report_alarm_astra_20261117.py','eye_current_O_train_20261116.py','prepare_eye_learning_20261116.py']
    for name in scripts:shutil.copy2(ROOT/'tools'/name,snap/name)
    write(OUT/'source_manifest.json',{name:sha(snap/name) for name in scripts})
    print('Astra integration verified;',len(allrows),'result rows;',OUT/'BAO_CAO_ASTRA.md',flush=True)

if __name__=='__main__':main()
