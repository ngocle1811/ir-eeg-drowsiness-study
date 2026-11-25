import argparse, copy, hashlib, importlib.metadata, joblib, platform, random, subprocess
import torch
from torch import nn
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from common import *
from models import TinyCamera

def best_threshold(y,prob):
    candidates=[(metrics(y,prob>=t)['macro_f1'],-abs(t-.5),t) for t in CFG['threshold_candidates']]
    return max(candidates)[2]

def teacher(c):
    return make_pipeline(StandardScaler(),LogisticRegression(C=c,class_weight='balanced',max_iter=1000,random_state=CFG['split_seed']))

def probabilities(model,x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(b).softmax(-1)[:,1] for b in x.split(128)]).numpy()

def train_camera(x,y,tr,va,target,seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    mean=float(x[tr].mean()); std=max(float(x[tr].std()),1e-6)
    model=TinyCamera(mean,std); opt=torch.optim.Adam(model.parameters(),lr=CFG['learning_rate'])
    yt=torch.tensor(y,dtype=torch.long); soft=torch.tensor(np.stack([1-target,target],axis=1),dtype=torch.float32)
    counts=np.bincount(y[tr],minlength=2); cw=torch.tensor(len(tr)/(2*counts),dtype=torch.float32)
    histories=[]; best=(-1.,-1.); saved=None; start=time.perf_counter()
    generator=torch.Generator().manual_seed(seed)
    for epoch in range(CFG['epochs']):
        model.train(); loss_sum=0.; order=tr[torch.randperm(len(tr),generator=generator).numpy()]
        for ix in np.array_split(order,int(np.ceil(len(order)/CFG['batch_size']))):
            opt.zero_grad(); logits=model(x[ix]); loss=(-(soft[ix]*logits.log_softmax(-1)).sum(-1)*cw[yt[ix]]).mean()
            loss.backward(); opt.step(); loss_sum+=float(loss.detach())*len(ix)
        prob=probabilities(model,x[va]); threshold=best_threshold(y[va],prob); met=metrics(y[va],prob>=threshold)
        histories.append(dict(epoch=epoch+1,loss=loss_sum/len(tr),threshold=threshold,validation=met))
        rank=(met['macro_f1'],met['balanced_accuracy'])
        if rank>best:
            best=rank; saved=dict(state_dict=copy.deepcopy(model.state_dict()),mean=mean,std=std,
                                 threshold=threshold,epoch=epoch+1,validation=met)
    model.load_state_dict(saved['state_dict']); saved['seconds']=time.perf_counter()-start
    return model,saved,histories

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true'); args=ap.parse_args()
    start=time.perf_counter(); torch.set_num_threads(CFG['cpu_threads']); torch.use_deterministic_algorithms(True)
    suffix='_smoke' if args.smoke else ''; cache=np.load(OUT/f'windows{suffix}.npz')
    assert str(cache['config_sha256'])==hashlib.sha256((ROOT/'config.json').read_bytes()).hexdigest(),'Stale cache: rerun prepare'
    x=torch.tensor(cache['images'].astype('float32')/255); e=cache['eeg']; y=cache['labels']; groups=cache['subjects']
    metadata=json.loads((OUT/f'windows{suffix}.json').read_text())
    dest=OUT/('smoke_training' if args.smoke else 'training'); dest.mkdir(exist_ok=True)
    results=[]; predictions=[]; per_subject=[]; splits=[]
    outer=StratifiedGroupKFold(n_splits=CFG['outer_folds'],shuffle=True,random_state=CFG['split_seed'])
    for fold,(dev,te) in enumerate(outer.split(e,y,groups)):
        inner=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=CFG['split_seed']+fold+1)
        train_local,val_local=next(inner.split(e[dev],y[dev],groups[dev])); tr=dev[train_local]; va=dev[val_local]
        sets=[set(groups[ix]) for ix in [tr,va,te]]
        assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
        assert all(len(np.unique(y[ix]))==2 for ix in [tr,va,te]),'Need both classes per split'
        split=dict(fold=fold,train_subjects=sorted(map(int,sets[0])),validation_subjects=sorted(map(int,sets[1])),test_subjects=sorted(map(int,sets[2])),
                   train_indices=tr.tolist(),validation_indices=va.tolist(),test_indices=te.tolist())
        splits.append(split); save_json(dest/'splits.json',splits)
        print('fold',fold,'subjects',[(k,split[k]) for k in ['train_subjects','validation_subjects','test_subjects']],flush=True)
        candidates=[]; b_start=time.perf_counter()
        for c in CFG['teacher_C_candidates']:
            b=teacher(c).fit(e[tr],y[tr]); pv=b.predict_proba(e[va])[:,1]; th=best_threshold(y[va],pv)
            candidates.append((metrics(y[va],pv>=th)['macro_f1'],-c,c,th,b))
        _,_,c,bth,b=max(candidates,key=lambda z:z[:2]); joblib.dump(b,dest/f'B_fold{fold}.joblib')
        save_json(dest/f'B_fold{fold}.json',dict(C=c,threshold=bth,seconds=time.perf_counter()-b_start,
            scaler_mean=b[0].mean_.tolist(),scaler_scale=b[0].scale_.tolist(),selection='validation_macro_f1'))
        # OOF teacher targets: each train subject is predicted by B trained on other
        # train subjects. Never fit B with validation/test EEG or labels.
        oof=np.zeros(len(y),dtype='float32'); oof_folds=[]
        for ot,oh in GroupKFold(n_splits=min(3,len(sets[0]))).split(e[tr],y[tr],groups[tr]):
            ti=tr[ot]; hi=tr[oh]; assert not(set(groups[ti])&set(groups[hi]))
            if len(np.unique(y[ti]))<2: oof[hi]=float(y[ti].mean())
            else: oof[hi]=teacher(c).fit(e[ti],y[ti]).predict_proba(e[hi])[:,1]
            oof_folds.append(dict(fit_subjects=sorted(map(int,set(groups[ti]))),heldout_subjects=sorted(map(int,set(groups[hi])))))
        save_json(dest/f'teacher_oof_fold{fold}.json',oof_folds)
        save_csv(dest/f'teacher_oof_fold{fold}.csv',[dict(index=int(i),subject=int(groups[i]),probability=float(oof[i])) for i in tr])

        def record(name,seed,prob,threshold,seconds):
            pred=(prob>=threshold).astype(int); met=metrics(y[te],pred)
            results.append(dict(fold=fold,model=name,seed=seed,threshold=float(threshold),seconds=seconds,**met))
            for i,p,pb in zip(te,pred,prob): predictions.append(dict(fold=fold,model=name,seed=seed,**metadata[i],probability=float(pb),prediction=int(p)))
            for g in sorted(set(groups[te])):
                mask=groups[te]==g; per_subject.append(dict(fold=fold,model=name,seed=seed,subject=int(g),**metrics(y[te][mask],pred[mask])))
            print(name,seed,'test',met,flush=True)
        record('B',0,b.predict_proba(e[te])[:,1],bth,time.perf_counter()-b_start)
        majority=int(np.bincount(y[tr],minlength=2).argmax()); record('majority',0,np.full(len(te),majority),.5,0.)
        for seed in (CFG['training_seeds'][:1] if args.smoke else CFG['training_seeds']):
            for name in ['A','C']:
                alpha=CFG['distillation_weight'] if name=='C' else 0.
                target=y.astype('float32').copy(); target[tr]=(1-alpha)*y[tr]+alpha*oof[tr]
                model,saved,hist=train_camera(x,y,tr,va,target,seed)
                saved.update(dict(fold=fold,seed=seed,model=name,config=CFG,train_subjects=split['train_subjects']))
                torch.save(saved,dest/f'{name}_fold{fold}_seed{seed}.pt')
                save_json(dest/f'{name}_fold{fold}_seed{seed}_history.json',hist)
                record(name,seed,probabilities(model,x[te]),saved['threshold'],saved['seconds'])
        if args.smoke: break
    save_json(dest/'results.json',results); save_csv(dest/'results.csv',[{**r,'confusion_matrix':json.dumps(r['confusion_matrix'])} for r in results])
    save_csv(dest/'predictions.csv',predictions); save_json(dest/'per_subject.json',per_subject)
    save_csv(dest/'per_subject.csv',[{**r,'confusion_matrix':json.dumps(r['confusion_matrix'])} for r in per_subject])
    versions={name:importlib.metadata.version(name) for name in sorted({d.metadata['Name'] for d in importlib.metadata.distributions()})}
    save_json(dest/'environment.json',dict(python=platform.python_version(),platform=platform.platform(),processor=platform.processor(),packages=versions,
             elapsed_seconds=time.perf_counter()-start,torch_threads=torch.get_num_threads(),device='cpu',config=CFG,smoke=args.smoke))
    (ROOT/'requirements-lock.txt').write_text(subprocess.check_output([__import__('sys').executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    if not args.smoke: make_reports(results,per_subject)

def make_reports(results,per_subject):
    report('03_mo_hinh.md','''# Bước 3 — Ba mô hình\n\nĐầu vào: cache ảnh và EEG thực đã ghép ở bước 2. Tất cả mô hình sử dụng đúng cùng cửa sổ và cùng chia theo người.\n\nA: CNN nhỏ, 3 Conv2D + ReLU, GlobalAveragePool, Linear ra 2 logit. 5 ảnh là 5 kênh đầu vào nên có thứ tự thời gian thô; không phải video encoder 3D đầy đủ. Học nhãn KSS bằng cross-entropy. Ảnh /255 là phép đổi đơn vị cố định; mean/std học trên train và lưu trong mô hình.\n\nB: StandardScaler + LogisticRegression với 25 đặc trưng năng lượng EEG. C (độ điều chuẩn) và ngưỡng phân loại được chọn bằng validation. B cuối mỗi fold fit toàn bộ train. Để tạo xác suất mềm cho C, dùng dự đoán out-of-fold theo người trong train: một người train được B dự đoán sau khi B học những người train còn lại. Lưu danh sách người fit/heldout để kiểm tra. Đây là biện pháp tránh teacher chỉ lặp lại nhãn đã học trên chính cửa sổ đó.\n\nC: cùng CNN, khởi tạo, thứ tự batch, optimizer, số epoch và tiền xử lý như A. Target = 0,7 × nhãn KSS + 0,3 × xác suất EEG out-of-fold. Ví dụ KSS cao (1), B cho 0,6 thì target là 0,88. EEG chỉ cung cấp lời gợi ý mềm trong train; C khi đánh giá/xuất/triển khai chỉ nhận ảnh. C không nhận EEG validation/test. Cùng trọng số class tính từ train áp dụng cho A/C.\n\nĐơn giản hóa từ SACD: chỉ giữ nguyên lý truyền kiến thức EEG→IR qua xác suất; không tái hiện các loss/attention/biểu diễn và pipeline sleep staging của SACD, không dùng S³VE hoặc trọng số của họ. KSS hai nhóm khác nhãn giai đoạn giấc ngủ. InterpretableCNN là hướng mạng EEG tham khảo; bản này chưa chạy mạng đó vì baseline năng lượng + logistic đã phù hợp CPU và dễ giải thích. Không báo là tái lập hai bài báo.\n\nMỗi CNN chạy đủ ngân sách epoch cấu hình; chọn checkpoint/ngưỡng bằng Macro-F1 validation. Không chọn model theo điểm test. Kiến trúc chưa có cơ chế xác định chính xác nhắm mắt/chớp mắt, có thể học các khác biệt giữa điều kiện ghi hoặc người.\n''')
    lines=['# Bước 4 — Đánh giá đã chạy','', 'Đầu vào: checkpoint được chọn bằng validation; test gồm người chưa có trong train hoặc validation của lượt đó. Mỗi ô là số đo thật trên các cửa sổ test.', '', '|Lượt|Mô hình|Seed|Macro-F1|Balanced accuracy|Recall cao|Báo nhầm thấp→cao|TN,FP,FN,TP|','|---|---|---|---|---|---|---|---|']
    for r in results:
        cm=r['confusion_matrix']; vals=','.join(map(str,[cm[0][0],cm[0][1],cm[1][0],cm[1][1]]))
        lines.append(f"|{r['fold']}|{r['model']}|{r['seed']}|{r['macro_f1']:.4f}|{r['balanced_accuracy']:.4f}|{r['high_recall']:.4f}|{r['false_alarm_rate']:.4f}|{vals}|")
    lines+=['','Macro-F1: tính F1 cho thấp và cao rồi lấy trung bình; tránh lớp đông che lớp ít. Balanced accuracy: trung bình recall hai lớp. Recall cao = TP/(TP+FN), ví dụ 80/100 là nhận ra 80 trong 100 cửa sổ cao. Tỷ lệ báo nhầm = FP/(TN+FP), chỉ mẫu thấp; không phải 1−precision. Confusion matrix có hàng nhãn thật thấp/cao, cột dự đoán thấp/cao. Ngưỡng chọn bằng validation, không phải ngưỡng đã hiệu chuẩn cho ứng dụng thực.','','Chi tiết theo người: `outputs/training/per_subject.csv` và JSON. Nếu người test chỉ có một lớp thì recall/FAR của lớp không tồn tại là null, balanced accuracy chỉ tính lớp hiện diện nên cần đọc cùng confusion matrix. `predictions.csv` lưu từng cửa sổ với subject/session/KSS/timestamp/xác suất.','','Mean/std dưới đây là trung bình và độ lệch chuẩn mô tả giữa các lần chạy; không phải khoảng tin cậy. Các cửa sổ cùng phiên có tương quan; 3 folds và 2 seeds không phải 6 dataset độc lập. Nhãn phiên, mẫu nhỏ, điều kiện PVT/ánh sáng khác nhau nên kết quả không đại diện lái xe thực tế. Không dùng test để sửa tham số sau báo cáo này.','']
    summary={}
    for name in ['majority','A','B','C']:
        selected=[r for r in results if r['model']==name]; summary[name]={}
        for field in ['macro_f1','balanced_accuracy','high_recall','false_alarm_rate']:
            vals=[r[field] for r in selected]; summary[name][field]=dict(mean=float(np.mean(vals)),std=float(np.std(vals)),n=len(vals))
        lines.append(f"- {name}: Macro-F1 {summary[name]['macro_f1']['mean']:.4f} ± {summary[name]['macro_f1']['std']:.4f}; balanced accuracy {summary[name]['balanced_accuracy']['mean']:.4f}.")
    paired=[]
    for r in results:
        if r['model']=='A':
            c=next(z for z in results if z['model']=='C' and z['fold']==r['fold'] and z['seed']==r['seed'])
            paired.append(dict(fold=r['fold'],seed=r['seed'],delta_macro_f1=c['macro_f1']-r['macro_f1'],delta_balanced_accuracy=c['balanced_accuracy']-r['balanced_accuracy']))
    save_json(OUT/'training'/'summary.json',dict(models=summary,paired_C_minus_A=paired))
    lines+=['',f"C−A theo cặp: {json.dumps(paired,ensure_ascii=False)}.",'','Baseline đoán lớp đông nhất chỉ đếm nhãn train. So sánh A với baseline là dấu hiệu ban đầu, không chứng minh mô hình nhìn thấy cơ chế sinh lý buồn ngủ.']
    report('04_danh_gia.md','\n'.join(lines)+'\n')

if __name__=='__main__': main()
