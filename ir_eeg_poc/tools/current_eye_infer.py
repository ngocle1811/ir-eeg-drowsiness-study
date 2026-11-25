"""Replay the raw16 alarm pipeline from DROZY coordinates, not a live detector.

Example: python -m tools.current_eye_infer --key 6-1 --end 145 --heldout 6
"""
import argparse,hashlib,json,re
from pathlib import Path
import numpy as np,joblib
from .prepare_eye_learning_20261116 import bounds,measure,acceptable
from .eye_current_O_train_20261116 import statistics

ROOT=Path(__file__).resolve().parents[1]
MODELS=ROOT/'outputs/eye_alarm_20261117_run01/decision'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def predict(key,end,model=None,heldout=None):
    if not re.fullmatch(r'(?:[1-9]|1[0-4])-[1-3]',key):raise ValueError('Mã phiên cần có dạng 6-1')
    person=int(key.split('-')[0])
    if person==1:raise ValueError('Người 1 đang được giữ riêng; không mở dữ liệu')
    if end<30 or not np.isclose(end/5,round(end/5),rtol=0,atol=1e-10):raise ValueError('Mốc kết thúc cần >=30 và là bội số5giây')
    if heldout is not None and heldout!=person:raise ValueError('--heldout cần trùng người trong --key')
    if model is None:
        heldout=person if heldout is None else heldout
        model=MODELS/'models'/f'binary_logistic_hold{heldout}.joblib'
    model=Path(model);model=model if model.is_absolute() else ROOT/model
    if not model.is_file():raise ValueError('Không tìm được mô hình; dùng --model chỉ tới mô hình raw16 đã lưu')
    tp=ROOT/'data/DROZY/timestamps'/f'{key}.txt';cp=ROOT/'data/DROZY/annotations-auto'/f'{key}-s2.txt'
    ts=np.loadtxt(tp)[:,-1]/1000;pts=np.loadtxt(cp).reshape(-1,68,2)
    if len(ts)!=len(pts):raise ValueError('Số mốc thời gian và tọa độ không khớp')
    begin=end-30;first=int(round(begin*5));targets=.1+np.arange(first,first+150)/5
    idx=np.searchsorted(ts,targets,side='right')-1;actual=ts[np.maximum(idx,0)]
    valid=(idx>=0)&(targets-actual<=.1+1e-9)&(actual<=targets)&(actual>=begin)&(actual<end)
    raw=np.full((150,2),np.nan,np.float32)
    for j in np.flatnonzero(valid):
        if bounds(pts[idx[j]]):raw[j]=measure(pts[idx[j]])
    if not acceptable(np.isfinite(raw)):return dict(status='insufficient_eye_data',alarm=None,p_alert=None,history=[begin,end],target=[end-5,end],missing_fraction=(~np.isfinite(raw)).mean(0).tolist())
    x,names=statistics(raw[None],~np.isfinite(raw[None]));im,sc,mo=joblib.load(model)
    if x.shape!=(1,16) or mo.n_features_in_!=16 or mo.classes_.tolist()!=[0,1]:raise ValueError('Mô hình không đúng hợp đồng raw16 nhị phân')
    p=float(mo.predict_proba(sc.transform(im.transform(x)))[0,1]);digest=sha(model)
    oldmanifest=json.loads((MODELS/'model_manifest.json').read_text(encoding='utf-8'))
    match=next((e for e in oldmanifest if e['kind']=='binary_logistic' and e['sha256']==digest),None)
    model_heldout=match['heldout'] if match else None
    split_file=model.with_suffix('.split.json')
    if model_heldout is None and split_file.is_file():model_heldout=json.loads(split_file.read_text(encoding='utf-8'))['heldout']
    if heldout is not None and model_heldout is not None and model_heldout!=heldout:raise ValueError('Mô hình đã lưu không đúng người được yêu cầu giữ riêng')
    return dict(status='ok',key=key,history=[begin,end],target=[end-5,end],p_alert=p,threshold=.5,alarm=bool(p>=.5),
        decision='canh_bao' if p>=.5 else 'chua_canh_bao',feature_names=names,raw16=x[0].tolist(),
        missing_fraction=(~np.isfinite(raw)).mean(0).tolist(),model_path=str(model),model_sha256=digest,
        model_heldout_person=model_heldout,
        source_person_excluded_from_model_training=(model_heldout==person) if model_heldout is not None else None,
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in (tp,cp)},
        scope='Offline supplied DROZY landmarks; not live camera or calibrated real-world sleepiness probability')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--key',required=True);ap.add_argument('--end',type=float,required=True);ap.add_argument('--heldout',type=int);ap.add_argument('--model',type=Path);ap.add_argument('--out',type=Path);args=ap.parse_args()
    try:result=predict(args.key,args.end,args.model,args.heldout)
    except (ValueError,OSError) as e:ap.exit(2,str(e)+'\n')
    text=json.dumps(result,ensure_ascii=False,indent=2)
    if args.out:args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(text,encoding='utf-8')
    print(text)
if __name__=='__main__':main()
