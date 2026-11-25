import argparse, hashlib
import cv2, pyedflib
from scipy.signal import welch
from common import *

def crop_face(frame, landmarks=None, detector=None):
    """Replace detector(frame)->(x0,y0,x1,y1) with a real P4 face detector.
    Current default uses supplied offline landmarks; never claim on-device detection.
    """
    h,w=frame.shape[:2]
    if detector is not None: box=detector(frame)
    elif CFG['crop_mode']=='dataset_landmarks':
        pts=np.asarray(landmarks).reshape(-1,2)
        if not np.isfinite(pts).all(): raise ValueError('Invalid landmarks')
        mn=pts.min(0); mx=pts.max(0); centre=(mn+mx)/2; side=max(mx-mn)*1.25
        box=[centre[0]-side/2,centre[1]-side/2,centre[0]+side/2,centre[1]+side/2]
    elif CFG['crop_mode']=='fixed_center': box=[w*.25,h*.15,w*.75,h*.75]
    else: raise ValueError('Unknown crop mode')
    x0,y0,x1,y1=map(int,box); x0=max(0,x0); y0=max(0,y0); x1=min(w,x1); y1=min(h,y1)
    if x1-x0<8 or y1-y0<8: raise ValueError('Empty face ROI')
    gray=cv2.cvtColor(frame[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray,(CFG['image_size'],CFG['image_size']),interpolation=cv2.INTER_AREA)

def eeg_features(signal,fs):
    # Welch spectrum averages short Fourier transforms. Fixed physical bands,
    # no fitted filtering/statistics across subjects. Relative power + log total.
    freq,power=welch(signal,fs=fs,nperseg=min(int(fs*2),signal.shape[-1]),axis=-1,detrend='constant')
    total=np.trapezoid(power[:,(freq>=.5)&(freq<30)],freq[(freq>=.5)&(freq<30)],axis=-1)
    bands=[]
    for lo,hi in CFG['bands_hz']:
        mask=(freq>=lo)&(freq<hi)
        bp=np.trapezoid(power[:,mask],freq[mask],axis=-1)
        bands.append(np.log(np.maximum(bp,1e-12)/np.maximum(total,1e-12)))
    return np.stack(bands+[np.log(np.maximum(total,1e-12))],axis=-1).reshape(-1).astype('float32')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true'); args=ap.parse_args()
    start=time.perf_counter(); rows=json.loads((OUT/'sessions.json').read_text()); rows=[r for r in rows if r['usable']]
    images=[]; feats=[]; meta=[]; rejected=[]
    for r in rows:
        key=r['key']; ts=np.loadtxt(ROOT/r['timestamp'])[:,-1]/1000
        landmarks=np.loadtxt(ROOT/r['landmarks']); off=r['sync_offset_ms']/1000
        f=pyedflib.EdfReader(str(ROOT/r['eeg'])); labels=f.getSignalLabels(); fs=f.getSampleFrequency(labels.index('Fz'))
        eeg=np.stack([f.readSignal(labels.index(ch)) for ch in CFG['eeg_channels']]); f.close()
        wsec=CFG['window_seconds']; nframes=CFG['frames_per_window']; candidates=[]
        for a in np.arange(0,min(ts[-1],eeg.shape[-1]/fs-off)-wsec+1e-9,CFG['stride_seconds']):
            if args.smoke and len(candidates)>=2: break
            targets=a+(np.arange(nframes)+.5)*wsec/nframes
            ix=nearest_indices(ts,targets); lo=int(round((a+off)*fs)); hi=lo+int(round(wsec*fs))
            if lo<0 or hi>eeg.shape[-1] or np.max(abs(ts[ix]-targets))>CFG['max_frame_distance_seconds'] or len(np.unique(ix))!=nframes:
                rejected.append(dict(key=key,start_s=float(a),reason='timestamp_gap_or_eeg_boundary')); continue
            segment=eeg[:,lo:hi]
            if not np.isfinite(segment).all() or np.any(np.std(segment,axis=1)<1e-9):
                rejected.append(dict(key=key,start_s=float(a),reason='nonfinite_or_flat_eeg')); continue
            candidates.append((float(a),ix,eeg_features(segment,fs)))
        needed=sorted({int(i) for _,ix,_ in candidates for i in ix}); selected={}
        cap=cv2.VideoCapture(str(ROOT/r['video'])); current=-1
        for i in needed:
            while current<i:
                if not cap.grab(): raise RuntimeError(f'{key}: failed frame {current+1}')
                current+=1
            ok,img=cap.retrieve()
            if not ok: raise RuntimeError(f'{key}: failed retrieve {i}')
            try: selected[i]=crop_face(img,landmarks[i])
            except ValueError: selected[i]=None
        cap.release()
        for a,ix,ef in candidates:
            if any(selected[int(i)] is None for i in ix):
                rejected.append(dict(key=key,start_s=a,reason='invalid_roi')); continue
            images.append(np.stack([selected[int(i)] for i in ix])); feats.append(ef)
            meta.append(dict(index=len(meta),subject=r['subject'],session=r['session'],key=key,kss=r['kss'],label=r['label'],
                             start_s=a,end_s=a+wsec,eeg_start_s=a+off,frame_indices=';'.join(map(str,ix)),
                             max_frame_distance_ms=float(np.max(abs(ts[ix]-(a+(np.arange(nframes)+.5)*wsec/nframes)))*1000)))
        print(key,'windows',len(candidates),'total',len(meta),flush=True)
    suffix='_smoke' if args.smoke else ''
    x=np.stack(images); e=np.stack(feats); y=np.array([m['label'] for m in meta]); g=np.array([m['subject'] for m in meta])
    cfg_hash=hashlib.sha256((ROOT/'config.json').read_bytes()).hexdigest()
    np.savez_compressed(OUT/f'windows{suffix}.npz',images=x,eeg=e,labels=y,subjects=g,config_sha256=cfg_hash)
    save_csv(OUT/f'windows{suffix}.csv',meta); save_json(OUT/f'windows{suffix}.json',meta)
    save_csv(OUT/f'rejected_windows{suffix}.csv',rejected)
    summary=dict(windows=len(meta),subjects=len(np.unique(g)),low_windows=int(sum(y==0)),high_windows=int(sum(y==1)),
                 rejected=len(rejected),seconds=time.perf_counter()-start,images_shape=list(x.shape),eeg_shape=list(e.shape),smoke=args.smoke)
    save_json(OUT/f'prepare{suffix}.json',summary)
    if not args.smoke:
        report('02_thi_nghiem.md',f'''# Bước 2 — Chuẩn bị thí nghiệm\n\nĐầu vào: các phiên có video/EEG/timestamp/landmarks nhất quán và Cam-Sync đạt ngưỡng bước 1.\n\nNhãn cố định: KSS 1–5 → 0 (thấp), 7–9 → 1 (cao); KSS 6 hoặc ngoài 1–9 bị loại. Đây là nhãn cho cả phiên: ví dụ người 1 phiên 3 có KSS 7 thì mọi cửa sổ hợp lệ đều mang nhãn cao, dù một số giây người đó vẫn mở mắt. Không phải nhãn ngủ vi thể.\n\nMỗi cửa sổ dài {wsec} giây, bước trượt {CFG['stride_seconds']} giây, lấy {nframes} ảnh ở giữa các khoảng đều nhau, mỗi ảnh {CFG['image_size']}×{CFG['image_size']} mức xám. Không dùng thời gian phát MP4 để ghép EEG. Không nội suy ảnh thiếu; loại cửa sổ có ảnh gần nhất lệch >{CFG['max_frame_distance_seconds']} giây.\n\nCắt mặt từ landmarks có sẵn, hộp vuông nới 25%. Đây là thông tin ngoại tuyến thuận lợi: tác giả đã khớp mặt trên dataset. `crop_face` có giao diện detector thay thế, nhưng chưa chứng minh chất lượng tìm mặt IR trên P4. Crop fixed_center có thể chạy mà không cần annotations nhưng không bảo đảm chứa mặt và cần huấn luyện lại.\n\nEEG dùng 5 kênh, phổ Welch theo cửa sổ; log năng lượng tương đối delta/theta/alpha/beta và log tổng năng lượng 0,5–30 Hz, tổng 25 số/cửa sổ. Ví dụ năng lượng theta lớn nghĩa là nhiều dao động 4–8 lần/giây; chưa tự động có nghĩa đang ngủ. Chưa lọc nhiễu sinh lý/chớp mắt chuyên sâu.\n\nKết quả thật: {json.dumps(summary,ensure_ascii=False)}. Đã chạy smoke trên tối đa 2 cửa sổ/phiên trước bộ đầy đủ; smoke chỉ kiểm tra luồng, không đưa vào báo cáo hiệu năng.\n\nBước huấn luyện tạo 3 lượt chia theo người. Toàn bộ phiên/cửa sổ của một người chỉ ở một nhóm train/validation/test trong mỗi lượt. Validation chọn C cho hồi quy logistic, ngưỡng phân loại và checkpoint CNN; test chỉ dùng đánh giá cuối. Mean/std ảnh và StandardScaler EEG chỉ fit train, lưu cùng checkpoint. Đổi cấu hình cửa sổ/crop cần chạy lại chuẩn bị và huấn luyện, không trộn cache.\n''')
    print(summary,flush=True)

if __name__=='__main__': main()
