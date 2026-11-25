"""Read actual DROZY; no synthetic fallback. Video frame indices are zero based."""
import argparse, datetime, hashlib, zipfile
import cv2, pyedflib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *

def session_data(key):
    ts=np.loadtxt(DATA/'timestamps'/f'{key}.txt')
    f=pyedflib.EdfReader(str(DATA/'psg'/f'{key}.edf'))
    labels=f.getSignalLabels(); sync=f.readSignal(labels.index('Cam-Sync'))
    fs=f.getSampleFrequency(labels.index('Cam-Sync'))
    # Zero crossings of the bipolar camera square wave; count both transitions.
    edges=(np.flatnonzero(np.diff(sync>0)!=0)+1)/fs
    rel=ts[:,-1]/1000
    ix=nearest_indices(edges,rel); delta=edges[ix]-rel
    offset=float(np.median(delta))
    return f,ts,edges,delta,offset

def extract_archive():
    start=time.perf_counter(); dest=ROOT/'data'; dest.mkdir(exist_ok=True)
    with zipfile.ZipFile(CFG['zip_path']) as z:
        if not all((dest/i.filename).resolve().is_relative_to(dest.resolve()) for i in z.infolist()):
            raise ValueError('Unsafe archive path')
        z.extractall(dest) # ZipFile checks each member CRC while reading.
        d=dict(zip_bytes=Path(CFG['zip_path']).stat().st_size,members=len(z.infolist()),
               uncompressed_bytes=sum(i.file_size for i in z.infolist()),all_members_extracted_crc_checked=True)
    with open(CFG['zip_path'],'rb') as f: d['sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    d['seconds']=time.perf_counter()-start; save_json(ROOT/'archive_check.json',d)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--extract',action='store_true'); args=ap.parse_args()
    if args.extract: extract_archive()
    start=time.perf_counter(); kss=np.loadtxt(DATA/'KSS.txt',dtype=int); rows=[]
    for s in range(1,15):
        for sess in range(1,4):
            key=f'{s}-{sess}'; val=int(kss[s-1,sess-1]); r=dict(subject=s,session=sess,key=key,kss=val,
                label=0 if 1<=val<=5 else 1 if 7<=val<=9 else -1)
            paths={'video':DATA/'videos_i8'/f'{key}.mp4','eeg':DATA/'psg'/f'{key}.edf',
                   'timestamp':DATA/'timestamps'/f'{key}.txt','landmarks':DATA/'annotations-auto'/f'{key}-s2.txt',
                   'interpolation':DATA/'interpIndices'/f'{key}.txt'}
            r.update({k:str(p.relative_to(ROOT)) if p.exists() else '' for k,p in paths.items()})
            r.update(dict(timestamp_rows=0,decoded_frames=0,container_frames=0,video_fps=0,
                          timestamp_gap_count=0,max_gap_ms=0,interpolated_30hz_slots=0,
                          eeg_duration_s=0,eeg_fs=0,eeg_channels='',edf_start='',pvt_start='',
                          wall_start_difference_s=0,sync_edges=0,sync_offset_ms=0,sync_p95_abs_ms=0,
                          sync_unique_fraction=0,landmark_rows=0,status='missing_files',usable=False))
            if all(p.exists() for p in paths.values()):
                f,ts,edges,delta,off=session_data(key)
                cap=cv2.VideoCapture(str(paths['video'])); r['video_fps']=cap.get(cv2.CAP_PROP_FPS)
                r['container_frames']=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); n=0
                while cap.grab(): n+=1
                cap.release(); r['decoded_frames']=n; r['timestamp_rows']=len(ts)
                gaps=np.diff(ts[:,-1]); nominal=float(np.median(gaps))
                r['timestamp_gap_count']=int(np.sum(gaps>1.5*nominal)); r['max_gap_ms']=float(gaps.max())
                interp=np.loadtxt(paths['interpolation']); r['interpolated_30hz_slots']=int(np.sum(interp[:,1]!=0))
                r['landmark_rows']=sum(1 for _ in open(paths['landmarks']))
                r['eeg_duration_s']=f.getFileDuration(); r['eeg_fs']=f.getSampleFrequency(f.getSignalLabels().index('Fz'))
                r['eeg_channels']=';'.join(f.getSignalLabels()); r['edf_start']=f.getStartdatetime().isoformat()
                pvt=(DATA/'pvt-rt'/f'{key}.csv').read_text().splitlines()[0]; r['pvt_start']=pvt
                pvt_dt=datetime.datetime.strptime(pvt,'%Y-%m-%d_%H.%M.%S.%f')
                r['wall_start_difference_s']=(pvt_dt-f.getStartdatetime()).total_seconds()
                r['sync_edges']=len(edges); r['sync_offset_ms']=off*1000
                r['sync_p95_abs_ms']=float(np.quantile(abs(delta),.95)*1000)
                r['sync_unique_fraction']=len(np.unique(nearest_indices(edges,ts[:,-1]/1000)))/len(ts)
                valid=n==len(ts)==r['landmark_rows'] and np.all(gaps>0)
                aligned=abs(off)<=CFG['max_sync_median_seconds'] and r['sync_p95_abs_ms']<=1000*CFG['max_sync_p95_seconds'] and r['sync_unique_fraction']>=CFG['min_sync_unique_fraction']
                r['status']='ok' if valid and aligned else 'sync_uncertain' if valid else 'frame_mapping_error'
                r['usable']=bool(valid and aligned and r['label']>=0)
                f.close()
                np.savez_compressed(OUT/f'sync_{key}.npz',video_seconds=ts[:,-1]/1000,eeg_edges=edges,
                                    nearest_residual_seconds=delta,offset_seconds=off)
                print(key,r['status'],'KSS',val,'frames',n,'sync_p95_ms',round(r['sync_p95_abs_ms'],2),flush=True)
            rows.append(r)
    save_csv(OUT/'sessions.csv',rows); save_json(OUT/'sessions.json',rows)
    summary=dict(sessions_present=sum(bool(r['video']) for r in rows),usable_sessions=sum(r['usable'] for r in rows),
                 missing=[r['key'] for r in rows if r['status']=='missing_files'],
                 uncertain_sync=[r['key'] for r in rows if r['status']=='sync_uncertain'],
                 excluded_kss=[r['key'] for r in rows if r['video'] and r['label']<0],seconds=time.perf_counter()-start)
    save_json(OUT/'audit_summary.json',summary)
    preview('1-1')
    report('01_du_lieu.md',f'''# Bước 1 — Kiểm chứng dữ liệu thực\n\nĐầu vào: ZIP DROZY người dùng cung cấp. Giải nén có kiểm tra CRC từng tệp; SHA-256 trong `archive_check.json` dùng nhận diện bản dữ liệu, không phải checksum do tác giả công bố. Chưa có checksum nguồn để khẳng định giống từng byte bản trên máy chủ.\n\nĐầu ra: `outputs/sessions.csv` có đủ 42 ô người × phiên; video, EEG, timestamp, KSS, số hình giải mã và trạng thái.\n\nKết quả chạy: {json.dumps(summary,ensure_ascii=False)}. Đọc/giải mã toàn bộ video bằng OpenCV grab, đối chiếu số hình với timestamp và landmarks. Khoảng trống timestamp >1,5 lần chu kỳ trung vị được ghi; `interpIndices` đo số vị trí phải nội suy trên lưới 30 Hz, bao gồm cả phiên vốn 15 Hz nên không gọi tất cả là hình bị mất do lỗi.\n\nGhép thời gian: dùng cột elapsedtime (mili giây kể từ đầu PVT), so với cạnh đổi dấu Cam-Sync trong EDF, ghép cạnh gần nhất. Offset = trung vị(cạnh EEG − timestamp video). Cửa sổ EEG được dịch theo offset này. Ngưỡng chấp nhận trong config; đây là kiểm tra định lượng sự nhất quán, chưa chứng minh đồng bộ tuyệt đối hoặc độ trôi nhỏ ở mọi thời điểm. EDF chỉ có giờ bắt đầu độ phân giải giây; không tự cộng phần mili giây PVT vào tín hiệu khi Cam-Sync đã xác nhận trục tương đối.\n\nVí dụ: cửa sổ video [10,15) giây ghép EEG [10+offset,15+offset). Khi offset âm, EEG được lấy sớm hơn một chút. `sync_*.npz` lưu sai lệch từng hình để kiểm tra lại. Phiên đồng bộ không chắc chắn được loại khỏi A/B/C cùng nhau, tránh so sánh trên các tập khác nhau.\n\nXem `outputs/preview.html`: video nguyên bản phiên 1-1, clip 5 giây và biểu đồ 5 kênh EEG cùng khoảng thời gian. Đường EEG lên xuống là điện thế đo ở da đầu, không phải xác suất buồn ngủ.\n\nREADME gốc ghi 5 phiên mất do sự cố sao lưu, 7-1 không được thực hiện; bản 2018 bỏ ảnh IR/depth thô nhưng giữ video IR 8-bit. Đây là giới hạn của bản phát hành, không phải code tải thiếu. Nhãn KSS chỉ theo phiên.\n''')
    print(summary,flush=True)

def preview(key):
    f,ts,edges,delta,off=session_data(key); fs=f.getSampleFrequency(f.getSignalLabels().index('Fz'))
    a=10; b=15; lo=max(0,int(round((a+off)*fs))); hi=int(round((b+off)*fs))
    fig,axs=plt.subplots(5,1,figsize=(10,7),sharex=True)
    for ax,ch in zip(axs,CFG['eeg_channels']):
        idx=f.getSignalLabels().index(ch); sig=f.readSignal(idx,lo,hi-lo)
        ax.plot(np.arange(len(sig))/fs+a,sig,lw=.65); ax.set_ylabel(ch+' ('+f.getPhysicalDimension(idx)+')')
    axs[-1].set_xlabel('Giây từ đầu PVT (trục video)'); fig.suptitle(f'DROZY {key}: EEG ghép Cam-Sync, offset {off*1000:.2f} ms')
    fig.tight_layout(); fig.savefig(OUT/'preview_eeg.png',dpi=130); plt.close(fig); f.close()
    cap=cv2.VideoCapture(str(DATA/'videos_i8'/f'{key}.mp4'))
    indices=nearest_indices(ts[:,-1]/1000,np.arange(a,b,1/10))
    writer=cv2.VideoWriter(str(OUT/'preview_10_15s.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(512,424))
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(i)); ok,img=cap.read()
        if not ok: raise RuntimeError('Preview decode failed')
        writer.write(img)
    cap.release(); writer.release()
    (OUT/'preview.html').write_text(f'''<!doctype html><meta charset="utf-8"><title>DROZY: video và EEG</title><style>body{{font:18px sans-serif;max-width:1050px;margin:30px auto;background:#f5f5f5}}video{{max-width:100%}}img{{width:100%}}</style><h1>Phiên {key} — KSS 3, nhóm thấp</h1><p>Dữ liệu thật. Clip tương ứng giây 10–15; offset EEG {off*1000:.2f} ms theo Cam-Sync.</p><video controls src="preview_10_15s.mp4"></video><img src="preview_eeg.png" alt="Năm kênh EEG"><h2>Video toàn phiên</h2><video controls src="../data/DROZY/videos_i8/{key}.mp4"></video><p>Video toàn phiên dùng nhịp phát của MP4; khi có khung hình bị thiếu, thời gian phát có thể khác timestamp thật. Code huấn luyện ghép theo timestamp thật.</p>''',encoding='utf-8')

if __name__=='__main__': main()
