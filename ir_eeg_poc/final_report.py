import hashlib, importlib, importlib.metadata, platform, os
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *
from prepare import crop_face

def main():
    audit=json.loads((OUT/'audit_summary.json').read_text()); prep=json.loads((OUT/'prepare.json').read_text())
    summary=json.loads((OUT/'training'/'summary.json').read_text()); results=json.loads((OUT/'training'/'results.json').read_text())
    deploy=json.loads((OUT/'deployment'/'results.json').read_text()); env=json.loads((OUT/'training'/'environment.json').read_text())
    m=summary['models']; pairs=summary['paired_C_minus_A']; wins=sum(r['delta_macro_f1']>0 for r in pairs)
    # Standalone measured figures, no synthetic points or inferred uncertainty.
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    colors={'majority':'#778899','A':'#2878b5','B':'#529447','C':'#d67a26'}
    for ax,field,title in zip(axes,['macro_f1','balanced_accuracy'],['Macro-F1 trên người test','Balanced accuracy trên người test']):
        for j,name in enumerate(['majority','A','B','C']):
            vals=np.array([r[field] for r in results if r['model']==name])
            ax.scatter(j+np.linspace(-.10,.10,len(vals)),vals,color=colors[name],alpha=.8,zorder=3)
            ax.hlines(vals.mean(),j-.22,j+.22,color=colors[name],lw=3)
        ax.set_xticks(range(4),['Đoán phổ biến','A: camera','B: EEG','C: camera+KD']); ax.set_ylim(0,1); ax.grid(axis='y',alpha=.2); ax.set_title(title)
    fig.suptitle('DROZY thật — 3 lượt chia theo người, A/C có 2 seed; gạch ngang = trung bình')
    fig.tight_layout(); fig.savefig(OUT/'evaluation.png',dpi=150); fig.savefig(OUT/'evaluation.svg'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); delta=[r['delta_macro_f1'] for r in pairs]
    ax.bar(range(len(delta)),delta,color=['#529447' if d>0 else '#bd4f4f' for d in delta]); ax.axhline(0,color='#555',lw=1)
    ax.set_xticks(range(len(delta)),[f"Fold {r['fold']}\nseed {r['seed']}" for r in pairs]); ax.set_ylabel('Macro-F1(C) − Macro-F1(A)'); ax.set_title(f'EEG giúp camera: {wins}/{len(pairs)} cặp tốt hơn A')
    fig.tight_layout(); fig.savefig(OUT/'distillation_delta.png',dpi=140); plt.close(fig)
    sync_rows=[]; fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True)
    sessions=json.loads((OUT/'sessions.json').read_text())
    for r in sessions:
        if not r['video']: continue
        s=np.load(OUT/f"sync_{r['key']}.npz"); times=s['video_seconds']; err=s['nearest_residual_seconds']
        med=[]; mid=[]
        for a in range(0,600,30):
            seg=err[(times>=a)&(times<a+30)]
            if not len(seg): continue
            q=np.quantile(seg,[.05,.5,.95])*1000; med.append(q[1]); mid.append(a+15)
            sync_rows.append(dict(key=r['key'],start_s=a,median_ms=float(q[1]),p05_ms=float(q[0]),p95_ms=float(q[2]),matched_frames=len(seg),status=r['status']))
        ax=axes[int(r['status']!='ok')]; ax.plot(mid,med,lw=1,alpha=.7,label=r['key'])
    axes[0].set_title('Phiên đạt kiểm tra: trung vị sai lệch trong từng 30 giây'); axes[1].set_title('Phiên Cam-Sync không chắc chắn (đã loại)')
    for ax in axes: ax.set_ylabel('EEG edge − video (ms)'); ax.grid(alpha=.2)
    axes[1].legend(); axes[1].set_xlabel('Giây từ đầu PVT'); fig.tight_layout(); fig.savefig(OUT/'sync_diagnostics.png',dpi=130); plt.close(fig)
    save_csv(OUT/'sync_30s_bins.csv',sync_rows)
    # Visual crop QA: actual corresponding frames at model sampling positions.
    ts=np.loadtxt(DATA/'timestamps/1-1.txt')[:,-1]/1000; landmarks=np.loadtxt(DATA/'annotations-auto/1-1-s2.txt')
    cap=cv2.VideoCapture(str(DATA/'videos_i8/1-1.mp4')); fig,axs=plt.subplots(2,5,figsize=(12,5))
    for j,i in enumerate(nearest_indices(ts,np.arange(10.5,15,1))):
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(i)); ok,img=cap.read()
        if not ok: raise RuntimeError('Crop preview failed')
        axs[0,j].imshow(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),cmap='gray',vmin=0,vmax=255)
        axs[1,j].imshow(crop_face(img,landmarks[i]),cmap='gray',vmin=0,vmax=255,interpolation='nearest')
        axs[0,j].set_title(f'{ts[i]:.3f} giây')
        for ax in axs[:,j]: ax.axis('off')
    cap.release(); fig.suptitle('Ảnh IR thật và crop mặt 32×32 dùng landmarks (phiên 1-1, KSS 3)'); fig.tight_layout(); fig.savefig(OUT/'face_crops.png',dpi=140); plt.close(fig)
    versions={}; pkgs=['numpy','scipy','opencv-python-headless','torch','scikit-learn','matplotlib','pyedflib','onnx','onnxruntime','esp-ppq','joblib']
    modules=['numpy','scipy','cv2','torch','sklearn','matplotlib','pyedflib','onnx','onnxruntime','esp_ppq','joblib']
    for pkg,mod in zip(pkgs,modules):
        module=importlib.import_module(mod); versions[pkg]=dict(version=importlib.metadata.version(pkg),import_path=module.__file__)
    save_json(OUT/'environment_actual.json',dict(python=platform.python_version(),platform=platform.platform(),logical_cpu_count=os.cpu_count(),
                                               torch_cpu_threads=CFG['cpu_threads'],packages=versions))
    (ROOT/'requirements.txt').write_text('\n'.join(f'{pkg}=={versions[pkg]["version"]}' for pkg in pkgs if pkg!='torch')+'\n',encoding='utf-8')
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob('*.py'))}
    hashes['config.json']=hashlib.sha256((ROOT/'config.json').read_bytes()).hexdigest(); save_json(OUT/'source_hashes.json',hashes)
    report_lines=['# Báo cáo cuối — kiểm chứng nhỏ IR/EEG, mục tiêu ESP32-P4','',
        'Ngày báo cáo: 12/10/2026 (Asia/Bangkok). Chạy thực trên laptop CPU; không có GPU, không có đánh giá bằng dữ liệu giả.','',
        f"Dữ liệu: ZIP giải nén/CRC thành công; {audit['sessions_present']} phiên hiện diện, {audit['usable_sessions']} phiên sau quy tắc nhãn/đồng bộ; {prep['windows']} cửa sổ hợp lệ, {prep['subjects']} người. 6 ô người/phiên không có dữ liệu, 4 phiên Cam-Sync không chắc chắn; các lý do có thể chồng nhau. {prep['rejected']} cửa sổ bị loại do biên EEG/khoảng trống thời gian. Xem [bước 1](01_du_lieu.md) và [bảng phiên](../outputs/sessions.csv).",'',
        '|Mô hình|Macro-F1 trung bình ± SD|Balanced accuracy|Recall cao|Tỷ lệ báo nhầm|Số lượt|',
        '|---|---:|---:|---:|---:|---:|']
    for name in ['majority','A','B','C']:
        s=m[name]; report_lines.append(f"|{name}|{s['macro_f1']['mean']:.3f} ± {s['macro_f1']['std']:.3f}|{s['balanced_accuracy']['mean']:.3f}|{s['high_recall']['mean']:.3f}|{s['false_alarm_rate']['mean']:.3f}|{s['macro_f1']['n']}|")
    report_lines+=['','A = camera KSS; B = EEG năng lượng + logistic; C = cùng camera A nhưng thêm target mềm EEG trong train. SD là độ phân tán giữa lượt chạy, không phải khoảng tin cậy. 3 folds: mỗi người làm test ở một lượt; A/C lặp seed 11 và 29. Người test chưa nằm trong train/validation của lượt đó. Test được dùng để báo kết quả, không chọn checkpoint/ngưỡng.','',
        '![Các điểm đánh giá thật](../outputs/evaluation.png)','',
        '**Dữ liệu và camera có tín hiệu học được trên người mới không?** Có dấu hiệu ban đầu: A hơn đối chứng đoán nhãn phổ biến về Macro-F1 và balanced accuracy trung bình. Tuy nhiên balanced accuracy chỉ khoảng 0,56, kết quả lệch nhiều giữa folds/seeds và recall cao thấp. Chưa đủ kết luận tổng quát hóa đáng tin cậy. Nhãn tự đánh giá theo phiên và điều kiện ghi khác nhau có thể tạo đường tắt (độ sáng IR, chuyển động đầu, nhịp ghi 15/30 Hz), nên chưa chứng minh mạng học đúng cơ chế buồn ngủ. 14 người không thể thay thế thử nghiệm trên camera/đường thực.','',
        f"**EEG hỗ trợ camera cải thiện ổn định, chưa rõ hay kém đi?** Không cải thiện ổn định trong thiết lập này: C tốt hơn A ở {wins}/{len(pairs)} cặp Macro-F1; chênh lệch trung bình {np.mean(delta):+.3f}. Trung bình C hơi kém A, recall cao cũng giảm, trong khi báo nhầm giảm. B chỉ đạt chất lượng vừa phải, nhãn KSS thô; teacher không chắc chắn có thể truyền tín hiệu yếu. Chưa có bằng chứng thống kê để kết luận EEG luôn có hại hoặc hữu ích ở kiến trúc/dataset khác.",'',
        '![Chênh lệch C và A](../outputs/distillation_delta.png)','',
        '**Khả năng triển khai P4 đã kiểm chứng tới đâu?** Đã kiểm tra ONNX thực và chạy ESP-PPQ target esp32p4 w8a8 trên CPU; xuất file .espdl và test vectors từ ảnh thật. Hai cách đặt phép chuẩn hóa (trong/ngoài graph) được so bằng sai lệch xác suất validation; không đổi trọng số hoặc chuẩn hóa theo test. Chỉ chuyển đổi A/C fold 0 seed 11, không phải tất cả checkpoint. Kết quả 8-bit dưới đây là mô phỏng ESP-PPQ trên test fold 0, chưa là đo P4.','',
        '|Camera|Profile chọn bằng validation|ONNX đầy đủ (byte)|ESP-DL (byte)|F1 float → 8-bit|BA float → 8-bit|Dự đoán đổi|',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in deploy:
        if r['espdl_status']=='exported_and_cpu_simulated':
            report_lines.append(f"|{r['model']}|{r['deployment_profile']}|{r['onnx_bytes']}|{r['espdl_bytes']}|{r['float_metrics']['macro_f1']:.3f} → {r['int8_metrics']['macro_f1']:.3f}|{r['float_metrics']['balanced_accuracy']:.3f} → {r['int8_metrics']['balanced_accuracy']:.3f}|{r['changed_predictions']}|")
    report_lines+=['',
        'Mỗi camera có 3.890 tham số. Kích thước tệp là storage/flash, không phải RAM khi chạy. File này chứa test input/output nên lớn hơn bản bỏ test vectors. Chưa build/flash, chưa xác nhận parity PC–chip, latency/RAM, camera acquisition hay detector mặt P4. `.info`, contract và hướng dẫn [triển khai](../deployment/README.md) cho phép tiếp tục khi có board/toolchain. Không có số đo P4 bị điền giả.','',
        f"Cửa sổ quan sát là {CFG['window_seconds']} giây. Thời gian tính CNN float trên laptop (median của 100 lần sau warmup): "+'; '.join(f"{r['model']} {r['cpu_float_single_window_ms']['median']:.3f} ms" for r in deploy)+'. Không gồm lấy ảnh, tìm/cắt mặt, resize hoặc chờ cửa sổ; không suy sang P4. KSS không đánh dấu onset nên chưa đo độ trễ phát hiện bắt đầu buồn ngủ.','',
        '**Trở ngại chính là gì?** Cho chất lượng dự đoán: dữ liệu nhỏ, phiên thiếu/đồng bộ khó và nhãn theo phiên là trở ngại đầu tiên; thuật toán nhỏ và ảnh 32×32 cũng còn hạn chế. Cho triển khai: detector IR và thiết bị/toolchain chưa được kiểm chứng, lượng tử hóa có thể thay đổi quyết định gần ngưỡng. Chưa có bằng chứng RAM/tốc độ P4 là nút thắt vì chưa đo.','',
        'Các bước tiếp theo có giá trị: kiểm tra trực quan nhiều crop và EEG nhiễu, thêm đối chứng đặc trưng mắt/độ sáng để tìm đường tắt; thu thêm người và nhãn thời điểm nếu cần cảnh báo onset; dùng validation hoặc test mới cho thử mô hình tiếp; đo P4 bằng test vectors trước, rồi detector/camera và RAM/latency toàn luồng. Không chỉnh model theo test cũ rồi báo như đánh giá độc lập.','',
        f"Thời gian đã đo: audit {audit['seconds']:.2f} s (không gồm giải nén), prepare đầy đủ {prep['seconds']:.2f} s, toàn bộ huấn luyện/đánh giá {env['elapsed_seconds']:.2f} s. Thời gian giải nén/SHA trong archive_check.json; runtime từng mô hình và lệnh nằm trong JSON/logs. CPU 4 threads; phiên bản thư viện và hash code/config đã lưu. Một phần tốc độ phụ thuộc cache đĩa và tải máy.",'',
        'Đã kiểm tra: chia người không giao nhau, OOF teacher chỉ dùng người train, mean/std ảnh đúng train, A/C cùng kiến trúc/ngân sách, KSS và thời gian cửa sổ đúng, ONNX parity và chuyển đổi ESP-DL. Kết quả kiểm tra trong `outputs/test_pipeline.log`. Một test timestamp nhỏ dùng số giả chỉ kiểm tra hàm ghép gần nhất; không đưa vào hiệu năng.','',
        'Nguồn: [DROZY](https://orbi.uliege.be/handle/2268/191620), [InterpretableCNN](https://github.com/cuijiancorbin/EEG-based-Cross-Subject-Driver-Drowsiness-Recognition-with-an-Interpretable-CNN), [SACD](https://github.com/SPIresearch/SACD), [ESP-DL](https://github.com/espressif/esp-dl) và [hướng dẫn lượng tử hóa](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html). Các phần đơn giản hóa ở [bước 3](03_mo_hinh.md); đây không phải tái lập kết quả các bài báo.','']
    report('06_ket_luan.md','\n'.join(report_lines))
    # Human-readable per-person table complements exact CSV/JSON.
    per=json.loads((OUT/'training'/'per_subject.json').read_text()); table=['','<!-- per-person -->','## Theo từng người (trung bình 2 seed A/C)','',
        '|Người|Fold test|Cửa sổ test|Macro-F1 A|Macro-F1 C|','|---|---:|---:|---:|---:|']
    for g in sorted({r['subject'] for r in per}):
        a=[r for r in per if r['subject']==g and r['model']=='A']; c=[r for r in per if r['subject']==g and r['model']=='C']
        table.append(f"|{g}|{a[0]['fold']}|{a[0]['windows']}|{np.mean([r['macro_f1'] for r in a]):.3f}|{np.mean([r['macro_f1'] for r in c]):.3f}|")
    table+=['','Một số người chỉ có một nhóm KSS hợp lệ. Macro-F1 luôn tính hai nhãn nên cần đọc confusion matrix và nhãn hiện diện; không so trực tiếp bảng người với bảng test tổng để kết luận ai buồn ngủ hơn. B và đối chứng cũng có đầy đủ metric theo người trong per_subject.csv.']
    p=ROOT/'reports'/'04_danh_gia.md'; base=p.read_text(encoding='utf-8').split('<!-- per-person -->')[0].rstrip(); p.write_text(base+'\n'+'\n'.join(table),encoding='utf-8')
    p=ROOT/'reports'/'01_du_lieu.md'; base=p.read_text(encoding='utf-8').split('<!-- additional-sync -->')[0].rstrip()
    addition='\n\n<!-- additional-sync -->\nBiểu đồ [chẩn đoán đồng bộ](../outputs/sync_diagnostics.png) và `sync_30s_bins.csv` hiển thị trung vị/sai lệch 5–95% trong từng 30 giây, để xem độ thay đổi theo thời gian. Ghép cạnh gần nhất có thể bị alias khi sai lệch lớn hơn nửa chu kỳ camera; kiểm tra này chưa chứng minh đồng bộ tuyệt đối từng hình hoặc sửa được phiên hỏng. `status=sync_uncertain` bị loại, không tự suy timestamp đáng tin từ nội suy.\n'
    if (ROOT/'references'/'source_versions.json').exists():
        sources=json.loads((ROOT/'references'/'source_versions.json').read_text()); source=next((r for r in sources if r['name']=='DROZY'),{})
        addition+=f"\nKiểm tra nguồn trực tuyến: Content-Length nguồn = {source.get('source_content_length')}, local = {source.get('local_bytes')}, same_size = {source.get('same_size')}. Thiếu checksum SHA của tác giả nên chưa xác nhận giống từng byte nguồn.\n"
    p.write_text(base+addition,encoding='utf-8')
    explanations={
        '01_du_lieu.md':'Timestamp là dấu thời gian của từng ảnh; 1 ms = 1/1.000 giây. EDF là tệp chứa nhiều tín hiệu sinh lý. Cam-Sync là tín hiệu trong EDF đổi mức khi camera ghi ảnh, dùng như dấu mốc nối hai loại dữ liệu. CRC phát hiện tệp ZIP hỏng khi đọc; SHA-256 nhận diện bản tệp. Ví dụ video ở 10 giây có offset −4 ms thì EEG tương ứng gần 9,996 giây. Phiên thiếu do bản phát hành và phiên bị loại do kiểm tra đồng bộ là hai lý do khác nhau.',
        '02_thi_nghiem.md':'Cửa sổ là một đoạn ngắn của phiên; stride là khoảng cách giữa điểm bắt đầu hai đoạn. Ví dụ cửa sổ 5 giây, stride 5 giây tạo [0,5), [5,10), không chồng nhau. Chuẩn hóa là đưa các số về thang dễ học; mean là trung bình, std là độ phân tán. Chỉ dùng train để tính chúng, tránh vô tình biết trước người test. Năng lượng dải tần là mức độ mạnh của dao động trong một khoảng tần số, khác nhãn buồn ngủ.',
        '03_mo_hinh.md':'CNN là mạng học từ ảnh; Conv là bộ lọc nhỏ tìm hoa văn, ReLU giữ tín hiệu dương, pooling gom thông tin. Epoch là một lượt học hết train; batch là nhóm mẫu xử lý cùng lúc (tối đa 64 cửa sổ ở cấu hình này). Loss là mức phạt dự đoán sai; optimizer đổi trọng số để giảm loss. Logistic regression là bộ phân loại đơn giản biến 25 số EEG thành xác suất. Truyền kiến thức (knowledge distillation) là cho camera học thêm lời gợi ý xác suất từ EEG: thay vì chỉ “cao”, lời gợi ý có thể là “60% cao”. Ngưỡng quyết định tách xác suất thành hai nhóm; thay ngưỡng thường đổi cả khả năng phát hiện lẫn báo nhầm.',
        '04_danh_gia.md':'Ví dụ confusion matrix [[80,20],[30,70]]: trong 100 mẫu thấp có 20 báo nhầm cao; trong 100 mẫu cao nhận ra 70 và bỏ sót 30. Recall cao = 70%, báo nhầm = 20%, balanced accuracy = (80%+70%)/2 = 75%. Đây chỉ là ví dụ giải thích phép tính, không phải kết quả PoC. Bảng metric phía trên và CSV là số đã chạy thật.',
        '05_trien_khai.md':'ONNX là định dạng trao đổi mạng để công cụ khác đọc; .espdl là định dạng model ESP-DL chạy trên chip. Lượng tử hóa 8-bit biểu diễn số bằng ít mức hơn (int8 có 256 giá trị), giúp tiết kiệm nhưng có làm tròn/bão hòa và có thể đổi dự đoán gần ngưỡng. Calibration dùng ảnh train để chọn thang lượng tử, khác huấn luyện lại trọng số. Ví dụ file model 16 KB không có nghĩa chỉ cần 16 KB RAM: còn ảnh đầu vào, kết quả giữa các tầng và camera. Số RAM/latency chip chưa đo được ghi rõ là chưa đo.'}
    for filename,explanation in explanations.items():
        p=ROOT/'reports'/filename; content=p.read_text(encoding='utf-8').split('<!-- beginner-explanation -->')[0].rstrip()
        p.write_text(content+'\n\n<!-- beginner-explanation -->\nGiải thích dễ hiểu: '+explanation+'\n',encoding='utf-8')
    print('Đã tạo reports/06_ket_luan.md và hình kiểm chứng.',flush=True)

if __name__=='__main__': main()
