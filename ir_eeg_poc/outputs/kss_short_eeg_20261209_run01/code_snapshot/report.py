from shared import *
import csv,shutil

NAMES=dict(HARD='Camera không thầy',SMOOTH='Camera làm mềm nhãn, không EEG',
 CAM='Trò học thầy camera',CAM_EEG3='Trò học thầy camera + EEG ba chỉ số',
 CAM_SHUFFLE3='Trò học thầy camera + EEG đã xáo',CAM_EOG3='Trò học thầy camera + ba chỉ số mắt')

def paired(y,a,b,s):
    def ba(yy,p):
        return (p[yy==1].mean()+1-p[yy==0].mean())/2
    rng=np.random.default_rng(20261209);people=np.unique(s);vals=[]
    for _ in range(5000):
        chosen=rng.choice(people,len(people),replace=True)
        rows=np.concatenate([np.flatnonzero(s==p) for p in chosen]);yy=y[rows]
        if len(np.unique(yy))==2:vals.append(ba(yy,a[rows])-ba(yy,b[rows]))
    return dict(delta=float(ba(y,a)-ba(y,b)),ci95=np.quantile(vals,[.025,.975]),valid_resamples=len(vals),
        unit='person; conditional on saved predictions, no refitting or multiple-search correction')

def main():
    v=read(OUT/'verification.json'); assert v['status']=='passed'
    r=read(OUT/'results.json');d=load(OUT/'data.npz');sc=load(OUT/'scores.npz')
    ix=d['paired_index'];s=d['subjects'][ix];y=d['y'][ix];keys=d['keys'][ix]
    comparisons={};changes={}
    for a,b in [('CAM_EEG3','HARD'),('CAM_EEG3','CAM'),('CAM_EEG3','CAM_SHUFFLE3'),
                ('T_CAM_EEG3','T_CAM'),('T_CAM_EEG3','T_CAM_SHUFFLE3'),('T_CAM_EEG3','T_CAM_EOG3')]:
        aa=sc[a+'_prediction'][0];bb=sc[b+'_prediction'][0];name=a+'_vs_'+b
        comparisons[name]=paired(y,aa,bb,s)
        changes[name]=dict(corrected=keys[(aa==y)&(bb!=y)].tolist(),lost=keys[(aa!=y)&(bb==y)].tolist())
    false_flag=read(OUT/'protocol.json')['cohort']['stricter_old_flag_false']
    keep=~np.isin(keys,false_flag)
    strict={a:counts(y[keep],sc[a+'_prediction'][0,keep],s[keep]) for a in ['HARD','CAM_EEG3','T_CAM','T_CAM_EEG3']}
    leave=[]
    for u in np.unique(s):
        k=s!=u
        aa=counts(y[k],sc['T_CAM_EEG3_prediction'][0,k],s[k]);bb=counts(y[k],sc['T_CAM_prediction'][0,k],s[k])
        leave.append(dict(removed_person=int(u),delta_ba=aa['pooled_ba']-bb['pooled_ba']))
    dump(OUT/'diagnostics.json',dict(paired_comparisons=comparisons,changed_sessions=changes,
        stricter_old_sync_subset=dict(excluded=false_flag,n=int(keep.sum()),results=strict,
            limitation='Post-fit sensitivity on saved predictions, not refitting after exclusion. Original response-sync rule retained as primary.'),
        direct_teacher_leave_one_person=leave))
    with (OUT/'per_session.csv').open('w',encoding='utf-8-sig',newline='') as f:
        rows=[]
        for i,key in enumerate(keys):
            row=dict(session=key,person=int(s[i]),kss=int(d['kss'][ix[i]]),high=int(y[i]))
            for a in STUDENTS:
                for j,t in enumerate(TIMES):
                    row[f'{a}_{t}_prediction']=int(sc[a+'_prediction'][j,i])
                    row[f'{a}_{t}_score']=float(sc[a+'_outer'][j,i])
            for a in TEACHERS:
                row['T_'+a+'_prediction']=int(sc['T_'+a+'_prediction'][0,i])
            rows.append(row)
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    direct_comp=comparisons['T_CAM_EEG3_vs_T_CAM']
    lines=[
      'EEG ÍT THAM SỐ VÀ KSS SAU 60 GIÂY — 09/12/2026',
      '',
      'QUYẾT ĐỊNH VÀ VIỆC TRƯỚC MẮT',
      'Không kết luận EEG không thể hữu ích. Đã thực hiện thêm một phép thử gọn, ghi quy tắc trước kết quả: thầy chỉ thêm ba số đo EEG vào camera, dự đoán nhãn KSS từ phút đầu và truyền kiến thức cho trò camera. Kết quả chưa đủ thay mô hình đã giữ. Không dùng một trường hợp sửa đúng để che các trường hợp sai thêm.',
      'Giữ 120 giây làm mốc quan sát ban đầu của nguyên mẫu KSS đang hoàn thiện. Đây là mốc đã có phép đánh giá, chưa phải thời gian tối thiểu hoặc thời gian đủ bảo đảm cảnh báo. Phong cả phiên không bắt buộc sản phẩm phải đợi 10 phút; nhưng không được lấy điểm cả phiên gán cho cửa sổ 60 giây.',
      'Mục tiêu thiết kế: lần đầu sau 120 giây dữ liệu hợp lệ; sau đó cập nhật mỗi 30 giây bằng cửa sổ 120 giây gần nhất. Nhịp cập nhật và cửa sổ trượt này là đề xuất cần học/chấm riêng, chưa được xác nhận bởi kết quả đầu phiên. Không cộng 120 giây lấy nền với thêm 120 giây quan sát: chúng có thể diễn ra trên cùng dữ liệu đầu. Trước khi đủ dữ liệu, trạng thái là chưa đủ dữ liệu.',
      '',
      '1. CÓ THỂ NÓI EEG CÓ ẢNH HƯỞNG Ở MỨC NÀO?',
      'Mức 1: EEG làm đổi điểm hoặc quyết định. Đây là ảnh hưởng của thuật toán, chưa chứng minh dự đoán tốt hơn.',
      'Mức 2: EEG sửa đúng vài phiên hoặc tăng điểm trong một cấu hình. Có thể trình bày như bằng chứng thăm dò nếu báo cả số sai thêm, đối chứng và khoảng bất định.',
      'Mức 3: EEG cải thiện ổn định trên người chưa dùng phát triển, với cùng mô hình/đích/ngưỡng chọn đúng và mức báo nhầm phù hợp. Dữ liệu hiện tại chưa chứng minh mức này.',
      'Lượt cũ về phản ứng tương lai có mạng nhỏ tăng BA từ 55,91% lên 60,37% khi học thêm EEG tương lai đã trừ mốc, nhưng vẫn bỏ sót 29/51 và khoảng bất định của mức tăng chứa 0. Vì vậy không nói mọi phép thử EEG đều hoàn toàn không có dấu hiệu; cũng không coi dấu hiệu đó là kết quả đủ tốt.',
      '',
      '2. THỜI GIAN THỰC TẾ CẦN PHÂN BIỆT',
      'Thời gian lấy nền: dữ liệu để điều chỉnh theo người/camera. Trong quy trình đã giữ, nền cá nhân là trung vị ba cửa sổ 60 giây kết thúc thường ở 60/90/120 giây. Nền này không được xác nhận là lúc tỉnh. Cùng 120 giây đầu có thể vừa lấy nền vừa tính quyết định; không phải bắt buộc đợi bốn phút.',
      'Độ dài cửa sổ: khoảng dữ liệu để tính một đầu vào. Bản 120 giây đã thử dùng ba cửa sổ con 60 giây chồng nhau. Bản mới chỉ dùng một cửa sổ 60 giây và không cần nền cá nhân.',
      'Nhịp cập nhật: bao lâu tính lại một lần. Ví dụ quan sát 120 giây nhưng cập nhật mỗi 30 giây: ở giây120 dùng0–120; ở giây150 dùng30–150; ở giây180 dùng60–180. Không đợi từng lô 120 giây rời nhau. Bộ làm trơn tín hiệu có thể giữ trạng thái từ dữ liệu đã xem trước cửa sổ.',
      'Số giây báo trước: chỉ có khi xác định một sự kiện/đáp án ở tương lai. KSS cao/thấp không tự cho số giây trước ngủ gật. KSS là thang tự báo buồn ngủ1–9; giữ thấp<=5/cao>=6. Nhãn DROZY hỏi trước phiên, không có KSS thật từng30giây để xác nhận máy bám theo thay đổi tức thời.',
      'Mốc 120 giây hiện có: 14/20 phiên cao được nhận ra,3/16 phiên thấp báo nhầm với quy tắc đã chọn; chưa xác nhận trên người mới. Mô hình/ngưỡng120 đọc dữ liệu tích lũy đến180 từng giảm xuống13/20 và5/16. Vì vậy không thể nói chỉ cần tăng thời gian hoặc cập nhật liên tục là chắc chắn tốt hơn.',
      '',
      '3. PHÉP THỬ GỌN ĐÃ LÀM',
      'Camera: chín số đo miệng/đầu/lông mày của Phong trước trừ nền cá nhân. Bỏ yawn_frac vì số đo ấy cần nền miệng720mẫu hợp lệ, thường gần60giây hoặc lâu hơn. Mô hình hồi quy logisticC=0,3 cố định, dữ liệu và phép tính dùng số thực64bit. Không tìm hàng loạt tham số.',
      'EEG là điện não đồ. Chỉ ba đầu vào: tỷ số công suất delta/beta,theta/beta,alpha/beta trên thang logarit; lấy trung vị qua Cz/C3/C4/Pz. EEG từ giây30–60, không dùng tương lai. Ba số đo mắt EOG làm đối chứng cùng kích thước. EEG xáo giữa người trong phần học giữ thứ tự phiên để kiểm cải thiện có cần ghép đúng tín hiệu hay không.',
      'Trò camera có chín đầu vào; thầy camera+EEG có12đầu vào, chỉ thêm ba hệ số so với thầy camera. Trò học70% nhãn thật và30% điểm thầy. Có đối chứng không thầy, làm mềm nhãn không EEG, thầy camera, thầy camera+EEG xáo và thầy camera+EOG.',
      'Mỗi lượt giữ người chấm ngoài toàn bộ quá trình học, chuẩn hóa và chọn ngưỡng. Điểm thầy dùng dạy một người cũng do thầy chưa học người đó tạo ra; không dùng người chấm của lớp ngoài hoặc lớp trong. Ngưỡng chính tối đa BA theo phiên ở phần chọn ngưỡng; ngưỡng0,5 chỉ là chẩn đoán phụ đã ghi trước.',
      'Camera có36phiên/14người:20KSS cao,16thấp. Phép so EEG chỉ dùng29phiên/13người:14cao,15thấp theo nhóm ghép thời gian lịch sử. Bảy phiên ngoài nhóm không được đoán mốc EEG. Không trộn mẫu số29với36 hoặc kết quả cũ.',
      'Quy tắc đồng bộ chính kế thừa audit cũ: sai khác thời điểm phản ứng mức95%<=30ms, ghép phản ứng>=95%, camera hợp lệ. Bốn phiên5-2,7-3,8-3,9-3 không đạt cờ tháng11khắt khe hơn có thêm điều kiện cạnh kích thích. Cờ cũ không được đổi thành đạt; báo riêng độ nhạy khi bỏ bốn phiên khỏi bảng chấm dự đoán đã lưu.',
      '',
      '4. KẾT QUẢ TRÒ CHỈ CÓ CAMERA — CÙNG29PHIÊN',
      'Phương án | Bắt KSS cao/14 | Báo nhầm KSS thấp/15 | BA theo phiên']
    for a in STUDENTS:
        m=r['primary'][a]['rolling'][0]
        lines.append(f"{NAMES[a]} | {m['tp']}/14 | {m['fp']}/15 | {m['pooled_ba']*100:.2f}%")
    lines += [
      'BA là độ đúng cân bằng: trung bình tỷ lệ nhận đúng hai lớp. Trò có EEG tăng từ44,76% lên51,43% so với trò học thầy camera, nhưng vẫn kém61,43% của camera học nhãn thật không thầy và kém65,24% của đối chứng EEG đã xáo. Không chọn một đối chứng yếu để tuyên bố EEG đã hữu ích.',
      f"So với không thầy, trò EEG sửa đúng các phiên {changes['CAM_EEG3_vs_HARD']['corrected']}, đồng thời làm sai thêm {changes['CAM_EEG3_vs_HARD']['lost']}. Đây là ví dụ EEG có tác động nhưng chưa tạo ích lợi tổng thể.",
      'Tất cả điều kiện nâng cấp đã ghi trước được giữ trong results.json. Nhánh mới không đạt; không thay mô hình cảnh báo.',
      '',
      '5. CÓ DẤU HIỆU KHI DÙNG EEG THẬT LÚC DỰ ĐOÁN',
      'Đây là phép chẩn đoán thầy trực tiếp, đòi có điện cực EEG khi chạy; không được báo là hiệu năng camera đã học được từ EEG.',
      'Đầu vào lúc dự đoán | Bắt cao/14 | Báo nhầm thấp/15 | BA theo phiên']
    for a in TEACHERS:
        m=r['direct_teachers'][a]['rolling'][0]
        lines.append(f"{a} | {m['tp']}/14 | {m['fp']}/15 | {m['pooled_ba']*100:.2f}%")
    lo,hi=direct_comp['ci95']
    lines += [
      f"Camera+EEG thật tăng BA {direct_comp['delta']*100:.2f}điểm so với camera, từ61,43% lên65,48%; bắt thêm ròng ba phiên cao nhưng báo nhầm thêm hai phiên thấp. Khoảng95% của chênh BA từ{lo*100:.2f}đến{hi*100:.2f}điểm, lấy mẫu lại5.000lần theo trọn người với cùng mẫu cho hai cách. Đây là dấu hiệu kết hợp có thể bổ sung thông tin trong cửa sổ ngắn, chưa là lợi ích ổn định được chứng minh.",
      f"Các phiên được thầy camera+EEG sửa đúng so với camera: {changes['T_CAM_EEG3_vs_T_CAM']['corrected']}; sai thêm: {changes['T_CAM_EEG3_vs_T_CAM']['lost']}. Toàn bộ thay đổi được lưu, không chỉ chọn ví dụ đẹp.",
      'Ngưỡng0,5 cũng được lưu đủ; không thay kết quả ngưỡng chính bằng ngưỡng có số đẹp hơn. EEG ba chỉ số đứng riêng còn yếu. Các đối chứng mắt/xáo giúp giới hạn diễn giải nhưng không chứng minh sạch nhiễu mắt hoặc quan hệ nhân quả thần kinh.',
      '',
      '6. CỬA SỔ TIẾP THEO KHÔNG TỰ NHIÊN ỔN ĐỊNH',
      'Giữ nguyên mô hình và ngưỡng học từ giây0–60, đọc lần lượt0–60,60–120,120–180. Không học lại hoặc chỉnh ngưỡng ở các cửa sổ sau. Mỗi cửa sổ vẫn đối chiếu cùng nhãn KSS đầu phiên; đây là kiểm độ ổn định theo thời gian, chưa phải kiểm KSS thật thay đổi.',
      'Mốc xuất | Cửa sổ camera | Camera không thầy trên36phiên: bắt cao/20; báo nhầm/16']
    for i,t in enumerate(TIMES):
        m=r['all36_camera_only']['rolling'][i]
        lines.append(f"{t}giây | {t-60}–{t}giây | {m['tp']}/20; {m['fp']}/16")
    lines += [
      'Bản một phút không cần nền đã xuất được điểm nhưng bỏ sót13/20phiên cao ở phút đầu. Ở các cửa sổ sau, số báo nhầm tăng. Nó chưa đủ lý do thay bản120giây. Đổi đồng thời cửa sổ, chuẩn hóa và đầu vào nghĩa là chênh lệch với bản120giây không cô lập riêng tác động rút ngắn thời gian.',
      '',
      '7. HƯỚNG HOÀN THIỆN TRONG THỜI GIAN CÒN LẠI',
      'Giữ một giải pháp có mục tiêu vận hành rõ: KSS từ120giây quan sát ban đầu cho nhắc phòng ngừa; Phong cả phiên làm mốc phương pháp; PVT tương lai chấm riêng vùngt+30đếnt+60. Không ép KSS cao thành dự đoán chắc chắn sẽ chuyển sang phản ứng chậm hoặc KSS8–9.',
      'Việc đáng làm tiếp là kiểm/học đúng cửa sổ120giây trượt với mô hình cố định theo thời gian và nhãn đúng mốc nếu có. Với dữ liệu hiện có chỉ làm được kiểm tính ổn định với nhãn phiên; không tự đổi nhãn đó thành sự thật tức thời. Không thêm nhiều thầy để tìm riêng một ô có điểm tăng.',
      'Nếu ưu tiên chứng minh ích lợi EEG, phải tách câu hỏi dùng EEG thật khi chạy khỏi truyền kiến thức sang camera. Dấu hiệu thầy trực tiếp ở bảng trên đáng giữ trong báo cáo; khả năng truyền sang camera chưa đạt. Muốn khẳng định rộng hơn cần phép kiểm đã khóa trên người chưa dùng phát triển. Có thể trình bày kết quả âm của trò cùng tín hiệu thăm dò của thầy một cách nhất quán.',
      '',
      '8. KIỂM CHỨNG VÀ GIỚI HẠN',
      f"Đã hoàn tất{v['models']}lần học:1.465thầy,312trò,56camera trên36phiên. Kiểm lại{v['saved_model_replays']}lần dự đoán từ trọng số đã lưu,{v['scaler_checks']}bộ chuẩn hóa,{v['ancestor_checks']}ranh giới tạo điểm thầy,{v['shuffle_scopes']}phạm vi xáo,{v['threshold_checks']}ngưỡng bằng cách liệt kê độc lập và{v['metric_cells']}ô kết quả.",
      f"Độ dốc mục tiêu lớn nhất sau học:{v['maximum_objective_gradient']:.3g},đạt kiểm1e-5; không có cảnh báo bộ giải chưa hội tụ. Có216phép cắt/đổi tương lai của camera và58phép của EEG/EOG; đầu vào quá khứ không đổi. Năm kiểm thử công thức tín hiệu nhân tạo đạt. {len(v['protected'])}tệp nguồn và dữ liệu cũ khớp mã kiểm nội dung.",
      'Mọi người DROZY trong phép thử đã được dùng phát triển từ trước. Giữ người ngoài từng lượt học không phải xác nhận độc lập bên ngoài. Khoảng bất định chỉ có điều kiện trên điểm đã lưu, chưa tính tìm nhiều hướng và chưa học lại trong từng lần lấy mẫu. Dữ liệu KSS là tự báo, khác PVT đo phản ứng và nhãn khép mắt máy.',
      'Lượt này một agent thực hiện và kiểm bằng mã riêng, không có agent độc lập. Tra cứu web gặp route_not_found; không coi lượt này đã hoàn tất một tổng quan tài liệu mới.',
      'Đã làm: phép thử gọn60giây, kiểm cửa sổ tiếp theo, phân tích và đề xuất thời gian vận hành. Chưa làm: học/chấm cửa sổ120giây trượt, xuất mô hình triển khai, tích hợp cảnh báo vào webcam, kiểm KSS liên tục hoặc xác nhận trên người mới.',
      '', 'TỆP TRA CỨU',
      str(OUT/'protocol.json'),str(OUT/'results.json'),str(OUT/'diagnostics.json'),
      str(OUT/'verification.json'),str(OUT/'per_session.csv'),
      str(POC/'outputs/kss_stability_20261208_run03/KET_QUA_VA_HUONG_TIEP.txt'),
      str(EEG/'report/BAO_CAO_THAY_EEG_RUN04.txt')]
    (OUT/'KET_QUA_VA_GIAI_PHAP.txt').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    runtime=dict(status='proposed_not_validated_online',first_decision_s=120,rolling_window_s=120,
        update_interval_s=30,baseline='Initial observation and personal-reference acquisition overlap; never assume confirmed alert baseline',
        current_evidence='Only initial120s KSS benchmark; minute3 stability concerns. New60s baseline-free variant insufficient.',
        limitations=['No per-time KSS truth','No current webcam inference implementation','No external confirmation'],
        operational_gate='Insufficient coverage or missing reference => insufficient data, not low risk',
        next='Evaluate matched rolling-window model before presenting repeated alerts as validated')
    dump(OUT/'runtime_proposal.json',runtime)
    dump(OUT/'summary.json',dict(status='complete_verified',date_local='2026-12-09',promoted=False,
        primary_cohort=dict(sessions=29,people=13,high=14,low=15),
        primary={a:r['primary'][a]['rolling'][0] for a in STUDENTS},
        direct={a:r['direct_teachers'][a]['rolling'][0] for a in TEACHERS},
        all36=r['all36_camera_only']['rolling'],advancement=r['advancement'],
        direct_eeg_gain=direct_comp,student_eeg_gain=comparisons['CAM_EEG3_vs_HARD'],
        model_fits=v['models'],independent_agents=False,runtime_proposal=runtime))
    snap=OUT/'code_snapshot';snap.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob('*.py'):shutil.copyfile(p,snap/p.name)
    deps=snap/'dependencies';deps.mkdir(exist_ok=True)
    for p in [POC/'tools/kss_causal_prefix/build_data.py',POC/'tools/kss_causal_prefix/run_extract.py',
              POC/'tools/kss_future_combination/common.py',K.ORIGINAL/'features.py',
              EEG/'past_distill/run_family_b.py',POC/'outputs/recall_ba_20261206_run02/code/threshold_rules.py']:
        shutil.copyfile(p,deps/p.name)
    dump(OUT/'source_manifest.json',{str(p):sha(p) for p in Path(__file__).parent.glob('*.py')})
    protected={p:sha(p)==h for p,h in read(OUT/'protected_before.json').items()};assert all(protected.values())
    dump(OUT/'final_integrity.json',dict(status='passed',protected=protected))
    dump(OUT/'status.json',dict(status='complete',promoted=False,stage='verified_and_reported'))
    dump(OUT/'artifact_manifest.json',{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='artifact_manifest.json'})
    print('DIRECT_GAP',direct_comp,flush=True)
    print('STUDENT_GAP',comparisons['CAM_EEG3_vs_HARD'],flush=True)
    print('STRICT',strict,flush=True)
    print('DIRECT_CHANGED',changes['T_CAM_EEG3_vs_T_CAM'],flush=True)
    print('REPORT',OUT/'KET_QUA_VA_GIAI_PHAP.txt',flush=True)

if __name__=='__main__':main()
