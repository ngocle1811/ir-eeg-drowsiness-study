from common import *
import csv,re,sys,platform
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    sets={name:read(OUT/name/'results.json')['methods'] for name in ('pvt','pvt_nonlinear','pvt_first120','pvt_expanded','pvt_expanded_tree','pvt_rich36','representation','events','events_lead1')}
    rows=[]
    for folder,methods in sets.items():
        for arm,q in methods.items():
            if folder.startswith('events'):
                rows.append(dict(group=folder,arm=arm,n=None,positive=q['events'],tp=q['hits'],fp=q['false_alarms'],negative=None,ba=None,person_ba=None,
                    recall=q['recall'],false_rate=q['false_per_hour'],false_unit='episodes/proxy-negative-hour',first120_tp=None,new_slow_tp=None))
            else:
                m=q['all'];rows.append(dict(group=folder,arm=arm,n=m['n'],positive=m['tp']+m['fn'],negative=m['fp']+m['tn'],tp=m['tp'],fp=m['fp'],ba=m['ba'],person_ba=m['person_ba'],
                    recall=m['recall'],false_rate=m['fpr'],false_unit='fraction of non-slow windows',first120_tp=q['t120']['tp'],new_slow_tp=q['new_slow']['tp']))
    for row in rows:
        row['student_input_dimensions']=None if row['arm'].startswith('T_') or row['arm']=='PAST_PVT' else (36 if row['group']=='pvt_rich36' else 10)
        if row['group']=='representation':
            row['student_input_dimensions']=(30 if row['arm'].startswith('ordered30') else 10)+(6 if 'eye6' in row['arm'] else 0)
    with (OUT/'all_comparisons.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    sources=['CAMERA','EEG','EOG','PVT','EMG','ECG','KSS','EEG_PVT','CAM_EEG','EEG_EOG_EMG','ECG_QUALITY','NUISANCE']
    labels={'CAMERA':'Camera mạnh','EEG':'Điện não','EOG':'Điện mắt','PVT':'Phản ứng quá khứ','EMG':'Điện cơ','ECG':'Điện tim','KSS':'Tự báo buồn ngủ','EEG_PVT':'Điện não + phản ứng','CAM_EEG':'Camera + điện não','EEG_EOG_EMG':'Não + mắt + cơ','ECG_QUALITY':'Chất lượng điện tim','NUISANCE':'Thứ tự phiên + thời gian'}
    text='''BÁO CÁO KIỂM CHỨNG DỰ BÁO TỪ CAMERA 120 GIÂY — 09/12/2026

VIỆC NÊN LÀM NGAY
Giữ nhánh KSS 120 giây/10 số làm nhánh trạng thái. Dùng PVT tương lai làm đích nghiên cứu chính riêng. Giữ hai ứng viên nghiên cứu: (A) đúng10 số, mô hình phi tuyến học điện não; (B) vẫn120 giây nhưng giữ thứ tự ba cửa sổ và thêm6 số đo mắt. Ưu tiên B để phát triển khả năng dự báo; A là phép kiểm lợi ích thầy, chưa phải phương án đã chứng minh tốt hơn. Chưa chọn dự báo nhắm mắt làm luận điểm chính.

Đã thực nghiệm và lưu đủ đối chứng; chưa có bằng chứng vững để viết rằng mọi thầy đều giúp camera. Đây là kết quả phát triển trên người đã được dùng nghiên cứu nhiều lần, dù từng người vẫn được giữ ngoài mỗi lượt học. Chưa phải xác nhận độc lập trên người mới.

LƯU Ý VỀ BA AGENT
Đã chuẩn bị và thử khởi chạy ba nhiệm vụ: PVT, sự kiện và kiểm độc lập. Cả ba Codex CLI bị dịch vụ từ chối với upstream_request_rejected trước khi thực hiện. Các phép thử dưới đây do agent chính viết/chạy/kiểm bằng chương trình. Không có ba báo cáo agent độc lập. Xem delegation_status.json và kế hoạch ở plans/20261209_forecast120_execution/.

1. BÀI TOÁN ĐƯỢC KIỂM
Tại giây120, chỉ lấy ảnh trước120, tính ba đoạn [0,60), [30,90), [60,120). Dấu ) nghĩa là không lấy mốc cuối. PVT (Psychomotor Vigilance Task) là bài bấm nút theo kích thích để đo thời gian phản ứng. Đáp án chính là trung bình phản ứng >=450 mili giây ở vùng [150,180), tối thiểu3 phản ứng hợp lệ. Mã thực sự yêu cầu kích thích>=150, phản ứng hoàn tất<180 và phản ứng>=100 mili giây. Đây là quy tắc dự án, không thay mọi định nghĩa lapse trong tài liệu.

EEG là điện não; EOG là điện mắt; EMG là điện cơ; ECG là điện tim. KSS là mức buồn ngủ tự báo đầu phiên. Thầy là mô hình tạo điểm hướng dẫn lúc học; trò là mô hình sẽ chỉ dùng camera. Chưng cất (distillation) ở đây dùng mục tiêu 75% nhãn thật +25% điểm thầy. Không đưa EEG/PVT thật vào đầu vào trò khi chạy. T_ trong tệp là thầy được dùng cảm biến thật lúc chấm, chỉ là phép đo nguồn thông tin; S_ là trò; SH_ là trò học điểm thầy đã xáo.

10 số gốc có miệng/đầu/lông mày, không có xác suất nhắm mắt. Nền cá nhân và mốc miệng đầu phiên vẫn được giữ từ quá khứ; không có chứng nhận nền đó là lúc tỉnh. Quan sát120 giây không có nghĩa hệ thống quên các mốc tham chiếu trước đó. Nhãn KSS cao, PVT chậm, nhắm mắt và ngủ thật là các đáp án khác nhau.

2. PHẠM VI VÀ CÁCH NGĂN DÙNG LẪN ĐÁP ÁN
Tập chung cho các cảm biến:217 thời điểm/29 phiên/13 người,47 chậm và170 không chậm. Riêng t=120:27 mẫu,4 chậm. Phần giao này kế thừa yêu cầu mắt/điện não của bộ cũ. Đã bỏ các yêu cầu cảm biến thừa để dựng tập camera–PVT tối đa trong lưới đang có:422 thời điểm cách30 giây,95 chậm,327 không chậm; cùng13 người/29 phiên. Lưới60 giây trên tập mở rộng có224 mẫu/50 chậm; phút thứ hai có28 mẫu/5 chậm. Tất cả217 mẫu cũ khớp chính xác đầu vào và nhãn. Có36 lần mới chuyển chậm trong tập422,18 trong tập217. Tăng cửa sổ không tạo thêm người độc lập.

Mỗi lượt giữ toàn bộ một người ngoài học/chọn ngưỡng. Trong người còn lại, chia ba nhóm theo người để chọn ngưỡng. Điểm thầy dùng dạy người A được tạo bởi thầy không học A; bước này còn được làm lại bên trong từng nhóm chọn ngưỡng. Chuẩn hóa và điền thiếu chỉ học từ nhóm học. Trọng số cân bằng hai lớp, rồi cân bằng người trong từng lớp. Ngưỡng PVT chọn để tỷ lệ báo ở đoạn không chậm <=20% trong dữ liệu chọn ngưỡng; tỷ lệ thực ở người giữ ngoài có thể vượt20%. Không chỉnh ngưỡng theo đáp án người kiểm để ép số báo sai bằng nhau.

Đã kiểm: ghép theo khóa phiên và giây; dựng lại nhãn từ phản ứng gốc; xóa/đổi dữ liệu camera sau t không đổi đặc trưng; bộ lọc tim/cơ một chiều không đổi phần trước t; đổi đáp án của người giữ ngoài không đổi dự đoán; nhóm học/nhận lời dạy/chọn ngưỡng tách người; đếm lại dự đoán và ngưỡng. EEG/EOG cũ tái dùng cache có kiểm nguồn và mã lọc một chiều, không tuyên bố đã tái xử lý mọi tín hiệu gốc. 5 kiểm thử hành vi đạt; phép đối chiếu số liệu và dấu vân tay tệp ở verification.json. Sự kiện máy không trở thành nhãn người nhờ các kiểm thử mã.

3. TỪNG NGUỒN THẦY TRÊN CÙNG217 MẪU
Mỗi ô là bắt được/47 đoạn chậm ; báo ở/170 đoạn không chậm. Tỷ lệ này không phải số cảnh báo mỗi giờ. Đối chứng không thầy: trò tuyến tính19;42, trò phi tuyến21;43. Tuyến tính là mô hình cộng có trọng số; phi tuyến dùng256 cây nhỏ, độ sâu tối đa4, ít nhất6 hàng ở mỗi lá, không dò tham số. Trò cùng loại luôn có đúng10 đầu vào. Toàn bộ điểm thầy xáo, làm mềm nhãn và số đo theo người nằm trong all_comparisons.csv và từng results.json.

Nguồn | Thầy dùng nguồn thật | Trò10 tuyến tính | Trò10 phi tuyến
'''
    for name in sources:
        vals=[]
        for folder,arm in [('pvt','T_'+name),('pvt','S_'+name),('pvt_nonlinear','S_'+name)]:
            m=sets[folder][arm]['all'];vals.append(f"{m['tp']};{m['fp']}")
        text+=f"{labels[name]} | "+' | '.join(vals)+'\n'
    text+='''
Diễn giải: thầy phản ứng quá khứ bắt35/47, báo32/170; trò10 tuyến tính học thầy này chỉ19/47, báo46/170. Nguồn có thông tin không đồng nghĩa thông tin truyền được sang camera. KSS và EOG có thông tin; điện não24 số đơn lẻ chỉ6/47, báo29/170 trong cấu hình này. Tổ hợp nhiều nguồn không tự động tốt hơn. Điện tim có210/217 hàng vượt bộ kiểm đỉnh đơn giản, nhưng chưa được chấm nhịp tim chuẩn độc lập; có cả đối chứng chỉ dùng cờ chất lượng. Không dùng con số này để khẳng định đo ECG chính xác.

Điểm sáng của thầy điện não: trò10 phi tuyến tăng từ21/47 lên24/47, cùng43/170 báo sai; BA tăng59,69% lên62,88%. BA (balanced accuracy) là trung bình độ nhận đúng hai lớp; BA gộp này khác BA cân bằng theo từng người cũng đã lưu. Khoảng95% chênh lệch tính bằng lấy lại mẫu theo người là -0,56 đến+7,56 điểm phần trăm, còn chứa0. Số bắt trường hợp mới chuyển chậm vẫn3/18 ở cả hai. Đối chứng thầy xáo là22/47 và48/170; làm mềm nhãn là22/47 và43/170. Sau kiểm nhiều phép so, chưa đủ kết luận điện não giúp ổn định. Giữ làm ứng viên xác nhận, không viết thành kết quả chắc chắn.

Khi chỉ học/chấm đúng phút thứ hai,27 mẫu với4 chậm: camera10 tuyến tính bắt0/4 và báo3/23. Các trò chưng cất cũng không bắt được4 mẫu này. Trong12 lượt huấn luyện thầy bên trong, nhóm học còn chỉ một lớp. Đây là bằng chứng giới hạn dữ liệu và cấu hình cụ thể; không chứng minh mọi mô hình tương lai đều bất khả thi. Bản KSS cũ14/20 vẫn là kết quả KSS, không được dùng thay cho điểm dự báo PVT này.

Trên tập mở rộng422, camera10 tuyến tính bắt49/95, báo75/327; phi tuyến53/95, báo66/327. Trò phi tuyến học PVT chỉ49/95, báo61/327; học KSS51/95, báo65/327. Riêng phút thứ hai, camera10 vẫn0/5. Thầy PVT dùng phản ứng thật đạt75/95, báo61/327, phút thứ hai4/5; nhưng sản phẩm camera không có tín hiệu này khi chạy. Tập mở rộng củng cố rằng thêm hàng chưa giải quyết được việc truyền kiến thức hoặc đánh giá sớm.

4. GIỮ120 GIÂY NHƯNG KIỂM NÚT THẮT Ở CÁCH TÍNH ĐẦU VÀO
Đã thử bốn cách biểu diễn với hai loại mô hình, tám phép so camera không thầy: trung bình10 số; giữ ba đoạn thành30 số có thứ tự; trung bình10+6 số mắt; ba đoạn30+6 số mắt. Cùng217 mẫu và cùng chia người/chọn ngưỡng.
Ứng viên36 số tuyến tính đạt24/47, báo30/170; bản10 tuyến tính19/47, báo42/170. BA66,71% so với57,86%; mới chuyển chậm5/18 so với3/18; phút thứ hai1/4 so với0/4. Khoảng95% chênh lệch BA là+2,80 đến+15,37 điểm phần trăm, nhưng đây là ứng viên được chọn sau nhiều phép thử phát triển. Phép đảo dấu theo người rồi sửa nhiều phép so cho p=0,09375, không đủ ngưỡng0,05. Không gọi đó là xác nhận độc lập. Cũng không gọi lợi ích này là do thầy: đầu vào camera đã thay đổi.
Đã thử thầy thêm ngay trên ứng viên36: EEG26/47, báo34/170 so với không thầy24/47, báo30/170; EOG23/47, báo37/170; PVT24/47, báo33/170; KSS24/47, báo31/170. Chưa có cải thiện chắc chắn vượt cả không thầy và đối chứng. Đây là phép theo sau đã ghi rõ trong protocol.json.
Phần tính36 số vẫn dựa ảnh trước t và tham chiếu quá khứ. Cần bộ đọc mắt khi chạy; chưa đo chi phí toàn bộ bộ đọc mắt trên ESP32-P4, chưa tích hợp đầu dự báo mới vào webcam. Không lấy tốc độ tính mô hình tuyến tính làm tốc độ toàn hệ thống.
'''
    text+=Path(__file__).with_name('report_tail.txt').read_text(encoding='utf-8')
    def spacing(token):
        if ('/' in token or '\\' in token or '_' in token) and not re.search(r'\d+/\d+',token):return token
        if re.search(r'\.(py|json|npz|txt|csv|svg|png)',token):return token
        token=re.sub(r'(?<=[^\W\d_])(?=\d)',' ',token)
        return re.sub(r'(?<=\d)(?=[^\W\d_])',' ',token)
    text=''.join(spacing(token) for token in re.split(r'(\s+)',text))
    (OUT/'BAO_CAO_KIEM_CHUNG.txt').write_text(text,encoding='utf-8')
    dump(OUT/'delegation_status.json',dict(requested_agents=3,attempted_agents=['PVT','event forecasting','independent audit'],successful_agents=0,
        error='upstream_request_rejected',execution='Primary agent directly implemented and ran experiments; code-based verification is not independent-agent review',
        logs='ir_eeg_poc/plans/20261209_forecast120_execution/agent_[a,b,c].log'))
    fig,axes=plt.subplots(1,2,figsize=(12,5.4),constrained_layout=True)
    points=[('10 số — tuyến tính','pvt','CAM10','#666666'),('10 số — phi tuyến','pvt_nonlinear','CAM10','#777777'),('10 số học EEG','pvt_nonlinear','S_EEG','#285ea8'),('36 số — camera','pvt_rich36','CAM10','#12785a'),('36 số học EEG','pvt_rich36','S_EEG','#56a78a'),('Thầy dùng PVT','pvt','T_PVT','#d57d22'),('Thầy dùng EOG','pvt','T_EOG','#a66c27')]
    for label,folder,arm,color in points:
        m=sets[folder][arm]['all'];axes[0].scatter(m['fp']/170*100,m['tp']/47*100,c=color,s=65)
        axes[0].annotate(label,(m['fp']/170*100,m['tp']/47*100),xytext=(5,-14 if arm=='T_EOG' else 6),textcoords='offset points',fontsize=8,color=color)
    axes[0].set(xlim=(10,38),ylim=(30,88),xlabel='Báo ở đoạn không chậm (%)',ylabel='Bắt được đoạn chậm (%)',title='Cùng 217 mẫu — dự báo PVT sau 30–60 giây')
    choices=[('Camera 10','CAM10'),('Trò học EEG','S_EEG'),('Trò học điện cơ','S_EMG'),('Trò học điện tim','S_ECG')]
    vals=[sets['events'][arm]['hits'] for _,arm in choices]
    bars=axes[1].barh([a for a,_ in choices],vals,color=['#777777','#285ea8','#6b8d63','#996d6b'])
    for bar,(_,arm),v in zip(bars,choices,vals):
        m=sets['events'][arm];axes[1].text(v+.06,bar.get_y()+bar.get_height()/2,f"{v}/69; {m['false_per_hour']:.2f} báo/giờ",va='center',fontsize=9)
    axes[1].set(xlim=(0,4.2),xlabel='Sự kiện bắt được trước 5–10 giây',title='Nhãn nhắm mắt do máy — chưa xác nhận người')
    axes[1].invert_yaxis()
    for ax in axes:ax.grid(alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Kết quả phát triển: tách thông tin của thầy và lợi ích truyền sang camera',fontsize=13)
    fig.savefig(OUT/'ket_qua_tong_hop.png',dpi=170);fig.savefig(OUT/'ket_qua_tong_hop.svg');plt.close(fig)
    import sklearn,scipy,pyedflib
    code=Path(__file__).parent
    dump(OUT/'code_and_runtime_manifest.json',dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,pyedflib=pyedflib.__version__,
        seed=SEED,alpha=ALPHA,code_sha256={str(p):sha(p) for p in sorted(code.glob('*')) if p.is_file()},
        result_sha256={str(OUT/folder/'results.json'):sha(OUT/folder/'results.json') for folder in sets},comparison_rows=len(rows),
        note='Final source bundle. Followups registered after primary results; this does not claim all hypotheses were preregistered before any observation.'))
    print('report part1, tables and plot written',len(rows))
if __name__=='__main__':main()
