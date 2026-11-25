"""Build new Vietnamese report from measured artifacts; never touch report 06."""
import collections
import csv
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import ROOT,OUT,save_json,save_csv
from sequence_features import DEST,SCFG


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    summary=read(DEST/'training/summary.json');models=summary['models']
    prepared=read(DEST/'prepare_summary.json');results=read(DEST/'training/results.json')
    deployment=read(DEST/'deployment/results.json');people=read(DEST/'training/per_subject.json')
    meta=read(DEST/'windows.json');rejected=read(DEST/'rejected_windows.json')
    original=read(OUT/'training/summary.json')['models']
    audits=[read(p) for p in (DEST/'sessions').glob('*/audit.json')]
    payloads={p.parent.name:read(p) for p in (DEST/'sessions').glob('*/features.json')}
    rejected_counts=collections.Counter(r['reason'] for r in rejected)
    duration=sum(p['meta']['duration_s'] for p in payloads.values())
    tail=duration-(len(meta)+len(rejected))*30
    lines=['| Phương án | Macro-F1 trung bình ± độ lệch chuẩn | Độ đúng cân bằng | Nhận ra cao | Nhầm thấp → cao | Số kết quả |',
           '|---|---:|---:|---:|---:|---:|']
    for name in ['majority','B_seq','A_seq','C_seq']:
        m=models[name]
        lines.append(f"| {name} | {m['macro_f1']['mean']:.3f} ± {m['macro_f1']['std']:.3f} | {m['balanced_accuracy']['mean']*100:.1f}% | {m['high_recall']['mean']*100:.1f}% | {m['false_alarm_rate']['mean']*100:.1f}% | {m['macro_f1']['n']} |")
    metrics_table='\n'.join(lines)
    lines=['| Lượt | Seed | Mô hình | Ngưỡng | Macro-F1 | Cân bằng | Nhận ra cao | Nhầm thấp → cao | Đúng thấp, nhầm cao; bỏ sót, đúng cao |',
        '|---:|---:|---|---:|---:|---:|---:|---:|---|']
    for r in results:
        if r['model'] in ('A_seq','C_seq'):
            cm=r['confusion_matrix']
            lines.append(f"| {r['fold']} | {r['seed']} | {r['model']} | {r['threshold']:.1f} | {r['macro_f1']:.3f} | {100*r['balanced_accuracy']:.1f}% | {100*r['high_recall']:.1f}% | {100*r['false_alarm_rate']:.1f}% | {cm[0][0]}, {cm[0][1]}; {cm[1][0]}, {cm[1][1]} |")
    run_table='\n'.join(lines)
    lines=['| Người | Đoạn thấp / cao | A_seq nhận ra cao | C_seq nhận ra cao | A_seq nhầm thấp → cao | C_seq nhầm thấp → cao |',
           '|---:|---:|---:|---:|---:|---:|']
    personrows=[]
    def pm(name,subject,k):
        values=[r[k] for r in people if r['model']==name and r['subject']==subject and r[k] is not None]
        return float(np.mean(values)) if values else None
    def pct(v):return '—' if v is None else f'{100*v:.1f}%'
    for subject in sorted(set(m['subject'] for m in meta)):
        low=sum(m['subject']==subject and m['label']==0 for m in meta)
        high=sum(m['subject']==subject and m['label']==1 for m in meta)
        vals=[pm(n,subject,k) for k in ['high_recall','false_alarm_rate'] for n in ['A_seq','C_seq']]
        lines.append(f"| {subject} | {low} / {high} | "+' | '.join(pct(v) for v in vals)+' |')
        personrows.append(dict(subject=subject,low_windows=low,high_windows=high,
            A_high_recall=vals[0],C_high_recall=vals[1],A_false_alarm=vals[2],C_false_alarm=vals[3]))
    person_table='\n'.join(lines);save_csv(DEST/'training/per_subject_seed_mean.csv',personrows)
    lines=['| Phiên | KSS | Mẫu có tỷ lệ hình học / tổng | Góc đầu qua điều kiện vẽ / tổng | Giữ đoạn | Loại đoạn |',
           '|---|---:|---:|---:|---:|---:|']
    for a in sorted(audits,key=lambda a:(a['subject'],int(a['key'].split('-')[1]))):
        key=a['key'];kept=sum(r['key']==key for r in meta);bad=sum(r['key']==key for r in rejected)
        lines.append(f"| {key} | {a['kss']} | {a['valid_geometry']} / {a['sampled_points']} | {a['valid_pose']} / {a['sampled_points']} | {kept} | {bad} |")
    session_table='\n'.join(lines)
    lines=['| Mô hình | Tham số | ONNX (byte) | ESP-DL (byte) | Trung vị / p95 CPU (ms) | Sai khác xác suất ONNX lớn nhất |',
           '|---|---:|---:|---:|---:|---:|']
    for d in deployment:
        lines.append(f"| {d['model']} | {d['parameters']} | {d['onnx_bytes']} | {d.get('espdl_bytes','chưa xuất')} | {d['cpu_timing_ms']['median']:.3f} / {d['cpu_timing_ms']['p95']:.3f} | {d['onnx_max_probability_abs_diff']:.2g} |")
    deploy_table='\n'.join(lines)
    labels=[f"{r['fold']}/{r['seed']}" for r in results if r['model']=='A_seq']
    fig,axs=plt.subplots(1,2,figsize=(12,4.4))
    for name,color in [('A_seq','#187fa0'),('C_seq','#b65a28')]:
        rr=[r for r in results if r['model']==name]
        axs[0].plot(labels,[r['balanced_accuracy'] for r in rr],'o-',label=name,color=color)
    axs[0].axhline(.5,color='gray',ls='--',label='Luôn đoán một lớp (0,50)')
    axs[0].set(ylabel='Độ đúng cân bằng',xlabel='Lượt chia người / seed',ylim=(0,1));axs[0].legend(fontsize=8)
    paired=summary['paired_C_minus_A'];delta=[r['delta_macro_f1'] for r in paired]
    axs[1].bar(labels,delta,color='#187fa0');axs[1].axhline(0,color='gray')
    axs[1].set(ylabel='Macro-F1(C_seq) − Macro-F1(A_seq)',xlabel='Cặp chạy cùng điều kiện',ylim=(-.005,.025))
    fig.suptitle('Đánh giá thăm dò DROZY: 486 đoạn 30 giây không chồng nhau')
    fig.tight_layout();fig.savefig(DEST/'sequence_results.png',dpi=160);plt.close(fig)
    improved=sum(v>1e-12 for v in delta);equal=sum(abs(v)<=1e-12 for v in delta)
    text=f'''# Thí nghiệm mở rộng: chuỗi độ mở mắt, EEG hướng dẫn và giới hạn trên ESP32-P4

Ngày thực hiện: **26/10/2026**, giờ Asia/Bangkok. Báo cáo mới; [kết luận cũ 06](06_ket_luan.md) và kết quả cũ được giữ nguyên.

## 1. Đọc trước: kết quả và việc cần làm ngay

- **Đã làm:** kiểm lại tệp đặc trưng cũ; trích các số mô tả mắt, miệng và ước lượng góc đầu từ điểm mặt tự động của DROZY; tạo [bản xem đồ thị ngoại tuyến](../outputs/sequence_extension/feature_timeline.html); huấn luyện và so sánh hai mạng đọc chuỗi trên **14 người, 28 phiên, 486 đoạn 30 giây**.
- **Phạm vi thực sự đã học:** chỉ hai tỷ lệ mở mắt. Đã thấy tay che miệng trong ảnh kiểm tra, trong khi điểm miệng vẫn có số; chưa xác nhận góc đầu 3D đúng. Vì vậy miệng và góc đầu chỉ để xem, chưa dùng làm đầu vào học. Không gọi đây là kết quả của mô hình mắt + miệng + đầu hoàn chỉnh.
- **Chưa thấy phương án hiện tại đủ hữu ích cho cảnh báo:** A_seq (camera chỉ học từ nhãn) đạt **45,1%**, C_seq (camera học thêm gợi ý điện não đồ) đạt **45,7% độ đúng cân bằng**, tức trung bình tỷ lệ nhận đúng nhóm thấp và nhóm cao. Mốc luôn đoán một lớp là **50%**. Đầu vào nhỏ và mạng nhỏ chưa mang lại chất lượng cần thiết.
- **EEG — điện não đồ, tín hiệu điện đo ở da đầu — chỉ giúp rất ít trong lượt thử này:** C_seq tăng trung bình **{np.mean(delta):.4f} Macro-F1**, là điểm tổng hợp cân đối kết quả của hai nhóm, thang 0–1, cao hơn tốt hơn; phần 7 giải thích cách tính. Tốt hơn ở **{improved}/6 cặp**, bằng ở **{equal}/6 cặp**. Chưa đủ bằng chứng về lợi ích ổn định hoặc có ý nghĩa thực tế. EEG không phải đáp án đúng mặc định.
- **Đã xuất và mô phỏng mô hình trên máy tính; chưa đo trên P4.** Chưa xác nhận bo ESP32-P4/camera kết nối, chưa có `idf.py` trong đường dẫn lệnh. Không có số tốc độ hoặc bộ nhớ P4 để công bố.
- **Việc quan trọng nhất tiếp theo:** kiểm định chất lượng điểm mắt trên ảnh/video có nhãn mở–đóng mắt riêng và che khuất; sửa khâu không đạt trước khi mở rộng mô hình. Chưa chọn mô hình này làm hệ thống cảnh báo. Không tự thu thêm người trong lượt làm này.

Mở [đồ thị](../outputs/sequence_extension/feature_timeline.html) bằng trình duyệt; chọn phiên **1-1**, nhập bắt đầu **60**, chọn khoảng xem **30 giây** để xem khoảng **60–90 giây**. Trang không cần mạng; giữ thư mục `viewer_data` cạnh tệp HTML. [Ảnh chụp bản đã mở và kiểm tra](../outputs/sequence_extension/viewer_verified_60_90s.png).

**Cập nhật trang xem ngày 30/10/2026:** trang có đủ **36 phiên có dữ liệu**, gồm **5 phiên KSS = 6**; có sóng điện áp gốc của mọi kênh EEG, bốn dải delta/theta/alpha/beta và phần xem riêng các tín hiệu mắt, cơ, tim, sự kiện. Kênh Oz chỉ có ở 1-1 và 2-1. Bốn phiên ghép thời gian chưa chắc giữ EEG theo đồng hồ EDF riêng, không coi là đã đồng bộ camera. Đây là mở rộng để xem dữ liệu; kết quả học trong báo cáo vẫn dựa trên 28 phiên.

## 2. Bài toán, nhãn và sơ đồ luồng dữ liệu

**KSS — Karolinska Sleepiness Scale** là thang tự đánh giá buồn ngủ từ 1 đến 9. Trong phép thử này, KSS 1–5 → thấp (0), 7–9 → cao (1); KSS 6 không dùng. Nhãn của DROZY theo **cả phiên**, không phải từng giây, từng lần nhắm mắt, ngáp hoặc ngủ rất ngắn. EEG B cũng học nhãn KSS này, nên không trở thành đáp án sinh lý độc lập.

```mermaid
flowchart LR
    V[Video hồng ngoại trong DROZY] --> L[Điểm mặt tự động có sẵn]
    L --> G[Hai tỷ lệ mở mắt + dấu thiếu]
    G --> S[Chuỗi 150 thời điểm trong 30 giây]
    S --> A[A_seq học từ KSS]
    S --> C[C_seq học từ KSS và gợi ý EEG]
    E[EEG đồng bộ bằng Cam-Sync] --> F[Sáu đoạn 5 giây thành đặc trưng 30 giây]
    F --> B[B học trên những người học khác]
    B --> H[Điểm hướng dẫn ngoài nhóm học của thầy]
    H --> C
```

Sơ đồ trên mô tả **lúc học**. Khi sử dụng dự kiến:

```mermaid
flowchart LR
    V[Camera thật] --> D[Bộ tìm mặt và điểm mặt cần triển khai]
    D --> G[Tính hai tỷ lệ mắt và dấu thiếu]
    G --> S[Giữ lịch sử 30 giây, kiểm đủ dữ liệu]
    S --> M[A_seq hoặc C_seq chỉ nhận camera]
    M --> P[Dự đoán nhóm KSS thấp hoặc cao]
```

Khâu tìm mặt thật chưa chạy trong thí nghiệm mới: **dùng `annotations-auto` của DROZY**, là chuỗi 68 điểm theo từng khung hình. `annotations-manual` là các mẫu đánh dấu thủ công theo người; không thay thế chuỗi tự động và không được dùng để học/đánh giá lần này. **PFLD** là một loại mạng định vị điểm mặt; chưa chạy PFLD hay bộ tìm mặt trên P4 ở đây.

## 3. Kiểm lại hiện trạng, dữ liệu dùng và dữ liệu loại

Đã đọc README, cấu hình và mã chuẩn bị/học/xuất của dự án; báo cáo 01–06; bảng phiên, cách chia người, kết quả cũ; README DROZY và hướng dẫn triển khai. [Kiểm tra tệp cũ](../outputs/sequence_extension/legacy_audit.json) xác nhận đủ bốn tệp được nhắc trong yêu cầu.

Tệp cũ đúng nguồn điểm mặt và công thức: tính lại tỷ lệ mắt/miệng chênh lớn nhất khoảng **0,0000005**, phù hợp việc lưu làm tròn 6 chữ số; EEG lệch lớn nhất khoảng **0,0000067 điểm phần trăm**. JSON và CSV cũ khớp nhau. Tuy nhiên **76/3.000 mẫu cũ chọn ảnh có dấu thời gian sau thời điểm yêu cầu**. Thí nghiệm mới sửa bằng cách chỉ lấy ảnh cuối cùng ở quá khứ/hiện tại. Không ghi đè những tệp cũ này.

| Nội dung | Số lượng / cách hiểu |
|---|---|
| Vị trí người × phiên | 42 vị trí = 14 người × 3 phiên dự kiến. |
| Có dữ liệu gốc | 36 phiên; 6 vị trí thiếu. |
| Đủ điều kiện từ kiểm tra gốc | 28 phiên, 14 người. |
| Mẫu camera yêu cầu trên lưới 5 Hz | {prepared['sampled_points']:,}; Hz nghĩa là số lần lấy mẫu trong một giây. |
| Mẫu tính được cả ba tỷ lệ hình học | {prepared['geometry_valid']:,}/{prepared['sampled_points']:,} = {100*prepared['geometry_valid']/prepared['sampled_points']:.2f}%. Chỉ là có số qua điều kiện kỹ thuật, chưa chứng minh điểm mặt chính xác. |
| Mẫu góc đầu được phép vẽ | {prepared['valid_pose']:,}/{prepared['sampled_points']:,} = {100*prepared['valid_pose']/prepared['sampled_points']:.2f}%. Không phải tỷ lệ góc đúng. |
| Đoạn 30 giây có thể xét | {len(meta)+len(rejected)} đoạn, không chồng nhau. |
| Bị loại trong số đoạn đã xét | {len(rejected)}: {rejected_counts['incomplete_six_eeg_blocks']} thiếu đủ sáu đoạn EEG; {rejected_counts['camera_coverage_below_90pct']} không đạt tỷ lệ ảnh hợp lệ; {rejected_counts['camera_missing_run_over_1s']} có chuỗi thiếu dài hơn 1 giây. |
| Đoạn giữ dùng cho mọi mô hình | {len(meta)} = {prepared['low_windows']} thấp + {prepared['high_windows']} cao. Mỗi đoạn 30 giây. |
| Thời lượng của các đoạn giữ | {len(meta)*30:,} giây = {len(meta)/2:.1f} phút. |

Tổng thời lượng theo mốc cuối của 28 phiên là **{duration:.3f} giây**. Các phần cuối chưa tròn cửa sổ 30 giây cộng lại **{tail:.3f} giây** không thành ứng viên, không nằm trong 48 đoạn bị loại. Hai phiên kết thúc đúng 600 giây có 20 ứng viên; 26 phiên còn lại kết thúc hơi trước 600 giây nên chỉ có 19 ứng viên theo quy tắc bảo thủ đang dùng. Không thêm thời gian giả để làm đủ đoạn cuối. Đầu phiên chưa có đủ 30 giây thì không dự đoán; mọi đoạn [0,30] trong 28 phiên bị loại vì ranh giới EEG tương ứng không đủ.

Sáu vị trí thiếu: **7-1, 9-1, 10-2, 12-2, 12-3, 13-3**. Bốn phiên đồng bộ không chắc: **4-2, 5-3, 6-3, 8-2**. Các phiên có dữ liệu nhưng không đạt KSS hai nhóm: **1-2, 2-3, 8-2, 9-2, 13-1**. Phiên 8-2 thuộc cả hai nhóm loại; không cộng trùng. Chi tiết: [phiên bị loại](../outputs/sequence_extension/excluded_sessions.csv), [đoạn bị loại và lý do](../outputs/sequence_extension/rejected_windows.csv), [đoạn giữ](../outputs/sequence_extension/windows.csv).

{session_table}

## 4. Các đặc trưng được tính thế nào và có đáng tin đến đâu?

Điểm `p[i] = (x, y)` tính bằng **pixel — điểm ảnh**; góc trên trái ảnh là (0,0), x tăng sang phải, y tăng xuống dưới. Chỉ số điểm dưới đây **bắt đầu từ 0**, không từ 1. `d(i,j)` là khoảng cách Euclid, tức độ dài đường thẳng giữa hai điểm.

| Số đo | Công thức | Đơn vị / chiều | Dùng trong mô hình? |
|---|---|---|---|
| EAR trái — Eye Aspect Ratio, tỷ lệ mở mắt trái của người được quay | `[d(43,47)+d(44,46)] / [2×d(42,45)]` | Không đơn vị; tăng nghĩa là khoảng mở theo chiều dọc lớn hơn so với bề ngang. Nhìn chính diện, mắt trái của người nằm bên phải ảnh. | Có. |
| EAR phải | `[d(37,41)+d(38,40)] / [2×d(36,39)]` | Cùng cách hiểu với mắt trái. | Có. |
| MAR — Mouth Aspect Ratio, tỷ lệ mở bên trong miệng | `[d(61,67)+d(62,66)+d(63,65)] / [3×d(60,64)]` | Không đơn vị; tăng nghĩa là khoảng mở bên trong miệng lớn hơn so với bề ngang. Không có một định nghĩa MAR chung duy nhất; đây là công thức cụ thể của phép thử. | Chỉ vẽ. |
| Pitch / yaw / roll — góc cúi-ngửa / quay / nghiêng | Khớp sáu điểm 2D bằng `solvePnP`, rồi phân rã ma trận quay thành các góc. | Độ, là ước lượng dựa trên khuôn mặt 3D mẫu và thông số camera. | Chỉ vẽ. |

Góc đầu dùng các điểm **[30,8,36,45,48,54]**: mũi, cằm, hai khóe mắt ngoài, hai khóe miệng. Điểm 3D mẫu lần lượt là `(0,0,0), (0,330,65), (-225,-170,135), (225,-170,135), (-150,150,125), (150,150,125)`, theo một thang chiều dài giả định chung, không phải đo mặt từng người. Dùng ma trận nội tại/tham số méo trong `kinect-intrinsics.yaml` của DROZY.

Quy ước trục camera là **X sang phải ảnh, Y xuống dưới, Z ra phía trước camera**. Ma trận quay được diễn giải `R = Rz(roll) × Ry(yaw) × Rx(pitch)`; dấu dương theo quy tắc bàn tay phải quanh từng trục. Gần chính diện và với khuôn mặt mẫu này: pitch dương hướng mũi xuống, yaw dương hướng mũi sang trái ảnh, roll dương theo chiều kim đồng hồ trên ảnh. Đây là quy ước toán học của mô hình mẫu; chưa được kiểm định thành góc sinh lý chính xác trên người thật. Không dùng dấu này để tự gắn nhãn gật đầu/ngủ.

Theo [tài liệu OpenCV về solvePnP](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html), phép khớp tìm phép quay/tịnh tiến làm nhỏ sai số chiếu các điểm 3D trở lại ảnh. **Sai số chiếu lại nhỏ không chứng minh góc thật đúng.** Điều kiện vẽ của lần thử là sai số căn trung bình bình phương không quá 5 pixel, góc tuyệt đối không quá 85°, nghiệm nằm trước camera. Đây là điều kiện lọc hiển thị tự đặt, chưa phải ngưỡng chất lượng đã được xác minh.

**Thiếu dữ liệu:** chọn ảnh cuối cùng có dấu thời gian ≤ thời điểm yêu cầu. Nếu ảnh cũ hơn 0,10 giây thì đánh dấu thiếu. Điểm không hữu hạn, ngoài ảnh, bề ngang gần bằng 0 hoặc tỷ lệ ngoài [0;1,5] cũng làm số đo liên quan không hợp lệ. Giới hạn [0;1,5] chỉ chặn lỗi hình học rõ ràng, không phân loại mở/nhắm mắt. CSV lưu thời điểm yêu cầu, ảnh thực tế, chỉ số khung hình, tuổi ảnh, trạng thái thời gian và trạng thái hình học. Giá trị thiếu để trống/`null`, không điền 0 để giả làm mắt nhắm.

**Điều có thể làm số đo sai:** điểm mặt lệch, nhòe ảnh, phản xạ kính, tay/tóc che, mặt quay mạnh và phép chiếu ảnh. Tỷ lệ không có đơn vị vẫn có thể thay đổi vì phối cảnh; chúng không tự bất biến với mọi góc quay 3D. Không có thông tin con ngươi/mống mắt phù hợp nên không tạo đặc trưng hướng nhìn.

**Kiểm tra ảnh trước khi học:** đã mở năm ảnh phiên 1-1 gồm bình thường, EAR nhỏ nhất/lớn nhất, MAR lớn nhất và ảnh trước khoảng thiếu. Điểm mắt/miệng nhìn hợp vị trí ở những ảnh này; riêng ảnh “missing_previous_context” chỉ là ảnh trước đó, không phải ảnh tại lúc mất. Sau đó đã xem hai bảng ghép cực trị của 28 phiên: [mắt nhỏ nhất](../outputs/sequence_extension/eye_min_all_sessions.png), [miệng lớn nhất](../outputs/sequence_extension/mouth_max_all_sessions.png). Đã thấy tay che miệng ở một số phiên như 11-2, 14-2, 6-2, 8-3 trong khi vẫn có điểm. Vì thế **loại MAR khỏi đầu vào học trên toàn bộ dữ liệu**, thay vì cố sửa từng đoạn bằng nhãn sự kiện chưa có. Quyết định này được lưu [trước khi học](../outputs/sequence_extension/scope_review_before_training.json).

Góc đầu cũng không ổn định về tỷ lệ được phép vẽ: ví dụ 11-1 chỉ có 85/{payloads['11-1']['camera'].__len__()} mẫu qua điều kiện, 3-2 có 101/{payloads['3-2']['camera'].__len__()}. Chưa biết bao nhiêu do khuôn mặt mẫu, nghiệm quay hay điểm thực bị sai. **Không khẳng định đã đo đầu đủ ổn định.** Điểm mắt qua kiểm tra ảnh giới hạn và điều kiện kỹ thuật đủ để làm phép thử thăm dò; chưa xác nhận độ chính xác mở–đóng mắt trên toàn bộ video.

## 5. Cách đọc đồ thị bằng số thật

Trong [bản xem](../outputs/sequence_extension/feature_timeline.html), camera dùng **giây từ đầu phiên theo dấu thời gian gốc**, không theo nhịp phát MP4. EEG được quy về trục camera chỉ khi phiên qua kiểm tra ghép thời gian; bốn phiên chưa chắc dùng đồng hồ EEG riêng và có ghi chú rõ. Trục dọc camera là EAR, MAR không đơn vị và góc đầu theo độ. EAR, MAR, góc đầu và EEG được xếp liền trên một đồ thị với cùng vị trí trục thời gian. Mặc định chọn Fz và hai đường theta/alpha; các kênh khác vẫn chọn được, gồm lựa chọn tất cả kênh. EEG có ba chế độ: năng lượng theo dải tần, điện áp gốc theo µV (microvolt), và điện áp đã lọc 0,5–30 Hz để xem bản ghi. Đổi khoảng từ 1 đến 60 giây, tăng chiều cao ô EEG hoặc dùng nút Phóng vùng đồ thị để các hàng mặc định cùng nằm vừa màn hình laptop. Bấm vào đồ thị để giữ mốc và đọc camera/EEG cùng lúc.

Ví dụ phiên **1-1**, KSS 3, khoảng 60–90 giây:

| Mốc yêu cầu | Ảnh thực tế | EAR trái / phải | Ý nghĩa trực tiếp |
|---:|---:|---:|---|
| 60,0 s | 59,992 s | 0,460 / 0,448 | Hai tỷ lệ hình học tại ảnh đã chọn. |
| 70,0 s | 69,993 s | 0,489 / 0,463 | Tỷ lệ mắt trái lớn hơn tại 60 s; chưa phải kết luận trạng thái buồn ngủ. |
| 72,8 s | ảnh trước ở 72,557 s | Thiếu / thiếu | Ảnh cũ 0,243 s > 0,10 s; đồ thị ngắt, không điền bằng mắt nhắm. |
| 73,0 s | 72,992 s | 0,429 / 0,402 | Có lại số đo hợp lệ theo điều kiện kỹ thuật. |

Kênh EEG **Fz** là điện cực vùng trán giữa. Trên [70,75) giây, theta khoảng **15,30%**, alpha **7,64%** năng lượng 0,5–30 Hz. Trên [80,85), chúng là **18,42%** và **23,21%**. Đây là **hai phép tính trên hai đoạn 5 giây khác nhau**, không có 25 phép EEG độc lập trong mỗi đoạn chỉ vì camera được lấy ở 5 Hz. Đường đi ngang từng 5 giây; chỉ có số sau khi đoạn kết thúc. Thay đổi phổ EEG chưa xác nhận người đó buồn ngủ hơn; chưa lọc nhiễu chớp mắt/cơ chuyên sâu.

**Đồng bộ:** giữ quy tắc cũ `thời gian EEG = thời gian camera + offset`, trong đó offset là trung vị chênh giữa cạnh Cam-Sync và mốc ảnh. **Cam-Sync** là kênh đổi mức khi camera ghi ảnh trong **EDF — định dạng tệp tín hiệu sinh lý**. Đã đọc lại tín hiệu thực và tính lại offset trên cả 28 phiên; khớp giá trị cũ. Phiên 1-1 offset **−0,0044375 s**: đoạn camera [70,75) ghép EEG [69,9955625;74,9955625). Tín hiệu có 512 mẫu/giây nên khi lấy chỉ số có sai số làm tròn tối đa nửa mẫu, khoảng 0,000977 s.

Giữ nguyên giới hạn đồng bộ cũ: ghép cạnh gần nhất cho thấy nhất quán, chưa chứng minh đồng bộ tuyệt đối hoặc loại hết nguy cơ ghép nhầm chu kỳ. Không dùng thời gian phát MP4 thay cho dấu thời gian gốc. Tần suất 5 ảnh/giây có thể bỏ lỡ chớp mắt nhanh; cửa sổ 30 giây không tự bảo đảm phát hiện sớm.

## 6. Tạo chuỗi, học mô hình và dùng EEG đúng vai trò

**Nhóm học (train)** điều chỉnh các tham số của mô hình. **Nhóm chọn cấu hình (validation)** chọn bản đã học và ngưỡng quyết định. **Nhóm kiểm tra cuối (test)** chấm kết quả sau các lựa chọn đó. **Lượt chia (fold)** là một lần sắp người vào ba nhóm này. Giữ nguyên danh sách người của ba lượt cũ, chỉ tính lại chỉ số đoạn mới; tất cả phiên của một người ở cùng một nhóm trong mỗi lượt.

**Đây là kết quả thăm dò trên bộ dữ liệu và các nhóm kiểm tra đã được xem ở nghiên cứu trước, không phải một đánh giá độc lập hoàn toàn mới.** Kiểm tra ảnh có thể bao gồm người từng là test cũ; do vậy càng không thể gọi đây là nhóm chưa từng được dùng. Chốt phạm vi mắt, kiến trúc và quy tắc trước khi học/đọc điểm mới; không sửa chúng theo kết quả mới.

Mỗi đoạn 30 giây có `30 × 5 = 150` thời điểm yêu cầu: với đoạn (30,60] là 30,2; 30,4; …; 60,0 giây. Cửa sổ không chồng nhau, bước 30 giây. Chỉ giữ khi từng đặc trưng có ít nhất 90% mẫu hợp lệ, không có chuỗi thiếu liên tục dài hơn 1 giây và đủ sáu đoạn EEG để A/C/B được so cùng dữ liệu. Các điều kiện EEG ở đây là để so sánh có cặp; hệ thống camera khi chạy thật không có EEG và không cần chờ EEG.

**Chuẩn hóa** là đưa các đặc trưng về thang phù hợp: `z = (EAR − trung bình nhóm học) / độ lệch chuẩn nhóm học`. Chỉ dùng các mẫu hữu hạn trong những đoạn của nhóm học; không dùng nhóm chọn cấu hình/kiểm tra. Mẫu thiếu được điền bằng trung bình nhóm học để z = 0, **đồng thời** bật kênh đánh dấu thiếu = 1. Mẫu đo thật đúng bằng trung bình có z = 0 nhưng đánh dấu thiếu = 0, nên hai trường hợp phân biệt được. Không nội suy bằng ảnh tương lai.

Đầu vào là một **khối số (tensor)** có dạng **[số đoạn, 4 kênh, 150 thời điểm]**: EAR trái, EAR phải, dấu thiếu trái, dấu thiếu phải. Thứ tự thời gian từ cũ đến mới. Mạng **1D-CNN — mạng tích chập một chiều theo thời gian** gồm hai tầng tích chập 4→8→16 kênh, mỗi bộ lọc dài 5 vị trí, bước 2; hàm ReLU giữ phần dương; lấy trung bình theo thời gian và một tầng tuyến tính ra hai điểm thấp/cao. Có **858 tham số**, là các số được học. Mạng học mẫu cục bộ rồi tổng hợp; không mặc định nhớ được mọi quan hệ dài trong 30 giây. Không bổ sung kiến trúc khác hoặc dò nhiều mạng sau khi thấy điểm kiểm tra.

Mỗi A_seq/C_seq chạy **12 vòng học (epoch)**, nhóm xử lý mỗi lần tối đa 64 đoạn, tốc độ điều chỉnh tham số 0,001. Dùng hai **seed 11 và 29 — số điều khiển các lựa chọn ngẫu nhiên để có thể chạy lại**. Từng cặp A/C có cùng khởi tạo, thứ tự nhóm đoạn khi học, dữ liệu, trọng số cân bằng lớp và ngân sách học; đã so mã nhận diện trạng thái ban đầu và thứ tự xử lý.

**Loss — hàm phạt sai số lúc học** ở đây là cross-entropy, đo mức lệch giữa phân bố điểm dự đoán và mục tiêu mềm, với trọng số lớp tính từ nhóm học. Mỗi mô hình chạy đủ 12 vòng; chọn bản lưu/ngưỡng bằng Macro-F1 của nhóm chọn cấu hình, hòa thì xét độ đúng cân bằng. Các ngưỡng ứng viên 0,3; 0,4; 0,5; 0,6; 0,7 được giữ như thí nghiệm cũ. Không chọn lại theo điểm kiểm tra.

**B_seq — thầy EEG:** dùng cùng 5 kênh Fz, Cz, C3, C4, Pz và hàm phổ của chương trình cũ. Trong từng đoạn 5 giây, **Welch** ước lượng mức năng lượng theo tần số bằng các đoạn con 2 giây. Mỗi kênh có log năng lượng tương đối delta 0,5–4 Hz, theta 4–8 Hz, alpha 8–13 Hz, beta 13–30 Hz và log năng lượng tổng 0,5–30 Hz: 5 × 5 = 25 số. Dấu log là logarit tự nhiên; đầu vào phổ dùng đơn vị microvolt (µV), năng lượng tổng theo µV² trước phép log.

Đối với cửa sổ 30 giây, **lấy trung bình 25 số của đủ sáu đoạn 5 giây liên tiếp**. Đây là trung bình các số đã lấy log, không phải lấy một điểm 5 giây đại diện cả 30 giây, và không hoàn toàn giống tính lại phổ trên đoạn 30 giây. B_seq là chuẩn hóa + hồi quy logistic, một bộ phân loại biến đặc trưng thành điểm thấp/cao. Độ điều chuẩn chọn trong [0,1;1;10] bằng nhóm chọn cấu hình.

**OOF — out-of-fold, dự đoán cho người được giữ ngoài nhóm học của thầy:** trong mỗi nhóm học, chia tiếp theo người thành tối đa ba nhóm. B chỉ học người ở hai nhóm, rồi tạo điểm cho người ở nhóm còn lại. Chuẩn hóa EEG của từng thầy cũng chỉ tính trên những người nó học. Không có người validation/test trong thầy OOF. Danh sách người/chỉ số đoạn được lưu trong [hồ sơ OOF](../outputs/sequence_extension/training/teacher_oof_fold0.json). Nếu thầy chỉ có một lớp, code dùng hằng số theo nhãn nhóm học và ghi rõ; không giả tín hiệu EEG.

**Truyền kiến thức (knowledge distillation)** là cho một mô hình học thêm gợi ý của mô hình khác. A_seq dùng mục tiêu = nhãn KSS. C_seq dùng `0,7 × nhãn + 0,3 × điểm EEG OOF`, chỉ ở nhóm học. Ví dụ nhãn cao = 1, EEG cho 0,6 thì mục tiêu = 0,88. **Trọng số 0,3 là lựa chọn thí nghiệm kế thừa, không phải chân lý và chưa được tối ưu cho dữ liệu này.**

Khi chấm A_seq/C_seq, hàm dự đoán chỉ nhận tensor camera; không đọc EEG kiểm tra hoặc điểm B kiểm tra. B_seq được chấm EEG riêng để biết chất lượng thầy, không cấp kết quả đó vào C_seq. Kiểm tra mã và giao diện đầu vào đã xác nhận phân biệt này. Các điểm xác suất chưa được xác minh là rủi ro thực tế đã hiệu chuẩn.

## 7. Kết quả và ý nghĩa thực tế

**Macro-F1:** tính F1 riêng cho thấp và cao rồi lấy trung bình; F1 kết hợp mức tìm được mẫu và mức đúng của dự đoán một lớp. Điểm 0–1, cao hơn tốt hơn; 0,361 không có nghĩa đúng 36,1% tất cả đoạn. **Độ đúng cân bằng (balanced accuracy):** trung bình tỷ lệ nhận đúng thấp và nhận đúng cao. **Nhận ra cao (recall):** số cao được tìm ra / tổng số cao. **Nhầm thấp → cao:** số thấp bị gọi cao / tổng số thấp; chưa phải số lần còi báo mỗi giờ.

{metrics_table}

Các con số là **trung bình của chỉ số từng lượt/seed**, không phải gộp mọi dự đoán rồi tính lại. Độ lệch chuẩn mô tả độ dao động; không phải khoảng tin cậy hay mức đảm bảo cho người mới. Ba lượt × hai seed dùng cùng 14 người, không phải sáu bộ người độc lập.

Diễn giải trên nhóm kiểm tra của các lượt đã dùng: theo tỷ lệ trung bình, **trong 100 đoạn nhãn cao A_seq nhận ra khoảng 12, C_seq khoảng 13**; trong 100 đoạn thấp, A_seq nhầm khoảng 22, C_seq khoảng 21. B_seq riêng EEG nhận ra khoảng 54/100 cao, nhầm khoảng 34/100 thấp. KSS là nhãn phiên nên đây là mức khớp nhãn phiên trên các đoạn 30 giây.

![Kết quả từng cặp và chênh lệch](../outputs/sequence_extension/sequence_results.png)

{run_table}

**Quan sát:** lượt 0 và 2, cả hai seed và cả A/C đều đoán toàn bộ đoạn kiểm tra là thấp: recall cao = 0, nhầm thấp = 0, cân bằng = 50%. Lượt 1 có một số dự đoán cao nhưng sai nhiều, làm trung bình cân bằng xuống dưới 50%. Vì vậy mức “báo nhầm thấp” ở các lượt toàn thấp không phải dấu hiệu cảnh báo tốt. Chênh lệch EEG dương chỉ xuất hiện ở lượt 1; bốn cặp còn lại không đổi quyết định.

**Cách giải thích có thể phù hợp:** hai tỷ lệ mắt với mô hình/giai đoạn học này chưa biểu diễn đủ điều cần thiết để khái quát sang người khác; ngưỡng từ validation có thể khó áp dụng sang nhóm người khác. **Chưa đủ bằng chứng** tách riêng ảnh hưởng của điểm mặt, nhãn phiên, số đoạn học, kiến trúc, cách chọn ngưỡng hoặc EEG. Không kết luận C yếu vì EEG nhiễu khi chưa có phép kiểm nguyên nhân. Không kết luận mọi mô hình thời gian hoặc mọi cách dùng EEG đều không có ích.

### Theo từng người

Mỗi ô là trung bình hai seed của lượt mà người đó nằm ở nhóm kiểm tra; số đoạn thấp/cao đếm một lần. Dấu “—” nghĩa là người đó không có lớp tương ứng, không được đổi thành 0%. Macro-F1, ma trận đúng/sai và cả hai seed đầy đủ nằm trong [bảng từng người](../outputs/sequence_extension/training/per_subject.csv).

{person_table}

Chỉ 9/14 người có cả thấp và cao sau lọc. Trong tệp chi tiết, độ đúng cân bằng của người chỉ có một lớp chỉ tính lớp hiện diện; Macro-F1 vẫn cố định hai lớp nên không so đơn giản với người có cả hai lớp. Không dùng hàng một người làm chất lượng dân số.

### Đối chiếu phương án camera cũ

| Nội dung | A/C ảnh cũ | A_seq/C_seq lần này |
|---|---|---|
| Quan sát mỗi dự đoán | 5 giây, 5 ảnh mặt 32×32 | 30 giây, 150 cặp EAR + dấu thiếu |
| Số đoạn | 3.211 đoạn | 486 đoạn |
| Điểm mặt | Tự động có sẵn để cắt mặt | Tự động có sẵn để tính tỷ lệ mắt |
| Mạng | Tích chập 2D trên ảnh | Tích chập 1D trên chuỗi số |
| Macro-F1 A / C trung bình | {original['A']['macro_f1']['mean']:.3f} / {original['C']['macro_f1']['mean']:.3f} | {models['A_seq']['macro_f1']['mean']:.3f} / {models['C_seq']['macro_f1']['mean']:.3f} |
| Cân bằng A / C | {original['A']['balanced_accuracy']['mean']*100:.1f}% / {original['C']['balanced_accuracy']['mean']*100:.1f}% | {models['A_seq']['balanced_accuracy']['mean']*100:.1f}% / {models['C_seq']['balanced_accuracy']['mean']*100:.1f}% |

Danh sách người được giữ giống nhau, nhưng thời lượng, lượng/thông tin đầu vào, tập đoạn hợp lệ và số mẫu học đều khác. **Đây là đối chiếu mô tả, không phải phép so chỉ thay kiến trúc.** Không quy toàn bộ chênh lệch cho 1D-CNN hoặc cho khoảng 30 giây. Chưa chạy đối chứng ảnh cũ trên cùng các khoảng mới, cũng chưa có đối chứng đặc trưng tĩnh tương ứng. Không chạy lại quy trình cũ vì yêu cầu giữ nguyên và không cần nó để trả lời lợi ích EEG trong cặp mới.

## 8. Tài nguyên và đường triển khai ESP32-P4

**ONNX** là định dạng trao đổi mô hình; **ESP-DL** là thư viện chạy mạng trên chip Espressif; **ESP-PPQ** là công cụ chuyển đổi/lượng tử hóa cho hệ này. **Lượng tử hóa 8-bit** biểu diễn trọng số và các giá trị trung gian bằng 256 mức số, có thể tiết kiệm nhưng gây làm tròn/bão hòa. Đã dùng ESP-PPQ **1.3.11**, target `esp32p4`, `w8a8` nghĩa là trọng số/giá trị trung gian đều 8-bit.

Chọn cố định **lượt 0, seed 11**, theo quy tắc trước khi xuất, không chọn mô hình có điểm kiểm tra tốt nhất. Khi xuất, phép trung bình theo thời gian được biểu diễn bằng `GlobalAveragePool`, tương đương phép mean khi học. ONNX opset 18 dùng Conv, ReLU, GlobalAveragePool, Flatten, Gemm; đã kiểm cấu trúc và chạy ONNX Runtime trên **cả 486 đoạn thật** để đối chiếu đầu ra PyTorch. Đây là kiểm tương đương số học, không dùng điểm kiểm tra để sửa cấu hình.

Đã đối chiếu [bảng toán tử ESP-DL tại commit cố định](https://raw.githubusercontent.com/espressif/esp-dl/17e9abb1c59cd66b77b4bdb95587abcfafbb124a/operator_support_state.md) và gọi trình chuyển đổi thực. Bảng có hỗ trợ Conv 1D/2D, nhưng bản thân bảng không thay thế kiểm trên bo. Cách xuất và mô phỏng theo [hướng dẫn lượng tử hóa chính thức](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html); phiên bản môi trường thực được lưu riêng.

**CPU — bộ xử lý trung tâm** của máy tính — là nền tảng đo trong bảng sau; chưa phải chip P4.

{deploy_table}

**p95** là mức mà 95% thời gian trong 100 lần đo không vượt quá; đã chạy khởi động 10 lần. Các số thời gian trên là **CPU laptop Windows, PyTorch dùng số thực 32-bit (float32), 4 luồng, đầu vào đã sẵn sàng**; không gồm thu ảnh, tìm mặt, điểm mặt, tính đặc trưng, chuẩn hóa hay chờ 30 giây lịch sử. Không suy tốc độ P4 từ các số này.

Chọn thang số lượng tử (**calibration**) bằng **128 đoạn của nhóm học**, không dùng validation/test. Mô phỏng ESP-PPQ trên 178 đoạn kiểm tra của lượt 0: A_seq/C_seq đều giữ Macro-F1 0,373 và **0/178 quyết định đổi nhãn**. Lưu ý các bản này vốn đoán tất cả là thấp, nên không đổi nhãn không chứng minh mạng phân loại tốt. Sai lệch xác suất trung bình khoảng 0,0090 / 0,0079, lớn nhất khoảng 0,0186 / 0,0170 cho A/C.

### Dung lượng bộ đệm khác dung lượng tệp và bộ nhớ lúc chạy

| Thành phần | Phép tính / trạng thái |
|---|---|
| Hai chuỗi EAR số thực 32-bit | 150 × 2 × 4 = **1.200 byte**. |
| Dấu thiếu lưu kiểu bool, trạng thái có/không, một byte | 150 × 2 × 1 = **300 byte**. Hai phần trên cộng **1.500 byte**, chưa có dấu thời gian/trạng thái khung. |
| Tensor đầu vào thực tế của mạng ở máy tính | 1 × 4 × 150 × 4 = **2.400 byte**, vì cả dấu thiếu cũng đổi thành số thực 32-bit. Nếu giữ đồng thời với dữ liệu gốc thì cộng thêm phần gốc. |
| Tensor đầu vào số nguyên 8-bit (int8) khi cấp cho mô hình lượng tử | 1 × 150 × 4 × 1 = **600 byte**; không thay cho toàn bộ bộ đệm lịch sử và các bước tiền xử lý. |
| Tệp ONNX / ESP-DL | **4.676 / 6.688 byte** mỗi mô hình. `.espdl` có cả cấu trúc và cặp đầu vào–đầu ra kiểm tra, không bằng tham số × 1 byte. |
| Kết quả trung gian, vùng tính tạm, bộ cấp phát của thư viện | Chưa có số đo bộ nhớ làm việc cao nhất của mô hình trên P4. Không lấy dung lượng tệp làm số này. |
| Camera, bộ tìm mặt, bộ định vị điểm mặt, hệ điều hành, giao tiếp | Chưa triển khai/đo toàn bộ; chưa biết RAM cao nhất và tốc độ từng khâu. |

**RAM** là bộ nhớ làm việc khi chương trình chạy. “Bộ đệm chỉ 1.500 byte” không chứng minh toàn bộ hệ thống nhẹ. Mô hình đầu chuỗi nhỏ vẫn cần khâu ảnh và điểm mặt vốn chưa có trên P4 trong phép thử này.

Tệp [hợp đồng đầu vào–đầu ra C_seq](../outputs/sequence_extension/deployment/C_seq_inference_contract.json) ghi số chuẩn hóa, thứ tự kênh/thời gian, ngưỡng và thang lượng tử. ONNX nhận **NCT = số mẫu, kênh, thời gian**, shape [1,4,150]; tệp ESP-DL thực xuất có **NTC**, shape [1,150,4], exponent đầu vào −5. Không tráo hai cách sắp xếp. Với P4: `q = clip(round_half_to_even(z / 2^exponent), -128, 127)`; đây là làm tròn trường hợp đúng giữa về số chẵn, theo công cụ đích. Đầu ra cần đọc exponent riêng, đổi về số thực và softmax trước khi so ngưỡng; không so byte đầu ra trực tiếp với 0,6.

**Chưa đo trên P4.** Kiểm kê cổng chỉ thấy các cổng nối tiếp Bluetooth, chưa xác nhận P4; `idf.py` không có trong PATH. Không tự nạp vào một cổng đoán. Cần bo/camera xác định, ESP-IDF (bộ công cụ phát triển Espressif), ESP-DL tương thích và chương trình cho đúng bo. Tiếp theo: chạy cặp đầu vào–đầu ra chuẩn bằng chương trình ví dụ chính thức, đối chiếu PC/bo; đo bộ nhớ và thời gian riêng mạng; rồi mới nối camera → tìm mặt → điểm mặt → đặc trưng → chuỗi. [Hướng dẫn cụ thể cho chuỗi](../outputs/sequence_extension/deployment/README.md). Xuất được tệp chưa chứng minh hệ thống đã chạy được trên bo.

## 9. Kiểm tra đã chạy, bằng chứng và tái tạo

Đã chạy các kiểm tra công thức và bất biến hình học 2D; lấy ảnh quá khứ và khoảng thiếu; dựng lại từng chuỗi từ số đã xuất; sáu đoạn EEG đúng cửa sổ; làm tròn chỉ số EEG; nhóm người không giao nhau; số chuẩn hóa chỉ từ nhóm học; thầy OOF không học người đang hướng dẫn; A/C cùng khởi tạo/thứ tự xử lý/12 vòng; cùng tập chấm; hàm mạng chỉ có đầu vào camera; tính lại các chỉ số từ từng dự đoán; HTML chứa đúng dữ liệu đã xuất; mã nhận diện tệp cũ/dữ liệu nguồn không đổi. Một số kiểm tra hàm dùng hình học/số thời gian tự dựng để biết đáp án đúng; chúng **không đưa vào huấn luyện hoặc bảng chất lượng**.

[Kết quả kiểm tra mã](../outputs/sequence_extension/verification.json) và [mã kiểm tra](../sequence_verify.py) là bằng chứng theo phạm vi đã viết, không thay thế kiểm nhãn mắt hoặc thử người/camera mới. [Kiểm trình duyệt hiện tại](../outputs/sequence_extension/browser_verification.json) chạy Chromium trên tệp cục bộ: cả 36 phiên, ba chế độ EEG, các khoảng xem và nút điều khiển hoạt động. Toàn bộ 122.265.600 mẫu của 398 kênh ghi trong 36 tệp được kiểm tra khớp với EDF gốc sau giải nén trong trình duyệt; đây là tổng cả EEG và tín hiệu phụ. Mức điện áp hiển thị cũng được đối chiếu riêng. Bộ lọc hiển thị được đối chiếu riêng với SciPy trên toàn phiên, gồm Fz và Oz của 1-1, Cz của 1-3 và Fz của 8-2; khớp các mẫu trong kiểm tra. Lọc hai chiều này dùng cả dữ liệu tương lai, chỉ phục vụ xem ngoại tuyến và không thay đổi phép tính năng lượng hoặc đầu vào học. Khoảng camera thiếu thực ở 72,8 s vẫn giữ thiếu. Không có lỗi JavaScript hoặc yêu cầu mạng bên ngoài; đã xem ảnh chụp máy tính, kiểm tra các hàng mặc định cùng vừa màn hình 1366×768 và không tràn ngang trên màn hình rộng 390 điểm ảnh.

Đã dùng `.venv` của dự án: Python 3.12.10, PyTorch 2.13.0+cpu, NumPy 2.5.4, SciPy 1.17.1, scikit-learn 1.9.0, OpenCV 5.0.0, pyedflib 0.1.42, ONNX 1.17.0, ONNX Runtime 1.20.1, ESP-PPQ 1.3.11. Một số thư viện được kế thừa từ Python hệ thống; [môi trường](../outputs/sequence_extension/environment.json) lưu cả đường dẫn import thực. [Danh sách phiên bản](../outputs/sequence_extension/requirements-lock.txt) chỉ ghi trong thư mục mới.

Trong lần chạy đầu, phần ghi phiên bản môi trường lỗi vì tìm tên gói `opencv-python` trong khi OpenCV thực được cài dưới tên khác. Huấn luyện và toàn bộ dự đoán/bảng điểm đã lưu trước lỗi đó. Đã sửa thu phiên bản từ module thực và chạy lại **chỉ bước ghi môi trường**, không học lại hay thay tham số theo điểm. Không có thời gian tổng của lần học để báo chính xác (`elapsed_training_seconds = null`); thời gian học từng mạng vẫn có trong tệp `.pt`. Dấu cảnh báo của trình xuất qua PowerShell được ghi trong log; hai mô hình và kết quả mô phỏng đã tạo đủ, có kiểm tra độc lập.

Các tệp chính:

- [Cấu hình đã chốt](../outputs/sequence_extension/frozen_config.json), [cấu hình nguồn](../sequence_config.json), [nhật ký lệnh](../outputs/sequence_extension/run_history.json).
- [Mã trích đặc trưng](../sequence_features.py), [học và chấm](../sequence_train.py), [xuất mô hình](../sequence_export.py), [tạo đồ thị](../sequence_viewer.py), [tạo báo cáo này](../sequence_report.py).
- [Tổng hợp điểm](../outputs/sequence_extension/training/summary.json), [điểm từng lượt](../outputs/sequence_extension/training/results.csv), [dự đoán từng đoạn](../outputs/sequence_extension/training/predictions.csv), [chia người](../outputs/sequence_extension/training/splits.json).
- [Bảng chất lượng từng phiên](../outputs/sequence_extension/session_quality.csv); số từng khung và từng đoạn EEG trong `outputs/sequence_extension/sessions/<phiên>/camera_features.csv`, `eeg_features.csv`, `features.json`.
- [Kết quả chuyển đổi](../outputs/sequence_extension/deployment/results.json), [mã nhận diện tệp cũ](../outputs/sequence_extension/original_artifact_hashes.json), [nguồn tài liệu chính thức](../outputs/sequence_extension/sources.json).

Để tái tạo các bước máy tính trong PowerShell, không gọi `run.py all` cũ:

```powershell
Set-Location 'D:\\test_cam\\ir_eeg_poc'
& '.\\.venv\\Scripts\\python.exe' sequence_features.py pilot
# Mở ảnh pilot_overlays, rồi dùng quyết định kiểm tra đã lưu để cho phép mở rộng.
& '.\\.venv\\Scripts\\python.exe' sequence_features.py all
& '.\\.venv\\Scripts\\python.exe' sequence_train.py
& '.\\.venv\\Scripts\\python.exe' sequence_viewer.py
& '.\\.venv\\Scripts\\python.exe' sequence_export.py
& '.\\.venv\\Scripts\\python.exe' sequence_verify.py
& '.\\.venv\\Scripts\\python.exe' sequence_browser_check.py
& '.\\.venv\\Scripts\\python.exe' sequence_report.py
```

Các lệnh ghi lại **thư mục thí nghiệm mở rộng**, không ghi kết quả/báo cáo cũ. Muốn thay quy tắc/đầu vào sau nghiên cứu này cần một phiên thí nghiệm có thư mục/cấu hình riêng; không sửa điểm của lượt đã báo rồi gọi là phép kiểm tra mới. Nhánh `pilot` không tự xác nhận ảnh đúng; cần giữ bước xem ảnh. `pilot_review.json` và `scope_review_before_training.json` là quyết định thực đã dùng trong lần này.

## 10. Vấn đề tồn đọng và điều kiện đi tiếp

| Vấn đề | Bằng chứng hiện có | Ảnh hưởng đến kết luận | Cách kiểm tra hoặc khắc phục | Trạng thái đã làm/chưa làm |
|---|---|---|---|---|
| Điểm mắt chưa có nhãn đối chiếu từng ảnh | Đã xem ảnh bình thường/cực trị; tỷ lệ có số cao, nhưng chưa chấm sai số điểm hoặc mở/đóng mắt. | Chưa gọi EAR là phép đo nhắm mắt đã được kiểm định. | Chấm một tập ảnh/video có nhãn mắt và che khuất, đo lỗi theo người/góc/kính. Chưa đạt thì sửa điểm mặt. | Đã kiểm giới hạn; chưa kiểm định đầy đủ. |
| Tay che miệng nhưng vẫn có điểm | Thấy trên bảng ảnh cực trị; điều kiện hữu hạn không phát hiện được. | Không bảo đảm MAR phản ánh miệng thật; không được tự gán ngáp. | Thêm trạng thái che khuất/độ tin cậy có đối chiếu; chỉ đưa MAR vào học sau khi đạt. | Đã loại MAR khỏi đầu vào học; chưa sửa bộ điểm. |
| Góc đầu mẫu thiếu ổn định và chưa có góc thật | Chỉ {100*prepared['valid_pose']/prepared['sampled_points']:.1f}% mẫu qua điều kiện vẽ; vài phiên rất thấp. | Không kết luận góc đầu đủ đúng để dùng cảnh báo. | Đối chiếu hướng/góc thật ở tập kiểm riêng; kiểm nghiệm khớp 3D và hiệu chuẩn. | Chỉ vẽ ước lượng; chưa kiểm định. |
| Nhãn KSS theo phiên | Cùng một nhãn áp cho cả phiên. | Không đo được bắt đầu buồn ngủ hay độ trễ sự kiện. | Chốt bài toán KSS; nếu muốn sự kiện thì cần nhãn thời điểm riêng. | Đã giữ đúng nhãn; chưa có nhãn sự kiện. |
| Ít người và đã dùng lại nhóm kiểm tra | 14 người, 9 người có hai lớp, ba lượt cũ. | Kết quả thăm dò; chưa khái quát ra người/camera mới. | Chọn cách làm trên nhóm phát triển; đánh giá tiếp trên người mới giữ riêng khi có phép thu. | Đã ghi rõ; chưa có kiểm tra độc lập mới. |
| A_seq/C_seq phân biệt kém | Cân bằng 45,1% / 45,7%; 4/6 lần mỗi mạng đoán toàn thấp. | Chưa phù hợp cảnh báo, không lấy mạng nhỏ làm bằng chứng triển vọng chất lượng. | Kiểm đầu vào/nhãn trước; trên nhóm phát triển thêm đối chứng tĩnh và so tại cùng mức báo nhầm. | Đã đo; chưa xác định nguyên nhân. |
| EEG hướng dẫn có cải thiện rất nhỏ | Chỉ 2/6 cặp thay đổi tích cực; B_seq tự nó còn sai. | Chưa chứng minh lợi ích ổn định hoặc nguyên nhân của kết quả. | Đánh giá thầy/đồng bộ/nhiễu và cách kết hợp bằng thí nghiệm có kiểm soát trên dữ liệu phát triển. | Đã so cặp đúng; chưa kiểm nguyên nhân. |
| Đồng bộ chưa có mốc độc lập | Đã tính lại Cam-Sync, kế thừa cách ghép cạnh gần nhất. | Còn khả năng sai hệ thống/nhầm chu kỳ. | Kiểm đoạn đầu–giữa–cuối và mốc đồng bộ độc lập; nếu không chắc thì giữ loại phiên. | Đã tính lại; chưa chứng minh tuyệt đối. |
| Chưa biết lợi ích riêng của chuỗi so với ảnh cũ | Đầu vào, số đoạn, khoảng quan sát khác nhau. | Không quy chênh lệch cho kiến trúc. | So cùng các cửa sổ/người, thay từng yếu tố trên nhóm phát triển. | Đã đối chiếu mô tả; chưa có so sánh kiểm soát đó. |
| Chưa có detector/PFLD chạy trên camera thật | Điểm mặt đều có sẵn từ DROZY. | Chưa chứng minh đường ảnh → điểm trên P4. | Chọn/triển khai khâu ảnh phù hợp camera, đo chất lượng và chi phí từng khâu. | Chưa làm. |
| Chưa chạy/đo P4 | Có tệp ESP-DL và mô phỏng CPU; chưa xác nhận bo/toolchain. | Chưa biết tốc độ, RAM hoặc kết quả chip có khớp không. | Có thiết bị thì chạy bộ đầu vào chuẩn, đo riêng mạng rồi toàn hệ thống. | Chưa đo trên P4; bị chặn bởi thiết bị/toolchain chưa sẵn sàng. |

Trình tự tiếp theo: **(1)** xác nhận điểm mắt và xử lý che khuất; đi tiếp khi số đo được chấm bằng dữ liệu đối chiếu, chưa đạt thì sửa khâu điểm mặt. **(2)** trên dữ liệu phát triển, kiểm nhãn/cách chọn ngưỡng và đối chứng tĩnh/chuỗi với cùng dữ liệu; chỉ chọn phương án sau so sánh có kiểm soát, không dùng lại điểm kiểm tra này để gọi là độc lập. **(3)** khi có P4/toolchain, kiểm cặp đầu vào–đầu ra chuẩn trước, sau đó đo toàn bộ camera → dự đoán. **(4)** chỉ đánh giá cảnh báo sự kiện/độ trễ khi có nhãn thời điểm tương ứng. Các bước này chưa được xem là đã hoàn thành trong báo cáo.
'''
    (ROOT/'reports/09_thi_nghiem_chuoi_dac_trung.md').write_text(text,encoding='utf-8')
    save_json(DEST/'report_facts.json',dict(duration_s=duration,discarded_tail_s=tail,
        candidate_windows=len(meta)+len(rejected),rejected_reasons=dict(rejected_counts),
        paired_improved=improved,paired_equal=equal,mean_delta_macro_f1=float(np.mean(delta))))
    print('reports/09_thi_nghiem_chuoi_dac_trung.md',flush=True)


if __name__=='__main__':main()
