"""Create the Vietnamese run04 evidence report from independently audited scores."""
import base64
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
D = json.loads((HERE / 'final_analysis.json').read_text(encoding='utf-8'))
E = D['evaluations']


def pct(x):
    return f'{100*x:.2f}'.replace('.', ',') + '%'


def point(x):
    return f'{100*x:+.2f}'.replace('.', ',')


def metric(name, policy='ba'):
    return E[name][policy]['metrics']


def table(items):
    rows = []
    for label, name in items:
        m = metric(name)
        c = m['pooled']
        rows.append(f'<tr><td>{label}</td><td>{pct(m["person_ba"])}</td><td>{c["fn"]}/51</td><td>{c["fp"]}/197</td></tr>')
    return '<table><thead><tr><th>Cách học</th><th>BA theo người</th><th>Bỏ sót</th><th>Báo nhầm</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table>'


def interval(new, ref):
    x = D['uncertainty']['ba']['contrasts'][new + '_minus_' + ref]['person_ba']
    return f'{point(x["delta"])} điểm; khoảng 95%: {point(x["ci95"][0])} đến {point(x["ci95"][1])}'


def citation(text, url):
    return f'<a href="{url}">{text}</a>'


def chart():
    pairs = [
        ('EEG → camera ghép', 'B_EEG24_FUSED', 'F_MEAN'),
        ('EEG + PVT → camera ghép', 'B_PVT4_EEG24_FUSED', 'F_MEAN'),
        ('EEG trừ mốc → camera ghép', 'B_EEG24_DELTA_FUSED', 'F_MEAN'),
        ('Học phụ EEG trừ mốc → mạng nhỏ', 'A_FUTURE_EEG24_DELTA', 'A_HARD'),
        ('EEG trừ mốc thật so với xáo / mạng nhỏ', 'A_FUTURE_EEG24_DELTA', 'A_FUTURE_EEG24_DELTA_SHUFFLED'),
    ]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    fig, ax = plt.subplots(figsize=(11, 3.4), layout='constrained')
    for i, (_, a, b) in enumerate(pairs):
        x = D['uncertainty']['ba']['contrasts'][a + '_minus_' + b]['person_ba']
        v, (lo, hi) = 100*x['delta'], [100*t for t in x['ci95']]
        ax.errorbar(v, i, xerr=[[v-lo], [hi-v]], fmt='o', capsize=5, color='#137b80' if i < 3 else '#a35b25', lw=2)
    ax.set_yticks(range(len(pairs)), [r[0] for r in pairs])
    ax.invert_yaxis()
    ax.axvline(0, color='#64748b', ls='--', lw=1)
    ax.set_xlim(-8, 17)
    ax.set_xlabel('Thay đổi BA theo người (điểm phần trăm) · khoảng 95%')
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.grid(axis='x', alpha=.18)
    fig.savefig(HERE / 'chenh_lech_EEG.png', dpi=180)
    plt.close(fig)
    return base64.b64encode((HERE / 'chenh_lech_EEG.png').read_bytes()).decode()


CSS = '''
@page {size:A4; margin:14mm 15mm 17mm;}
* {box-sizing:border-box} body {margin:0;background:#e8eef1;color:#172f3b;font-family:Arial,"Segoe UI",sans-serif;font-size:10.3pt;line-height:1.45}
.sheet {background:white;max-width:900px;margin:22px auto;padding:32px 42px;break-before:page}
.sheet:first-child {break-before:auto} .eyebrow {font-size:9pt;letter-spacing:1.4px;color:#54717d;text-transform:uppercase;font-weight:700}
h1 {font-size:27pt;line-height:1.15;margin:10px 0 16px;letter-spacing:-.6px} h2 {font-size:20pt;line-height:1.2;margin:9px 0 16px} h3 {font-size:12pt;margin:17px 0 6px}
p {margin:7px 0 11px} .lead {font-size:12pt;line-height:1.45} .note {background:#fff5df;border-left:4px solid #bd8131;padding:12px 15px;margin:13px 0}
.good {background:#edf7f6;border-left-color:#13858a} .small {font-size:8.8pt;line-height:1.38;color:#45616c}
table {width:100%;border-collapse:collapse;margin:12px 0;font-size:9.4pt;line-height:1.3} th {text-align:left;color:white;background:#173e50;padding:8px 9px} td {padding:7px 9px;border-bottom:1px solid #d9e4e8;vertical-align:top}
tbody tr:nth-child(even) {background:#f3f7f8} th:not(:first-child),td:not(:first-child) {text-align:right;white-space:nowrap} table.textual td {text-align:left;white-space:normal} table.textual th {text-align:left}
.cards {display:flex;gap:12px;margin:16px 0} .card {flex:1;padding:12px 15px;background:#eff5f6;border-top:3px solid #158187} .big {display:block;font-size:23pt;font-weight:bold;line-height:1.2}
.flow {display:flex;align-items:stretch;gap:7px;margin:15px 0} .box {flex:1;background:#edf5f6;border:1px solid #bdd5d9;padding:12px 10px;border-radius:6px;text-align:center;font-size:10pt} .arrow {align-self:center;color:#0f7d82;font-size:18pt}
.timeline {display:flex;margin:12px 0;font-size:10pt;text-align:center} .timeline div {padding:14px 9px;border:1px solid white} .past {background:#dceeed;flex:2} .gap {background:#e9edf0;flex:1} .future {background:#ffecd1;flex:1}
ul,ol {padding-left:22px;margin:8px 0} li {margin:5px 0} a {color:#146a82;text-decoration:none} code {font-size:.9em;color:#4f6170;overflow-wrap:anywhere} img {max-width:100%;display:block}
.appendix table {font-size:8pt;line-height:1.2} .appendix td {padding:6px 5px} .appendix th {padding:6px 5px} .appendix td:first-child {font-family:Consolas,monospace;font-size:7.6pt}
.footer {font-size:8.5pt;color:#5c747f;border-top:1px solid #dce5e8;padding-top:8px;margin-top:17px}
@media print {body {background:white} .sheet {margin:0;padding:0;max-width:none} .no-print {display:none} a {color:#146a82} tr,.note,.flow,.cards {break-inside:avoid}}
'''


def sheet(title, body, tag='Kết quả phát triển · vòng 04', extra=''):
    return f'<section class="sheet {extra}"><div class="eyebrow">{tag}</div><h2>{title}</h2>{body}</section>'


def main():
    assert D['status'] == 'passed_independent_metric_and_threshold_audit'
    assert not any(v['pass_screen'] for p in D['independent_screen'].values() for v in p.values())
    figure = chart()
    parts = []
    parts.append('''<section class="sheet" id="ket-luan"><div class="eyebrow">Đồ án camera – EEG · 06/12/2026 · vòng 04</div>
    <h1>EEG đã giúp camera<br>đến mức nào?</h1>
    <p class="lead"><b>Đã thử xong hai hướng và phép cải tiến theo mốc đầu phiên. Chưa có phương án vừa đủ tốt, vừa chứng minh được lợi ích ổn định của EEG.</b></p>
    <div class="cards"><div class="card"><span class="big">248</span>đoạn từ 13 người<br>29 phiên ghi</div><div class="card"><span class="big">51</span>đoạn phản ứng chậm<br>197 đoạn còn lại</div><div class="card"><span class="big">0</span>người mới được chấm<br>trong vòng này</div></div>
    ''' + table([
        ('Camera không thầy, mốc F_MEAN', 'F_MEAN'),
        ('Camera học thầy EEG', 'B_EEG24_FUSED'),
        ('Camera học thầy EEG + PVT quá khứ', 'B_PVT4_EEG24_FUSED'),
        ('Camera học EEG đã trừ mốc đầu phiên', 'B_EEG24_DELTA_FUSED'),
    ]) + '''
    <p><b>BA</b> là độ chính xác cân bằng: coi trọng cả việc bắt được đoạn phản ứng chậm và không báo nhầm đoạn còn lại. Bảng dùng BA trung bình theo người; mỗi người có ảnh hưởng tương đương trong từng lớp.</p>
    <div class="note"><b>Điểm sáng có giới hạn:</b> một mạng camera nhỏ học thêm EEG đã tăng BA từ 55,91% lên 60,37%. Tuy nhiên, nó vẫn bỏ sót 29/51 đoạn dương, và khoảng bất định của mức tăng còn chứa 0. Có thể báo là dấu hiệu thăm dò, chưa đủ gọi là phương pháp EEG hữu ích đã được xác nhận.</div>
    <p><b>Quyết định hiện tại:</b> giữ F_MEAN đã khóa làm mốc kiểm trên người mới. Giữ các nhánh EEG làm bằng chứng nghiên cứu, chưa chọn làm bản triển khai. F_MEAN là lựa chọn đang giữ theo ưu tiên bỏ sót; nó không có BA cao nhất tuyệt đối trong mọi đối chứng.</p>
    <p><b>Bước tiếp theo:</b> giải quyết dữ liệu người mới và nhãn theo thời gian; kiểm vai trò EEG trên một đích phù hợp đã đăng ký riêng. Kết quả này chưa đạt mong muốn “EEG giúp ở chất lượng đủ tốt” của đồ án.</p>
    <div class="footer">Đã hoàn thành: hai Sol thực hiện, Astra kiểm độc lập và tổng hợp. Các bảng sau tách rõ kết quả đã đo với đề xuất chưa chạy.</div></section>''')

    parts.append(sheet('Quy trình đang dùng và ý nghĩa “báo sớm”', '''
    <p>Hệ thống đang dự báo <b>phản ứng PVT trung bình chậm</b>. PVT là bài bấm nút khi thấy kích thích. Dương nghĩa là trung bình các phản ứng hợp lệ đã hoàn tất đạt từ 450 mili giây, với ít nhất ba phản ứng trong khoảng chấm.</p>
    <div class="timeline"><div class="past"><b>60–120 giây</b><br>camera đã quan sát</div><div class="gap"><b>120–150</b><br>khoảng cách</div><div class="future"><b>150–180</b><br>đáp án PVT</div></div>
    <p class="small">Ví dụ xuất điểm ở giây 120. Khoảng chấm bắt đầu sau 30 giây và kết thúc trước giây 180. “Báo trước 30 giây” ở đây là khoảng cách đến đầu cửa sổ chấm, chưa phải báo trước một cơn ngủ 30 giây.</p>
    <h3>Khi sử dụng: chỉ có camera</h3>
    <div class="flow"><div class="box">Video mặt<br>mắt, miệng, lông mày</div><span class="arrow">→</span><div class="box">10 đặc trưng gốc<br>40 giá trị có ngữ cảnh</div><span class="arrow">→</span><div class="box">Hai bộ tính điểm<br>lấy trung bình 50/50</div><span class="arrow">→</span><div class="box">Ngưỡng đã khóa<br>phát cảnh báo</div></div>
    <p><b>F_MEAN:</b> một bộ hồi quy logistic tính điểm từ 10 đặc trưng; một bộ ExtraTrees gồm nhiều cây quyết định dùng 40 giá trị. Ngữ cảnh gồm thay đổi so với phút đầu đã quan sát, 10 giây gần nhất và chênh lệch so với 50 giây trước đó. Phần mắt dùng mạng ảnh IR96 đã học sẵn; vòng này không học lại mạng mắt. Không đưa chuyển động đầu vào bộ dự báo này.</p>
    <h3>Khi huấn luyện: hai cách thử EEG</h3>
    <table class="textual"><tr><th>Hướng Sol A: thêm bài học phụ</th><th>Hướng Sol B: học điểm của thầy</th></tr>
    <tr><td>Camera học đáp án PVT, đồng thời cố dự đoán 24 đặc trưng EEG của khoảng tương lai. EEG tương lai chỉ là đáp án phụ khi học; bỏ đầu ra phụ khi sử dụng.</td><td>Thầy xem EEG trong 30 giây vừa qua, hoặc EEG cộng PVT đã hoàn tất trong 60 giây vừa qua. Trò camera học 70% đáp án thật và 30% điểm thầy.</td></tr></table>
    <p><b>Ba con số khác nhau:</b> 30% là mức nghe thầy khi học; 50/50 là cách ghép hai bộ tính điểm camera; 450 ms là mốc định nghĩa phản ứng chậm. Chúng không phải cùng một “ngưỡng”.</p>
    <div class="note good">Mỗi lượt giữ nguyên một người ngoài để chấm. Trong phần còn lại, chia theo người để chọn ngưỡng. Khi tạo lời dạy cho người A, thầy cũng chưa từng học người A. EEG, PVT tương lai và cờ thiếu EEG không đi vào đầu vào trò khi chạy.</div>
    <p class="small">Căn cứ phương pháp: ''' + citation('Lopez-Paz và cộng sự (2016)', 'https://leon.bottou.org/publications/pdf/iclr-2016.pdf') + ''' về học từ thông tin chỉ có lúc huấn luyện; ''' + citation('Karlsson và cộng sự (2022)', 'https://proceedings.mlr.press/v151/k-a-karlsson22a.html') + ''' về dùng chuỗi thông tin muộn khi học. Các bài không bảo đảm cấu hình EEG–camera của đồ án sẽ tăng chất lượng.</p>'''))

    parts.append(sheet('Thầy EEG và thầy EEG + PVT: kết quả chính', '''
    <p>Các dòng dưới giữ cùng trò camera và cùng cách ghép 50/50 với bộ cây. Chỉ thay cách dạy. Mọi dòng chấm cùng 248 đoạn, bằng ngưỡng chọn trong phần học.</p>
    ''' + table([
        ('Không thầy — F_MEAN', 'F_MEAN'),
        ('Làm mềm nhãn, không có EEG', 'B_SMOOTH30_FUSED'),
        ('Thầy EEG', 'B_EEG24_FUSED'),
        ('Thầy PVT quá khứ', 'B_PVT4_FUSED'),
        ('Thầy EEG + PVT quá khứ', 'B_PVT4_EEG24_FUSED'),
        ('Thầy điện mắt EOG + PVT', 'B_PVT4_EOG17_FUSED'),
        ('Thầy EEG sau trừ mốc', 'B_EEG24_DELTA_FUSED'),
        ('Thầy EEG sau trừ mốc, đã xáo', 'B_EEG24_DELTA_SHUFFLED_FUSED'),
        ('Thầy EEG + PVT sau trừ mốc', 'B_PVT4_EEG24_DELTA_FUSED'),
    ]) + '''
    <p><b>Làm mềm nhãn</b> nghĩa là giảm mức chắc chắn của đáp án khi học, không bổ sung EEG. <b>Xáo EEG</b> nghĩa là ghép lại tín hiệu giữa những người trong phần học để phá quan hệ đúng người/đúng đoạn, nhưng giữ thứ tự buổi. Đây là đối chứng xem cải thiện có thực sự cần thông tin EEG đúng hay không. <b>EOG</b> là tín hiệu điện do mắt; so với EOG giúp kiểm khả năng lợi ích chỉ đến từ mắt.</p>
    <h3>Điểm khá chưa đồng nghĩa EEG đã giúp</h3>
    <p>Bản EEG 69,20% giảm ròng 8 báo nhầm so với F_MEAN, nhưng thêm 2 bỏ sót: một ở người 9 và một ở người 11. Nó không cứu được đoạn dương nào mà F_MEAN bỏ sót. Vì ưu tiên của bạn là giảm bỏ sót, đổi chác này chưa thuận lợi.</p>
    <p>Bản EEG trừ mốc đạt 69,43%, giữ 15 bỏ sót nhưng tăng 4 báo nhầm. Bản xáo đạt 71,41% không chứng minh EEG thật có ích. Bản làm mềm đạt 70,59% nhưng thêm một bỏ sót so với F_MEAN; vì vậy không lấy riêng BA cao hơn để tự động đổi mốc.</p>
    <div class="note"><b>Thầy kết hợp chưa khai thác tốt EEG.</b> So EEG + PVT với chỉ PVT, BA tăng rất nhỏ: ''' + interval('B_PVT4_EEG24_FUSED', 'B_PVT4_FUSED') + '''. Đồng thời thêm một bỏ sót. Chưa quy được lợi ích cho phần EEG.</div>
    <p class="small">Ngưỡng phụ ưu tiên bắt đoạn dương cũng đã chấm toàn bộ. Không nhánh EEG nào qua tiêu chí đã đăng ký. Bảng đầy đủ của cả hai cách chọn ngưỡng nằm ở phụ lục.</p>'''))

    parts.append(sheet('Học phụ EEG: có dấu hiệu, chất lượng còn thấp', '''
    <p>Hướng này dùng mạng nhỏ gồm 40 đầu vào, hai lớp 16 và 8 nút, rồi xuất điểm. Mọi bản có cùng cách khởi tạo và ngân sách học. Đối chứng đúng là mạng này không EEG, không phải chỉ so với F_MEAN khác cấu trúc.</p>
    ''' + table([
        ('Mạng nhỏ học đáp án thật', 'A_HARD'),
        ('Mạng nhỏ làm mềm nhãn', 'A_SMOOTH30'),
        ('Học thêm EEG tương lai', 'A_FUTURE_EEG24'),
        ('Học thêm EOG tương lai', 'A_FUTURE_EOG17'),
        ('Học thêm EEG tương lai đã xáo', 'A_FUTURE_EEG24_SHUFFLED'),
        ('Học thêm EEG tương lai sau trừ mốc', 'A_FUTURE_EEG24_DELTA'),
        ('Học thêm EEG sau trừ mốc, đã xáo', 'A_FUTURE_EEG24_DELTA_SHUFFLED'),
        ('Học thêm EOG tương lai sau trừ mốc', 'A_FUTURE_EOG17_DELTA'),
    ]) + '''
    <h3>Vì sao đã thử trừ mốc đầu phiên?</h3>
    <p>Trước phép này, phần biến thiên công suất EEG giữa người chiếm khoảng 83% tổng biến thiên. Dùng mức EEG hiện tại trừ mức ở giây 30–60 của cùng phiên làm tỷ lệ này còn khoảng 31–33%. Đây là lý do thử tín hiệu “thay đổi so với chính mình”. Mốc đầu phiên không được giả định là tỉnh táo.</p>
    <p><b>Kết quả:</b> EEG đã trừ mốc tăng 4,46 điểm BA so với mạng không thầy. Nó cứu được 9 đoạn dương nhưng lại bỏ sót mới 8 đoạn khác, nên chỉ giảm ròng một bỏ sót. Người 5 được cứu 5 đoạn; người 7 mất 5 đoạn. Lợi ích chưa đồng đều.</p>
    <p>Sai số dự đoán EEG trên người giữ ngoài vẫn là <b>1,48</b>, trong khi chỉ đoán trung bình của phần học có sai số <b>1,13</b>. Đây là sai số bình phương trên thang đã chuẩn hóa; thấp hơn tốt hơn. Mạng chưa học được tín hiệu EEG tổng quát đủ tốt.</p>
    <div class="note">Tiêu chí đã khóa yêu cầu BA ít nhất 65%, bỏ sót tối đa 18/51 và còn phải hơn đối chứng. Nhánh này đạt 60,37%, bỏ sót 29/51 nên dừng ở mức thăm dò. Ở ngưỡng phụ, BA 57,90% và bỏ sót 22/51: đổi ngưỡng cũng chưa giải quyết được.</div>
    <p class="small">243 đoạn có EEG tương lai; năm đoạn thiếu vẫn được học bằng đáp án PVT và vẫn tính khi chấm. Trừ mốc có thể xóa cả khác biệt sinh lý thật, không chỉ nhiễu. Bộ EEG24 dùng sáu dải công suất ở Cz/C3/C4/Pz, bỏ Fz; như vậy vẫn chưa bảo đảm loại sạch tín hiệu do mắt.</p>'''))

    parts.append(sheet('Astra tổng hợp: nguyên nhân và quyết định', f'''
    <img src="data:image/png;base64,{figure}" alt="Chênh lệch BA theo người và khoảng bất định của các cặp EEG">
    <p class="small">Mỗi chấm là chênh lệch đã đo; đoạn ngang là khoảng 95% khi lấy mẫu lại nguyên người 2.000 lần. Đường dọc 0 nghĩa là không cải thiện. Khoảng này chỉ mô tả các dự đoán đã có; không tính hết việc thử nhiều mô hình trên cùng dữ liệu.</p>
    <h3>Điều đã đo được</h3>
    <p><b>1. Bản thân thầy còn yếu với đích tương lai.</b> Thầy EEG đạt BA 56,10%, PVT đạt 62,34%, EEG + PVT đạt 62,10%. Sai số xác suất Brier — trung bình bình phương xác suất trừ đáp án 0/1 — lần lượt khoảng 0,259; 0,179; 0,199. Thêm EEG chưa thắng lịch sử PVT.</p>
    <p><b>2. Trò khó học phần EEG.</b> Sai số đầu phụ còn thua cách đoán trung bình phần học. Trừ mốc giúp một số kết quả, nhưng chưa đủ nâng chất lượng hay làm lợi ích đồng đều theo người.</p>
    <p><b>3. Dữ liệu phát triển nhỏ và đã dùng nhiều lần.</b> Có 13 người, trong đó chỉ 11 có đoạn dương. Các đoạn của một người có liên quan với nhau. Chia người trong từng lượt ngăn học trực tiếp đáp án người kiểm, nhưng không biến cả bộ thành một phép xác nhận độc lập mới.</p>
    <h3>Giả thuyết hợp lý, chưa phải kết luận cơ chế</h3>
    <p>EEG có thể thể hiện trạng thái chậm thay đổi nhưng không dự báo được từng dao động PVT sau 30 giây bằng bộ đặc trưng này. Việc camera nhìn thấy mắt/miệng cũng không có nghĩa nó suy ra được mọi thành phần EEG. Nghiên cứu EEG trước kích thích của {citation('Tramonti Fantozzi và cộng sự (2022)', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC9775863/')} có liên hệ với suy giảm sau thiếu ngủ, nhưng chưa tìm được đặc trưng dự đoán từng lượt phản ứng; do đó không thể lấy bài đó làm bảo đảm cho mục tiêu hiện tại.</p>
    <div class="note good"><b>Quyết định:</b> dừng thêm biến thể trên nhóm cũ ở vòng này. Giữ mốc camera; tiếp tục hướng EEG bằng việc xác định đúng đích và dữ liệu có thể xác nhận. Không chạy thêm hai lần khởi tạo ngẫu nhiên đã dự kiến vì không nhánh nào qua vòng sàng lọc.</div>'''))

    parts.append(sheet('Kế hoạch tiếp theo cho đồ án EEG', '''
    <p class="lead">Giữ riêng hai câu hỏi: “EEG giúp nhận biết trạng thái nào?” và “camera có báo trước đúng lúc không?”. Mỗi câu hỏi cần đáp án và phép kiểm riêng.</p>
    <table class="textual"><thead><tr><th>Hướng ưu tiên</th><th>Việc làm và điều kiện đi tiếp</th></tr></thead><tbody>
    <tr><td><b>1. EEG và KSS theo phiên</b><br>Sol B phụ trách</td><td>KSS là mức buồn ngủ người tham gia tự báo. Tận dụng dự đoán Phong đã lưu; giữ camera không thầy, làm mềm, thầy camera và thầy camera + EEG. Kết quả so công bằng hiện đều 86,875%; phép bỏ EEG của quy trình Phong chỉ đổi phiên 9-2. Chỉ mở phép xác nhận mới khi có người ngoài và đủ đối chứng EEG xáo/EOG. Không cần chạy lại lưới cũ.</td></tr>
    <tr><td><b>2. EEG quanh sự kiện</b><br>Sol A phụ trách</td><td>Kiểm khả năng đặt mốc sự kiện từ dữ liệu đã ghi. Cần người chấm hành vi độc lập, chưa xem EEG hoặc dự đoán máy; đối chiếu EEG riêng sau khi khóa nhãn. Dữ liệu O2 cũ tập trung vào rất ít người nên chỉ đủ kiểm cách chấm. Nếu EEG có thông tin bổ sung và mốc đáng tin, mới đăng ký phép học mới.</td></tr>
    <tr><td><b>3. Cảnh báo trước sự kiện</b><br>Astra duyệt sau hai hướng</td><td>Cần biết lúc nhắm kéo dài bắt đầu và có đủ thời gian âm được chấm. Thử một mốc chính 10 giây đã khóa; đo số sự kiện bắt được, số giây báo trước và báo nhầm mỗi giờ. Giữ báo nguy cơ sớm và báo nhắm kéo dài đang diễn ra thành hai đầu ra riêng.</td></tr>
    </tbody></table>
    <p>Hướng 1 cho phép theo đuổi chất lượng tuyệt đối khá ngay cả khi không là mô hình tốt nhất, nhưng vẫn phải hơn cùng trò không EEG mới chứng minh lợi ích EEG. Hiệu quả Phong 89,375% so với 86,875% trong phép bỏ nguồn là tín hiệu hẹp: chỉ một phiên thay đổi, khoảng bất định chạm 0. Các số đó là <b>KSS theo phiên</b>, không được đưa chung vào bảng PVT tương lai.</p>
    <p>Hướng 2 là kiểm giá trị thông tin và chất lượng nhãn; nó chưa chứng minh truyền kiến thức. Nếu nhãn được tạo từ EEG rồi mô hình EEG được chấm lại trên chính nhãn ấy, kết quả không còn là kiểm độc lập. Cần giữ rõ nguồn nhãn và ca bất đồng.</p>
    <div class="note">''' + citation('Makowski và cộng sự (2024)', 'https://proceedings.mlr.press/v226/makowski24a/makowski24a.pdf') + ''' dự báo dấu hiệu nhắm liên tục ít nhất một giây trong 10 giây tới. Đây là mốc nghiên cứu tham khảo cho nhãn hành vi, không phải thời gian an toàn chung hay xác nhận ngủ bằng EEG. Không dùng KSS hoặc PVT thay cho mốc khởi phát.</div>
    <p class="small"><b>Trạng thái:</b> hai Sol đã hoàn tất các phép thử vòng 04; Sol B đã phản biện các hướng trên. Các hướng tiếp theo ở trang này chưa huấn luyện. Cần dữ liệu/nhãn phù hợp trước khi phân công thực nghiệm tiếp; mọi kết quả đã có được giữ nguyên để tránh lặp lại.</p>'''))

    parts.append(sheet('Thử trên người mới: tốt thì sao, chưa tốt thì sao?', '''
    <p><b>Điều kiện mở phép kiểm:</b> người chưa tham gia chọn mô hình trong dự án; có video đúng kiểu đầu vào, PVT từng phản ứng và đồng hồ đồng bộ. Khóa mô hình, cách trích đặc trưng, ngưỡng, xử lý mất tín hiệu và tiêu chí trước khi ghép đáp án. Tất cả người DROZY 1–14 đã có lịch sử sử dụng; không còn ai là người kiểm mới nguyên vẹn.</p>
    <table class="textual"><thead><tr><th>Kết quả trên người mới</th><th>Hành động sau đó</th></tr></thead><tbody>
    <tr><td><b>Chất lượng đạt và EEG có lợi riêng</b></td><td>Giữ nguyên bản đã khóa, xác nhận ở nhóm/điều kiện khác. Sau đó đo toàn bộ quy trình trên phần cứng. Với thầy EEG + PVT, yêu cầu so thêm bản bỏ EEG để biết phần tăng có đến từ EEG không.</td></tr>
    <tr><td><b>Cả có thầy lẫn không thầy cùng giảm</b></td><td>Kiểm nhìn rõ mắt, ánh sáng, đồng hồ và cách trích. Sửa lỗi được chứng minh. Nếu dùng lô này để chọn lại cấu hình/ngưỡng, gọi nó là dữ liệu phát triển và để dành lô mới khác cho xác nhận.</td></tr>
    <tr><td><b>Thầy tốt nhưng trò không hưởng lợi</b></td><td>Kiểm phần thông tin thầy có thể quan sát qua camera. Chỉ thử một thay đổi truyền kiến thức có giả thuyết rõ, giữ đối chứng làm mềm và EEG xáo. Không tăng mức nghe thầy chỉ để tìm điểm đẹp.</td></tr>
    <tr><td><b>Thầy vẫn yếu hoặc chỉ PVT có ích</b></td><td>Ưu tiên đích EEG phù hợp hơn, cách đo/nhãn hoặc dữ liệu bổ sung. Giữ mô hình camera thực dụng. Nếu EEG + PVT không hơn PVT, báo đúng rằng EEG chưa có đóng góp đã chứng minh.</td></tr>
    <tr><td><b>EEG có dấu hiệu giúp nhưng chất lượng thấp</b></td><td>Giữ làm kết quả thăm dò; bổ sung dữ liệu trước khi chuyển sang tối ưu bo mạch. Khoảng bất định rộng cũng cần nhiều người hơn, không chỉ nhiều đoạn của cùng người.</td></tr></tbody></table>
    <h3>Hiện thiếu dữ liệu gì?</h3>
    <p><b>UTA:</b> nhãn cả video không đủ chấm PVT tương lai. <b>Potsdam:</b> có tín hiệu mắt dẫn xuất; chưa xác minh được video mặt gốc và từng phản ứng phù hợp. <b>EPOC:</b> danh mục có 97 bản EEG/PVT, không có video; chưa rõ ánh xạ điện cực và vài điểm đồng bộ. Đã kiểm mô tả dữ liệu, chưa tải EEG thô và chưa chấm mô hình trên đó. <b>UL-DD:</b> cần duyệt, phù hợp xem xét bài KSS riêng khi được cấp. Xem ''' + citation('Potsdam', 'https://osf.io/hmyc4/') + ', ' + citation('EPOC', 'https://nemar.org/dataset/on007605') + ', ' + citation('UL-DD', 'https://zenodo.org/records/17978727') + '''.</p>
    <h3>Phần cứng đứng sau chất lượng</h3>
    <p>Đã có bộ chấm camera đóng gói và 12 nhóm kiểm kỹ thuật đạt. Phần tính điểm cuối trên CPU máy này mất khoảng 7,27–8,46 ms/mẫu tùy bản; chưa gồm đọc video, tìm mặt, mạng mắt và chưa đo trên bo mạch. Sau khi chất lượng đạt, đo toàn bộ độ trễ, bộ nhớ, điện năng và số khung bị bỏ.</p>'''))

    parts.append(sheet('Cách dùng kết quả trong báo cáo đồ án', '''
    <p class="lead"><b>Kết luận có thể viết:</b> đã xây dựng và kiểm hai cách dùng EEG chỉ trong huấn luyện để tạo mô hình chạy bằng camera. Các nhánh có EEG đạt khoảng 69% BA theo người ở bài PVT tương lai, nhưng chưa cho thấy lợi ích ổn định hơn đối chứng. Học phụ EEG sau trừ mốc có dấu hiệu tăng trên mạng nhỏ, chất lượng tuyệt đối chưa đạt. Khả năng EEG giúp thực tế còn cần phép kiểm khác được khóa trước và người mới.</p>
    <h3>Mạch trình bày đề xuất</h3>
    <ol><li>Nhu cầu: bắt được nguy cơ sớm bằng camera, ưu tiên giảm bỏ sót.</li><li>Phân biệt ba đáp án: tự báo KSS, phản ứng PVT và sự kiện nhắm/ngủ; giải thích vì sao không đổi lẫn.</li><li>Lịch sử thử nghiệm và mốc camera có mắt/miệng/lông mày; chọn F_MEAN làm mốc đang giữ.</li><li>Hai phương pháp EEG, đối chứng và cách chia người; trình bày cả kết quả âm.</li><li>Phân tích thầy yếu, khó truyền thông tin và giới hạn dữ liệu; tách điều đo được với giả thuyết.</li><li>Kế hoạch xác nhận trên người mới và phần cứng, có điều kiện đi tiếp rõ ràng.</li></ol>
    <h3>Đã kiểm gì để tin bảng số?</h3>
    <p>Kiểm độc lập <b>46 nhánh, 92 điểm vận hành, 1.196 lần chọn ngưỡng, 5.148 đối chiếu người nhận lời dạy và 104 phạm vi học mạng</b>. Tính lại điểm từ dự đoán đã lưu, kiểm nguồn gốc mục tiêu thầy, mã kiểm tệp, cùng mẫu và cùng đối chứng. Không học lại mô hình để tạo báo cáo.</p>
    <p>BA theo người = trung bình của tỷ lệ bắt dương ở 11 người có dương và tỷ lệ nhận đúng âm ở 13 người có âm. Ví dụ F_MEAN có hai tỷ lệ 68,45% và 71,66%, cho BA 70,05%. Nếu gộp toàn bộ đoạn trước khi tính, BA là 70,83%. Hai cách cân trọng số khác nhau nên số khác nhau.</p>
    <p>Tiêu chí sàng lọc vòng này là lựa chọn dự án: BA ≥65%, tỷ lệ báo nhầm theo người ≤45%, bỏ sót ≤18/51; thêm điều kiện cải thiện đúng cặp và đối chứng EEG. Không phải chuẩn học thuật chung. Trước phép xác nhận ngoài, chọn một mục tiêu chính: tăng BA ít nhất 2 điểm mà không giảm tỷ lệ bắt, hoặc tăng tỷ lệ bắt ít nhất 5 điểm mà BA không giảm; không chọn cái đẹp hơn sau khi xem kết quả.</p>
    <h3>Tệp gốc để tra cứu</h3>
    <p class="small"><a href="final_analysis.json">final_analysis.json</a>: bảng điểm, chênh lệch, khoảng bất định và kiểm độc lập.<br><a href="../KE_HOACH_NGUOI_MOI.txt">KE_HOACH_NGUOI_MOI.txt</a>: quy trình người mới và điều kiện dừng.<br><a href="../research/sources.json">research/sources.json</a>: 14 nguồn học thuật/dữ liệu, giới hạn từng nguồn.<br><a href="../external/DOC_TRUOC.txt">external/DOC_TRUOC.txt</a>: cách chạy bộ chấm đã khóa.<br><a href="../research/NEXT_STEP_REVIEW.txt">research/NEXT_STEP_REVIEW.txt</a>: phản biện của Sol B.</p>
    <div class="note"><b>Giới hạn cuối cùng:</b> chưa có phép chấm người ngoài độc lập trong vòng 04. Không dùng “đã chạy được bằng camera” hoặc “EEG có BA khá” thay cho bằng chứng EEG cải thiện độ đúng. Cũng không dùng kết quả âm ở một giao thức để kết luận EEG vô ích trong mọi bài toán.</div>'''))

    order = list(E)
    for page, start in enumerate(range(0, len(order), 23), 1):
        rows = []
        for name in order[start:start+23]:
            a, b = metric(name), metric(name, 'recall_near_ba')
            rows.append(f'<tr><td>{html.escape(name)}</td><td>{pct(a["person_ba"])}</td><td>{a["pooled"]["fn"]}</td><td>{a["pooled"]["fp"]}</td><td>{pct(b["person_ba"])}</td><td>{b["pooled"]["fn"]}</td><td>{b["pooled"]["fp"]}</td></tr>')
        content = '''<p>Đủ 46 nhánh, gồm đối chứng và thầy chấm trực tiếp. Mỗi dòng có hai chính sách ngưỡng được đặt trước; cả hai chọn ngưỡng chỉ trong phần học. Mọi BA ở bảng là theo người.</p>
        <table><thead><tr><th>Mã nhánh trong tệp</th><th>BA chính</th><th>FN</th><th>FP</th><th>BA phụ</th><th>FN</th><th>FP</th></tr></thead><tbody>''' + ''.join(rows) + '''</tbody></table>
        <p class="small"><b>FN</b>: số bỏ sót trên 51 đoạn dương. <b>FP</b>: số báo nhầm trên 197 đoạn âm.<br><b>A_</b>: mạng nhỏ học phụ. <b>B_</b>: trò logistic học thầy. <b>T_</b>: bản thân thầy, cần EEG/PVT khi chấm, không phải trò camera triển khai.<br><b>FUSED</b>: ghép điểm trò 50/50 với cây camera. <b>DELTA</b>: trừ EEG/EOG mốc giây 30–60 cùng phiên. <b>SHUFFLED</b>: tín hiệu đã xáo trong phần học. <b>SMOOTH30</b>: làm mềm nhãn với mức 30%.<br><b>Chính (ba)</b>: chọn ngưỡng tốt nhất về BA. <b>Phụ (recall_near_ba)</b>: ưu tiên tỷ lệ bắt trong các ngưỡng có BA cách mức tốt nhất không quá 2 điểm ở phần học. Nó không bảo đảm giữ BA trên người kiểm.</p>'''
        parts.append(sheet(f'Toàn bộ bảng điểm · {page}/2', content, tag='Phụ lục kiểm chứng', extra='appendix'))
    document = '<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Báo cáo thầy EEG — vòng 04</title><style>' + CSS + '</style><body>' + ''.join(parts) + '</body></html>'
    (HERE / 'BAO_CAO_THAY_EEG_RUN04.html').write_text(document, encoding='utf-8')
    print(json.dumps({'sections': len(parts), 'arms': len(E), 'html': str(HERE / 'BAO_CAO_THAY_EEG_RUN04.html')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
