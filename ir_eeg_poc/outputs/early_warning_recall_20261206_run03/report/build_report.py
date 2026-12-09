"""Readable Vietnamese report from verified results; no training or new policies."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = json.loads((HERE / 'final_analysis.json').read_text(encoding='utf-8'))
FULL = DATA['original_cohort']['metrics']
PAIRED = DATA['paired_cohort']['metrics']
SOURCES = json.loads((ROOT / 'research/sources.json').read_text(encoding='utf-8-sig'))['sources']


def pct(value):
    return f'{100 * value:.2f}'.replace('.', ',') + '%'


def point(value):
    return f'{100 * value:+.2f}'.replace('.', ',')


def comparison_table(items, collection, pos, neg, small=False):
    rows = []
    for label, key in items:
        v = collection[key]
        c = v.get('pooled', v)
        pooled_ba = c.get('ba', v.get('pooled_ba'))
        style = ' class="selected"' if key in ('F_MEAN_ba', 'FIXED_OR') else ''
        rows.append(f'<tr{style}><td>{label}</td><td>{c["fn"]}</td><td>{c["fp"]}</td><td>{pct(v["person_ba"])}</td><td>{pct(pooled_ba)}</td></tr>')
    return (f'<table class="{"small" if small else ""}"><thead><tr><th>Cách làm</th><th>Bỏ sót<br>/{pos}</th>'
            f'<th>Báo nhầm<br>/{neg}</th><th>BA<br>theo người</th><th>BA<br>gộp đoạn</th></tr></thead><tbody>'
            + ''.join(rows) + '</tbody></table>')


def make_chart():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    keys = ['H30_F_MEAN_ba', 'H10_F_MEAN_ba', 'FIXED_OR']
    labels = ['Chỉ 30 giây', 'Chỉ 10 giây', '30 rồi 10 giây']
    colors = ['#55718b', '#4d9c96', '#b15c26']
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), layout='constrained')
    values = [[PAIRED[k]['pooled']['fn'] for k in keys],
              [PAIRED[k]['pooled']['fp'] for k in keys],
              [100 * PAIRED[k]['person_ba'] for k in keys]]
    titles = ['Bỏ sót / 43 đoạn dương', 'Báo nhầm / 176 đoạn âm', 'BA theo người (%)']
    for i, (ax, value, title) in enumerate(zip(axes, values, titles)):
        bars = ax.bar(range(3), value, color=colors, width=.65)
        ax.set_xticks(range(3), labels, rotation=12, ha='right')
        ax.set_title(title, fontsize=11, weight='bold', pad=13)
        ax.set_ylim(0, [43, 176, 100][i])
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
        ax.bar_label(bars, labels=[f'{v:.2f}' if i == 2 else str(v) for v in value], padding=4, fontsize=11)
    fig.savefig(HERE / 'so_sanh_canh_bao.png', dpi=190, facecolor='white')
    plt.close(fig)


def main():
    make_chart()
    encoded = base64.b64encode((HERE / 'so_sanh_canh_bao.png').read_bytes()).decode()
    new_items = [
        ('Mốc giữ lại: ghép hai mô hình camera (F_MEAN)', 'F_MEAN_ba'),
        ('Học mức phản ứng liên tục', 'C_tree_future_rt_ba'),
        ('Nhánh trên, chọn ngưỡng ưu tiên bắt thêm', 'C_tree_future_rt_recall_near_ba'),
        ('Cây sửa lỗi nối tiếp (C_boost)', 'C_boost_ba'),
        ('C_boost, ưu tiên bắt thêm', 'C_boost_recall_near_ba'),
        ('Ghép cây sửa lỗi với mô hình đơn giản', 'F_BOOST_ba'),
        ('Nhánh ghép trên, ưu tiên bắt thêm', 'F_BOOST_recall_near_ba'),
        ('Học tỷ lệ phản ứng ≥500 ms', 'C_lapse_fraction_ba'),
        ('Nhánh tỷ lệ trên, ưu tiên bắt thêm', 'C_lapse_fraction_recall_near_ba'),
        ('Ghép F_MEAN với nhánh tỷ lệ bằng thứ hạng', 'F_RANK_ba'),
        ('Ghép thứ hạng, ưu tiên bắt thêm', 'F_RANK_recall_near_ba')]
    timing_items = [
        ('Chỉ mốc 30 giây, chọn theo BA', 'H30_F_MEAN_ba'),
        ('Chỉ mốc 30 giây, ưu tiên bắt thêm', 'H30_F_MEAN_recall_near_ba'),
        ('Chỉ mốc 10 giây, chọn theo BA', 'H10_F_MEAN_ba'),
        ('Chỉ mốc 10 giây, ưu tiên bắt thêm', 'H10_F_MEAN_recall_near_ba'),
        ('Mốc 0 giây, chọn theo BA', 'H0_F_MEAN_ba'),
        ('Mốc 0 giây, ưu tiên bắt thêm', 'H0_F_MEAN_recall_near_ba'),
        ('Chọn chung hai ngưỡng, theo BA', 'JOINT_ba'),
        ('Chọn chung hai ngưỡng, ưu tiên bắt thêm', 'JOINT_recall_near_ba'),
        ('Giữ hai ngưỡng riêng: 30 rồi 10 giây', 'FIXED_OR')]
    teacher_items = [('Không thầy, chọn trò ở nhóm trong', 'T_selected_ba'),
                     ('Làm mềm nhãn, không dùng thầy', 'T_smooth_ba'),
                     ('Thầy PVT, giữ nguyên nhãn dương', 'T_protected_ba')]
    historical_items = [('Mốc thầy PVT cũ, hạn chế báo nhầm', 'R3_cap20'),
                        ('10 số đo, cách học cũ', 'R1_ba'),
                        ('10 số đo, cân bằng người và lớp', 'C_weighted_ba'),
                        ('Cây với 10 số đo', 'C_tree_base_ba'),
                        ('Cây với 40 số đo', 'C_tree_ba'),
                        ('Ghép 10 số đo + cây 40 số đo', 'F_MEAN_ba')]
    ci = DATA['fixed_warning_bootstrap']['contrasts']
    urows = []
    for label, key in [('Hai mốc so với chỉ 30 giây', 'FIXED_OR_minus_H30_F_MEAN_ba'),
                       ('Hai mốc so với chỉ 10 giây', 'FIXED_OR_minus_H10_F_MEAN_ba')]:
        v = ci[key]['person_ba']
        urows.append(f'<tr><td>{label}</td><td>{point(v["delta"])}</td><td>{point(v["ci95"][0])} đến {point(v["ci95"][1])}</td></tr>')
    refs = ''.join(f'<li id="{x["id"]}"><b>{x["id"]}. {html.escape(x["authors"])} ({x["year"]}).</b> '
                   f'<a href="{html.escape(x["url"], quote=True)}">{html.escape(x["title"])}</a>.</li>' for x in SOURCES)
    css = """
    :root{--ink:#18333e;--muted:#5a6c76;--teal:#086e6a;--pale:#eaf5f1;--line:#d8e2e5;--orange:#9d4b16}
    *{box-sizing:border-box}body{margin:0;background:#eef2f3;color:var(--ink);font:15px/1.52 'Segoe UI',Arial,sans-serif}
    a{color:#00655f;text-decoration:underline;text-underline-offset:2px}h1{font-size:35px;line-height:1.15;margin:12px 0 20px}
    h2{font-size:25px;line-height:1.25;margin:5px 0 16px}h3{font-size:17px;margin:18px 0 7px}
    p{margin:8px 0}ul,ol{padding-left:22px;margin:8px 0}li{margin:5px 0}
    .sheet{max-width:960px;margin:24px auto;background:white;padding:42px 48px;border-top:5px solid var(--teal);box-shadow:0 5px 24px #152f3b0c}
    .kicker{font-size:12px;text-transform:uppercase;letter-spacing:1.6px;color:var(--teal);font-weight:700}
    .subtitle,.muted{color:var(--muted)}.note{font-size:13px;color:var(--muted)}
    .callout{background:var(--pale);border-left:4px solid var(--teal);padding:13px 16px;margin:14px 0}
    .caution{background:#fff4e8;border-left:4px solid #c3702b;padding:12px 16px;margin:12px 0}
    .cards{display:grid;grid-template-columns:1fr 1fr;gap:15px;margin:18px 0}.card{padding:18px;border:1px solid var(--line);border-radius:10px}
    .big{font-size:34px;font-weight:700;color:var(--teal);line-height:1.2}.card p{font-size:14px}
    table{border-collapse:collapse;width:100%;margin:10px 0 14px;font-size:13px;line-height:1.35}
    th{background:#e9f1f2;color:#25434d;font-weight:600;text-align:left}th,td{padding:9px 8px;border-bottom:1px solid var(--line);vertical-align:top}
    td:not(:first-child),th:not(:first-child){text-align:center;white-space:nowrap}tr.selected{background:#edf7ee;font-weight:600}
    .small{font-size:12px}.small td,.small th{padding:6px 6px}
    .flow{display:flex;align-items:stretch;gap:7px;margin:12px 0}.flow .box{flex:1;padding:13px 9px;background:#f1f6f7;border:1px solid #c8d9dd;border-radius:8px;text-align:center;font-size:13px}
    .flow .arrow{align-self:center;color:var(--teal);font-size:22px}.flow b{display:block;margin-bottom:5px}
    .two{display:grid;grid-template-columns:1fr 1fr;gap:20px}.two>div{min-width:0}
    .timeline{width:100%;height:auto;display:block;margin:8px 0}.chart{width:100%;height:auto}
    .refs{font-size:12px;line-height:1.3}.refs li{margin:7px 0}code{font:12px Consolas,monospace;overflow-wrap:anywhere}
    .filelist{font-size:12px}.footer{font-size:11px;color:#647b83;margin-top:22px;border-top:1px solid var(--line);padding-top:8px}
    nav{max-width:960px;margin:18px auto;padding:0 20px;font-size:13px}nav a{margin-right:15px}.appendix table{font-size:12px}
    @media(max-width:700px){.sheet{padding:25px 20px;margin:12px 0}.cards,.two{grid-template-columns:1fr}.flow{flex-wrap:wrap}.flow .box{min-width:120px}table{font-size:11px}h1{font-size:29px}}
    @page{size:A4;margin:14mm 14mm 15mm}
    @media print{
      body{background:white;font-size:10.2pt;line-height:1.37}
      .sheet{max-width:none;box-shadow:none;margin:0;padding:0;border-top:3px solid var(--teal);padding-top:10px;break-after:page}
      .sheet:last-of-type{break-after:auto}h1{font-size:28pt}h2{font-size:20pt;margin-bottom:12px}h3{font-size:12pt;margin:12px 0 5px}
      p{margin:6px 0}.kicker{font-size:8pt}.note{font-size:9pt}.cards{margin:12px 0;gap:12px}.card{padding:12px}.card p{font-size:10pt}.big{font-size:27pt}
      table{font-size:9pt;margin:8px 0 10px}td,th{padding:6px 5px}.small{font-size:8.4pt}.small td,.small th{padding:5px}
      tr,figure,.card,.callout,.caution,.flow{break-inside:avoid}thead{display:table-header-group}
      .callout,.caution{padding:9px 12px;margin:10px 0}.flow .box{font-size:9pt;padding:10px 7px}.flow{gap:5px}
      .two{gap:16px}.refs{font-size:8pt;line-height:1.3}.refs li{margin:6px 0}.filelist,code{font-size:8pt}.footer{margin-top:15px;font-size:8pt}
      .no-print{display:none!important}a{text-decoration:none;color:#086e6a}.chart{max-height:180px;object-fit:contain}
    }
    """
    sections = []
    sections.append(f"""
    <section class="sheet" id="ket-luan"><div class="kicker">DROZY · Tổng hợp hoàn tất ngày 06/12/2026</div>
    <h1>Giảm bỏ sót và cảnh báo sớm:<br>kết quả nào nên giữ?</h1>
    <p class="subtitle">Báo cáo cho người mới học. Số liệu được kiểm lại từ dự đoán đã lưu; không huấn luyện thêm trong bước tổng hợp.</p>
    <div class="callout"><b>Kết luận:</b> giữ <b>F_MEAN, ghép hai mô hình camera không thầy</b>, làm mốc chính. Nếu ưu tiên bắt thêm ca khó, mang quy tắc <b>cảnh báo ở 30 giây, kiểm tra bổ sung ở 10 giây</b> sang bước kiểm độc lập. Hiện chưa chứng minh được báo trước thời điểm ngủ gật thật.</div>
    <div class="cards">
      <div class="card"><div class="kicker">So mô hình · 248 đoạn</div><div class="big">70,05%</div><p>Độ chính xác cân bằng theo người cao nhất quan sát được: <b>F_MEAN</b>.</p><p>Bỏ sót <b>15/51</b> đoạn phản ứng chậm.<br>Báo nhầm <b>57/197</b> đoạn còn lại.</p></div>
      <div class="card"><div class="kicker">So thời điểm · 219 đoạn khác</div><div class="big">14 → 7</div><p>Số bỏ sót trên <b>43 đoạn phản ứng chậm</b>, khi thêm lần kiểm tra ở mốc 10 giây.</p><p>BA theo người: <b>59,18% → 60,25%</b>.<br>Báo nhầm: <b>51 → 74 trên 176</b>.</p></div>
    </div>
    <p class="note">Hai ô thuộc hai phép so có số đoạn và quá trình học khác nhau. Không lấy 70,05% trừ 60,25% để đánh giá tác dụng của cảnh báo hai mốc.</p>
    <h3>Trả lời những điều bạn quan tâm</h3>
    <ol>
      <li><b>Có cách mới thắng đồng thời cả bỏ sót và BA không?</b> Chưa. Các kiểu học mới chưa thay được mốc F_MEAN theo BA tính công bằng giữa người.</li>
      <li><b>Có tiến bộ về bắt thêm không?</b> Có trên nhóm đủ dữ liệu: cách hai mốc bắt 36/43 đoạn dương, tức 83,72%; 29 đoạn được báo ở mốc 30 giây và 7 đoạn chỉ bắt thêm ở mốc 10 giây.</li>
      <li><b>Có cần thầy ngay không?</b> Chưa có bằng chứng lợi ích ổn định. Đối chứng đúng cặp của vòng trước cho thấy thầy PVT còn làm tăng bỏ sót.</li>
      <li><b>Mắt, miệng, lông mày có được dùng không?</b> Có cả ba. Không dùng chuyển động đầu trong các ứng viên hiện tại; chưa chứng minh đầu luôn có hại.</li>
      <li><b>Đã đạt mục tiêu cảnh báo sớm chưa?</b> Mới dự báo phản ứng chậm trong một khoảng tương lai. Muốn nói “báo trước ngủ gật”, cần mốc bắt đầu sự kiện được chấm độc lập.</li>
    </ol>
    <div class="caution">Tất cả kết quả mới vẫn thuộc nhóm phát triển đã được dùng để thử nhiều hướng. Đây là căn cứ chọn bước tiếp theo, chưa là kết quả cuối trên người mới.</div>
    <p class="footer">Đọc nhanh: trang 1 và 6. Cách hoạt động: trang 2. Bảng đầy đủ của lượt mới: trang 3-4. Giải thích và độ chắc chắn: trang 5.</p></section>
    """)
    sections.append("""
    <section class="sheet" id="pipeline"><div class="kicker">Cách hoạt động và cách chấm</div><h2>Camera đi đến cảnh báo như thế nào?</h2>
    <p><b>Pipeline</b> nghĩa là chuỗi bước xử lý. Cấu hình F_MEAN đang được giữ có chuỗi sau:</p>
    <div class="flow">
      <div class="box"><b>1. Camera quá khứ</b>60 giây vừa qua<br>+ phút đầu đã quan sát</div><div class="arrow">→</div>
      <div class="box"><b>2. Mắt · miệng · mày</b>10 số đo gốc<br>và 40 số có ngữ cảnh</div><div class="arrow">→</div>
      <div class="box"><b>3. Hai mô hình</b>Mô hình cộng trọng số<br>+ nhiều cây quyết định</div><div class="arrow">→</div>
      <div class="box"><b>4. Điểm cảnh báo</b>Trung bình 50/50<br>rồi so với ngưỡng</div>
    </div>
    <div class="two"><div><h3>Nhánh 1: C_weighted</h3><p>Hồi quy logistic: cộng các số đo theo trọng số đã học để tạo điểm nguy cơ. Nhận <b>10 số gốc</b>: 2 về lông mày, 2 về miệng, 6 về mắt.</p></div>
    <div><h3>Nhánh 2: C_tree</h3><p>ExtraTrees: nhiều cây quyết định kết hợp các điều kiện. Nhận <b>40 số</b>: 10 gốc; 10 độ lệch so với phút đầu; 10 của 10 giây gần nhất; 10 độ thay đổi so với 50 giây trước đó.</p></div></div>
    <p class="note">Bộ đọc ảnh mắt ResNet18 IR96 được giữ nguyên từ lần học trước. Phút đầu chỉ là mốc tham chiếu, không mặc định là tỉnh. Chỉ số miệng mở theo mã chưa tự động là “ngáp thật”.</p>
    <div class="callout"><b>50/50 ở đây là ghép hai điểm camera.</b> Cả hai mô hình đều học từ đáp án thật. Nó khác việc cho trò “nghe thầy 50%”. Chưa xuất một mô hình duy nhất để chạy ngoài thực tế.</div>
    <h3>Đáp án hiện tại đo điều gì?</h3>
    <p><b>PVT</b> (Psychomotor Vigilance Test) là bài bấm nút phản ứng với kích thích. <b>RT</b> là thời gian phản ứng; <b>ms</b> là mili giây, 1.000 ms = 1 giây. Một đoạn được đánh dấu dương khi RT trung bình trong đoạn đích 30 giây đạt ít nhất <b>450 ms</b>. Đây là quy ước của dự án, không phải nhãn bắt đầu ngủ.</p>
    <p>Ví dụ: dự đoán ở giây <b>120</b>, xem camera giây <b>60 đến trước 120</b>, chấm đáp án PVT giây <b>150 đến trước 180</b>. Khoảng trống là 30 giây. Camera sau 120 không được vào dự đoán này.</p>
    <h3>Học và chọn ngưỡng sao cho không xem trước đáp án</h3>
    <p>Mỗi lượt giữ trọn <b>một người</b> để chấm; 12 người còn lại chia ba nhóm bên trong để chọn ngưỡng. Chuẩn hóa số đo chỉ học từ người đang dùng để học. Lặp đủ 13 người. Trọng số được cân bằng để người nhiều đoạn không lấn át người ít đoạn trong cùng lớp.</p>
    <p><b>Ngưỡng</b> là mức điểm từ đó phát cảnh báo. Ví dụ điểm 0,40 sẽ được báo nếu ngưỡng 0,35, nhưng không nếu ngưỡng 0,50. Đây chỉ là ví dụ. Ngưỡng thực tế khác nhau giữa các lượt và được chọn bằng nhóm bên trong.</p>
    <h3>Vì sao hai cột BA khác nhau?</h3>
    <p><b>BA</b> (balanced accuracy, độ chính xác cân bằng) = trung bình của tỷ lệ bắt đúng dương và nhận đúng âm. Với F_MEAN, <b>BA gộp đoạn = (36/51 + 140/197)/2 = 70,83%</b>.</p>
    <p><b>BA theo người</b> tính tỷ lệ riêng cho từng người rồi lấy trung bình để mỗi người có sức nặng ngang nhau trong từng lớp: <b>(68,45% + 71,66%)/2 = 70,05%</b>. Bộ 248 đoạn có 11 người góp phần dương và 13 người góp phần âm; bộ 219 đoạn tương ứng là 9 và 13.</p>
    <p class="note">“Bắt đúng 83,72% đoạn dương” không đồng nghĩa “BA 83,72%”. “74/176 đoạn âm bị báo nhầm” cũng không phải 74 lượt báo mỗi giờ.</p>
    </section>
    """)
    sections.append(f"""
    <section class="sheet" id="models"><div class="kicker">Phép so A · Cùng 248 đoạn, 29 phiên, 13 người</div>
    <h2>Những cách học mới đã thử</h2>
    <p>Giữ nguyên <b>51 đoạn dương, 197 đoạn âm</b>, camera, phép chia người và đáp án trung bình RT ≥450 ms. Chỉ thay cách học hoặc ghép điểm như từng chặng đã ghi trước khi chạy.</p>
    {comparison_table(new_items, FULL, 51, 197, small=True)}
    <p class="note">Mặc định chọn ngưỡng có BA theo người cao nhất ở nhóm trong. “Ưu tiên bắt thêm” chọn mức bắt đúng cao nhất trong vùng BA cách mức tốt nhất không quá 2 điểm phần trăm ở nhóm trong; không bảo đảm chỉ mất 2 điểm ở người giữ ngoài.</p>
    <div class="callout"><b>Không có ứng viên mới nào đồng thời bỏ sót ít hơn 15 đoạn và đạt BA theo người ít nhất 70,05%.</b> Học mức phản ứng liên tục có thể hạ bỏ sót xuống 7/51, nhưng báo nhầm tới 120/197 và BA chỉ 50,39%; không phù hợp yêu cầu tăng cả BA.</div>
    <p>“Học mức phản ứng liên tục” dùng 1.000 chia cho RT trung bình tương lai. “Học tỷ lệ” dùng phần phản ứng ≥500 ms để học, nhưng vẫn chấm bằng nhãn 450 ms ban đầu. “Cây sửa lỗi nối tiếp” (boosting) thêm cây để sửa lỗi của cây trước. “Ghép thứ hạng” đổi mỗi điểm thành vị trí tương đối trong điểm nhóm trong rồi lấy trung bình, tránh cộng hai đơn vị khác nhau.</p>
    <h3>Vì sao nhánh tỷ lệ có BA gộp cao hơn nhưng BA theo người thấp hơn?</h3>
    <p>Nó sửa 4 bỏ sót ở Người 4, 5, 14 nhưng tạo 3 bỏ sót mới ở Người 2, 10, 11. Người 2 và 10 chỉ có một đoạn dương, nên mỗi lỗi mới làm tỷ lệ bắt đúng của người đó giảm mạnh. Kết quả tổng đoạn tốt hơn không đồng nghĩa phân bố tốt hơn giữa người. Vì đã chọn BA theo người làm chỉ số chính, không đổi sang BA gộp để tuyên bố nhánh này thắng.</p>
    <h3>Thầy có giúp không? Đối chứng đúng cặp của vòng trước</h3>
    {comparison_table(teacher_items, FULL, 51, 197, small=True)}
    <p class="note">Ba dòng dùng cùng quy trình chọn trò ở nhóm trong. “Làm mềm nhãn” dùng mức trung bình thay điểm riêng từng đoạn của thầy. Các dòng này không phải cùng cấu hình cố định với F_MEAN. Kết quả chỉ cho thấy cách truyền kiến thức đã thử chưa giúp; không chứng minh mọi loại thầy đều vô ích.</p>
    </section>
    """)
    sections.append(f"""
    <section class="sheet" id="timing"><div class="kicker">Phép so B · Cùng 219 đoạn, 43 dương, 176 âm</div>
    <h2>Báo sớm rồi kiểm tra lại có giúp không?</h2>
    <p>Giữ cùng đoạn đáp án, chỉ dịch mốc cắt camera. Ví dụ đoạn PVT giây 150-180: dự đoán ở giây 120 là mốc 30 giây; ở giây 140 là mốc 10 giây.</p>
    <svg class="timeline" viewBox="0 0 760 140" role="img" aria-label="Cùng đoạn PVT 150 đến 180, dùng camera 60 đến 120 cho mốc 30 giây; camera 80 đến 140 cho mốc 10 giây">
      <rect x="80" y="12" width="300" height="30" rx="5" fill="#dcebed"/><text x="90" y="32" font-size="14" fill="#18333e">Camera 60-120</text>
      <rect x="180" y="62" width="300" height="30" rx="5" fill="#cdebe2"/><text x="190" y="82" font-size="14" fill="#18333e">Camera 80-140</text>
      <rect x="530" y="12" width="150" height="80" rx="5" fill="#f5dfbd"/><text x="545" y="43" font-size="14" fill="#18333e">Đáp án PVT</text><text x="551" y="65" font-size="14" fill="#18333e">150-180</text>
      <line x1="380" y1="27" x2="525" y2="27" stroke="#9d4b16" stroke-width="2"/><text x="407" y="19" font-size="12" fill="#9d4b16">30 giây</text>
      <line x1="480" y1="77" x2="525" y2="77" stroke="#9d4b16" stroke-width="2"/><text x="482" y="108" font-size="12" fill="#9d4b16">10 giây</text>
      <text x="80" y="132" font-size="12" fill="#5a6c76">Phút đầu đã quan sát được dùng thêm làm mốc tham chiếu. Thời gian xử lý chưa được đo.</text>
    </svg>
    {comparison_table(timing_items, PAIRED, 43, 176, small=True)}
    <p><b>Quy tắc giữ lại để kiểm tiếp:</b> nếu mốc 30 đã báo thì giữ cảnh báo đó. Nếu chưa báo, đến mốc 10 kiểm lại bằng ngưỡng riêng của mốc 10; một trong hai báo thì đoạn đó được tính là có cảnh báo. Đây là phép <b>OR</b>, nghĩa là “hoặc”.</p>
    <div class="two"><div class="callout"><b>43 đoạn dương</b><br>29 báo lần đầu ở mốc 30.<br>7 chỉ bắt thêm ở mốc 10.<br>7 vẫn bị bỏ sót.</div><div class="caution"><b>176 đoạn âm</b><br>51 báo nhầm ở mốc 30.<br>23 báo nhầm thêm ở mốc 10.<br>Tổng 74/176, tức 42,05%.</div></div>
    <p><b>Nhóm mới chuyển chậm:</b> theo phút PVT trước mốc 30, có 16 đoạn trước chưa chậm nhưng tương lai chậm. Chỉ mốc 30 bỏ sót 12/16; mốc 10 và quy tắc hai mốc đều bỏ sót 6/16. Nhóm 27 đoạn đã chậm từ trước: hai mốc bỏ sót 1/27. Đây là chuyển trạng thái trung bình PVT, chưa phải khởi phát ngủ.</p>
    <p class="note">Chỉ 219/248 đoạn có đủ camera ở cả ba mốc 0, 10, 30. Mô hình mốc 30 phải học lại trên cùng 219 đoạn để so công bằng. 29 đoạn bị loại có 8 đoạn dương, đều được F_MEAN gốc bắt đúng. Kết quả 70,05% và 59,18% vì vậy khác cả nhóm chấm và nhóm học. Bộ chung còn được lọc hồi cứu theo độ phủ ở các mốc muộn; khi chạy thật, mốc 30 chưa biết sau đó có đủ tín hiệu hay không.</p>
    </section>
    """)
    sections.append(f"""
    <section class="sheet" id="ly-do"><div class="kicker">Diễn giải bằng chứng và giới hạn</div><h2>Điều gì đã giúp, điều gì chưa chắc?</h2>
    {comparison_table(historical_items, FULL, 51, 197, small=True)}
    <p><b>Bằng chứng trực tiếp:</b> với cùng mô hình cây, thêm thông tin về thay đổi theo thời gian và so với phút đầu giúp bỏ sót 24 → 16, BA 56,99% → 64,45%. Ghép với mô hình 10 số đo đưa BA lên 70,05%. Vì chưa bỏ riêng từng nhóm để so, không quy toàn bộ lợi ích cho lông mày, miệng, mắt hay phút tham chiếu.</p>
    <p><b>Hạ ngưỡng không đủ:</b> nó có thể bắt thêm nhưng đồng thời tăng báo nhầm rất nhiều. <b>Học đích liên tục cũng chưa đủ:</b> số đo camera hiện có và khác biệt giữa người có thể hạn chế việc học mức phản ứng; đây là giả thuyết, không phải nguyên nhân đã chứng minh.</p>
    <p><b>Hai mốc có lỗi khác nhau:</b> thông tin gần đoạn đích sửa một số bỏ sót của mốc xa, nên phép “hoặc” bắt thêm. Bảy đoạn được cứu tập trung ở <b>3 người: Người 4 (1), 6 (3), 9 (3)</b>. Không coi lợi ích này đã đồng đều trên mọi người.</p>
    <img class="chart" src="data:image/png;base64,{encoded}" alt="Ba biểu đồ cùng nhóm 219 đoạn: bỏ sót, báo nhầm và BA theo người cho mốc 30, mốc 10 và hai mốc"/>
    <h3>Độ chắc chắn của mức tăng BA</h3>
    <p>Lấy mẫu lại <b>2.000 lần theo trọn người</b> (bootstrap): mỗi lần chọn lại 13 người, có thể chọn lặp; mọi đoạn của người được chọn đi cùng nhau. Đây là cách xem kết quả nhạy thế nào với nhóm người, thay vì coi các đoạn cùng người là độc lập.</p>
    <table><thead><tr><th>So sánh BA theo người</th><th>Chênh lệch quan sát<br>(điểm phần trăm)</th><th>Khoảng 95% có điều kiện<br>(điểm phần trăm)</th></tr></thead><tbody>{''.join(urows)}</tbody></table>
    <p>Khoảng có cả số âm và dương: <b>chưa chứng minh hai mốc làm tăng BA ổn định</b>. So chỉ 10 giây, hai mốc ít bỏ sót hơn nhưng BA quan sát còn thấp hơn. Tùy ưu tiên, không có một dòng thắng mọi mặt.</p>
    <p class="note">Các khoảng chỉ xét dự đoán đã cố định; chưa tính hết việc học lại, chọn ngưỡng, lọc dữ liệu và thử nhiều hướng trên cùng nhóm. Vòng đánh giá tách người giúp tránh dùng đáp án của người đó để chọn ngưỡng trong lượt, nhưng không biến toàn bộ quá trình thăm dò thành kiểm chứng độc lập.</p>
    </section>
    """)
    sections.append("""
    <section class="sheet" id="huong-tiep"><div class="kicker">Căn cứ học thuật và quyết định tiếp theo</div><h2>Cảnh báo sớm nên được đặt mục tiêu thế nào?</h2>
    <p><b>Không có mốc “báo trước an toàn” chung được thiết lập bởi các nguồn đã xem.</b> Mốc 30 giây của dự án là khoảng trước đầu đoạn phản ứng cần dự báo; không phải thời gian xử lý an toàn được nghiên cứu xác nhận.</p>
    <div class="two"><div>
      <h3>Điều nghiên cứu có hỗ trợ</h3>
      <p>Basner và Dinges ưu tiên chỉ số phản ứng chậm kiểu lapse và tốc độ phản ứng trong đánh giá ảnh hưởng thiếu ngủ. Bài không xác nhận đoạn 30 giây hay ngưỡng trung bình 450 ms của dự án. <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC3079937/">[S2]</a></p>
      <p>Anderson và cộng sự thấy phản ứng chậm có thể xảy ra khi mắt mở, mắt nhắm hoặc nhìn đi chỗ khác. Vì vậy không đồng nhất PVT chậm với ngủ gật. <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC2817906/">[S3]</a></p>
    </div><div>
      <h3>Căn cứ cho nhánh dự báo sự kiện</h3>
      <p>Makowski và cộng sự dùng 60 giây tín hiệu mắt để dự báo nhắm liên tục ít nhất 1 giây <b>trong 10 giây tới</b>, và chấm riêng ca chưa có sự kiện trước đó. “Trong 10 giây” không bảo đảm “sớm đủ 10 giây”. <a href="https://proceedings.mlr.press/v226/makowski24a/makowski24a.pdf">[S5]</a></p>
      <p>Đó là nhãn hành vi dựa trên mắt; muốn khẳng định giấc ngủ sinh lý cần bằng chứng phù hợp khác. Các nguồn đã chọn chưa cho mốc dự báo cố định riêng cho lông mày hoặc miệng.</p>
    </div></div>
    <h3>Hướng nên làm tiếp, theo thứ tự</h3>
    <ol>
      <li><b>Khóa cách đang có để kiểm ở người mới.</b> Giữ F_MEAN và cách báo 30 rồi 10 giây; giữ chỉ 30 và chỉ 10 làm đối chứng. Định trước cách xử lý mất camera và ghi thời điểm phát cảnh báo thật. Không chọn ngưỡng bằng đáp án người mới.</li>
      <li><b>Giữ hai câu hỏi nghiên cứu riêng.</b> Câu hỏi A: dự báo phản ứng PVT tương lai, cần camera và PVT đồng bộ. Câu hỏi B: dự báo sự kiện nhắm mắt kéo dài sắp bắt đầu, cần mốc sự kiện do người chấm độc lập. Nhãn KSS (điểm tự báo buồn ngủ) của cả phiên hoặc nhãn UTA của video không thay thế các mốc này.</li>
      <li><b>Với câu hỏi B, bắt đầu ở phạm vi 10 giây.</b> Lấy cảm hứng từ S5, chấm sự kiện nhắm dài mới bắt đầu trong 10 giây sau cảnh báo. Báo riêng tỷ lệ được bắt trước ít nhất 5 giây. Mức 5 giây là tiêu chí thăm dò của dự án, chưa là thời gian an toàn được xác nhận.</li>
      <li><b>Tái dùng đặc trưng để thử đích học phù hợp.</b> Khi đã có nhãn sự kiện, thử một đầu ra riêng cho nguy cơ sự kiện mới; dùng cùng đặc trưng và mô hình đơn giản trước. Đáp án mới làm thay đổi câu hỏi học, nên phải có đối chứng cùng nhãn. Đây là đề xuất, chưa chạy và chưa có số điểm.</li>
      <li><b>Chỉ quay lại thầy sau khi có đối chứng camera tốt.</b> Nếu thầy có thông tin hữu ích cho cùng đích và đúng thời điểm, so trò không thầy, làm mềm nhãn và trò có thầy bằng cùng người/cách chấm. Chưa có lý do mở lại lưới mọi loại thầy hoặc học lại mạng mắt ngay.</li>
    </ol>
    <div class="callout"><b>Điều kiện để nói “đúng lúc, đúng chỗ”:</b> báo số sự kiện mới bị bỏ sót; độ sớm thực sau thời gian xử lý; lượt báo nhầm trên mỗi giờ có dữ liệu chấm; tỷ lệ thời gian hệ thống không nhìn rõ. Một sự kiện chỉ tính một lần bắt đúng, cảnh báo sau khởi phát tính là muộn.</div>
    <p><b>Nếu chưa đạt:</b> xem chính những sự kiện bị bỏ sót trên nhóm phát triển để chọn một thay đổi có lý do; giữ nhóm kiểm cuối chưa sử dụng. Nếu dữ liệu không có mốc sự kiện, tiếp tục gọi kết quả là dự báo suy giảm phản ứng, chưa công bố đã giải quyết báo trước ngủ gật.</p>
    <p class="note">Hướng trên là bước nghiên cứu tiếp theo được đề xuất. Không có thử nghiệm người mới, nhãn sự kiện mới, mô hình triển khai hay tối ưu phần cứng nào được thực hiện trong báo cáo này.</p>
    </section>
    """)
    sections.append(f"""
    <section class="sheet" id="tra-cuu"><div class="kicker">Tra cứu và hồ sơ kiểm chứng</div><h2>Thuật ngữ và nguồn để viết báo cáo</h2>
    <table class="small"><thead><tr><th>Từ gặp trong báo cáo</th><th style="text-align:left;white-space:normal">Hiểu đơn giản</th></tr></thead><tbody>
    <tr><td>Dương / âm</td><td style="text-align:left;white-space:normal">Có / không đạt điều kiện RT trung bình ≥450 ms; không có nghĩa đã xác nhận ngủ / tỉnh.</td></tr>
    <tr><td>Bỏ sót (FN) / báo nhầm (FP)</td><td style="text-align:left;white-space:normal">Đoạn dương không báo / đoạn âm lại báo.</td></tr>
    <tr><td>Recall / FPR</td><td style="text-align:left;white-space:normal">Tỷ lệ bắt đúng trong các đoạn dương / tỷ lệ báo nhầm trong các đoạn âm.</td></tr>
    <tr><td>Đặc trưng (feature)</td><td style="text-align:left;white-space:normal">Một số đo rút từ camera, ví dụ tỷ lệ nhắm mắt; không phải nhãn đáp án.</td></tr>
    <tr><td>Lapse</td><td style="text-align:left;white-space:normal">Một phản ứng chậm; lượt thử tỷ lệ dùng RT ≥500 ms. Khác với trung bình cả đoạn ≥450 ms.</td></tr>
    <tr><td>Thầy / trò</td><td style="text-align:left;white-space:normal">Mô hình thầy tạo thông tin hướng dẫn khi học; trò là mô hình dự kiến dùng camera để dự đoán.</td></tr>
    <tr><td>Người giữ ngoài / nhóm trong</td><td style="text-align:left;white-space:normal">Người dành riêng để chấm lượt đó / người dùng học và chọn ngưỡng của lượt đó.</td></tr>
    <tr><td>Kiểm độc lập / tập phát triển</td><td style="text-align:left;white-space:normal">Dữ liệu chưa dùng chọn hướng / dữ liệu được dùng thử và điều chỉnh thiết kế.</td></tr>
    </tbody></table>
    <h3>Nguồn học thuật gốc</h3><ol class="refs">{refs}</ol>
    <h3>Những gì đã được đối chiếu</h3>
    <p class="filelist">Hai agent Sol đã hoàn tất kiểm điểm cảnh báo, phép chia người, ngưỡng, khớp mã đoạn và đích phản ứng. Bước tổng hợp kiểm lại 26 ngưỡng ghép thứ hạng, 10 dòng mô hình mới, 18 dòng mô hình theo thời điểm, quy tắc hai mốc và cách lấy mẫu lại giữ trọn người. Không học lại mô hình trong bước kiểm cuối.</p>
    <p class="filelist">Bản HTML có phụ lục toàn bộ 46 điểm vận hành trên 248 đoạn và các điểm trên 219 đoạn. Các tệp gốc giữ nguyên. Số liệu và mã tổng hợp nằm trong thư mục cùng bản HTML:</p>
    <ul class="filelist"><li><a href="final_analysis.json">final_analysis.json</a>: số liệu, thay đổi theo người, khoảng 95% và mã kiểm toàn vẹn tệp.</li>
    <li><a href="consolidate_results.py">consolidate_results.py</a>: mã tính lại, không huấn luyện.</li>
    <li><a href="../research/NGHIEN_CUU_CANH_BAO_SOM.txt">Bản đối chiếu nghiên cứu</a> và <a href="../research/sources.json">sổ nguồn</a>: phần đã đọc và giới hạn từng nguồn.</li></ul>
    <p class="footer">Mạch viết báo cáo: giới hạn của nhãn và cảnh báo cũ → cân bằng cách học theo người → khai thác diễn biến camera → ghép mô hình bù lỗi → kiểm vai trò thầy bằng đối chứng → so cùng đích ở các mốc thời gian → kiểm người mới và sự kiện có mốc bắt đầu.</p>
    </section>
    """)
    all_original = comparison_table([(html.escape(k), k) for k in FULL], FULL, 51, 197, small=True)
    all_paired = comparison_table([(html.escape(k), k) for k in PAIRED], PAIRED, 43, 176, small=True)
    appendix = f'<section class="sheet appendix no-print" id="phu-luc"><h2>Phụ lục tra cứu trên HTML</h2><p>Mã nhánh được giữ để đối chiếu tệp kết quả. Ba mươi sáu dòng cũ cộng mười dòng mới; các cấu hình kém cũng được lưu.</p><details><summary>Mở toàn bộ 46 điểm vận hành trên 248 đoạn</summary>{all_original}</details><details><summary>Mở toàn bộ 21 điểm vận hành trên 219 đoạn</summary>{all_paired}</details><p><a href="final_analysis.json">Tải số liệu có khoảng bất định và phân bố theo người</a></p></section>'
    doc = ('<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
           '<title>Giảm bỏ sót và cảnh báo sớm - Báo cáo 06/12/2026</title><style>' + css + '</style></head><body>'
           '<nav class="no-print"><a href="#ket-luan">Kết luận</a><a href="#pipeline">Cách hoạt động</a><a href="#models">Mô hình</a><a href="#timing">Thời điểm</a><a href="#ly-do">Lý do</a><a href="#huong-tiep">Bước tiếp</a><a href="#tra-cuu">Nguồn</a><a href="#phu-luc">Phụ lục</a></nav>'
           + ''.join(sections) + appendix + '</body></html>')
    (HERE / 'BAO_CAO_CANH_BAO_SOM.html').write_text(doc, encoding='utf-8')
    print(json.dumps({'html': str(HERE / 'BAO_CAO_CANH_BAO_SOM.html'), 'sections': len(sections),
                      'original_rows': len(FULL), 'paired_rows': len(PAIRED)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
