"""Generate the report only from finished and verified comparisons."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import ROOT,read,dump,sha

LABELS={"CAM36":"Camera 36 số",
        "GEOMETRIC":"Massoz-inspired — điểm mí dự án",
        "AUTHORSEQ":"Massoz-inspired — chuỗi tác giả"}

def fmt(x):
    return f"{100*x:.1f}%".replace(".",",")

def delta(x):
    return f"{100*x:+.1f}".replace(".",",")

def main():
    from completion_guard import require_complete
    require_complete(ROOT)
    verified=read(ROOT/"final_verification.json")
    assert verified["passed"]
    analysis=read(ROOT/"analysis.json");rows=analysis["results"]
    result={r["method"]:r for r in rows}
    diffs={(r["method"],r["metric"]):r for r in analysis["paired_differences"]}
    intervals=list(csv.DictReader((ROOT/"metric_intervals.csv").open(encoding="utf-8-sig")))
    budget=list(csv.DictReader((ROOT/"training_budget.csv").open(encoding="utf-8-sig")))
    budget_summary="; ".join(f"{LABELS[r['method']]}: {r['inner_fits_reached_cap']}/{r['inner_fits']} lượt bên trong chạm giới hạn {r['maximum_epochs']} vòng" for r in budget)
    ci={(r["method"],r["metric"]):(float(r["low"]),float(r["high"])) for r in intervals}
    table=["| Cách làm | Phát hiện chậm | Báo nhầm | Mới chuyển chậm | AUC | Độ đúng cân bằng |",
           "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        table.append(f"| {LABELS[r['method']]} | {r['tp']}/{r['tp']+r['fn']} ({fmt(r['recall'])}) | "
                     f"{r['fp']}/{r['fp']+r['tn']} ({fmt(r['fpr'])}) | "
                     f"{r['new_slow_tp']}/{r['new_slow_n']} ({fmt(r['new_slow_recall'])}) | "
                     f"{r['auc']:.3f} | {fmt(r['ba'])} |")
    g=result["GEOMETRIC"];c=result["CAM36"];a=result["AUTHORSEQ"]
    gap=diffs["GEOMETRIC","ba"]
    new_gap=diffs["GEOMETRIC","new_slow_recall"]
    author_gap=diffs["AUTHORSEQ","ba"]
    within={r["method"]:r for r in csv.DictReader((ROOT/"within_session.csv").open(encoding="utf-8-sig"))
            if r["session"]=="UNWEIGHTED_MEAN"}
    if gap["low"]>0:
        judgement="Biến thể dùng điểm mí dự án đạt độ đúng cân bằng cao hơn camera36 trong phép so này; khoảng bất định theo người cũng nằm trên 0."
    elif gap["high"]<0:
        judgement="Camera36 đạt độ đúng cân bằng cao hơn biến thể dùng điểm mí dự án trong phép so này; khoảng bất định theo người cũng cho cùng chiều."
    else:
        judgement="Chưa xác lập bên nào tốt hơn ổn định: khoảng bất định của chênh lệch độ đúng cân bằng còn chứa 0."
    ci_text=[]
    for arm in ("GEOMETRIC","AUTHORSEQ"):
        for metric,name in (("ba","độ đúng cân bằng"),("recall","phát hiện chậm"),
                            ("fpr","báo nhầm"),("new_slow_recall","phát hiện mới chuyển chậm")):
            q=diffs[arm,metric]
            ci_text.append(f"| {LABELS[arm]} | {name} | {delta(q['difference'])} | "
                           f"[{delta(q['low'])}; {delta(q['high'])}] |")
    strict=analysis["strict_sensitivity"]
    strict_lines=["| Cách làm | Phát hiện chậm | Báo nhầm | Mới chuyển chậm |",
                  "|---|---:|---:|---:|"]
    for r in strict:
        strict_lines.append(f"| {LABELS[r['method']]} | {r['tp']}/{r['tp']+r['fn']} | "
                            f"{r['fp']}/{r['fp']+r['tn']} | {r['new_slow_tp']}/{r['new_slow_n']} |")
    text=f"""# Kết quả so sánh dự báo dựa trên Massoz với camera36

**Đã chạy xong cả 13 lượt giữ riêng người cho mỗi nhánh.** Đây là hai biến thể dự báo **dựa trên Massoz**, đã đổi đầu ra sang phản ứng chậm trong 30–60 giây tiếp theo; không phải tái hiện nguyên bản bài năm 2018.

## 1. Kết quả chính để đưa vào quyển

Cùng **215 thời điểm, 13 người, 29 phiên**: 47 khoảng chậm, 168 không chậm, 18 mới chuyển chậm. Cả ba cách học và chấm trên cùng danh sách.

Ví dụ: tại giây 300, mô hình chỉ xem camera từ giây 180 đến trước giây 300, rồi dự báo phản ứng trong khoảng giây 330 đến trước giây 360. “Mới chuyển chậm” nghĩa là trung bình phản ứng trong 60 giây trước thời điểm dự báo dưới 450 mili giây, nhưng trung bình của khoảng tương lai từ 450 mili giây trở lên; không phải nhãn xác nhận bắt đầu ngủ.

{chr(10).join(table)}

**Đọc trực tiếp kết quả:** nhánh điểm mí phát hiện ít hơn camera {c['tp']-g['tp']} khoảng chậm, đồng thời báo nhầm ít hơn {c['fp']-g['fp']} khoảng không chậm. Nhánh chuỗi tác giả phát hiện thêm {a['tp']-c['tp']} khoảng chậm và thêm {a['new_slow_tp']-c['new_slow_tp']} khoảng mới chuyển chậm, nhưng tăng {a['fp']-c['fp']} báo nhầm. Vì vậy không thể chỉ nhìn số phát hiện cao nhất để chọn bên tốt nhất.

Phát hiện chậm càng cao càng tốt; báo nhầm càng thấp càng tốt. AUC là khả năng xếp khoảng chậm có điểm nguy cơ cao hơn khoảng không chậm; 0,5 tương đương không phân biệt được. Độ đúng cân bằng là trung bình tỷ lệ phát hiện chậm và tỷ lệ nhận đúng không chậm.

Mỗi tỷ lệ tính trên **khoảng thời gian**, không phải số người. Quy tắc báo nhầm ≤20% chỉ dùng chọn ngưỡng từ người ở vòng trong; tỷ lệ báo nhầm trên người được chấm có thể cao hơn 20%. Không chỉnh ngưỡng sau khi thấy điểm của người đó.

Khoảng bất định 95% bên dưới ước lượng độ dao động khi lấy lại nhóm người từ 13 người hiện có. Nếu khoảng chênh lệch chứa 0, dữ liệu chưa loại trừ khả năng không có ưu thế; điều đó cũng không chứng minh hai cách làm bằng nhau.

**{judgement}** Chênh lệch độ đúng cân bằng của nhánh điểm mí so với camera là {delta(gap['difference'])} điểm phần trăm, khoảng bất định 95% [{delta(gap['low'])}; {delta(gap['high'])}].

Về chuyển trạng thái: camera phát hiện {c['new_slow_tp']}/18; nhánh điểm mí {g['new_slow_tp']}/18; nhánh chuỗi tác giả {a['new_slow_tp']}/18. Đây là con số cần tách riêng khi nói về báo trước, vì phát hiện tình trạng chậm kéo dài dễ bị hiểu thành dự báo khởi phát.

Riêng nhánh điểm mí, chênh lệch phát hiện mới chuyển chậm so với camera là {delta(new_gap['difference'])} điểm phần trăm, khoảng bất định 95% [{delta(new_gap['low'])}; {delta(new_gap['high'])}]. Khoảng này nằm dưới 0 trong phép lấy lại theo người hiện tại: kết quả về chuyển trạng thái của nhánh này thấp hơn camera trong lượt thử này. Chưa tách được nguyên nhân do bộ đo mí, biểu diễn hay cách học.

Nhánh chuỗi tác giả có độ đúng cân bằng cao hơn camera {delta(author_gap['difference'])} điểm phần trăm, nhưng khoảng [{delta(author_gap['low'])}; {delta(author_gap['high'])}] còn chứa 0; **chưa chứng minh cải thiện ổn định**. Trong những lần phát hiện chậm đúng, {c['tp']-c['new_slow_tp']}/{c['tp']} của camera, {g['tp']-g['new_slow_tp']}/{g['tp']} của nhánh điểm mí và {a['tp']-a['new_slow_tp']}/{a['tp']} của chuỗi tác giả thuộc nhóm đã chậm từ trước. Khả năng dự báo chuyển trạng thái vẫn là hạn chế cần nêu rõ.

## 2. Hai nhánh Massoz khác nhau ở đâu?

- **Điểm mí dự án:** dùng khoảng cách giữa các điểm mí trên–dưới và cấu trúc nhiều thang Massoz. Các quan sát hợp lệ truy được về khung nguồn; đã kiểm không lấy khung sau thời điểm dự báo. Phần thiếu được điền bằng trung bình từ nhóm học. Bộ đo hình học còn thô, không phải bộ hồi quy khoảng cách mí bằng ảnh của Massoz.
- **Chuỗi tác giả:** dùng đúng chuỗi khoảng cách mí được công bố, đã ghép phiên bằng nội dung tệp phản ứng trùng hoàn toàn. Tuy nhiên chưa xác minh được thời gian nguồn của từng giá trị và danh tính từng người đã học trong bộ đọc mí. Kết quả này là đối chiếu bổ sung trên biểu diễn xử lý sẵn, chưa đủ chứng minh toàn hệ thống chỉ nhận quá khứ hoặc chưa từng học ảnh của người chấm.

Hai nhánh đều dùng 120 giây lịch sử, hai đoạn 60 giây qua chung bộ trích, và một đầu dự báo tương lai. Có hiệu chỉnh từ quá khứ cá nhân. Chỉ một cấu hình và một quy tắc khởi tạo, tối đa 60 vòng học; số vòng cuối chọn từ người vòng trong. Không chọn cấu hình theo điểm của người chấm.

Thực tế sử dụng giới hạn học: {budget_summary}. “Chạm giới hạn” nghĩa là lượt đó đã chạy tới số vòng tối đa; không tự coi mô hình đã học đủ hoặc lấy điểm chấm để tăng số vòng. [Số vòng học đã dùng](training_budget.csv).

| Thành phần | Massoz 2018 nguyên bản | Biến thể đã chạy trong đồ án |
|---|---|---|
| Câu hỏi | Phân loại mức buồn ngủ ở bốn thang quanh hiện tại | Dự báo phản ứng chậm trong 30–60 giây tiếp theo |
| Chuỗi đầu vào | 60 giây khoảng cách mí | 120 giây, chia hai đoạn 60 giây |
| Nhãn khi chấm | Phản ứng đã chuẩn hóa; bỏ vùng không rõ 400–500 mili giây | Trung bình phản ứng thô ≥450 mili giây; giữ vùng gần ngưỡng |
| Chia người | 29 người; mỗi lượt 23 học, 5 chọn mô hình, 1 chấm | 13 người; mỗi lượt 12 dùng cho học/chọn bên trong, 1 chấm |
| Ý nghĩa phép so | Kết quả công bố của bài gốc | So các cách làm trên cùng dữ liệu và đích tương lai của đồ án |

Đối chiếu nội dung tệp phản ứng đã xác minh 36/36 phiên DROZY tương ứng với kho tác giả, bao gồm đủ 29 phiên đang dùng. Đây là bằng chứng mạnh hơn việc chỉ thấy cùng tên bộ dữ liệu; không có nghĩa mọi phiên bản nhãn và bộ xử lý đầu vào giống nhau. [Ánh xạ phiên](../development_session_mapping.json).

## 3. Kết luận có thể dùng

> Trên cùng 215 thời điểm đủ đầu vào thuộc 13 người, camera 36 đặc trưng phát hiện {c['tp']}/47 khoảng phản ứng chậm, báo nhầm {c['fp']}/168 khoảng không chậm và phát hiện {c['new_slow_tp']}/18 khoảng mới chuyển chậm. Biến thể dự báo dựa trên Massoz dùng khoảng cách từ điểm mí đạt các số tương ứng {g['tp']}/47, {g['fp']}/168 và {g['new_slow_tp']}/18. {judgement} Phép đối chiếu bổ sung dùng chuỗi mí do tác giả phát hành đạt {a['tp']}/47, {a['fp']}/168 và {a['new_slow_tp']}/18, nhưng còn giới hạn về khả năng truy vết thời gian và nguồn học của bộ đọc mí. Các kết quả phản ánh những biến thể dự báo trong điều kiện nghiên cứu hiện tại, chưa cho phép khẳng định hơn hoặc kém phương pháp Massoz nguyên bản.

Hai mẫu F30_6-1_t480 và F30_6-1_t540 không đạt quy tắc mất chuỗi tối đa 2 giây đã khóa; cả hai đều không chậm. Vì học lại camera trên tập 215, không thay số này vào bảng cũ 217 mẫu mà bỏ chú thích. Giữ bảng cũ cho nghiên cứu học từ thầy và bảng này cho phép so Massoz.

**Cách đưa vào quyển:** đặt bảng ba nhánh này ở mục “So sánh với biến thể dựa trên Massoz”; dùng phát hiện chậm, báo nhầm và mới chuyển chậm làm ba con số dễ đọc, kèm độ đúng cân bằng và khoảng bất định. Các bảng từng người, trong từng phiên và đồng bộ nghiêm để ở phần phân tích hoặc phụ lục. Phép so này không có nhánh học từ thầy nên tự nó không thay đổi kết luận về lợi ích của thầy ở bảng cũ.

13 người đã được dùng phát triển nhiều lần; chưa phải xác nhận độc lập. Bộ điểm mắt chỉ được máy kiểm ảnh, chưa có nhãn mí do người thật duyệt. Không kết luận ngủ sinh lý, khả năng cảnh báo lái xe thực tế, hoặc kiến trúc nào tối ưu.

## 4. Chênh lệch và kiểm tra

Khoảng bất định 95% lấy lại nguyên người 10.000 lần, giữ hai mô hình ghép cặp trên cùng mẫu. Đơn vị bảng sau là **điểm phần trăm**; chênh lệch báo nhầm dương là bất lợi. Đây là độ bất định của dự báo đã lưu, chưa bao gồm việc học lại hay thay khởi tạo.

| Nhánh so với camera36 | Chỉ số | Chênh lệch | Khoảng bất định 95% |
|---|---|---:|---:|
{chr(10).join(ci_text)}

Phân tích phụ trên giao với tập đạt đồng bộ nghiêm cũ:

{chr(10).join(strict_lines)}

Phân tích phụ này giữ mô hình đã học trên 215 mẫu, chọn ngưỡng bằng các hàng đạt đồng bộ ở vòng trong và chỉ chấm các hàng đạt đồng bộ ngoài. Không phải thí nghiệm học lại sau khi lọc đồng bộ.

Trong {within['CAM36']['n']} phiên có cả khoảng chậm và không chậm, AUC được tính riêng từng phiên rồi lấy trung bình là {float(within['CAM36']['auc']):.3f} cho camera, {float(within['GEOMETRIC']['auc']):.3f} cho điểm mí và {float(within['AUTHORSEQ']['auc']):.3f} cho chuỗi tác giả. Vì vậy điểm AUC gộp cao hơn của chuỗi tác giả chưa đồng nghĩa theo dõi biến động trong cùng phiên tốt hơn camera. [Kết quả trong từng phiên](within_session.csv) · [Chia theo trạng thái trước đó](transitions.csv).

Kiểm tra cuối: tái nạp và đối chiếu {verified['neural_checkpoint_replays']} mô hình mạng đã lưu; kiểm {verified['inner_scope_checks']} phạm vi chia người bên trong; kiểm mốc tham chiếu cá nhân cho {verified['reference_availability_checks']} thời điểm; {verified['source_files_unchanged']} tệp nguồn/kết quả cũ không đổi.

[Giao thức và khác biệt so với bài](GIAO_THUC_DA_KHOA.md) · [Kết quả từng người](by_person.csv) · [Khoảng chênh](paired_differences.csv) · [Kiểm tra cuối](final_verification.json).

![Ba chỉ số chính cùng khoảng bất định theo người](comparison.png)

[Biểu đồ để chèn quyển, dạng PDF](comparison.pdf).

## 5. Phần thiếu đã xử lý và giới hạn còn lại

- Đã tạo đầu vào khoảng cách từ điểm mí có mốc nguồn, kiểm 217 lần cắt bỏ dữ liệu tương lai, đối chiếu lại 48 ảnh, khóa quy tắc mất dữ liệu và học/chấm cùng tập. Nhận xét ảnh vẫn là của máy.
- Đã học lại camera và hai nhánh dựa trên Massoz. Bộ điều phối ban đầu gặp lỗi đặt lại luồng PyTorch khi tái dùng tiến trình; các người còn thiếu được chạy trong tiến trình riêng, giữ nguyên mã học, dữ liệu, cấu hình và quy tắc khởi tạo. [Ghi nhận thực thi](EXECUTION_NOTE.md).
- Đối chứng bỏ mẫu tương đương (C) trong kiểm tra đồng bộ vẫn không có nhóm ghép đầy đủ về số mẫu chậm, người và phiên. Cho phép huấn luyện không khắc phục thiếu hụt dữ liệu này; không ép tạo một đối chứng lệch rồi quy nguyên nhân cho đồng bộ. [Kiểm chứng A/B và khả năng ghép C](../../massoz_precomparison_audit_20261210_run01/BAO_CAO_BO_SUNG.md).
- Chưa xác minh toàn bộ cách tạo chuỗi mí tác giả, chưa phục hồi đầy đủ chuẩn hóa bộ đọc ảnh nguyên bản, chưa có người mới độc lập. Các điểm này giới hạn phạm vi kết luận, không được đánh dấu đã hoàn tất.

Các tài liệu `TRANG_THAI_SO_SANH.md`, `VIET_QUYEN_TRUOC.md` ở thư mục cha và báo cáo kiểm chứng cũ phản ánh thời điểm trước huấn luyện; trạng thái thực nghiệm hiện hành nằm trong báo cáo này và [training_completion.json](training_completion.json).

Nguồn phương pháp: [Massoz, Verly và Van Droogenbroeck (2018), *Multi-Timescale Drowsiness Characterization Based on a Video of a Driver’s Face*](https://pmc.ncbi.nlm.nih.gov/articles/PMC6165048/). Không đặt độ đúng 94,22% của bài gốc cạnh các tỷ lệ phát hiện trên đây để kết luận hơn/kém.
"""
    (ROOT/"BAO_CAO_SO_SANH.md").write_text(text,encoding="utf-8")
    # An exportable scientific figure, separating verified and supplementary inputs.
    fig,axes=plt.subplots(1,3,figsize=(11.5,4.8),layout="constrained")
    names=["Camera 36","Điểm mí","Chuỗi tác giả*"];colors=["#176878","#c56a16","#85739c"]
    for ax,(metric,title) in zip(axes,[("recall","Phát hiện chậm ↑"),("fpr","Báo nhầm ↓"),("new_slow_recall","Mới chuyển chậm ↑")]):
        values=[r[metric]*100 for r in rows]
        low=[(r[metric]-ci[r["method"],metric][0])*100 for r in rows]
        high=[(ci[r["method"],metric][1]-r[metric])*100 for r in rows]
        bars=ax.bar(names,values,color=colors,yerr=np.array([low,high]),capsize=4)
        bars[2].set_hatch("//")
        for bar,r in zip(bars,rows):
            if metric=="recall": count=f"{r['tp']}/{r['tp']+r['fn']}"
            elif metric=="fpr": count=f"{r['fp']}/{r['fp']+r['tn']}"
            else: count=f"{r['new_slow_tp']}/{r['new_slow_n']}"
            ax.text(bar.get_x()+bar.get_width()/2,3,count,ha="center",va="bottom",fontsize=10,
                    bbox=dict(facecolor="white",alpha=.85,edgecolor="none",pad=1.5))
        ax.set_ylim(0,105);ax.set_title(title);ax.set_ylabel("%")
        ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
        ax.tick_params(axis="x",rotation=20)
    fig.suptitle("Camera 36 và hai biến thể dự báo dựa trên Massoz\n"
                 "215 thời điểm · 13 người · Khoảng bất định theo người 95%\n"
                 "* Chuỗi tác giả: đối chiếu bổ sung, chưa kiểm mốc từng khung",fontsize=11)
    fig.savefig(ROOT/"comparison.png",dpi=180)
    fig.savefig(ROOT/"comparison.pdf")
    plt.close(fig)
    (ROOT/"README.md").write_text("# Phép so dự báo dựa trên Massoz đã hoàn tất\n\n"
        "Đọc [báo cáo kết quả](BAO_CAO_SO_SANH.md), [giao thức](GIAO_THUC_DA_KHOA.md) "
        "và [kiểm tra cuối](final_verification.json).\n\n"
        "Cả ba nhánh đã học và chấm trên cùng 215 thời điểm thuộc 13 người. "
        "Đây là biến thể cho dự báo tương lai, không phải tái hiện nguyên bản Massoz 2018. "
        "Các ghi chú chưa huấn luyện trong thư mục cha là trạng thái lịch sử.\n",
        encoding="utf-8")
    dump(ROOT/"running.json",dict(state="completed",report=str(ROOT/"BAO_CAO_SO_SANH.md"),
                                  comparison_type="Massoz-inspired forecast variants"))
    dump(ROOT/"artifact_hashes.json",{str(p.relative_to(ROOT)):sha(p) for p in ROOT.rglob("*")
         if p.is_file() and p.name!="artifact_hashes.json" and "__pycache__" not in p.parts})
    print(str(ROOT/"BAO_CAO_SO_SANH.md"))

if __name__=="__main__":
    main()
