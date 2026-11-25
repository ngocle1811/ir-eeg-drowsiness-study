"""Astra integration of bounded follow-ups, preserving negative findings."""
import csv
import shutil
import platform
import sys
from importlib.metadata import version
from pathlib import Path
import numpy as np
from .eye_improvement_20261117 import DEFAULT,SOURCE
from .prepare_eye_learning_20261116 import read,write,table,sha,ROOT


def main(out=DEFAULT):
    write(out/'environment.json',dict(python=sys.version,platform=platform.platform(),
        packages={name:version(name) for name in ['numpy','scikit-learn','torch','joblib']},
        torch_threads=4,device='cpu'))
    arms=[]
    for folder in ['logistic','person_balance','balance_ablation','optimization']:
        for r in read(out/folder/'summary.json'):arms.append(dict(direction=folder,**r))
    write(out/'all_results.json',arms);table(out/'all_results.csv',arms)
    paired=read(out/'paired_evidence.json')
    opt=read(out/'optimization/results.json');manifest=read(out/'optimization/model_manifest.json')
    diagnoses=[]
    for arm in ['seq_raw','image_E30']:
        for seed in [11,29,47]:
            before=next(x for x in opt if x['model']==arm+'_e15' and x['seed']==seed)
            after=next(x for x in opt if x['model']==arm+'_e60' and x['seed']==seed)
            diagnoses.append(dict(model=arm,seed=seed,delta_BA=after['balanced_accuracy']-before['balanced_accuracy'],
                before_correct=before['correct'],after_correct=after['correct'],support=after['support']))
    write(out/'optimization_deltas.json',diagnoses)
    curves=[]
    for person in [2,4,6,7,9,11]:
        for arm in ['seq_raw','image_E30']:
            for seed in [11,29,47]:
                b=next(x for x in manifest if x['person']==person and x['model']==arm and x['seed']==seed and x['epoch']==15)
                a=next(x for x in manifest if x['person']==person and x['model']==arm and x['seed']==seed and x['epoch']==60)
                curves.append(dict(person=person,model=arm,seed=seed,train_BA15=b['train_metrics']['balanced_accuracy'],
                   train_BA60=a['train_metrics']['balanced_accuracy'],train_correct15=b['train_metrics']['correct'],
                   train_correct60=a['train_metrics']['correct'],train_support=a['train_metrics']['support']))
    write(out/'optimization_train_diagnosis.json',curves)
    train_summary={arm:{str(epoch):float(np.mean([m['train_metrics']['balanced_accuracy'] for m in manifest
        if m['model']==arm and m['epoch']==epoch])) for epoch in [15,60]} for arm in ['seq_raw','image_E30']}
    write(out/'optimization_train_summary.json',dict(mean_over_18_fits=train_summary,
        interpretation='descriptive unweighted mean of six folds times three initializations; overlapping training sets'))
    # Keep each direction separately reviewable even though execution used one parent.
    notes={
      'temporal':'Dùng 5 giây cuối hoặc ghép 30+5 giây chưa vượt mốc trên toàn bộ247 đoạn. Trong147 đoạn có mức O thay đổi trong lịch sử đã biết, BA giảm từ0,524 xuống0,484/0,472. Chưa có bằng chứng việc gộp30giây là nguyên nhân chính; không tự coi lịch sử chưa chấm là ổn định.',
      'normalization':'Ghép EAR gốc+tương đối đạt BA0,556; thêm tham chiếu đạt0,540, so với gốc0,592. Giữ thêm thông tin tuyệt đối chưa giải quyết được lỗi trong hai cấu hình đã thử. Chưa kết luận mọi cách chuẩn hóa đều vô ích.',
      'person_balance':'Cân bằng người rồi lớp và dùng cùng trọng số khi chuẩn hóa học đạt BA0,627/F1 trung bình0,630. Chỉ đổi chuẩn hóa học đạt0,605; chỉ đổi trọng số học đạt0,607. Bằng chứng can thiệp cho thấy cả hai bước đóng góp; không chứng minh toàn bộ lỗi do lệch người.'}
    for folder,note in notes.items():
        (out/folder).mkdir(exist_ok=True)
        (out/folder/'KET_QUA.md').write_text('# Kết quả hướng thử\n\n'+note+'\n\nNguồn: all_results.json, các thư mục logistic/person_balance/balance_ablation. Đây là phát triển lặp trên dữ liệu đã xem. Agent Sol đã lỗi hạn mức; Astra thực thi và tổng hợp.\n','utf-8')
    optext=['# Hướng tăng số vòng học','',
       'Giữ kiến trúc, đầu vào, trọng số lớp và thứ tự mẫu; học15→60 vòng. Không chọn vòng tốt nhất từ điểm người giữ lại. Ba số khởi tạo11/29/47, sáu phép giữ riêng người.','',
       '| Mô hình | Khởi tạo | Chênh BA60−15 | Đúng O0/O1/O2 ở60 |','|---|---:|---:|---|']
    for x in diagnoses:optext.append(f"|{x['model']}|{x['seed']}|{x['delta_BA']:+.4f}|{x['after_correct']} / {x['support']}|")
    optext+=['','Điểm trên nhóm học lưu trong optimization_train_diagnosis.json; điểm người giữ lại lưu riêng. Tăng điểm nhóm học không đủ chứng minh cải thiện ở người mới.']
    optext += ['', 'Kết quả: chuỗi EAR gốc tăng BA trung bình 0,474 → 0,564, cả ba khởi tạo cùng tăng; vẫn dưới mốc thống kê 0,592. '
        'Ảnh mắt giảm 0,521 → 0,441: hai khởi tạo giảm, một tăng. BA trung bình trên nhóm học của ảnh lại tăng 0,517 → 0,657. '
        'Đây là dấu hiệu mô hình phù hợp hơn với nhóm học nhưng kém hơn ở người được giữ riêng; không có bằng chứng tăng vòng tiếp sẽ giải quyết vấn đề. '
        'Trung bình nhóm học lấy đều 18 mô hình có nhóm học chồng nhau, chỉ dùng mô tả diễn biến.']
    (out/'optimization/KET_QUA.md').write_text('\n'.join(optext),'utf-8')
    baseline=.5920325203252033
    top=max(arms,key=lambda r:r['BA_mean'])
    write(out/'decision.json',dict(complete_this_bounded_investigation=True,baseline_BA=baseline,
        highest_observed=top,better_on_reused_data=top['BA_mean']>baseline,independent_confirmation=False,
        weighting_candidate_BA=paired['candidate']['balanced_accuracy'],
        weighting_corrections=paired['corrected_total'],weighting_regressions=paired['damaged_total'],
        causal_conclusion='Specific training weighting/scaling interventions improve this frozen benchmark. Not all remaining errors have identified causes.',
        stop_reason='bounded candidates completed, measured gain and component ablation obtained; further adaptive tuning would inflate claims',
        model_promotion='development candidate only; no deployable single full-data model trained',
        person1_opened=False,new_labels=0,no_HTML=True,actual_executor='Astra; Sol agents failed quota'))
    lines=['# Astra tổng hợp các hướng cải thiện', '',
      '**Đã có cải thiện trên cùng 247 đoạn, nhưng chưa có kiểm chứng độc lập trên người mới.** Ba agent Sol được tạo theo yêu cầu đều lỗi hạn mức trước khi thực thi. Astra trực tiếp chạy ba hướng và hai phép tách nguyên nhân, lưu toàn bộ kết quả.', '',
      'BA là trung bình tỷ lệ nhận đúng ba lớp O0/O1/O2; mẫu số lần lượt 100/65/82 đoạn. F1 trung bình lấy đều ba lớp và cân bằng báo nhầm/bỏ sót. Đầu vào 30 giây, nhãn 5 giây cuối; lần lượt giữ riêng từng người trong 6 người để chấm. Ba khởi tạo chỉ đo độ ổn định việc học, không tạo thêm người.', '',
      '| Hướng/cấu hình | BA trung bình | Khoảng khởi tạo | F1 trung bình |','|---|---:|---:|---:|']
    labels={'baseline_raw30':'16 thống kê EAR gốc, 30 giây',
        'baseline_relative30':'16 thống kê EAR tương đối, 30 giây',
        'context30_last5':'Ghép thống kê 30 và 5 giây','last5':'Chỉ thống kê 5 giây cuối',
        'raw_relative':'Ghép EAR gốc và tương đối','raw_relative_reference':'Ghép gốc, tương đối và tham chiếu',
        'equal_person_then_class':'Cân bằng người rồi lớp; đổi cả chuẩn hóa và học',
        'equal_person_within_class':'Cân bằng người bên trong từng lớp',
        'weighted_fit_only':'Chỉ đổi trọng số học','weighted_scaler_only':'Chỉ đổi trọng số chuẩn hóa học',
        'image_E30_e15':'Chuỗi ảnh, 15 vòng','image_E30_e60':'Chuỗi ảnh, 60 vòng',
        'seq_raw_e15':'Chuỗi EAR gốc, 15 vòng','seq_raw_e60':'Chuỗi EAR gốc, 60 vòng'}
    for r in arms:
        spread=f"{r['BA_min']:.3f}–{r['BA_max']:.3f}" if len(r['seeds'])>1 else 'Một kết quả tất định'
        lines.append(f"|{labels.get(r['model'],r['model'])}|{r['BA_mean']:.3f}|{spread}|{r['macro_f1_mean']:.3f}|")
    lines += ['', '**Ba hướng đã thử và cách sửa cụ thể:**', '',
        '| Hướng | Câu hỏi và cách sửa | Đã kiểm bằng gì? |',
        '|---|---|---|',
        '| Thời gian | Nhãn thuộc 5 giây cuối nhưng đầu vào dài 30 giây có làm loãng tín hiệu? Thử chỉ 5 giây cuối và ghép thống kê 30 + 5 giây. | Cùng 247 đoạn, cùng chia người; thêm phân tích riêng lịch sử có đổi mức O. Chưa vượt mốc. |',
        '| Cách học | 15 vòng học có quá ít? Giữ nguyên mạng, học đến đúng 60 vòng; sau khi thấy lệch người, thử giảm ảnh hưởng của người có nhiều đoạn. | So 15/60 ở ba khởi tạo; thử cân bằng người rồi lớp, sau đó tách riêng thay đổi chuẩn hóa và trọng số học. |',
        '| Chuẩn hóa EAR | Chia EAR cho mức tham chiếu có làm mất thông tin tuyệt đối? Thử giữ đồng thời EAR gốc, tương đối, và mức tham chiếu. | Cùng dữ liệu và bộ phân loại; hai cấu hình ghép chưa vượt mốc. |', '',
        'EAR là tỷ lệ mở mắt tính từ điểm mí. Một vòng học là một lượt dùng hết nhóm dữ liệu học. '
        'Khởi tạo là điểm xuất phát ngẫu nhiên của mạng; mỗi khởi tạo được chạy với cùng quy trình. '
        'Trọng số học quy định mỗi đoạn ảnh hưởng mạnh hay nhẹ đến việc sửa mô hình. '
        'Cân bằng người rồi lớp: ban đầu chia đều tổng ảnh hưởng cho mỗi người, sau đó điều chỉnh để ba lớp có tổng ảnh hưởng bằng nhau; '
        'sau bước điều chỉnh lớp, tổng ảnh hưởng giữa người không nhất thiết còn bằng nhau.']
    lines += ['', '**Phép sửa có bằng chứng tách thành phần:** cân bằng người trước rồi lớp, áp dụng trọng số đó cho cả chuẩn hóa học và mô hình 16 thống kê EAR gốc. '
       'BA 0,592 → 0,627; F1 0,596 → 0,630. Đúng O0: 62/100 → 71/100; O1: 26/65 → 27/65; O2: 62/82 → 62/82 đoạn. '
       'Sửa đúng 10 đoạn, không làm sai thêm đoạn nào vốn đúng; một đoạn sai chuyển sang lớp sai khác. '
       'Chỉ đổi chuẩn hóa học đạt 0,605; chỉ đổi trọng số học đạt 0,607. Chuẩn hóa học ở đây là trung bình/độ lệch chuẩn trên nhóm học, khác hiệu chỉnh EAR theo mắt.', '',
       '| Người | Số đoạn | Sửa đúng | Làm sai thêm |','|---|---:|---:|---:|']
    for r in paired['per_person']:lines.append(f"|{r['person']}|{r['n']}|{r['corrected']}|{r['damaged']}|")
    lines += ['', 'Bảng nhầm lớp của ứng viên cân bằng người: hàng là O thật, cột là O dự đoán.', '',
       '| Thật / dự đoán | O0 | O1 | O2 |','|---|---:|---:|---:|']
    for i,row in enumerate(paired['candidate']['confusion_matrix']):lines.append(f"|O{i}|{row[0]}|{row[1]}|{row[2]}|")
    lines += ['', '**Điều đã biết:** dữ liệu học lệch theo người; giữ người 4 để chấm khiến nhóm học chỉ còn 6 đoạn O2. '
       'Can thiệp cân bằng người cải thiện một phần lỗi. Cách gộp thời gian hoặc ghép EAR tương đối đơn giản chưa cải thiện tổng thể. '
       'Học 60 vòng giúp chuỗi EAR gốc: BA 0,474 → 0,564, cả ba khởi tạo tăng nhưng vẫn chưa vượt thống kê gốc 0,592. '
       'Với ảnh, BA nhóm học tăng 0,517 → 0,657 nhưng BA người giữ lại giảm 0,521 → 0,441 (hai khởi tạo giảm, một tăng). '
       'Vì vậy tăng số vòng có ích cho chuỗi EAR trong phép thử này, nhưng không phải cách sửa chung cho mô hình ảnh.', '',
       '**Điều chưa thể kết luận chính xác:** chưa xác định từng lỗi còn lại là nhãn, tín hiệu mắt không đủ hay biểu diễn chưa phù hợp. '
       'Nhãn O ban đầu xét mắt, miệng và đầu, trong khi mô hình chỉ nhìn mắt; sự khác biệt phạm vi được xác nhận từ protocol_v0, nhưng chưa đo được bao nhiêu lỗi do nó. '
       'Không tự thêm đầu/miệng hoặc đổi nhãn để cải thiện điểm.', '',
       '**Giới hạn:** 247 cửa sổ có chồng nhau; 76/82 đoạn O2 thuộc người 4. Ứng viên cân bằng vẫn bỏ sót toàn bộ 26 đoạn O1 của người 6 và cả 2 đoạn O2 của người 7. '
       'Các lựa chọn được thử sau khi đã xem dữ liệu nên mọi cải thiện là bằng chứng phát triển, không phải điểm cuối độc lập. '
       'Lấy mẫu lại theo6 người chỉ là phép kiểm độ nhạy,không đủ xác nhận độ chắc chắn thống kê.', '',
       '**Việc tiếp theo nên làm:** khóa ứng viên có lợi và kiểm bằng nhãn bổ sung thật trên video có sẵn, ưu tiên O1 người6 và O2 người7, cùng khoảng mở/âm đã duyệt đầy đủ. '
       'Giữ kết quả gốc để so;không tiếp tục quét tham số trên247 đoạn này đến khi được điểm đẹp. Muốn giải thích chính xác từng lỗi cần người chấm xác nhận trạng thái mắt/độ nhìn rõ trong những đoạn cụ thể; xem changed_predictions.csv và remaining_errors.csv.', '',
       '**Chạy lại:** dùng Python .venv, chọn thư mục mới; lệnh đã chạy nằm trong CHAY_LAI.md. Trọng số và chuẩn hóa trong model_manifest từng hướng; dữ liệu gốc giữ nguyên.','']
    lines += ['**Ba việc tiếp theo, theo thứ tự ưu tiên:**', '',
        '| Ưu tiên | Câu hỏi | Dữ liệu cần | Phép so và điều kiện dừng |',
        '|---|---|---|---|',
        '| 1 | Mắt có đủ dấu hiệu để giải thích O1 người 6 và O2 người 7? | 28 đoạn lỗi đã ghi mốc trong remaining_errors.csv; người thật xác nhận mắt nhìn rõ/mở/nhắm, giữ riêng với nhãn O. | Đối chiếu EAR, ảnh mắt và xác nhận; dừng kết luận tự động nếu còn thiếu nhãn. Nếu mắt không có dấu hiệu tương ứng, ghi giới hạn của nhiệm vụ mắt với nhãn O. |',
        '| 2 | Cân bằng dữ liệu có giữ được lợi ích trên người khác? | Thêm người hoặc nguồn chưa dùng chọn mô hình, có O0/O1/O2 phù hợp; không tự mở người 1 dự trữ. | Khóa hai cấu hình gốc và cân bằng; chấm đúng cùng đoạn, báo từng người/lớp. Không tăng tiếp tham số theo điểm của nhóm này. |',
        '| 3 | Bộ đo mắt sai ở hình học hay bộ đọc ảnh? | Các đoạn ở bước 1 thật sự có lỗi đo, nhãn đúng khung và độ nhìn rõ. | So EAR với hai bộ đọc ảnh cũ trên cùng vùng cắt; chỉ sửa lỗi xác định được. Không mở huấn luyện điểm mí lớn nếu chưa chứng minh lỗi hình học là nút thắt. |', '']
    (out/'BAO_CAO_ASTRA.md').write_text('\n'.join(lines),'utf-8')
    candidate=list(csv.DictReader((out/'person_balance/predictions.csv').open(encoding='utf-8-sig')))
    meta=read(SOURCE/'windows.json');errors=[]
    for r in candidate:
        if r['model']!='equal_person_then_class' or r['label']==r['prediction']:continue
        m=meta[int(r['index'])];errors.append(dict(priority=1 if (int(r['subject']),int(r['label'])) in [(6,1),(7,2)] else 2,
            **r,source_key=m['key'],start=m['start'],end=m['end'],
            needs='confirm eye visibility and eye state independently; keep existing O label unless explicit human revision'))
    table(out/'remaining_errors.csv',sorted(errors,key=lambda x:(x['priority'],int(x['subject']),x['start'])))
    snap=out/'source_snapshot';snap.mkdir(exist_ok=True)
    scripts=['eye_improvement_20261117.py','eye_improvement_diagnostics_20261117.py','eye_balance_ablation_20261117.py',
        'eye_improvement_evidence_20261117.py','report_eye_improvement_20261117.py',
        'verify_eye_improvement_20261117.py','eye_current_O_train_20261116.py','prepare_eye_learning_20261116.py']
    for name in scripts:shutil.copy2(ROOT/'tools'/name,snap/name)
    write(out/'source_manifest.json',{name:sha(snap/name) for name in scripts})
    commands=[
       '.\\.venv\\Scripts\\python.exe -m tools.eye_improvement_20261117 --mode logistic --out "$runRoot/logistic"',
       '.\\.venv\\Scripts\\python.exe -m tools.eye_improvement_20261117 --mode optimization --out "$runRoot/optimization"',
       '.\\.venv\\Scripts\\python.exe -m tools.eye_improvement_20261117 --mode diagnose --out "$runRoot/diagnose"',
       '.\\.venv\\Scripts\\python.exe -m tools.eye_improvement_diagnostics_20261117 --out "$runRoot/person_balance"',
       '.\\.venv\\Scripts\\python.exe -m tools.eye_balance_ablation_20261117 --out "$runRoot/balance_ablation"',
       '.\\.venv\\Scripts\\python.exe -m tools.eye_improvement_evidence_20261117 --root "$runRoot"',
       '.\\.venv\\Scripts\\python.exe -m tools.verify_eye_improvement_20261117 --root "$runRoot"',
       '.\\.venv\\Scripts\\python.exe -m tools.report_eye_improvement_20261117 --root "$runRoot"']
    (out/'CHAY_LAI.md').write_text('# Chạy lại\n\n'
       'Các chương trình dưới đây đã chạy hoàn chỉnh ở thư mục lượt 01. Để lặp lại phép học, dùng một thư mục mới chưa tồn tại; không cần sửa mã nguồn. '
       'Giữ nguyên dữ liệu nguồn trong eye_learning_20261117_run02/current_O_final; phiên bản môi trường ghi trong environment.json.\n\n'
       '```powershell\nSet-Location D:\\test_cam\\ir_eeg_poc\n'
       '$runRoot = "outputs/eye_improvement_20261117_replay01"\n'+ '\n'.join(commands)+'\n```\n\n'
       'Muốn chỉ kiểm lại mô hình đã lưu, chạy hai lệnh cuối với --root outputs/eye_improvement_20261117_run01. '
       'Các chương trình học từ chối ghi đè thư mục mô hình đã tồn tại. Ảnh và chuỗi dùng CPU, không cần dịch vụ ngoài.\n','utf-8')
    print(out/'BAO_CAO_ASTRA.md',flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=DEFAULT);main(p.parse_args().root)
