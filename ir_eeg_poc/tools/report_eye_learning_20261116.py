"""Vietnamese Markdown/JSON handoff, with counts and no generated HTML."""
import argparse
import csv
import json
from pathlib import Path
import shutil
from .prepare_eye_learning_20261116 import ROOT, read, write, table, sha

NAMES={'stats16_raw':'16 thống kê EAR gốc','stats16_relative':'16 thống kê EAR chuẩn hóa theo mắt',
       'seq_raw':'Chuỗi EAR gốc','seq_relative':'Chuỗi EAR chuẩn hóa theo mắt','image_E30':'Chuỗi ảnh hai mắt E30',
       'majority':'Luôn đoán lớp phổ biến của nhóm học'}
ORDER=['stats16_raw','stats16_relative','seq_raw','seq_relative','image_E30']


def main(out):
    data=out/'current_O_final';train=data/'training_run01'
    results=read(train/'results.json');summary=read(train/'summary.json');cov=read(data/'coverage.json')
    eye=read(out/'eye/metrics.json');v=read(train/'verification.json');re=read(train/'independent_reload_verification.json')
    assert re['all_passed'] and re['models']==66
    summaryby={x['model']:x for x in summary}
    representative={k:next(x for x in results if x['model']==k and x['seed']==(0 if k.startswith('stats') or k=='majority' else 11)) for k in NAMES}
    perperson=read(train/'per_subject.json');delta=[]
    for p in [2,4,6,7,9,11]:
        for raw,norm in [('stats16_raw','stats16_relative'),('seq_raw','seq_relative')]:
            for seed in ([0] if raw.startswith('stats') else [11,29,47]):
                a=next(x for x in perperson if x['model']==raw and x['held_out_person']==p and x['seed']==seed)
                b=next(x for x in perperson if x['model']==norm and x['held_out_person']==p and x['seed']==seed)
                delta.append(dict(person=p,raw=raw,normalized=norm,seed=seed,n=a['n'],
                    raw_correct=a['correct'],normalized_correct=b['correct'],support=a['support'],
                    raw_balanced_accuracy=a['balanced_accuracy'],normalized_balanced_accuracy=b['balanced_accuracy'],
                    delta=b['balanced_accuracy']-a['balanced_accuracy'],
                    metric_scope='person BA averages only observed true classes; absent classes not zero'))
    write(out/'normalization_by_person.json',delta);table(out/'normalization_by_person.csv',delta)
    table(out/'five_config_results.csv',[x for x in results if x['model'] in ORDER]);write(out/'five_config_results.json',results)
    write(out/'five_config_summary.json',summary)
    write(out/'model_manifest.json',dict(current_O_models=read(train/'model_manifest.json'),
       frozen_eye_state_readers=read(ROOT/'outputs/eye_closeout_20261115_run01/model_manifest.json'),
       current_O_model_count=66,neural_fits=54,logistic_fits=12,
       all_five_current_O_configurations_run=True,selected_deployment_model=None,
       reference_for_next_O_comparison='stats16_raw',
       image_reader_reference='matched_baseline; hard_50pct remains a separate comparator',
       cross_validation_models_are_not_one_deployed_model=True,
       seed_results_not_ensembled_or_counted_as_new_people=True))
    write(out/'data_and_split_manifest.json',dict(data_file=str(data/'data.npz'),data_sha256=sha(data/'data.npz'),
       windows_file=str(data/'windows.json'),all_label_rows_file=str(data/'all_label_windows.csv'),
       split_file=str(train/'splits.json'),coverage=cov,labels=['O0','O1','O2'],
       common_class_counts=[100,65,82],all_eligible_class_counts=[116,73,93],
       KSS_used_for_training=False,eye_state_labels_used_as_O=False,
       grouping='six whole-person held-out folds; overlapping windows never cross a person boundary',
       time_contract='at t, input [t-30,t), target O of completed [t-5,t), update every5seconds',
       point_source='DROZY annotations-auto/*-s2.txt supplied auto68; estimator version undocumented',
       point_source_details=str(data/'coordinate_source_manifest.json'),
       current_O_sampling_phase='0.1+0.2*k seconds; latest native frame at or before target, max age0.1s',
       exact_eye_sampling_phase='reference grid anchored to first native timestamp, step0.2s; latest frame max1.5 source intervals; see eye/source_audit.json',
       physical_eye_visibility_not_certified=True))
    failures=[
       dict(category='geometry_or_crop',evidence='E02 reader loses2/200frames; TURN09 loses9/451; no new coordinate transformation bug identified',
            limitation='face/crop technical validity is separate from human-confirmed visibility'),
       dict(category='EAR_fails_after_normalization',evidence='not observed on common20 labelled evaluation frames: both EAR methods2/2closed and0/18open false closures',
            limitation='only2closed frames; says nothing about all video frames or runtime PFLD points'),
       dict(category='reader_error',evidence='CLOSE08 exact closed frame missed by matched_baseline, captured by hard_50pct; OPEN14 exact open frame false closed by both',
            limitation='visibility of new crops not independently labelled; cannot certify error on a clearly visible eye'),
       dict(category='insufficient_image_information',evidence='no dense visibility truth for the6 priority segments; S_TURN has no corresponding auto68 points',
            limitation='missing landmarks does not prove the image itself is unreadable; preserve unknown and request only missing labels')]
    write(out/'failure_evidence.json',failures)
    decision=dict(complete_this_execution=True,all_five_run=True,independent_final_test=False,early_warning_trained=False,
       normalization='mixed; stats decrease, sequence mean increases with high initialization variation; no global promotion',
       O_reference='stats16_raw as exploratory comparator, not a validated deployment model',
       reader_reference='keep matched_baseline,retain hard_50pct comparator',
       eyelid='no evidence requiring a large new landmark training run; supplied auto68 remains useful; runtime point validity unresolved',
       original_labels_modified=False,reserved_person1_opened=False,new_HTML_files=0,
       no_FAR_per_hour_reason='no exhaustively reviewed negative time intervals',
       model_checks=dict(models_reloaded=66,max_prediction_difference=0),
       coverage=dict(common=247,labelled=282,raw_and_image=250,relative=247))
    write(out/'decision.json',decision)
    lines=[
      '# Kết quả phần mắt và năm cách học mức O hiện tại',
      '', 'Lượt bắt đầu ngày 16/11/2026, hoàn tất kiểm tra sau nửa đêm 17/11/2026. Không tạo HTML mới.', '',
      'Đã chạy đủ năm cấu hình trên cùng247 đoạn của6 người, giữ riêng người1 và bỏ người5 thực hành. '
      'Trong lượt thăm dò này,16 thống kê EAR gốc có điểm cân bằng ba lớp cao nhất(0,592); chuẩn hóa theo mắt chưa giúp nhất quán. '
      'Mạng chuỗi vẫn biến động rõ theo khởi tạo và theo người, nên chưa có mô hình đủ căn cứ đưa vào vận hành. '
      'Không cần mở huấn luyện lớn điểm mí lúc này; tiếp tục giữ bộ đọc ảnh hiện tại làm mốc riêng, đồng thời giữ EAR DROZY để đối chứng.', '',
      '## Đã chạy, kết quả và giới hạn', '',
      '| Đã chạy | Kết quả | Ý nghĩa | Giới hạn |', '|---|---|---|---|',
      '| Kiểm nhãn kế thừa |282 đoạn O đủ điều kiện trước lọc;87 cặp ảnh thật(79 mở,8 nhắm);44 sự kiện nhắm bên chưa biết|Giữ riêng O, KSS, nhãn khung, sự kiện, chất lượng và nhận xét máy|Nhãn O2 tập trung vào người4; không có nhãn âm liên tục đủ để tính báo nhầm/giờ|',
      '| Dựng đầu vào |247/282 đoạn chung; EAR gốc và ảnh250/282, chuẩn hóa247/282|Cùng30giây,150mẫu ở5Hz|12 đoạn thiếu lịch sử;20 không đạt độ phủ đo;3 chưa đủ hiệu chỉnh|',
      '| Năm cấu hình O |54 lần học mạng+12 hồi quy logistic;khóa15 vòng học và3 lớp|Giữ riêng từng người khi chấm;không chọn cấu hình trên người giữ lại|247 đoạn chồng nhau,không phải247 quan sát độc lập|',
      '| Kiểm mắt đúng khung |EAR gốc3/3 nhắm,0/27 mở báo nhầm;chuẩn hóa thiếu10/30 ảnh|Trên20 ảnh chung,cảhai đúng2/2 nhắm và18/18 mở|Nhóm đã dùng phát triển,chỉ3 ảnh nhắm,toàn chuỗi chưa có nhãn nhìn rõ|',
      '| Kiểm chạy lại |17/17 kiểm dữ liệu;14/14 mảng trùng khi dựng lại;66/66 mô hình nạp lại sai khác0|Đầu ra tái lập trên máy hiện tại|Không chứng minh chạy đúng ở camera khác hoặc thiết bị|', '',
      '## Năm cấu hình', '',
      'O0/O1/O2 giữ nguyên ba mức do người quan sát chấm, không phải nhãn mắt. BA(balanced accuracy) là trung bình tỷ lệ nhận đúng từng lớp: '
      '`(đúng_O0/100 + đúng_O1/65 + đúng_O2/82)/3`. F1 trung bình lấy đều điểm của ba lớp, cân bằng bỏ sót và báo nhầm; thang0–1. '
      'Mỗi lần khởi tạo chấm đúng247 đoạn của6 người. Khoảng dưới chỉ là biến động khởi tạo11/29/47 trên cùng người, không phải khoảng tin cậy khi gặp người mới.', '',
      '| Cấu hình | BA trung bình(khoảng khởi tạo) | F1 trung bình | Nhận đúng O0 | Nhận đúng O1 | Nhận đúng O2 |',
      '|---|---:|---:|---:|---:|---:|']
    for arm in ORDER:
        s=summaryby[arm];r=representative[arm]
        span='—' if len(s['seeds'])==1 else f"{s['balanced_accuracy_range'][0]:.3f}–{s['balanced_accuracy_range'][1]:.3f}"
        c=r['correct'];d=r['support']
        lines.append(f"|{NAMES[arm]}|{s['balanced_accuracy_mean']:.3f}({span})|{s['macro_f1_mean']:.3f}|{c[0]}/{d[0]}|{c[1]}/{d[1]}|{c[2]}/{d[2]}|")
    lines += ['', 'Các cột số đúng dùng khởi tạo11 cho mạng; hồi quy logistic tất định chỉ chạy một lần mỗi phép chia. '
       'Mốc đoán lớp phổ biến của nhóm học đạt BA0,103:đúng31/100 O0,0/65 O1,0/82 O2. '
       'Lớp phổ biến đổi theo phép chia; thành phần lớp của người giữ lại có thể khác nhóm học.', '',
       'Bảng nhầm lớp dưới dùng cùng khởi tạo11. Trong mỗi ô, ba hàng lần lượt là đáp án thật O0,O1,O2; ba số trên mỗi hàng là dự đoán O0,O1,O2. '
       'Ví dụ hàng`62,34,4` nghĩa là100 đoạn O0 được đoán62 O0,34 O1,4 O2. Toàn bộ bảng cho từng khởi tạo nằm trong JSON/CSV.', '',
       '| Cấu hình | Ba hàng của bảng nhầm lớp |', '|---|---|']
    for arm in ORDER:
        cm=representative[arm]['confusion_matrix']
        lines.append('|'+NAMES[arm]+'|'+' / '.join(','.join(map(str,row)) for row in cm)+'|')
    lines += ['', 'Đây là kết quả kiểm chéo của6 mô hình theo người cho mỗi cấu hình/khởi tạo, không phải thành tích của một mô hình duy nhất. '
       'BA riêng từng người chỉ lấy trung bình trên lớp thực sự có mặt; F1 riêng từng người vẫn tính cố định ba lớp, nên người chỉ có một lớp được đoán hoàn hảo có F1 bằng1/3. '
       'KSS tự báo theo phiên không được dùng học hoặc thay nhãn O trong lượt này.', '',
       '## Chuẩn hóa giúp ở đâu?', '',
       '- Với16 thống kê:BA giảm0,024 điểm(từ0,592 xuống0,568). Người2 giảm nhận đúng O0 từ16/24 xuống6/24;người6 tăng đúng O1 từ0/26 lên2/26. '
       'Người7 tăng đúng O2 từ0/2 lên2/2 nhưng đúng O1 giảm1/2 xuống0/2;người9 giảm đúng O2 từ4/4 xuống3/4. Người4 giữ nguyên bảng nhầm143 đoạn.',
       '- Với chuỗi EAR:BA trung bình tăng0,024 điểm,từ0,474 lên0,498;nhưng khoảng khởi tạo của bản chuẩn hóa là0,374–0,577. '
       'Ở khởi tạo29,bản chuẩn hóa chỉ đúng6/82 đoạn O2;khởi tạo11 đúng81/82. Chênh lệch này không đo khả năng khái quát sang người khác.',
       '- Với trạng thái mắt đúng khung:không cải thiện trên20 ảnh chung(2 nhắm/18 mở). Chuẩn hóa chỉ có đầu ra20/30 ảnh,thiếu1 nhắm và9 mở do khởi động;EAR gốc có30/30.',
       '- Quy tắc tham chiếu:q90 của600giây quá khứ/hiện tại,mỗi mắt riêng,tối thiểu50mẫu trải9,8giây,cập nhật1giây/lần,không giảm,đặt lại sau mất quan sát>30giây. '
       'Mắt lim dim kéo dài không kéo tham chiếu xuống trong phép kiểm giả lập;đổi lại,tham chiếu quá cao có thể bị giữ. q90 chưa được xác nhận là mức mở sinh lý bình thường.', '',
       '## Điểm mí và bộ đọc ảnh', '',
       'Chưa có bằng chứng buộc phải sửa toàn bộ điểm mí hoặc học PFLD/ELG lớn trước khi đi tiếp. EAR ở đây đến từ điểm68 tự động có sẵn của DROZY,không phải EyeCropNet;'
       'phiên bản bộ ước lượng gốc không được ghi rõ. Điểm này hữu ích trong nhãn thưa hiện có nhưng không chứng minh bộ lấy điểm trên camera mới sẽ tương đương.', '',
       'Giữ YuNet ngưỡng0,85→EyeCropNet hiện tại và matched_baseline làm mốc. Trên30 ảnh,matched_baseline đúng2/3 nhắm,báo nhầm1/27 mở;hard_50pct đúng3/3 nhắm,báo nhầm1/27 mở. '
       'Riêng mô hình person11:matched đúng1/1 nhắm,báo nhầm0/8 mở;hard đúng1/1,báo nhầm1/8. Không cộng hai bộ trọng số này thành thành tích một mô hình.', '',
       'E03:EAR gốc lệch đầu−0,067giây,cuối+0,033giây,thời lượng+0,100giây so mốc sự kiện đã nhận;matched_baseline bắt đầu muộn3,401giây. '
       'E02:EAR gốc/chuẩn hóa lệch đầu−0,068giây,cuối+0,067giây,thời lượng+0,135giây;matched lệch−0,876/−1,591giây. '
       'Đây chỉ là chẩn đoán giao thời gian:nhãn chưa rõ bên mắt,độ bất định mốc chưa có và độ nhìn rõ chưa được chấm đủ. Không báo bắt đúng/bỏ sót sự kiện hoặc báo nhầm/giờ như đã được xác nhận.', '',
       '## Dùng tiếp được và phần chưa đủ bằng chứng', '',
       'Dùng tiếp được:mã chạy offline,dữ liệu kèm nguồn/thời gian,dấu thiếu,hiệu chỉnh tuần tự,năm cấu hình O ba lớp,phép chia theo người và trọng số đã nạp lại. '
       'Giữ16 EAR gốc làm đối chứng O cho lần sau;chưa nâng thành mô hình vận hành.', '',
       'Chưa đủ:chỉ6 người,76/82 đoạn O2 thuộc người4;người7/9 được chọn quanh sự kiện,người11 chỉ1 đoạn O0. '
       'Nhãn nhìn rõ theo thời gian,mắt nhỏ tự nhiên,kính/che/mờ và khoảng âm đầy đủ chưa đủ để báo độ đúng từng tình huống. '
       'OPEN14 bản chuẩn hóa thiếu293/448 khung,9,947/15giây chưa có đầu ra có hỗ trợ;S_TURN thiếu điểm mí192/192 khung,không có nghĩa192 ảnh đều không đọc được. '
       'Bộ điểm nguồn và quy tắc cắt ảnh E30 lịch sử khác bộ cắt YuNet/EyeCropNet hiện tại;không quy khác biệt nguồn này cho chuẩn hóa. '
       'Độ nhìn rõ thực tế chưa xác nhận trên toàn chuỗi;điện não,cảnh báo tương lai và thiết bị chưa được kiểm trong lượt này.', '',
       '## Ba hướng tiếp theo theo ưu tiên', '',
       '1. **Bổ sung nhãn O trên người/phiên còn thiếu lớp.** Câu hỏi:kết quả có giữ khi O2 không tập trung vào người4? '
       'Dữ liệu:duyệt thêm video có sẵn của người7/9/11 và người khác không dự trữ,giữ đúng lớp thật và cả đoạn âm. '
       'Phép so:khóa năm cấu hình,cùng cửa sổ và nhóm người. Dừng lượt chuẩn bị khi các nhóm chấm có đủ từng lớp;'
       'nếu video không có lớp cần tìm,ghi thiếu,không gộp/đổi lớp hoặc mở người1. Số người tối thiểu chỉ giải quyết cấu trúc,chưa bảo đảm độ chính xác thống kê.',
       '2. **Duyệt phần nhãn mắt còn thiếu ở sáu đoạn ưu tiên.** Câu hỏi:lỗi do cắt,EAR,bộ đọc hay ảnh khó nhìn? '
       'Dữ liệu:E02,N11,OPEN14,CLOSE08,E03,S_TURN;chỉ thêm trạng thái/độ nhìn rõ/mốc bất định còn thiếu. '
       'Phép so:bốn phương pháp đã khóa trên cùng khung,ngắt khi mất quan sát. Dừng sau sáu đoạn;chỗ không nhìn rõ giữ chưa biết;'
       'chỉ sửa điểm/cắt khi xác định được lỗi hình học cụ thể.',
       '3. **Kiểm camera mục tiêu bằng video gốc đã được cung cấp.** Câu hỏi:đầu vào có đủ để đo mắt và thời lượng trên camera đó không? '
       'Dữ liệu:video gốc,thời gian nguồn,người/phiên,nhãn nhìn rõ và trạng thái mắt;ảnh quay màn hình không thay được. '
       'Phép so:giữ bộ cắt/bộ đọc hiện tại,đo độ phủ,lỗi và thời lượng. Dừng ở kiểm kỹ thuật nếu chưa có video/nhãn phù hợp;chưa mua/sinh dữ liệu hoặc triển khai bo.', '',
       '## Tệp và lệnh chạy lại', '',
       '- `five_config_results.json/csv`:bảng nhầm lớp và tỷ lệ từng lớp,mỗi khởi tạo247 đoạn.',
       '- `current_O_final/training_run01/splits.json`, `model_manifest.json`:nhóm người,trọng số,cách chuẩn hóa học và mã băm.',
       '- `normalization_config.json`, `current_O_final/reference_trace.csv`, `eye/native_*.npz`:EAR gốc,tương đối,tham chiếu và nguyên nhân thiếu.',
       '- `next_review_queue.json/csv`:sáu đoạn cần duyệt phần còn thiếu;không tạo nhãn thay người.',
       '- `source_exposure_audit.json`, `inventory/label_audit.json`, `failure_evidence.json`:kế thừa nhãn,tiếp xúc nguồn và giới hạn.', '',
       'Lệnh đã kiểm trực tiếp(từ thư mục ir_eeg_poc),chọn thư mục mới khi dựng/học lại:', '',
       '```powershell',
       '.\\.venv\\Scripts\\python.exe -m tools.prepare_eye_learning_20261116 --out outputs/eye_learning_NEW/current_O_final',
       '.\\.venv\\Scripts\\python.exe -m tools.eye_current_O_train_20261116 --data-dir outputs/eye_learning_NEW/current_O_final --out outputs/eye_learning_NEW/current_O_final/training_run01',
       f'.\\.venv\\Scripts\\python.exe -m tools.eye_current_O_train_20261116 --data-dir "{data}" --out "{train}" --verify-only',
       '.\\.venv\\Scripts\\python.exe -m tools.eye_state_compare_20261116 --out outputs/eye_learning_NEW/eye',
       '```', '',
       'Đính chính báo cáo chữ cũ:giao tọa độ mí và nhãn trạng thái có5 ảnh=3 mở+2 nhắm(JSON gốc nhất quán),không phải4 mở+1 nhắm. Nhãn và báo cáo gốc được giữ nguyên.', '']
    import re as regex
    def prose_spacing(rows):
        fixed=[];code=False
        for line in rows:
            if line.startswith('```'):code=not code
            if not code and not line.startswith('```'):
                line=regex.sub(r'(?<=[a-zÀ-ỹ])(?=\d)', ' ', line)
                line=regex.sub(r'(?<=\d)(?=[a-zÀ-ỹ])', ' ', line)
                line=line.replace('q 90','q90').replace('auto 68','auto68').replace('hard_50 pct','hard_50pct')
                line=regex.sub(r',(?=[^\s\d])', ', ',line)
            fixed.append(line)
        return '\n'.join(fixed)
    (out/'CHI_TIET_KIEM_CHUNG.md').write_text(prose_spacing(lines),'utf-8')
    short=[
       '# Kết quả phần mắt và năm cấu hình O', '',
       'Đã thực hiện xong lượt thăm dò, không tạo HTML và không mở dữ liệu người 1. '
       '16 thống kê EAR gốc đạt điểm cân bằng ba lớp cao nhất trong lượt này. '
       'Chuẩn hóa theo mắt có lợi và hại tùy người/cách học; chưa đủ bằng chứng chọn bản dùng chung. '
       'Chưa cần mở huấn luyện lớn điểm mí; giữ bộ đọc ảnh hiện tại và EAR DROZY làm các mốc riêng.', '',
       '**Dữ liệu và cách chấm.** Dùng nhãn O của đoạn 5 giây vừa kết thúc, từ 30 giây lịch sử lấy 5 mẫu/giây. '
       '282 đoạn có nhãn của 6 người → 247 đoạn đủ cả năm đầu vào: O0=100, O1=65, O2=82. '
       'EAR gốc/ảnh đủ 250/282 đoạn, bản chuẩn hóa 247/282. Loại riêng 12 đoạn thiếu lịch sử, 20 đoạn thiếu số đo và 3 đoạn chưa hiệu chỉnh. '
       'Lần lượt giữ cả một người để chấm; các đoạn chồng nhau không được coi là quan sát độc lập. '
       '76/82 đoạn O2 thuộc người 4. Không thay O bằng KSS tự báo hoặc nhãn mắt.', '',
       '**Năm cấu hình đã chạy.** BA là trung bình tỷ lệ nhận đúng O0/O1/O2, thang 0–1; F1 trung bình cân bằng bỏ sót và báo nhầm, lấy đều ba lớp. '
       'Mỗi khởi tạo chấm cùng 247 đoạn của 6 người. Khoảng dưới là dao động do khởi tạo 11/29/47, không đo độ chắc chắn ở người mới.', '',
       '| Cấu hình | BA trung bình (khoảng khởi tạo) | F1 trung bình | Đúng O0/O1/O2 ở khởi tạo 11 |',
       '|---|---:|---:|---|']
    for arm in ORDER:
        s=summaryby[arm];r=representative[arm];c=r['correct']
        span='tất định' if len(s['seeds'])==1 else f"{s['balanced_accuracy_range'][0]:.3f}–{s['balanced_accuracy_range'][1]:.3f}"
        short.append(f"|{NAMES[arm]}|{s['balanced_accuracy_mean']:.3f} ({span})|{s['macro_f1_mean']:.3f}|{c[0]}/100; {c[1]}/65; {c[2]}/82|")
    short += ['', 'Hồi quy logistic tất định không chạy lặp ba lần. Mốc đoán lớp phổ biến của nhóm học: BA 0,103; đúng 31/100 O0, 0/65 O1, 0/82 O2. '
       'Các điểm trên tổng hợp quy trình kiểm chéo sáu mô hình theo người, không phải một mô hình duy nhất.', '',
       '**Chuẩn hóa có giúp?** Với 16 thống kê, BA giảm 0,024: người 2 đúng O0 giảm 16/24 → 6/24; người 6 đúng O1 tăng 0/26 → 2/26. '
       'Người 7 bắt O2 tăng 0/2 → 2/2 nhưng đúng O1 giảm 1/2 → 0/2; người 9 đúng O2 giảm 4/4 → 3/4. '
       'Với chuỗi, BA trung bình tăng 0,024, nhưng khởi tạo 29 chỉ đúng 6/82 O2. Không thể kết luận lợi ích ổn định.', '',
       'Tham chiếu mỗi mắt là q90 trong tối đa 600 giây quá khứ/hiện tại, tối thiểu 50 mẫu trải 9,8 giây, cập nhật mỗi giây, không giảm và đặt lại sau mất quan sát trên 30 giây. '
       'Quy tắc ngăn tham chiếu trôi xuống khi lim dim kéo dài, nhưng có thể giữ mức quá cao; đây chưa phải mức mở sinh lý được xác nhận.', '',
       '**Điểm mí và bộ đọc.** Trên 30 ảnh đánh giá (3 nhắm, 27 mở), EAR gốc đúng 3/3 nhắm, báo nhầm 0/27 mở; bản chuẩn hóa thiếu 10/30 ảnh. '
       'Trên 20 ảnh chung, cả hai cùng đúng 2/2 nhắm và 18/18 mở. matched_baseline đúng 2/3 nhắm, báo nhầm 1/27 mở; hard_50pct đúng 3/3, báo nhầm 1/27. '
       'Giữ matched_baseline làm mốc, hard_50pct làm đối chứng. EAR dùng điểm auto68 DROZY có sẵn, không phải EyeCropNet/PFLD; chưa chứng minh tương đương trên camera khác.', '',
       '**Dùng tiếp và giới hạn.** Đã có mã, nhãn, cách chia, chuỗi EAR/tham chiếu/dấu thiếu và 66 trọng số nạp lại sai khác 0. '
       'Chạy lại dữ liệu trùng cả 14 mảng; 17/17 kiểm tra đầu vào đạt. Bảng nhầm lớp mọi khởi tạo nằm trong `five_config_results.json/csv`. '
       'Nhãn sự kiện chưa rõ bên mắt và khoảng bất định; chưa đủ nhãn nhìn rõ để đo chính xác thời lượng hoặc báo nhầm/giờ. '
       'E03 bộ đọc cơ bản bắt đầu muộn 3,401 giây so mốc đã nhận; đây chỉ là chẩn đoán thời gian. Chưa có kiểm cuối độc lập/cảnh báo tương lai/thiết bị.', '',
       '**Ba việc tiếp theo.** (1) Bổ sung nhãn O trên video có sẵn của người thiếu lớp, so lại năm cấu hình khóa; dừng chuẩn bị khi nhóm chấm có đủ lớp, nếu nguồn không có thì ghi thiếu. '
       '(2) Duyệt phần trạng thái/nhìn rõ/mốc bất định còn thiếu ở E02, N11, OPEN14, CLOSE08, E03, S_TURN; so bốn phương pháp trên cùng khung, dừng sau sáu đoạn và giữ chưa biết khi khó nhìn. '
       '(3) Khi có video camera gốc và nhãn phù hợp, kiểm độ phủ/lỗi/thời lượng bằng bộ hiện tại; thiếu video/nhãn thì dừng ở kiểm kỹ thuật, chưa triển khai.', '',
       'Đọc `CHI_TIET_KIEM_CHUNG.md` để xem bảng nhầm lớp, giới hạn và lệnh chạy lại; `next_review_queue.csv` là hàng cần bổ sung. '
       'Đính chính báo cáo chữ cũ: giao tọa độ mí/trạng thái có 5 ảnh = 3 mở + 2 nhắm; nhãn gốc không thay đổi.', '']
    (out/'BAO_CAO.md').write_text('\n'.join(short),'utf-8')
    (out/'CHAY_LAI.ps1').write_text(
       "param([string]$OutputDirectory = 'outputs/eye_learning_20261117_run03')\n"
       "$ErrorActionPreference = 'Stop'\n"
       f"Push-Location -LiteralPath '{ROOT}'\n"
       "try {\n"
       "  & '.\\.venv\\Scripts\\python.exe' -m tools.run_eye_learning_20261116 --out $OutputDirectory\n"
       "  if ($LASTEXITCODE -ne 0) { throw 'Run failed; inspect execution_log.json.' }\n"
       "} finally { Pop-Location }\n",'utf-8')
    snapshot=out/'source_snapshot';snapshot.mkdir(exist_ok=True)
    scripts=['eye_reference_20261116.py','prepare_eye_learning_20261116.py','verify_eye_learning_20261116.py',
       'eye_current_O_train_20261116.py','eye_state_compare_20261116.py','eye_label_inventory_20261116.py',
       'eye_learning_handoff_20261116.py','report_eye_learning_20261116.py','run_eye_learning_20261116.py']
    for name in scripts:shutil.copy2(ROOT/'tools'/name,snapshot/name)
    write(out/'source_snapshot_manifest.json',{name:sha(snapshot/name) for name in scripts})
    write(out/'delivery_verification.json',dict(data_checks=read(out/'independent_data_verification.json')['all_passed'],
      model_reloads=re['models'],model_reloads_all_passed=re['all_passed'],eye_checks=read(out/'eye/verification.json')['passed'],
      source_snapshots=len(scripts),all_five_configurations_present=set(ORDER).issubset({x['model'] for x in results}),
      html_files_created=len(list(out.rglob('*.html'))),originals_preserved=True,
      all_checked_commands_use_existing_python_environment=True))
    print('report',out/'BAO_CAO.md',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out)
