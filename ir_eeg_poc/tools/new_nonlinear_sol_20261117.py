"""One locked raw16 RBF-SVC alternative, exactly six paired LOPO folds.

Prepare never fits. Run requires Astra's explicit approval and a new run folder.
Usage: python -m tools.new_nonlinear_sol_20261117 --mode prepare
       python -m tools.new_nonlinear_sol_20261117 --mode run --astra-approved
       python -m tools.new_nonlinear_sol_20261117 --mode verify
"""
import argparse
import csv
import json
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .alarm_decision_sol_20261117 import (
    ROOT, DATA, CHAMP, load_data, weights, errors, read, sha, table,
)
from .eye_current_O_train_20261116 import metric

DEFAULT = ROOT / 'outputs/eye_new_directions_20261117_run01/nonlinear'
BASE = 'weighted_logistic_raw16'
RBF = 'weighted_rbf_svc_raw16'
ARMS = [BASE, RBF]
EXPECTED_CM = [[71, 25, 4], [26, 27, 12], [0, 20, 62]]
SVC_CFG = dict(kernel='rbf', C=1.0, gamma=0.0625, class_weight=None,
               probability=False, tol=0.001, shrinking=True, cache_size=64,
               max_iter=100000, decision_function_shape='ovr', break_ties=False)
BASE_CFG = dict(C=1.0, solver='lbfgs', max_iter=2000, random_state=0,
                class_weight=None)
URLS = [
    'https://www.csie.ntu.edu.tw/~cjlin/papers/guide/guide.pdf',
    'https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html',
    'https://scikit-learn.org/stable/modules/svm.html',
    'https://scikit-learn.org/stable/common_pitfalls.html',
]


def write_new(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def source_rows(y, g, meta):
    with (CHAMP / 'predictions.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['model'] == 'equal_person_then_class']
    rows.sort(key=lambda r: int(r['index']))
    assert [int(r['index']) for r in rows] == list(range(247))
    for i, r in enumerate(rows):
        assert (int(r['label']), int(r['subject']), r['window_id']) == (
            int(y[i]), int(g[i]), meta[i]['window_id'])
    pb = np.array([[float(r[f'p_O{c}']) for c in range(3)] for r in rows])
    assert metric(y, pb.argmax(1))['confusion_matrix'] == EXPECTED_CM
    assert ((g == 6) & (y == 1) & (pb.argmax(1) == 0)).sum() == 26
    return pb


def bound(out):
    out = out.resolve()
    assert out == DEFAULT.resolve() or DEFAULT.resolve() in out.parents
    return out


def prepare(out):
    out = bound(out)
    assert not out.exists(), 'Refuse overwrite: choose a new child directory.'
    x, y, g, meta, names = load_data()
    source_rows(y, g, meta)
    splits = []
    for p in sorted(set(g.tolist())):
        tr, te = np.flatnonzero(g != p), np.flatnonzero(g == p)
        assert np.all(np.bincount(y[tr], minlength=3) > 0)
        assert not np.isnan(x[tr]).all(axis=0).any()
        splits.append(dict(heldout=p, train_indices=tr.tolist(), test_indices=te.tolist(),
                           train_people=sorted(set(g[tr].tolist()))))
    inputs = [DATA / 'data.npz', DATA / 'windows.json', CHAMP / 'predictions.csv',
              CHAMP / 'model_manifest.json', Path(__file__),
              ROOT / 'tools/alarm_decision_sol_20261117.py',
              ROOT / 'tools/eye_current_O_train_20261116.py',
              ROOT / 'tools/prepare_eye_learning_20261116.py',
              ROOT / 'tools/eye_reference_20261116.py']
    protocol = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        status='prefit; no models fitted by prepare', arms=ARMS, fixed_SVC=SVC_CFG,
        fixed_logistic=BASE_CFG, exact_fit_budget=12, folds=6, n=247,
        support_O0_O1_O2=[100, 65, 82], feature_names=names,
        feature='unchanged16 raw EAR statistics over existing preceding30s',
        label='unchanged original observer O of last completed5s; not future prediction',
        transform='training-only unweighted median imputation; sample-weighted StandardScaler',
        weighting='existing equal_person_then_class: inverse train-person count, normalize each class, sum n_train; same weights for scaler and classifier; class_weight=None',
        split='six whole-person LOPO; no person1; no random window split',
        decision='use estimator.predict; alert iff predicted O>0; SVC scores are NOT probabilities',
        selection='one fixed candidate; no parameter/threshold search or outer-outcome tuning',
        convergence='fail on ConvergenceWarning or SVC fit_status!=0; no outcome-driven retry',
        improvement_rule='O2miss/O1miss/O0false all no worse, at least one strictly better; report all tradeoffs and threeclass scores',
        limitations=['reused development people; overlapping windows are not independent',
            '76/82 O2 from person4; six people cannot establish unseen-person performance',
            'fixed C/gamma is not optimized; failure does not reject every SVM',
            'SVC and logistic also differ in loss and multiclass formulation; not pure kernel ablation',
            'no eye-only classifier can recover distinctions absent from these16 measurements',
            'window counts do not measure alarm episodes/hour or prospective warning delay'],
        source_urls=URLS, expected_baseline_CM=EXPECTED_CM,
        input_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in inputs},
        versions=dict(python=sys.version, executable=sys.executable, numpy=np.__version__,
                      sklearn=sklearn.__version__, joblib=joblib.__version__, platform=platform.platform()))
    out.mkdir(parents=True, exist_ok=False)
    write_new(out / 'protocol.json', protocol)
    write_new(out / 'splits.json', splits)
    write_new(out / 'preparation_checks.json', dict(fits=0, original_labels_and_ids_checked=True,
        baseline_CM_from_saved_predictions=EXPECTED_CM, training_support_and_features_checked=True))
    text = '''# Đề xuất Sol: một mô hình phi tuyến trên raw16 mắt

Chạy đúng 6 lượt SVM RBF và 6 lượt Logistic Regression đối chứng sau khi Astra duyệt. Mỗi lượt giữ trọn một người ngoài tập học (leave-one-person-out, LOPO); dùng đúng 247 cửa sổ và nhãn O gốc. Không mở người 1, không sinh hay tải dữ liệu lên dịch vụ.

Mục tiêu: kiểm xem ranh giới cong giữa 16 thống kê độ mở mắt có giảm nhầm O0/O1, đặc biệt 26 O1 của người 6 đang bị chọn O0. Tỷ lệ mở mắt (eye aspect ratio, EAR) là đại lượng tính từ các điểm mí; nó không phải nhãn buồn ngủ O.

## Cấu hình khóa trước học

```json
''' + json.dumps(SVC_CFG, indent=2) + '''
```

gamma=1/16 là quy tắc cố định theo số đặc trưng, tương ứng gamma="auto"; C=1 là mức phạt lỗi cố định, không suy ra từ kết quả kiểm tra. Giữ cách điền thiếu, chuẩn hóa, trọng số equal_person_then_class và Logistic Regression C=1 của mốc. Tổng cộng đúng 12 lượt học. Không dò cấu hình, không thử ExtraTrees dự phòng sau khi xem kết quả, không dùng chia cửa sổ ngẫu nhiên để hiệu chỉnh xác suất. Dùng trực tiếp predict(); điểm SVM không phải xác suất và không dùng ngưỡng tự chọn.

Đối chứng phải tái tạo từng dự đoán, xác suất và ma trận [[71,25,4],[26,27,12],[0,20,62]]. Báo cáo đầy đủ ba lớp, độ nhận đúng trung bình các lớp (balanced accuracy), F1 trung bình ba lớp, từng người và bỏ sót O1/O2 thành O0, báo nhầm O0. Chỉ gọi là cải thiện cảnh báo không đánh đổi khi cả ba số lỗi không tăng và ít nhất một giảm. Mốc nhị phân có 25 báo nhầm thuộc nhiệm vụ khác, ghi riêng để tránh đánh đồng.

## Cơ sở và giới hạn bằng chứng

Hướng dẫn gốc của Hsu, Chang và Lin, mục 3.1, giải thích RBF biểu diễn được quan hệ phi tuyến. Hướng dẫn cũng đề xuất chọn C/gamma bằng kiểm tra chéo; lượt này chủ động khóa một cấu hình để tránh thử nhiều lần trên sáu người. Nguồn không bảo đảm cấu hình cố định thắng:
https://www.csie.ntu.edu.tw/~cjlin/papers/guide/guide.pdf

Tài liệu SVC định nghĩa gamma="auto" là 1/số đặc trưng, sample_weight điều chỉnh mức phạt theo từng mẫu, và probability=True thêm bước học xác suất bằng kiểm tra chéo nội bộ. Tắt bước này giữ phép thử gọn và tránh hiệu chỉnh bằng các cửa sổ cùng người:
https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html

Tài liệu SVM yêu cầu chú ý thang đo; tài liệu tránh sai sót yêu cầu học phép biến đổi trên tập học. Script kiểm trung vị, trung bình và phương sai chuẩn hóa từ đúng người thuộc tập học:
https://scikit-learn.org/stable/modules/svm.html
https://scikit-learn.org/stable/common_pitfalls.html

Đây mới là giả thuyết có cơ sở toán học; bằng chứng thực nghiệm phải đọc trong run01/KET_QUA.md sau chạy. Tập này đã dùng phát triển nhiều lần, các cửa sổ chồng nhau và 76/82 O2 thuộc người 4. Không coi 247 cửa sổ là 247 quan sát độc lập; chưa đo số đợt báo nhầm mỗi giờ hoặc độ sớm cảnh báo. Nếu O0/O1 trùng nhau trong 16 số, RBF không tự tạo thêm thông tin. Hai mô hình còn khác hàm phạt lỗi và cách ghép ba lớp, nên không quy toàn bộ thay đổi cho riêng tính phi tuyến.

## Thực thi

Từ D:/test_cam/ir_eeg_poc:

```powershell
.\\.venv\\Scripts\\python.exe -m tools.new_nonlinear_sol_20261117 --mode prepare
# Chỉ sau thông báo Astra duyệt:
.\\.venv\\Scripts\\python.exe -m tools.new_nonlinear_sol_20261117 --mode run --astra-approved
.\\.venv\\Scripts\\python.exe -m tools.new_nonlinear_sol_20261117 --mode verify
```

prepare không học mô hình. run kiểm mã băm cấu hình/đầu vào, tạo thư mục run01 mới và từ chối ghi đè. Nếu không hội tụ, dừng và giữ hồ sơ dở; không đổi cấu hình để cứu kết quả. Dự đoán, phép chia, trọng số, mô hình và kết quả nạp lại đều được lưu.
'''
    (out / 'DE_XUAT_SOL.md').write_text(text, encoding='utf-8')
    print(json.dumps(dict(status='prepared_without_fit', output=str(out), fits=0)))


def check_inputs(out):
    protocol = read(out / 'protocol.json')
    assert protocol['fixed_SVC'] == SVC_CFG and protocol['fixed_logistic'] == BASE_CFG
    for name, digest in protocol['input_sha256'].items():
        if sha(ROOT / name) != digest:
            assert (ROOT / name).resolve() == Path(__file__).resolve(), name
            amendment = read(out / 'reporting_fix_amendment.json')
            assert amendment['prefit_script_sha256'] == digest
            assert sha(out / amendment['prefit_snapshot']) == digest
            assert sha(ROOT / name) == amendment['corrected_script_sha256']
            assert amendment['additional_fits'] == 0
    return protocol


def summarize(rows):
    pooled, people = [], []
    for arm in ARMS:
        rr = sorted([r for r in rows if r['model'] == arm], key=lambda r: r['index'])
        assert [r['index'] for r in rr] == list(range(247))
        for p in [None, 2, 4, 6, 7, 9, 11]:
            sub = rr if p is None else [r for r in rr if r['subject'] == p]
            y = np.array([r['label'] for r in sub])
            pred = np.array([r['prediction'] for r in sub])
            result = {'model': arm, **metric(y, pred), **errors(y, pred > 0)}
            if p is None:
                pooled.append(result)
            else:
                people.append(dict(subject=p, **result))
    return pooled, people


def verify(out):
    check_inputs(out)
    run = out / 'run01'
    protocol_hash = sha(out / 'protocol.json')
    assert read(run / 'execution.json')['protocol_sha256'] == protocol_hash
    assert sha(run / 'protocol.json') == protocol_hash
    x, y, g, meta, _ = load_data()
    pb = source_rows(y, g, meta)
    with (run / 'predictions.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ['index', 'heldout', 'subject', 'label', 'prediction', 'alert']:
            r[k] = int(r[k])
        for c in range(3):
            r[f'score_O{c}'] = float(r[f'score_O{c}'])
    assert len(rows) == 494
    entries = read(run / 'model_manifest.json')
    assert len(entries) == 12
    checks = []
    splits = read(out / 'splits.json')
    for e in entries:
        path = run / e['path']
        assert sha(path) == e['sha256']
        tr, te = np.array(e['train_indices']), np.array(e['test_indices'])
        assert e['train_indices'] == next(s['train_indices'] for s in splits if s['heldout'] == e['heldout'])
        assert np.array_equal(tr, np.flatnonzero(g != e['heldout']))
        assert np.array_equal(te, np.flatnonzero(g == e['heldout']))
        im, sc, model = joblib.load(path)
        w = weights(y[tr], g[tr])
        assert np.array_equal(w, e['weights'])
        assert np.array_equal(im.statistics_, np.nanmedian(x[tr], axis=0), equal_nan=True)
        xt = im.transform(x[tr])
        mean = np.average(xt, axis=0, weights=w)
        assert np.allclose(sc.mean_, mean, rtol=1e-12, atol=1e-12)
        assert np.allclose(sc.var_, np.average((xt - mean)**2, axis=0, weights=w), rtol=1e-12, atol=1e-12)
        assert model.classes_.tolist() == [0, 1, 2]
        config = BASE_CFG if e['model'] == BASE else SVC_CFG
        assert all(model.get_params()[k] == v for k, v in config.items())
        held = sc.transform(im.transform(x[te]))
        pred, scores = model.predict(held), model.decision_function(held)
        rr = sorted([r for r in rows if r['model'] == e['model'] and r['heldout'] == e['heldout']], key=lambda r: r['index'])
        assert [r['index'] for r in rr] == te.tolist()
        for i, r in zip(te, rr):
            assert (r['label'], r['subject'], r['window_id'], r['alert']) == (
                int(y[i]), int(g[i]), meta[i]['window_id'], int(r['prediction'] > 0))
        assert np.array_equal(pred, [r['prediction'] for r in rr])
        expected = np.array([[r[f'score_O{c}'] for c in range(3)] for r in rr])
        assert np.array_equal(scores, expected)
        delta = None
        if e['model'] == BASE:
            delta = float(np.max(abs(model.predict_proba(held) - pb[te])))
            assert delta <= 1e-12
            assert np.array_equal(pred, pb[te].argmax(1))
        else:
            assert model.fit_status_ == 0 and model.n_iter_.max() < 100000
        checks.append(dict(model=e['model'], heldout=e['heldout'], reload_predictions_and_scores_exact=True,
                           baseline_probability_max_abs_difference=delta, train_only_transforms_checked=True))
    pooled, people = summarize(rows)
    assert pooled == read(run / 'results.json')
    assert people == read(run / 'per_person.json')
    assert pooled[0]['confusion_matrix'] == EXPECTED_CM
    failure = run / 'reporting_failure_record.json'
    if failure.exists():
        for name, digest in read(failure)['models_sha256'].items():
            assert sha(run / name) == digest
    return dict(status='passed', exact_fits=12, models_checked=12, same247_each_arm=True,
        baseline_confusion_and_each_prediction_match=True, data_and_utility_sources_unchanged=True,
        reporting_script_amendment_disclosed=(out / 'reporting_fix_amendment.json').exists(),
        no_person1=True, all_labels_and_window_ids_match=True, no_search=True, checks=checks)


def run(out, approved):
    assert approved, 'Astra final approval is required before any fit.'
    protocol = check_inputs(out)
    x, y, g, meta, _ = load_data()
    pb = source_rows(y, g, meta)
    folder = out / 'run01'
    folder.mkdir(exist_ok=False)
    (folder / 'models').mkdir()
    (folder / 'protocol.json').write_bytes((out / 'protocol.json').read_bytes())
    write_new(folder / 'execution.json', dict(start_utc=datetime.now(timezone.utc).isoformat(),
        astra_final_approval=True, approval_source='explicit user relay of Astra approval in conversation',
        protocol_sha256=sha(out / 'protocol.json'), script_sha256=sha(Path(__file__)),
        exact_fit_budget=12, selection='fixed; no fallback configuration'))
    rows, manifest = [], []
    start = time.perf_counter()
    for split in read(out / 'splits.json'):
        p = split['heldout']
        tr, te = np.array(split['train_indices']), np.array(split['test_indices'])
        w = weights(y[tr], g[tr])
        for arm in ARMS:
            im = SimpleImputer(strategy='median').fit(x[tr])
            sc = StandardScaler().fit(im.transform(x[tr]), sample_weight=w)
            model = LogisticRegression(**BASE_CFG) if arm == BASE else SVC(**SVC_CFG)
            with warnings.catch_warnings():
                warnings.simplefilter('error', ConvergenceWarning)
                model.fit(sc.transform(im.transform(x[tr])), y[tr], sample_weight=w)
            if arm == RBF:
                assert model.fit_status_ == 0
            assert model.n_iter_.max() < model.max_iter
            held = sc.transform(im.transform(x[te]))
            pred, scores = model.predict(held), model.decision_function(held)
            if arm == BASE:
                assert np.array_equal(pred, pb[te].argmax(1))
                assert np.allclose(model.predict_proba(held), pb[te], rtol=0, atol=1e-12)
            path = folder / 'models' / f'{arm}_hold{p}.joblib'
            joblib.dump((im, sc, model), path)
            ri, rs, rm = joblib.load(path)
            reheld = rs.transform(ri.transform(x[te]))
            assert np.array_equal(pred, rm.predict(reheld))
            assert np.array_equal(scores, rm.decision_function(reheld))
            manifest.append(dict(model=arm, heldout=p, path=path.relative_to(folder).as_posix(),
                sha256=sha(path), train_indices=tr.tolist(), test_indices=te.tolist(),
                train_people=split['train_people'], weights=w.tolist(), n_iter=model.n_iter_.tolist(),
                n_support=model.n_support_.tolist() if arm == RBF else None,
                reload_exact=True))
            for j, i in enumerate(te):
                rows.append(dict(model=arm, heldout=p, index=int(i), subject=int(g[i]),
                    window_id=meta[i]['window_id'], label=int(y[i]), prediction=int(pred[j]),
                    alert=int(pred[j] > 0), **{f'score_O{c}': float(scores[j, c]) for c in range(3)}))
            print(f'fit {len(manifest)}/12: {arm}, heldout={p}', flush=True)
    finish(out, protocol, rows, manifest, start)


def finalize(out):
    """Recover reporting from saved models, without executing any fit method."""
    protocol = check_inputs(out)
    folder = out / 'run01'
    assert (folder / 'reporting_failure_record.json').exists()
    assert not (folder / 'predictions.csv').exists(), 'Never overwrite a finalized run.'
    failure = read(folder / 'reporting_failure_record.json')
    x, y, g, meta, _ = load_data()
    assert len(failure['models_sha256']) == 12
    rows, manifest = [], []
    start = time.perf_counter()
    for split in read(out / 'splits.json'):
        p = split['heldout']
        tr, te = np.array(split['train_indices']), np.array(split['test_indices'])
        for arm in ARMS:
            path = folder / 'models' / f'{arm}_hold{p}.joblib'
            assert sha(path) == failure['models_sha256'][path.relative_to(folder).as_posix()]
            im, sc, model = joblib.load(path)
            held = sc.transform(im.transform(x[te]))
            pred, scores = model.predict(held), model.decision_function(held)
            manifest.append(dict(model=arm, heldout=p, path=path.relative_to(folder).as_posix(),
                sha256=sha(path), train_indices=tr.tolist(), test_indices=te.tolist(),
                train_people=split['train_people'], weights=weights(y[tr], g[tr]).tolist(),
                n_iter=model.n_iter_.tolist(),
                n_support=model.n_support_.tolist() if arm == RBF else None, reload_exact=True))
            for j, i in enumerate(te):
                rows.append(dict(model=arm, heldout=p, index=int(i), subject=int(g[i]),
                    window_id=meta[i]['window_id'], label=int(y[i]), prediction=int(pred[j]),
                    alert=int(pred[j] > 0), **{f'score_O{c}': float(scores[j, c]) for c in range(3)}))
    finish(out, protocol, rows, manifest, start)


def finish(out, protocol, rows, manifest, start):
    folder = out / 'run01'
    pooled, people = summarize(rows)
    rows.sort(key=lambda r: (ARMS.index(r['model']), r['index']))
    table(folder / 'predictions.csv', rows)
    write_new(folder / 'model_manifest.json', manifest)
    write_new(folder / 'results.json', pooled)
    table(folder / 'results.csv', pooled)
    write_new(folder / 'per_person.json', people)
    table(folder / 'per_person.csv', people)
    paired = []
    for i in range(247):
        b, c = rows[i], rows[i + 247]
        assert b['index'] == c['index'] == i
        paired.append(dict(index=i, subject=b['subject'], window_id=b['window_id'], label=b['label'],
            baseline_prediction=b['prediction'], candidate_prediction=c['prediction'],
            baseline_alert=b['alert'], candidate_alert=c['alert'],
            threeclass_changed=int(b['prediction'] != c['prediction']),
            alert_changed=int(b['alert'] != c['alert']),
            baseline_alarm_error=int(b['alert'] != (b['label'] > 0)),
            candidate_alarm_error=int(c['alert'] != (c['label'] > 0))))
    table(folder / 'paired_rows.csv', paired)
    table(folder / 'paired_changed_rows.csv', [r for r in paired if r['threeclass_changed']], list(paired[0]))
    checked = verify(out)
    checked['elapsed_seconds'] = time.perf_counter() - start
    write_new(folder / 'verification.json', checked)
    keys = ['O2_missed', 'O1_missed', 'O0_falsealarm']
    better = all(pooled[1][k] <= pooled[0][k] for k in keys) and any(pooled[1][k] < pooled[0][k] for k in keys)
    lines = ['# Kết quả Sol: SVM phi tuyến trên raw16 mắt', '',
        'Đã chạy đúng 12 lượt học: 6 SVM RBF cố định và 6 Logistic Regression đối chứng. Mỗi lượt giữ riêng trọn một người. Không dò tham số hay thay nhãn.', '',
        '| Mô hình | Nhận đúng cân bằng ba lớp | F1 trung bình ba lớp | Sót O2 /82 | Sót O1 /65 | Báo nhầm O0 /100 |',
        '|---|---:|---:|---:|---:|---:|']
    for r in pooled:
        lines.append(f"| {r['model']} | {r['balanced_accuracy']:.6f} | {r['macro_f1']:.6f} | {r['O2_missed']} | {r['O1_missed']} | {r['O0_falsealarm']} |")
    lines += ['', 'Độ nhận đúng cân bằng là trung bình tỷ lệ nhận đúng O0, O1 và O2; F1 kết hợp mức tìm đủ và mức dự đoán đúng của từng lớp rồi lấy trung bình. Bỏ sót ở đây là O1/O2 bị dự đoán O0; nhầm O1 thành O2 vẫn là lỗi phân lớp nhưng có cảnh báo.', '',
        'Ma trận có hàng là nhãn gốc, cột là dự đoán, theo thứ tự O0/O1/O2:']
    for r in pooled:
        lines += ['', f"{r['model']}: `{r['confusion_matrix']}`"]
    lines += ['', '**Kết luận theo quy tắc khóa trước:** ' + ('giảm lỗi cảnh báo mà không tăng loại lỗi nào.' if better else 'chưa đạt cải thiện cảnh báo không đánh đổi; giữ đầy đủ kết quả và đánh đổi.'), '',
        '| Người | Số nhãn O0/O1/O2 | Mốc: sót O2/O1, nhầm O0 | SVM: sót O2/O1, nhầm O0 | BA mốc → SVM |',
        '|---|---|---|---|---|']
    for p in [2, 4, 6, 7, 9, 11]:
        b, c = [next(r for r in people if r['subject'] == p and r['model'] == arm) for arm in ARMS]
        lines.append(f"| {p} | {'/'.join(map(str, b['support']))} | {'/'.join(str(b[k]) for k in keys)} | {'/'.join(str(c[k]) for k in keys)} | {b['balanced_accuracy']:.4f} → {c['balanced_accuracy']:.4f} |")
    lines += ['', 'BA trong bảng từng người chỉ trung bình trên lớp có nhãn thật ở người đó; không so trực tiếp người chỉ có O0 với người có đủ ba lớp. F1 từng người vẫn dùng ba lớp theo tiện ích cũ, nên lớp vắng có thể làm giảm chỉ số; xem support trong JSON.', '',
        'Đối chứng khớp từng dự đoán và xác suất đã lưu trước đó (sai khác tối đa 1e-12), đúng ma trận yêu cầu. Đã kiểm nạp lại đủ 12 mô hình, điểm quyết định và dự đoán khớp chính xác; kiểm trung vị và chuẩn hóa chỉ từ tập học; mã băm dữ liệu và tiện ích nguồn không đổi. verification.json ghi chi tiết.', '',
        'Mốc nhị phân cũ có sót O2/O1/báo nhầm O0 = 0/26/25; đây là nhiệm vụ có/không cảnh báo riêng, không phải mốc phân biệt ba lớp. Điểm SVM lưu trong CSV không phải xác suất. paired_rows.csv chứa đủ 247 đối chiếu; paired_changed_rows.csv chứa những dòng đổi dự đoán ba lớp.', '',
        'Đây là kết quả trên dữ liệu phát triển đã xem nhiều lần; cửa sổ chồng nhau, chỉ sáu người và 76/82 O2 từ người 4. Chưa chứng minh hiệu quả trên người mới, chưa đo cảnh báo sớm hay báo nhầm mỗi giờ. Cấu hình cố định chưa đại diện mọi SVM; không mở rộng dò cấu hình sau khi xem kết quả. Không dùng người 1, không sinh mới, không tải lên, không sửa nhãn.', '',
        'Nguồn lý thuyết và tài liệu triển khai (không phải bằng chứng kết quả của tập này):', '']
    lines += [f'- {url}' for url in protocol['source_urls']]
    if (folder / 'reporting_failure_record.json').exists():
        lines += ['', 'Minh bạch thực thi: sau đủ 12 lượt học, phần tổng hợp lỗi do hai hàm cùng trả khóa n. Đã giữ bản mã trước học, ghi reporting_failure_record.json và reporting_fix_amendment.json, sửa phần tổng hợp và chạy finalize chỉ nạp mô hình. Không học lại: vẫn đúng 12 lượt; mã băm cả 12 tệp mô hình khớp hồ sơ trước sửa. elapsed_seconds trong verification.json là thời gian hoàn tất báo cáo sau lỗi.']
    (folder / 'KET_QUA.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(dict(output=str(folder), results=pooled, per_person=people,
        verification=checked['status'], fits=12), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['prepare', 'run', 'verify', 'finalize'], default='prepare')
    parser.add_argument('--out', type=Path, default=DEFAULT)
    parser.add_argument('--astra-approved', action='store_true')
    args = parser.parse_args()
    destination = bound(args.out)
    if args.mode == 'prepare':
        prepare(destination)
    elif args.mode == 'run':
        run(destination, args.astra_approved)
    elif args.mode == 'finalize':
        finalize(destination)
    else:
        print(json.dumps(verify(destination), ensure_ascii=False))
