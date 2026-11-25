"""Fixed raw16 control versus raw16+12 temporal proxies; whole-person LOPO.

Run from repository root with .venv/Scripts/python.exe -m tools.alarm_temporal_sol_20261117.
No reference recalculation, label changes, search, images, network or person1 access.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import joblib
import numpy as np
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .eye_current_O_train_20261116 import statistics, metric

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'outputs/eye_learning_20261117_run02/current_O_final'
CHAMPION = ROOT / 'outputs/eye_improvement_20261117_run01/person_balance'
DEFAULT = ROOT / 'outputs/eye_alarm_20261117_run01/temporal'
CONTRACT = DEFAULT.parent / 'evaluation_contract.json'
ARMS = ('raw16_control', 'raw16_temporal28')
EXPECTED_CM = [[71, 25, 4], [26, 27, 12], [0, 20, 62]]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def table(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def longest_low_seconds(low, times):
    """Grid occupancy: n uninterrupted 5-Hz low slots means n * 0.2 seconds."""
    best = run = 0
    for j, value in enumerate(low):
        adjacent = j == 0 or np.isclose(times[j] - times[j-1], .2, rtol=0, atol=1e-8)
        run = (run + 1 if adjacent else 1) if value else 0
        best = max(best, run)
    return float(best * .2)


def temporal_features(a, meta):
    n = len(meta)
    z = np.full((n, 12), np.nan)
    names = []
    counts = []
    for e, eye in enumerate(('left', 'right')):
        names.extend([f'{eye}_relative_below_0p6_fraction', f'{eye}_relative_below_0p8_fraction',
                      f'{eye}_relative_below_0p6_longest_s', f'{eye}_relative_below_0p8_longest_s',
                      f'{eye}_raw_mean_abs_adjacent_difference', f'{eye}_raw_last5_minus_preceding25_mean'])
        for i, m in enumerate(meta):
            times = a['sample_times'][i]
            raw = a['raw'][i, :, e]
            rel = a['relative'][i, :, e]
            valid_raw = ~a['source_missing'][i, :, e] & np.isfinite(raw)
            valid_rel = valid_raw & np.isfinite(rel) & np.isfinite(a['reference'][i, :, e]) & (a['reference'][i, :, e] > 0)
            low6 = valid_rel & (rel < .6)
            low8 = valid_rel & (rel < .8)
            pair = valid_raw[:-1] & valid_raw[1:] & np.isclose(np.diff(times), .2, rtol=0, atol=1e-8)
            last = valid_raw & (times >= m['end'] - 5) & (times < m['end'])
            previous = valid_raw & (times >= m['end'] - 30) & (times < m['end'] - 5)
            nr = int(valid_rel.sum())
            z[i, e*6:(e+1)*6] = [
                low6.sum()/nr if nr else np.nan, low8.sum()/nr if nr else np.nan,
                longest_low_seconds(low6, times) if nr else np.nan,
                longest_low_seconds(low8, times) if nr else np.nan,
                float(np.mean(np.abs(np.diff(raw))[pair])) if pair.any() else np.nan,
                float(np.mean(raw[last]) - np.mean(raw[previous])) if last.any() and previous.any() else np.nan]
            counts.append(dict(index=i, window_id=m['window_id'], subject=int(a['subjects'][i]), eye=eye,
                               valid_raw_samples=int(valid_raw.sum()), valid_relative_samples=nr,
                               low_0p6_samples=int(low6.sum()), low_0p8_samples=int(low8.sum()),
                               valid_adjacent_pairs=int(pair.sum()), last5_valid_samples=int(last.sum()),
                               preceding25_valid_samples=int(previous.sum())))
    return z, names, counts


def weights(y, groups, train):
    # Match eye_improvement_diagnostics_20261117.py exactly: first inverse person
    # counts, then normalize each class's total weight, then total n_train.
    w = np.ones(len(train), float)
    for person in set(groups[train]):
        mask = groups[train] == person
        w[mask] = 1 / mask.sum()
    for c in range(3):
        mask = y[train] == c
        w[mask] /= w[mask].sum()
    w *= len(train)/w.sum()
    return w


def alarm_metric(y, alarm):
    y = np.asarray(y, int)
    alarm = np.asarray(alarm, int)
    cm = np.zeros((3, 2), int)
    np.add.at(cm, (y, alarm), 1)
    binary = np.stack((cm[0], cm[1:].sum(0)))
    support = cm.sum(1)
    return dict(n=len(y), support_O0_O1_O2=support.tolist(),
                truth_O_by_alarm_0_1=cm.tolist(), binary_confusion_true_by_pred=binary.tolist(),
                O2_missed=int(cm[2, 0]), O1_missed=int(cm[1, 0]), O0_false_alarm=int(cm[0, 1]),
                O2_missed_rate=float(cm[2, 0]/support[2]) if support[2] else None,
                O1_missed_rate=float(cm[1, 0]/support[1]) if support[1] else None,
                O0_false_alarm_rate=float(cm[0, 1]/support[0]) if support[0] else None,
                alert_windows=int(cm[:, 1].sum()), no_alert_windows=int(cm[:, 0].sum()),
                error_windows=int(cm[2, 0]+cm[1, 0]+cm[0, 1]))


def aggregate(rows):
    y = [int(r['label']) for r in rows]
    return dict(n=len(rows), three_class=metric(y, [int(r['prediction']) for r in rows]),
                alarm_from_argmax=alarm_metric(y, [int(r['alarm_argmax']) for r in rows]),
                alarm_sum_ge_0p5=alarm_metric(y, [int(r['alarm_sum_ge_0p5']) for r in rows]))


def data_audit(a, meta):
    assert a['raw'].shape == a['relative'].shape == a['reference'].shape == (247, 150, 2)
    assert np.bincount(a['labels'], minlength=3).tolist() == [100, 65, 82]
    assert set(a['subjects']) == {2, 4, 6, 7, 9, 11}
    assert len(meta) == len(set(a['window_ids'])) == 247
    assert np.array_equal(a['source_missing'], ~np.isfinite(a['raw']))
    assert np.array_equal(a['relative'], a['raw']/a['reference'], equal_nan=True)
    times = a['sample_times']
    ends = np.array([m['end'] for m in meta])
    assert np.allclose(np.diff(times, axis=1), .2, rtol=0, atol=1e-8)
    assert np.all((times >= ends[:, None]-30) & (times < ends[:, None]))
    observed = np.isfinite(a['raw']).any(2)
    assert np.all(np.isfinite(a['actual_times'][observed]))
    assert np.all(a['actual_times'][observed] <= times[observed])
    assert np.all(a['actual_times'][observed] >= np.broadcast_to(ends[:, None]-30, times.shape)[observed])
    assert np.all(((times >= ends[:, None]-5) & (times < ends[:, None])).sum(1) == 25)
    for i, m in enumerate(meta):
        assert m['window_id'] == a['window_ids'][i]
        assert int(m['subject']) == int(a['subjects'][i])
        assert int(m['label']) == int(a['labels'][i])
    # A missing slot must break a run, including at window boundaries.
    assert longest_low_seconds([True, False, True, True, False], np.arange(5)*.2) == .4
    assert longest_low_seconds([True, True], np.array([0., .4])) == .2
    return dict(same_247_windows=True, labels_O0_O1_O2=[100, 65, 82],
                people=[2, 4, 6, 7, 9, 11], source_missing_equals_raw_nan=True,
                raw_relative_source_missing_samples=int(a['source_missing'].sum()),
                relative_exactly_raw_divided_by_precomputed_reference=True,
                all_150_sample_times_inside_history_and_strictly_before_score=True,
                source_frames_not_after_grid_time=True, last5_has25_grid_samples=True,
                source_missing_breaks_runs=True, timestamp_gaps_break_runs=True,
                no_person1_loaded=True)


def verify(out):
    protocol = read(out/'protocol.json')
    a = dict(np.load(SOURCE/'data.npz'))
    meta = read(SOURCE/'windows.json')
    data_audit(a, meta)
    saved = np.load(out/'features.npz')
    extra, names, _ = temporal_features(a, meta)
    raw, raw_names = statistics(a['raw'], a['source_missing'])
    assert np.array_equal(saved['raw16_control'], raw, equal_nan=True)
    assert np.array_equal(saved['raw16_temporal28'], np.concatenate([raw, extra], axis=1), equal_nan=True)
    assert np.array_equal(saved['labels'], a['labels']) and np.array_equal(saved['window_ids'], a['window_ids'])
    assert read(out/'feature_names.json') == {ARMS[0]:raw_names, ARMS[1]:raw_names+names}
    predictions = list(csv.DictReader((out/'predictions.csv').open(encoding='utf-8-sig')))
    checks = []
    for m in read(out/'model_manifest.json'):
        path = out/m['relative_path']
        assert sha(path) == m['sha256']
        tr, te = np.array(m['train_indices']), np.array(m['test_indices'])
        assert set(a['subjects'][tr]).isdisjoint(set(a['subjects'][te]))
        assert np.array_equal(np.array(m['sample_weights']), weights(a['labels'], a['subjects'], tr))
        im, sc, mo = joblib.load(path)
        assert mo.C == 1. and mo.class_weight is None
        pb = mo.predict_proba(sc.transform(im.transform(saved[m['model']][te])))
        rr = sorted([r for r in predictions if r['model'] == m['model'] and int(r['subject']) == m['held_out_person']], key=lambda r:int(r['index']))
        expected = np.array([[float(r[f'p_O{c}']) for c in range(3)] for r in rr])
        assert np.array_equal(pb, expected)
        assert np.array_equal(pb.argmax(1), np.array([int(r['prediction']) for r in rr]))
        assert np.array_equal((pb[:, 1]+pb[:, 2] >= .5).astype(int), np.array([int(r['alarm_sum_ge_0p5']) for r in rr]))
        checks.append(dict(model=m['model'], held_out_person=m['held_out_person'], max_abs_probability_difference=0.))
    assert len(checks) == 12
    for path, expected in protocol['protected_sha256'].items():
        assert sha(ROOT/path) == expected, path
    for arm in ARMS:
        rr = [r for r in predictions if r['model'] == arm]
        assert sorted(int(r['index']) for r in rr) == list(range(247))
        assert all(int(r['label']) == int(a['labels'][int(r['index'])]) for r in rr)
        pooled = aggregate(rr)
        expected = next(r for r in read(out/'results.json') if r['model'] == arm)
        assert pooled == {k:expected[k] for k in pooled}
    report = dict(verified_at_utc=stamp(), all_passed=True, reloaded_models=len(checks), checks=checks,
                  saved_features_recomputed_exact=True, every_model_same247_evaluation_windows=True,
                  training_people_disjoint_from_evaluation_person=True, fixed_C_and_alarm_threshold=True,
                  source_hashes_unchanged=True, original_O_labels_preserved=True)
    write(out/'independent_reload_verification.json', report)
    print(json.dumps(dict(verification='passed', reloaded_models=12, output=str(out)), ensure_ascii=False), flush=True)
    return report


def report(out, results, people, comparison):
    def values(item, rule):
        r = item[rule]
        return f"{r['O2_missed']} | {r['O1_missed']} | {r['O0_false_alarm']}"
    lines = ['# Kết quả nhánh đặc trưng thời gian', '',
             'Đã chạy hai bản cố định, mỗi bản sáu lượt bỏ toàn bộ một người ra đánh giá (LOPO). '
             'Đủ 247 cửa sổ, nhãn gốc O0/O1/O2 = 100/65/82; người 1 không được mở.', '',
             'O1 và O2 đều phát cảnh báo. Số bên dưới là số cửa sổ, không phải số đợt báo nhầm mỗi giờ.', '',
             '| Bản / quy tắc | Bỏ sót O2 /82 | Bỏ sót O1 /65 | O0 báo nhầm /100 |',
             '|---|---:|---:|---:|']
    for r in results:
        for rule in ('alarm_from_argmax', 'alarm_sum_ge_0p5'):
            lines.append(f"| {r['model']} / {rule} | {values(r, rule)} |")
    lines += ['', 'Argmax chọn lớp có xác suất lớn nhất; quy tắc còn lại phát cảnh báo khi p(O1)+p(O2) ≥ 0,5. '
              'Ngưỡng và C=1 được chốt trước khi huấn luyện, không chọn bằng kết quả người bị giữ lại.', '',
              '| Bản | Độ đúng cân bằng ba lớp | Ma trận: hàng nhãn thật, cột dự đoán O0/O1/O2 |',
              '|---|---:|---|']
    for r in results:
        lines.append(f"| {r['model']} | {100*r['three_class']['balanced_accuracy']:.2f}% | {r['three_class']['confusion_matrix']} |")
    lines += ['', 'Độ đúng cân bằng là trung bình tỷ lệ đoán đúng của ba lớp.', '',
              '| Người | Nhãn thật O0/O1/O2 | Bản | Argmax: O2 sót / O1 sót / O0 báo nhầm | Tổng xác suất ≥0,5: cùng thứ tự |',
              '|---|---|---|---|---|']
    for r in people:
        lines.append(f"| {r['person']} | {r['three_class']['support']} | {r['model']} | {values(r, 'alarm_from_argmax').replace(' | ', ' / ')} | {values(r, 'alarm_sum_ge_0p5').replace(' | ', ' / ')} |")
    lines += ['', 'Theo hợp đồng đánh giá: cải thiện rõ chỉ khi cả ba số lỗi không tăng và ít nhất một số giảm.', '']
    for rule, c in comparison.items():
        lines.append(f"- {rule}: thay đổi [O2 sót, O1 sót, O0 báo nhầm] = {c['delta_augmented_minus_control']}; "
                     f"cải thiện rõ: {'có' if c['unambiguous_improvement'] else 'không'}.")
    lines += ['', '12 đặc trưng mới gồm, cho mỗi mắt: tỷ lệ mẫu hợp lệ thấp hơn 0,6 và 0,8 lần mức tham chiếu; '
              'chuỗi thấp liên tiếp dài nhất tại hai mức, tính số vị trí ×0,2 giây; trung bình thay đổi tuyệt đối '
              'giữa hai mẫu EAR liền kề; trung bình EAR 5 giây cuối trừ trung bình 25 giây trước. '
              'EAR (eye aspect ratio) là tỷ số hình học biểu thị độ mở mắt. Mẫu thiếu ngắt chuỗi, không được tính là mắt nhắm; '
              'không nối hai phía của khoảng thiếu khi tính thay đổi.', '',
              'Mức tham chiếu dùng mảng có sẵn, chỉ tính từ quá khứ/hiện tại của cùng phiên; có thể dùng lịch sử trước 30 giây. '
              'Các mức 0,6/0,8 là chỉ báo thay thế, chưa xác nhận nhắm mắt hoặc chớp mắt. '
              'Đặc trưng được tính sau khi đủ cửa sổ 30 giây, mọi mẫu đều trước thời điểm chấm nhãn. '
              'Nhãn O là nhãn thật của 5 giây vừa kết thúc; đây không phải dự báo tương lai.', '',
              'Dữ liệu phát triển đã được dùng lại và các cửa sổ có thời gian chồng nhau. '
              'Một số người chỉ có 1–4 cửa sổ; không suy rộng thành chất lượng trên người mới. '
              'Chưa đo số đợt báo nhầm mỗi giờ, độ trễ báo trước hoặc đánh giá cuối độc lập.', '',
              'Đã lưu đặc trưng, dự đoán từng cửa sổ, toàn bộ mô hình, trọng số huấn luyện, số lỗi theo người '
              'và xác minh tải lại 12 mô hình. Bản đối chứng khớp xác suất đã lưu của champion.', '',
              '## Chạy lại từ D:\\test_cam\\ir_eeg_poc', '', '```powershell',
              '.\\.venv\\Scripts\\python.exe -m tools.alarm_temporal_sol_20261117 --verify-only',
              '.\\.venv\\Scripts\\python.exe -m tools.alarm_temporal_sol_20261117 --out outputs/eye_alarm_20261117_run01/temporal/rerun01',
              '```', '', 'Lệnh đầu chỉ kiểm tra lại; lệnh sau huấn luyện lại đúng hai bản vào thư mục mới. '
              'Script từ chối ghi đè một lượt đã bắt đầu có protocol.json.']
    (out/'KET_QUA.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def run(out):
    assert out.resolve().is_relative_to(DEFAULT.resolve()), 'Output must stay inside assigned temporal directory'
    assert not (out/'protocol.json').exists(), 'Refuse to overwrite a registered run; use temporal/rerun01'
    out.mkdir(parents=True, exist_ok=True)
    (out/'models').mkdir(exist_ok=True)
    protected = ['outputs/eye_learning_20261117_run02/current_O_final/data.npz',
                 'outputs/eye_learning_20261117_run02/current_O_final/windows.json',
                 'outputs/eye_improvement_20261117_run01/person_balance/predictions.csv',
                 'outputs/eye_improvement_20261117_run01/person_balance/results.json',
                 'outputs/eye_alarm_20261117_run01/evaluation_contract.json',
                 'tools/eye_reference_20261116.py', 'tools/prepare_eye_learning_20261116.py',
                 'tools/eye_current_O_train_20261116.py', 'tools/eye_improvement_diagnostics_20261117.py']
    protocol = dict(registered_at_utc=stamp(), direction='temporal_only',
                    feature_dimensions={ARMS[0]:16, ARMS[1]:28},
                    candidates='Exactly raw16 champion control and raw16 plus twelve fixed temporal descriptors; no search',
                    input='Existing raw,relative,reference,source_missing,sample_times; never recalculate reference for model input',
                    labels='Unchanged true currentO for last completed5s; descriptors from preceding30s; not forecasting',
                    reference='Existing causal per-eye q90 from up to preceding600s incl current, nondecreasing; may use history before30s; no future',
                    thresholds=[.6, .8], threshold_comparison='strict less-than; not confirmed closure/blinks',
                    fractions='Count valid relative samples below threshold divided by valid relative sample count, per eye',
                    runs='Uninterrupted low valid slots times0.2s, missing/nonadjacent time breaks; no interpolation or physiological duration claim',
                    adjacent_change='Mean abs consecutive rawEAR difference; both slots valid and adjacent0.2s; never bridge missing',
                    contrast='Mean valid rawEAR at [end-5,end) minus mean valid rawEAR at [end-30,end-5)',
                    feature_missing='NaN if no relative samples/pairs/segment samples, except no-low with valid samples gives run0; train-only median imputation',
                    no_future='All150 source grid samples in [end-30,end), actual source time<=gridtime; no reference future lookahead; no symmetric smoothing',
                    folds='Six whole-person LOPO, people2,4,6,7,9,11; same247 windows in both arms',
                    train_weights='For train person p:1/n_p; within each train class normalize sum to1; rescale total to n_train',
                    preprocessing='SimpleImputer median fit train only (unweighted, matching champion); StandardScaler weighted train fit',
                    classifier=dict(name='LogisticRegression', C=1., max_iter=2000, solver='lbfgs', random_state=0, class_weight=None, weighted_fit=True),
                    decisions=['argmax3class and collapse O1/O2 for alarm', 'fixed p1+p2>=0.5 alarm'],
                    selection='None; no thresholds,hyperparameters,features or epochs selected with heldout outcomes',
                    evaluation_contract=read(CONTRACT),
                    evidence_scope='Reused development, overlapping windows; not independent final assessment',
                    protocol_written_before_fitting=True, number_of_fits=12,
                    protected_sha256={p:sha(ROOT/p) for p in protected},
                    script_sha256=sha(Path(__file__)),
                    versions=dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__, joblib=joblib.__version__, executable=sys.executable))
    # This write precedes feature computation, every fit and every new prediction.
    write(out/'protocol.json', protocol)
    protocol_hash = sha(out/'protocol.json')
    a = dict(np.load(SOURCE/'data.npz'))
    meta = read(SOURCE/'windows.json')
    audit = data_audit(a, meta)
    raw, raw_names = statistics(a['raw'], a['source_missing'])
    extra, extra_names, feature_counts = temporal_features(a, meta)
    features = {ARMS[0]:raw, ARMS[1]:np.concatenate([raw, extra], axis=1)}
    np.savez_compressed(out/'features.npz', **features, labels=a['labels'], subjects=a['subjects'], window_ids=a['window_ids'])
    write(out/'feature_names.json', {ARMS[0]:raw_names, ARMS[1]:raw_names+extra_names})
    table(out/'feature_valid_counts.csv', feature_counts)
    rows, manifest, splits, fit_log = [], [], [], []
    y, g = a['labels'], a['subjects']
    for person in sorted(set(g)):
        tr, te = np.flatnonzero(g != person), np.flatnonzero(g == person)
        assert set(g[tr]).isdisjoint(set(g[te])) and set(y[tr]) == {0, 1, 2}
        w = weights(y, g, tr)
        splits.append(dict(held_out_person=int(person), train_people=sorted(set(g[tr].tolist())), train_indices=tr.tolist(), test_indices=te.tolist(),
                           train_class_counts=np.bincount(y[tr], minlength=3).tolist(), test_class_counts=np.bincount(y[te], minlength=3).tolist()))
        for arm, z in features.items():
            started = stamp()
            im = SimpleImputer(strategy='median').fit(z[tr])
            x = im.transform(z)
            sc = StandardScaler().fit(x[tr], sample_weight=w)
            x = sc.transform(x)
            mo = LogisticRegression(C=1., max_iter=2000, solver='lbfgs', random_state=0).fit(x[tr], y[tr], sample_weight=w)
            assert np.array_equal(mo.classes_, [0, 1, 2])
            pb = mo.predict_proba(x[te])
            path = out/'models'/f'{arm}_hold{person}.joblib'
            joblib.dump((im, sc, mo), path)
            ri, rs, rm = joblib.load(path)
            assert np.array_equal(pb, rm.predict_proba(rs.transform(ri.transform(z[te]))))
            manifest.append(dict(model=arm, held_out_person=int(person), relative_path=path.relative_to(out).as_posix(), sha256=sha(path),
                                 train_indices=tr.tolist(), test_indices=te.tolist(), sample_weights=w.tolist(), reload_exact=True))
            fit_log.append(dict(model=arm, held_out_person=int(person), fit_started_at_utc=started, fit_finished_at_utc=stamp(),
                                protocol_sha256=protocol_hash, n_iter=mo.n_iter_.tolist(), train_metrics=metric(y[tr], mo.predict(x[tr]))))
            for i, p in zip(te, pb):
                prediction = int(p.argmax())
                rows.append(dict(model=arm, index=int(i), window_id=meta[i]['window_id'], subject=int(g[i]), key=meta[i]['key'],
                                 score_time_s=meta[i]['end'], label=int(y[i]), prediction=prediction, p_O0=float(p[0]), p_O1=float(p[1]), p_O2=float(p[2]),
                                 alarm_argmax=int(prediction > 0), alarm_sum_ge_0p5=int(p[1]+p[2] >= .5)))
            print('fit', arm, 'heldout', int(person), flush=True)
    rows.sort(key=lambda r:(r['model'], r['index']))
    results, people = [], []
    for arm in ARMS:
        rr = [r for r in rows if r['model'] == arm]
        assert sorted(r['index'] for r in rr) == list(range(247))
        results.append(dict(model=arm, feature_count=features[arm].shape[1], **aggregate(rr)))
        for person in sorted(set(g)):
            people.append(dict(model=arm, person=int(person), **aggregate([r for r in rr if r['subject'] == person])))
    assert results[0]['three_class']['confusion_matrix'] == EXPECTED_CM
    old = [r for r in csv.DictReader((CHAMPION/'predictions.csv').open(encoding='utf-8-sig')) if r['model'] == 'equal_person_then_class']
    old.sort(key=lambda r:int(r['index']))
    control = [r for r in rows if r['model'] == ARMS[0]]
    assert np.array_equal(np.array([[float(r[f'p_O{c}']) for c in range(3)] for r in old]),
                          np.array([[r[f'p_O{c}'] for c in range(3)] for r in control]))
    comparison = {}
    for rule in ('alarm_from_argmax', 'alarm_sum_ge_0p5'):
        fields = ('O2_missed', 'O1_missed', 'O0_false_alarm')
        delta = [results[1][rule][f]-results[0][rule][f] for f in fields]
        comparison[rule] = dict(order=list(fields), delta_augmented_minus_control=delta,
                                unambiguous_improvement=all(v <= 0 for v in delta) and any(v < 0 for v in delta),
                                rule='No increase in any of three errors and decrease in at least one')
    write(out/'results.json', results)
    write(out/'per_person.json', people)
    write(out/'comparison.json', comparison)
    write(out/'splits.json', splits)
    write(out/'model_manifest.json', manifest)
    write(out/'fit_log.json', fit_log)
    table(out/'predictions.csv', rows)
    flat = []
    for item in results + people:
        for rule in ('alarm_from_argmax', 'alarm_sum_ge_0p5'):
            z = item[rule]
            flat.append(dict(model=item['model'], person=item.get('person', 'all'), rule=rule, n=item['n'],
                             support_O0=z['support_O0_O1_O2'][0], support_O1=z['support_O0_O1_O2'][1], support_O2=z['support_O0_O1_O2'][2],
                             O2_missed=z['O2_missed'], O1_missed=z['O1_missed'], O0_false_alarm=z['O0_false_alarm'],
                             alert_windows=z['alert_windows'], no_alert_windows=z['no_alert_windows'],
                             three_class_balanced_accuracy=item['three_class']['balanced_accuracy']))
    table(out/'full_counts.csv', flat)
    for p, expected in protocol['protected_sha256'].items():
        assert sha(ROOT/p) == expected
    assert sha(out/'protocol.json') == protocol_hash
    write(out/'verification.json', dict(**audit, completed_at_utc=stamp(), model_count=12, same_fixed_protocol=True,
                                       protocol_sha256=protocol_hash, champion_confusion_matches=True, champion_probabilities_match_exact=True,
                                       all_model_reloads_exact=True, source_files_unchanged=True, train_only_imputer_scaler_weights=True,
                                       no_heldout_threshold_or_hyperparameter_selection=True))
    report(out, results, people, comparison)
    verify(out)
    print(json.dumps(dict(results=results, comparison=comparison), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    assert out.is_relative_to(DEFAULT.resolve()), 'Write scope is the assigned temporal directory only'
    (verify if args.verify_only else run)(out)
