"""Locked, offline synthetic pair-state encoder transfer; real O labels unchanged.

Run from repository: .venv/Scripts/python.exe -B -m tools.alarm_synthetic_sol_20261117
Replay saved models: append --verify-only. No network access or generation.
"""
import argparse
import collections
import copy
import csv
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from .eye_current_O_train_20261116 import Net, input_arrays, probs, metric, statehash
from .prepare_eye_learning_20261116 import ROOT, read, write, sha, table

DATA = ROOT/'outputs/eye_learning_20261117_run02/current_O_final'
SYN = ROOT/'outputs/synthetic_eye_addition_20261115_run01'
OUT = ROOT/'outputs/eye_alarm_20261117_run01/synthetic'
CONTRACT = OUT.parent/'evaluation_contract.json'
PEOPLE = [7, 9, 11]
SEEDS = [11, 29, 47]
ARMS = ['random_encoder', 'synthetic_pretrained_encoder']


def hashes():
    paths = [DATA/'data.npz', DATA/'windows.json', SYN/'weak_synthetic_samples.json',
             SYN/'synthetic_matched_uint8.npy', SYN/'weak_labels_locked.json',
             SYN/'machine_observations.json', CONTRACT, Path(__file__),
             ROOT/'tools/eye_current_O_train_20261116.py']
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def alarm_metric(y, p):
    y, p = np.asarray(y), np.asarray(p)
    out = metric(y, p)
    out.update(O2_to_O0=int(np.sum((y == 2) & (p == 0))),
               O1_to_O0=int(np.sum((y == 1) & (p == 0))),
               O0_false_alarm=int(np.sum((y == 0) & (p != 0))),
               alarm_confusion_matrix=[[int(np.sum((y == 0) & (p == 0))), int(np.sum((y == 0) & (p != 0)))],
                                       [int(np.sum((y != 0) & (p == 0))), int(np.sum((y != 0) & (p != 0)))]])
    return out


def inspect():
    rows = read(SYN/'weak_synthetic_samples.json')
    locked = read(SYN/'weak_labels_locked.json')
    raw = np.load(SYN/'synthetic_matched_uint8.npy')
    assert locked['samples_sha256'] == sha(SYN/'weak_synthetic_samples.json')
    assert locked['observations_sha256'] == sha(SYN/'machine_observations.json')
    assert locked['human_frame_confirmation'] is False
    assert raw.dtype == np.uint8 and raw.shape == (384, 2, 16, 32)
    assert [r['native_index'] for r in rows] == list(range(len(raw)))
    clips = []
    for clip in sorted({r['clip_id'] for r in rows}):
        rr = [r for r in rows if r['clip_id'] == clip]
        persons = sorted({int(p) for r in rr for p in r['source_subjects']})
        assert 1 not in persons
        assert all(r['human_frame_confirmation'] is False for r in rr)
        assert all(r['label_origin'] == 'synthetic_machine_observed' for r in rr)
        clips.append(dict(clip_id=clip, source_people=persons,
                          open=sum(r['label'] == 0 for r in rr), closed=sum(r['label'] == 1 for r in rr),
                          excluded=sum(r['label'] is None for r in rr)))
    assert sum(c['open'] for c in clips) == 255 and sum(c['closed'] for c in clips) == 66
    assert all(6 in c['source_people'] for c in clips)
    assert not {'clip_513aec23f345', 'clip_5389fb8966fa'} & {c['clip_id'] for c in clips}
    return rows, raw, clips


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, raw, clips = inspect()
    protocol = dict(created_utc=datetime.now(timezone.utc).isoformat(), hashes=hashes(),
        eligible_heldouts=PEOPLE, seeds=SEEDS, arms=ARMS, real_O_fits=18, cpu_threads=2,
        split='Leave one whole person out. Train on all other original people, including real 2/4/6.',
        synthetic_filter='Per-clip source_people must be disjoint from heldout. Only existing 8 labelled clips.',
        not_tested_heldouts=[2, 4, 6], synthetic_sources=clips,
        pair_label='0 both-open / 1 both-closed; weak machine observed; NOT per-eye truth and NOT O labels',
        human_frame_confirmation=False, new_labels=False,
        pixel_norm='Both arrays float32/255, then mean/std of valid REAL train-only eye pixels; invalid real eyes zeroed.',
        synthetic_shape=list(raw.shape), synthetic_uint8_range=[int(raw.min()), int(raw.max())],
        synthetic_pretrain=dict(steps=100, batch_size=32, open_per_step=16, closed_per_step=16,
            sampling='Replacement, uniform labelled frame within each pair-state; generator seed=seed+10000',
            aggregation='Mean of BOTH 8-dimensional eye embeddings, one binary pair-state linear head',
            optimizer='Adam', learning_rate=.001, trainable='encoder and disposable binary pair head only'),
        O_training=dict(epochs=15, batch_size=32, optimizer='Adam', learning_rate=.001,
            class_weight='n_train/(3*count_train_class)', loss='mean(class_weight[y]*cross_entropy)',
            architecture='Unmodified Net(image=True) from eye_current_O_train_20261116.py',
            matching='Same original O initial network, O adapter/temporal/head, real normalization, batch order and optimizer reset; only encoder warmstart differs'),
        selection='No heldout threshold, epoch, hyperparameter or best-seed selection; argmax3 then alarm if O1/O2.',
        priorities=['O2_to_O0', 'O1_to_O0', 'O0_false_alarm'],
        conclusion_rule='Benefit only if no increase in any priority error and decrease in at least one; full per-seed/per-person counts.',
        support_per_seed=[1, 2, 6], unique_eval_windows=9,
        limits='Reused development people; 9 windows only. Does not test person6 or prove better than champion (already zero alarm errors here).',
        next_reuse_opportunity=dict(clips=['clip_513aec23f345', 'clip_5389fb8966fa'], source_people=[2, 4],
            already_in_weak_labels=False, used=False, note='Need separate reviewed pair-state labels before any future experiment; no scope expansion.'),
        prohibited=['person1', 'uploads', 'generation', 'paid calls', 'fabricated O labels', 'HTML'])
    path = OUT/'protocol.json'
    if path.exists():
        old = read(path)
        assert old['hashes'] == protocol['hashes'], 'Frozen source/input hash changed'
        return old
    assert not list(OUT.glob('hold*/predictions.csv')), 'Protocol must precede predictions'
    write(path, protocol)
    return protocol


def pretrain(net, raw, rows, tr_people, person, seed, norm):
    valid = [r for r in rows if r['label'] in (0, 1) and
             not ({int(p) for p in r['source_subjects']} & {person})]
    sources = sorted({int(p) for r in valid for p in r['source_subjects']})
    assert not set(sources) - set(tr_people) and person not in sources and len(valid) == 321
    ix = {c: np.array([r['native_index'] for r in valid if r['label'] == c]) for c in (0, 1)}
    x = torch.from_numpy((raw.astype(np.float32)/255 - norm['mean'])/norm['std'])
    rng = np.random.default_rng(seed + 10000)
    history = []
    drawhash = hashlib.sha256()
    # Isolate disposable-head RNG from original O initialization.
    with torch.random.fork_rng():
        torch.manual_seed(seed + 10000)
        head = nn.Linear(8, 2)
        optimizer = torch.optim.Adam([*net.encoder.parameters(), *head.parameters()], lr=.001)
        net.train()
        for step in range(100):
            draws = np.concatenate([rng.choice(ix[c], 16, replace=True) for c in (0, 1)])
            drawhash.update(draws.tobytes())
            b = x[draws]; target = torch.tensor([0]*16+[1]*16)
            z = net.encoder(b.reshape(-1, 1, 16, 32)).reshape(32, 2, 8).mean(1)
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(head(z), target)
            loss.backward(); optimizer.step()
            history.append(float(loss.detach()))
    return dict(source_people=sources, allowed_native_indices=sorted(r['native_index'] for r in valid),
                class_counts=[len(ix[0]), len(ix[1])], steps=100, history=history,
                draw_sha256=drawhash.hexdigest(), pair_head_state_dict=head.state_dict())


def fit_O(net, a, tr, x, missing, seed):
    # Same loop, loss, optimizer, ordering, batch layout and epochs as original train_net.
    optimizer = torch.optim.Adam(net.parameters(), lr=.001)
    y = torch.tensor(a['labels'], dtype=torch.long)
    counts = np.bincount(a['labels'][tr], minlength=3)
    weights = torch.tensor(len(tr)/(3*counts), dtype=torch.float32)
    generator = torch.Generator().manual_seed(seed)
    orderhash = hashlib.sha256(); history = []
    for epoch in range(15):
        net.train(); total = 0.
        order = tr[torch.randperm(len(tr), generator=generator).numpy()]
        orderhash.update(order.tobytes())
        for b in np.array_split(order, int(np.ceil(len(order)/32))):
            optimizer.zero_grad(); logits = net(x[b], missing[b])
            loss = (nn.functional.cross_entropy(logits, y[b], reduction='none') * weights[y[b]]).mean()
            loss.backward(); optimizer.step(); total += float(loss.detach())*len(b)
        history.append(dict(epoch=epoch+1, training_loss=total/len(tr)))
    return dict(batch_order_sha256=orderhash.hexdigest(), history=history,
                class_counts=counts.tolist(), class_weights=weights.tolist())


def part_hash(net, encoder=False):
    h = hashlib.sha256()
    for key, value in net.state_dict().items():
        if key.startswith('encoder.') == encoder:
            h.update(key.encode()); h.update(value.numpy().tobytes())
    return h.hexdigest()


def run_pair(person, seed):
    protocol = prepare(); folder = OUT/f'hold{person}_seed{seed}'
    if (folder/'completed.json').exists():
        print('skip completed', person, seed, flush=True); return
    assert person in PEOPLE and seed in SEEDS
    folder.mkdir(exist_ok=True)
    rows, raw, clips = inspect()
    a = dict(np.load(DATA/'data.npz')); meta = read(DATA/'windows.json')
    assert len(a['labels']) == 247 and np.bincount(a['labels']).tolist() == [100, 65, 82]
    assert set(a['subjects']) == {2, 4, 6, 7, 9, 11}
    tr = np.flatnonzero(a['subjects'] != person); te = np.flatnonzero(a['subjects'] == person)
    tr_people = sorted(set(a['subjects'][tr].tolist()))
    x, missing, norm = input_arrays(a, 'image_E30', tr)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    original = Net(image=True); initial = statehash(original)
    init_nonencoder = part_hash(original)
    torch.save(dict(state_dict=original.state_dict(), seed=seed, heldout=person), folder/'initial_O.pt')
    predictions = []; manifests = []; audits = []; orders = []
    for arm in ARMS:
        tick = time.perf_counter(); net = copy.deepcopy(original)
        assert statehash(net) == initial
        pre = None
        if arm == ARMS[1]:
            pre = pretrain(net, raw, rows, tr_people, person, seed, norm)
            torch.save(dict(encoder_state_dict=net.encoder.state_dict(), **pre), folder/'synthetic_pretrain.pt')
        assert part_hash(net) == init_nonencoder
        warm_encoder_hash = part_hash(net, True)
        if pre is not None:
            assert warm_encoder_hash != part_hash(original, True)
        train_audit = fit_O(net, a, tr, x, missing, seed); orders.append(train_audit['batch_order_sha256'])
        pb = probs(net, x, missing, te)
        path = folder/f'{arm}.pt'
        torch.save(dict(state_dict=net.state_dict(), normalizer=norm, arm=arm, seed=seed,
            held_out_person=person, train_people=tr_people, training_indices=tr.tolist(), evaluation_indices=te.tolist(),
            initial_O_sha256=initial, initial_nonencoder_sha256=init_nonencoder,
            warm_encoder_sha256=warm_encoder_hash, protocol_sha256=sha(OUT/'protocol.json'), **train_audit), path)
        replay = Net(image=True)
        replay.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['state_dict'])
        delta = float(np.max(np.abs(probs(replay, x, missing, te)-pb)))
        assert delta == 0
        for index, prob in zip(te, pb):
            pred = int(prob.argmax())
            predictions.append(dict(model=arm, seed=seed, index=int(index), subject=person,
                held_out_person=person, window_id=meta[index]['window_id'], label=int(a['labels'][index]),
                prediction=pred, alarm=int(pred != 0), p_O0=float(prob[0]), p_O1=float(prob[1]), p_O2=float(prob[2])))
        manifests.append(dict(model=arm, seed=seed, held_out_person=person, path=str(path.relative_to(ROOT)),
            sha256=sha(path), seconds=time.perf_counter()-tick, normalizer=norm,
            train_people=tr_people, initial_O_sha256=initial, initial_nonencoder_sha256=init_nonencoder,
            warm_encoder_sha256=warm_encoder_hash, **{k:v for k,v in train_audit.items() if k != 'history'}))
        audits.append(dict(model=arm, max_abs_reload_difference=delta, encoder_pretrained=pre is not None,
            synthetic_source_people=[] if pre is None else pre['source_people'],
            synthetic_pairs=0 if pre is None else sum(pre['class_counts']),
            heldout_excluded_from_real_and_synthetic=True, same_initial_nonencoder=True))
        table(folder/'predictions.csv', predictions)
        write(folder/'model_manifest.json', manifests)
        print('FIT', person, seed, arm, round(manifests[-1]['seconds'], 2), alarm_metric(a['labels'][te], pb.argmax(1)), flush=True)
    assert len(set(orders)) == 1
    assert hashes() == protocol['hashes']
    write(folder/'completed.json', dict(person=person, seed=seed, real_O_fits=2, pretrain_steps=100,
        same_O_batch_order=True, same_initial_O=True, same_initial_nonencoder=True,
        normalization_train_only=True, verification=audits, protocol_sha256=sha(OUT/'protocol.json')))


def summarize():
    protocol = prepare(); predictions = []; manifests = []; checks = []
    for seed in SEEDS:
        for person in PEOPLE:
            folder = OUT/f'hold{person}_seed{seed}'
            checks.append(read(folder/'completed.json'))
            predictions.extend(list(csv.DictReader((folder/'predictions.csv').open(encoding='utf-8-sig'))))
            manifests.extend(read(folder/'model_manifest.json'))
    for r in predictions:
        for k in ['seed', 'index', 'subject', 'held_out_person', 'label', 'prediction', 'alarm']: r[k] = int(r[k])
    per_person = []; pooled = []
    for arm in ARMS:
        for seed in SEEDS:
            pp = [r for r in predictions if r['model'] == arm and r['seed'] == seed]
            assert len(pp) == 9 and len({r['index'] for r in pp}) == 9
            pooled.append(dict(model=arm, seed=seed, **alarm_metric([r['label'] for r in pp], [r['prediction'] for r in pp])))
            for person in PEOPLE:
                rr = [r for r in pp if r['subject'] == person]
                per_person.append(dict(model=arm, seed=seed, person=person,
                    **alarm_metric([r['label'] for r in rr], [r['prediction'] for r in rr])))
    priorities = ['O2_to_O0', 'O1_to_O0', 'O0_false_alarm']
    comparison = []
    for seed in SEEDS:
        control, transfer = [next(r for r in pooled if r['model'] == arm and r['seed'] == seed) for arm in ARMS]
        delta = {k: transfer[k]-control[k] for k in priorities}
        comparison.append(dict(seed=seed, transfer_minus_control_errors=delta,
            unambiguous_improvement=all(v <= 0 for v in delta.values()) and any(v < 0 for v in delta.values())))
    aggregate = []
    for arm in ARMS:
        rr = [r for r in pooled if r['model'] == arm]
        aggregate.append(dict(model=arm, n_unique_windows=9, repeated_seed_evaluations=27,
            error_totals_over_3_seeds={k:sum(r[k] for r in rr) for k in priorities},
            error_mean_per_seed={k:sum(r[k] for r in rr)/3 for k in priorities},
            balanced_accuracy_mean=float(np.mean([r['balanced_accuracy'] for r in rr])),
            macro_f1_mean=float(np.mean([r['macro_f1'] for r in rr]))))
    table(OUT/'predictions.csv', predictions); write(OUT/'model_manifest.json', manifests)
    write(OUT/'per_person.json', per_person); table(OUT/'per_person.csv', per_person)
    write(OUT/'results.json', pooled); table(OUT/'results.csv', pooled)
    write(OUT/'summary.json', dict(aggregate=aggregate, paired_comparisons=comparison,
        not_tested_people=[2, 4, 6], tested_people=PEOPLE, support=[1, 2, 6], unique_windows=9,
        repeated_seed_rows_are_not_independent=True, human_frame_confirmation=False))
    write(OUT/'verification.json', dict(real_O_fits=len(manifests), paired_checks=checks,
        hashes_unchanged=hashes() == protocol['hashes'], protocol_written_before_predictions=True,
        no_person1=True, original_labels_unchanged=True, no_new_labels=True,
        no_heldout_selection=True, no_synthetic_heldout_source_overlap=True, cpu_threads=2,
        torch_version=torch.__version__, human_frame_confirmation=False,
        all_reload_differences_zero=all(v['max_abs_reload_difference'] == 0 for c in checks for v in c['verification']),
        total_fit_seconds=sum(r['seconds'] for r in manifests)))
    lines = ['# Kết quả thử học trước bộ trích ảnh bằng cặp mắt tổng hợp', '',
        'Đã chạy đủ 18 lượt học O: hai nhánh × ba người giữ riêng 7/9/11 × ba hạt giống ngẫu nhiên 11/29/47. Mỗi nhánh học O 15 vòng; nhánh tổng hợp học trước bộ trích đặc trưng đúng 100 bước. Hai luồng CPU (bộ xử lý trung tâm).', '',
        'Chỉ có 9 cửa sổ đánh giá duy nhất: O0=1, O1=2, O2=6. Ba hạt giống lặp lại trên cùng dữ liệu, không tạo thành 27 cửa sổ độc lập. O1 hoặc O2 đều phát cảnh báo; vẫn giữ đánh giá ba lớp.', '',
        '| Hạt giống | Nhánh | Bỏ sót O2 → O0 / 6 | Bỏ sót O1 → O0 / 2 | Báo nhầm O0 / 1 |',
        '|---|---|---:|---:|---:|']
    for r in pooled:
        lines.append(f"| {r['seed']} | {r['model']} | {r['O2_to_O0']} | {r['O1_to_O0']} | {r['O0_false_alarm']} |")
    good = sum(c['unambiguous_improvement'] for c in comparison)
    lines += ['', f'Số hạt giống có cải thiện rõ theo quy tắc đã chốt: {good}/3. Quy tắc: không tăng bất kỳ loại lỗi ưu tiên nào và giảm ít nhất một loại. Không chọn hạt giống tốt nhất.', '',
        '| Người | Số cửa sổ O0/O1/O2 |', '|---|---|', '|7|0/2/2|', '|9|0/0/4|', '|11|1/0/0|', '',
        'Xem `per_person.csv` để có số lỗi riêng từng người, từng nhánh và hạt giống; `results.json` giữ ma trận nhầm lẫn ba lớp (hàng nhãn thật, cột dự đoán).', '',
        '321 cặp có nhãn yếu (255 mở, 66 nhắm), loại 63 cặp không rõ. Nhãn chỉ thuộc cả cặp mắt, không được biến thành nhãn O hay nhãn thật từng mắt. Bộ trích ảnh nhận hai mắt rồi lấy trung bình hai biểu diễn trước đầu phân loại nhị phân; bỏ đầu này trước học O.', '',
        'Ảnh tổng hợp uint8 0–183, ảnh thật uint8 0–255; cùng chia 255 và cùng dùng trung bình/độ lệch chuẩn của điểm ảnh mắt thật hợp lệ ở nhóm huấn luyện. Không tự co dải ảnh tổng hợp lên 255.', '',
        'Nguồn gốc được kiểm tra từng clip trong protocol.json. Bốn clip có nguồn 2/6, bốn clip có nguồn 2/4/6; cả tám liên quan người 6. Không thử học tổng hợp khi giữ riêng người 2/4/6. Hai clip clip_513aec23f345 và clip_5389fb8966fa không nằm trong tập có nhãn yếu, chỉ là cơ hội xem xét tiếp theo.', '',
        'Giới hạn: dữ liệu phát triển đã được dùng lại; 9 cửa sổ rất ít, đặc biệt chỉ một O0. Không đo số đợt báo nhầm mỗi giờ hay độ trễ báo trước. Mô hình dẫn đầu đã có 0 lỗi cảnh báo trên nhóm này; thử nghiệm chỉ trả lời học trước có giúp mô hình ảnh so với đối chứng ảnh, không chứng minh vượt mô hình dẫn đầu và không đánh giá sửa lỗi người 6. Mọi xác nhận con người giữ false.', '',
        'Chạy từ D:\\test_cam\\ir_eeg_poc:', '', '```powershell',
        '.venv\\Scripts\\python.exe -B -m tools.alarm_synthetic_sol_20261117',
        '.venv\\Scripts\\python.exe -B -m tools.alarm_synthetic_sol_20261117 --verify-only', '```', '',
        'Lệnh đầu tiếp tục các cặp chưa hoàn thành, không ghi đè cặp đã xong. Để tái huấn luyện từ đầu, dùng --out trỏ một thư mục mới bên trong synthetic; mã kiểm tra nguồn và quy trình được lưu trước dự đoán. Lệnh verify-only tải lại đủ mô hình và kiểm tra xác suất.', '']
    (OUT/'KET_QUA.md').write_text('\n'.join(lines), encoding='utf-8')
    audit_path = OUT/'sol_audit.json'
    if audit_path.exists():
        audit = read(audit_path); audit.update(status='actual_experiments_completed', fits_executed=18,
            awaiting_user_command=False, actual_script='tools/alarm_synthetic_sol_20261117.py')
        write(audit_path, audit)
    print(json.dumps(aggregate), flush=True)


def verify_only():
    protocol = prepare(); a = dict(np.load(DATA/'data.npz'))
    rows = list(csv.DictReader((OUT/'predictions.csv').open(encoding='utf-8-sig')))
    checks = []
    for m in read(OUT/'model_manifest.json'):
        path = ROOT/m['path']; assert sha(path) == m['sha256']
        ck = torch.load(path, map_location='cpu', weights_only=False)
        tr = np.array(ck['training_indices']); te = np.array(ck['evaluation_indices'])
        x, missing, norm = input_arrays(a, 'image_E30', tr); assert norm == ck['normalizer']
        net = Net(image=True); net.load_state_dict(ck['state_dict'])
        got = probs(net, x, missing, te)
        rr = [next(r for r in rows if r['model'] == m['model'] and int(r['seed']) == m['seed'] and int(r['index']) == i) for i in te]
        expected = np.array([[float(r[k]) for k in ['p_O0', 'p_O1', 'p_O2']] for r in rr])
        delta = float(np.max(np.abs(got-expected))); assert delta == 0
        checks.append(dict(model=m['model'], seed=m['seed'], person=m['held_out_person'], max_abs_difference=delta))
    assert len(checks) == 18 and hashes() == protocol['hashes']
    write(OUT/'independent_reload_verification.json', dict(all_passed=True, models=18, checks=checks))
    print('Independent reload passed: 18 models, max absolute difference 0', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path)
    parser.add_argument('--pair', help='Single heldout:seed, e.g. 7:11')
    parser.add_argument('--exclude-pair', help='Exclude a pair run by the Sol worker')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--summarize-only', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if args.out:
        candidate = args.out.resolve()
        assert candidate.is_relative_to(OUT.resolve()) and candidate != OUT.resolve()
        OUT = candidate
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.verify_only: verify_only()
    elif args.prepare_only: prepare()
    elif args.summarize_only: summarize()
    elif args.pair:
        person, seed = map(int, args.pair.split(':')); run_pair(person, seed)
    else:
        prepare()
        for seed in SEEDS:
            for person in PEOPLE:
                if args.exclude_pair != f'{person}:{seed}': run_pair(person, seed)
        if not args.exclude_pair:
            summarize(); verify_only()
