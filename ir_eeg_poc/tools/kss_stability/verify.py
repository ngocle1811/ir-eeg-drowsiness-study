"""Check saved audit outputs, source provenance and training-only accounting."""
from audit_common import *
from common import choose_threshold


def independent_budget(y, p, budget=.2):
    # Enumerate attainable prediction sets and rank integer counts.
    candidates = sorted(set(map(float, p))) + [float(np.nextafter(max(p), np.inf))]
    n0 = int(np.sum(y == 0))
    ranked = []
    for c in candidates:
        positive = np.flatnonzero(p >= c)
        fp = sum(int(y[i] == 0) for i in positive)
        tp = sum(int(y[i] == 1) for i in positive)
        if fp <= budget * n0 + 1e-12:
            ranked.append((tp, -fp, c))
    return max(ranked)[2]


def assert_counts(y, p, saved):
    tp = int(np.sum(p[y == 1])); fp = int(np.sum(p[y == 0]))
    n1 = int(np.sum(y == 1)); n0 = int(np.sum(y == 0))
    for k, v in dict(n=len(y), positive=n1, negative=n0, tp=tp, fp=fp,
                     fn=n1-tp, tn=n0-fp).items():
        assert saved[k] == v, (k, saved[k], v)
    if n1 and n0:
        np.testing.assert_allclose(saved['pooled_ba'], (tp/n1+1-fp/n0)/2, atol=1e-12, rtol=0)


def helper_cases():
    cases = [([1, 0], [.5, .5], 0),
             ([1, 0], [.9, .1], 0),
             ([1, 1, 0, 0, 0, 0, 0], [.8, .7, .75, .6, .5, .4, .3], .2),
             ([1, 0, 0, 0, 0], [.5, .6, .4, .3, .2], .2),
             ([1, 0, 1, 0], [1, 1, 0, 0], 1)]
    for y, p, b in cases:
        y, p = np.asarray(y), np.asarray(p)
        assert choose_budget(y, p, b)['threshold'] == independent_budget(y, p, b)
    for y, p in [([0, 0], [.1, .2]), ([0, 1], [np.nan, .2]), ([0, 1], [.1, np.inf])]:
        try:
            choose_budget(y, p)
        except ValueError:
            continue
        raise AssertionError('Invalid input was not rejected')
    return len(cases) + 3


def main():
    r = read(OUT/'results.json'); z = loadz(OUT/'scores.npz')
    d = loadz(OLD/'state_dataset.npz'); f = read(OUT/'models_and_folds.json')
    oldf = read(OLD/'folds.json'); oldz = loadz(OLD/'scores.npz')
    dec = read(OUT/'margin_decomposition.json')
    protected = read(OUT/'protected_before.json')
    protected.update(read(OUT/'code_before.json'))
    for filename in ['protected_manifest_before.json', 'evaluation_code_manifest.json']:
        protected.update(read(OLD/filename))
    protected.update(read(OLD/'data_checks.json')['code_sha'])
    for path, digest in protected.items():
        assert sha(path) == digest, path
    for field, path in [('protocol_sha', OUT/'protocol.json'), ('dataset_sha', OLD/'state_dataset.npz'),
                        ('input_fold_sha', OLD/'folds.json'), ('scores_sha', OUT/'scores.npz')]:
        assert r[field] == sha(path)
    assert read(OLD/'verification.json')['status'] == 'passed'
    data = {t: {k: v[d['t'] == t] for k, v in d.items() if k != 'feature_names'} for t in TIMES}
    for k in ['key', 'label', 'subject', 'kss', 'test']:
        np.testing.assert_array_equal(data[120][k], data[180][k])
    y, s, keys = z['y'], z['subject'], z['key']
    for k, v in [('label', y), ('subject', s), ('key', keys)]:
        np.testing.assert_array_equal(data[120][k], v)
    assert len(y) == 36 and y.sum() == 20 and len(np.unique(s)) == 14
    np.testing.assert_array_equal(data[120]['kss'] >= 6, y)
    assert np.all(d['last_source_s'] < d['t']) and np.all(d['mouth_ready_s'] < d['t'])
    assert np.all(d['reference_ready_s'] <= d['t'])
    names = d['feature_names'].tolist(); mouth = names.index('yawn_frac')
    for t in TIMES:
        dt = data[t]
        np.testing.assert_array_equal(dt['absolute_plus_enrolled20'], np.c_[dt['absolute10'], dt['enrolled10']])
        np.testing.assert_array_equal(dt['enrolled9_without_yawn'], np.delete(dt['enrolled10'], mouth, axis=1))
    replay_count = 0; split_count = 0; scaler_count = 0; threshold_count = 0
    all_folds = set()
    for row in f:
        arm, t, u = row['arm'], row['train_time'], row['heldout_person']
        all_folds.add((arm, t, u))
        tr, te = np.asarray(row['train_indices']), np.asarray(row['test_indices'])
        np.testing.assert_array_equal(tr, np.flatnonzero(s != u))
        np.testing.assert_array_equal(te, np.flatnonzero(s == u))
        orig = next(v for v in oldf if (v['arm'], v['checkpoint'], v['heldout_person']) == (arm, t, u))
        assert row['inner_splits'] == orig['inner_splits']
        np.testing.assert_array_equal(row['inner_scores'], orig['inner_scores'])
        used = []
        for split in row['inner_splits']:
            a, b = np.asarray(split['train']), np.asarray(split['validation'])
            assert not set(s[a]) & set(s[b]) and u not in s[a] and u not in s[b]
            assert set(a) | set(b) == set(tr) and not set(a) & set(b)
            used.extend(b); split_count += 1
        assert sorted(used) == tr.tolist()
        inner = np.asarray(row['inner_scores'])
        cut = independent_budget(y[tr], inner)
        assert cut == row['budget_choice']['threshold']
        choice = choose_budget(y[tr], inner)
        assert choice == row['budget_choice'] and choice['inner_fpr'] <= .2
        assert row['original_threshold'] == choose_threshold(y[tr], inner, np.arange(len(tr)))['threshold']
        threshold_count += 2
        for policy, c in [('budget20', cut), ('original', row['original_threshold'])]:
            np.testing.assert_array_equal(z[f'cut_{arm}_{t}_{policy}'][te], c)
        x = data[t][arm][tr]; m = row['model']
        # Reconstruct train-only balancing weights without calling the fit helper.
        w = np.asarray([len(tr)/(2*len(np.unique(s[tr][y[tr] == yy]))*
                         np.sum((s[tr] == uu) & (y[tr] == yy))) for yy, uu in zip(y[tr], s[tr])])
        np.testing.assert_allclose(w.sum(), row['training_weight_sum'], atol=1e-12, rtol=0)
        mu = np.average(x, axis=0, weights=w)
        sd = np.sqrt(np.average((x-mu)**2, axis=0, weights=w)); sd[sd == 0] = 1
        np.testing.assert_allclose(mu, m['scale_mean'], atol=1e-12, rtol=0)
        np.testing.assert_allclose(sd, m['scale_sd'], atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.asarray(m['scaled_coef'])/sd, m['beta'], atol=1e-10, rtol=0)
        scaler_count += 1
        for test_t in TIMES:
            scores = expit(data[test_t][arm][te] @ np.asarray(m['beta']) + m['intercept'])
            np.testing.assert_allclose(scores, z[f'p_{arm}_{t}_{test_t}'][te], atol=1e-12, rtol=0)
            replay_count += 1
    assert len(f) == len(all_folds) == r['fits'] == 84
    metrics_count = 0; decomp_count = 0; diagnostics = {}
    for arm in ARMS:
        for t in TIMES:
            np.testing.assert_allclose(z[f'p_{arm}_{t}_{t}'], oldz[f'{t}_{arm}_score'], atol=1e-12, rtol=0)
            np.testing.assert_array_equal(z[f'cut_{arm}_{t}_original'], oldz[f'{t}_{arm}_threshold'])
            for test_t in TIMES:
                for policy in ['original', 'budget20']:
                    pred = z[f'p_{arm}_{t}_{test_t}'] >= z[f'cut_{arm}_{t}_{policy}']
                    assert_counts(y, pred, r['matrices'][arm][str(t)][str(test_t)][policy]); metrics_count += 1
        margins = np.c_[logit(z[f'p_{arm}_120_120'])-logit(z[f'cut_{arm}_120_original']),
                        logit(z[f'p_{arm}_120_180'])-logit(z[f'cut_{arm}_120_original']),
                        logit(z[f'p_{arm}_180_180'])-logit(z[f'cut_{arm}_120_original']),
                        logit(z[f'p_{arm}_180_180'])-logit(z[f'cut_{arm}_180_original'])]
        for i, case in enumerate(dec[arm]['cases']):
            assert case['key'] == keys[i] and case['label'] == int(y[i])
            np.testing.assert_allclose(case['margins'], margins[i], atol=1e-12, rtol=0)
            np.testing.assert_array_equal(case['predictions_A_B_C_D'], (margins[i] >= 0).astype(int))
            changes = [case[k] for k in ['input_change', 'model_refit_change', 'threshold_change']]
            np.testing.assert_allclose(changes, np.diff(margins[i]), atol=1e-12, rtol=0)
            np.testing.assert_allclose(sum(case['feature_input_contributions'].values()), changes[0], atol=1e-10, rtol=0)
            decomp_count += 1
        transitions = {}
        for j, step in enumerate(['input', 'refit', 'threshold']):
            pa, pb = margins[:, j] >= 0, margins[:, j+1] >= 0
            transitions[step] = dict(newly_wrong=keys[(pa == y) & (pb != y)],
                                     newly_correct=keys[(pa != y) & (pb == y)])
        diagnostics[arm] = dict(transitions=transitions,
            top_input_terms=sorted(dec[arm]['mean_absolute_input_feature_contribution'].items(), key=lambda q: -q[1])[:5])
        for j, letter in enumerate('ABCD'):
            assert_counts(y, margins[:, j] >= 0, dec[arm]['metrics'][letter])
    cmp = r['primary_budget_comparison']
    a = z['p_absolute_plus_enrolled20_120_120'] >= z['cut_absolute_plus_enrolled20_120_budget20']
    b = z['p_enrolled10_120_120'] >= z['cut_enrolled10_120_budget20']
    assert_counts(y, a, cmp['candidate20']); assert_counts(y, b, cmp['baseline10'])
    gain = {int(u): int(a[(s == u) & (y == 1)].sum()-b[(s == u) & (y == 1)].sum()) for u in np.unique(s)}
    largest = max(gain, key=lambda u: (gain[u], -u)); keep = s != largest
    assert largest == cmp['largest_gain_person']
    assert_counts(y[keep], a[keep], cmp['without_largest_gain_person']['candidate20'])
    assert_counts(y[keep], b[keep], cmp['without_largest_gain_person']['baseline10'])
    gate = a[y == 1].sum() > b[y == 1].sum() and a[y == 0].mean() <= .2 and a[keep & (y == 1)].sum() > b[keep & (y == 1)].sum()
    assert bool(gate) == cmp['candidate_passes_development_gate']
    dump(OUT/'diagnostics.json', dict(status='complete', arms=diagnostics,
        caution='Changes in score accounting, not observed physiological causation or changing KSS labels'))
    result = dict(status='passed', cohort=dict(sessions=36, people=14, high=20, low=16),
        saved_model_replays=replay_count, training_only_scalers=scaler_count,
        inner_splits_checked=split_count, thresholds_checked=threshold_count,
        metric_cells=metrics_count, decomposition_cases=decomp_count, budget_helper_cases=helper_cases(),
        historical_diagonals_identical_decisions=True, protected_files_unchanged=len(protected),
        primary_gate=bool(gate), independent_agents=False, external_validation=False,
        results_sha=sha(OUT/'results.json'), models_sha=sha(OUT/'models_and_folds.json'), code_sha=sha(Path(__file__)))
    dump(OUT/'verification.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
