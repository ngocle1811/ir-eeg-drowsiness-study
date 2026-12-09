"""Replay every new inner/outer model and all predefined remedy gates."""
from audit_common import *
from common import choose_threshold
from verify import independent_budget, assert_counts


def check_scaler(m, x, y, s):
    w = np.asarray([len(y)/(2*len(np.unique(s[y == yy]))*np.sum((s == u)&(y == yy))) for yy,u in zip(y,s)])
    mu = np.average(x, axis=0, weights=w)
    sd = np.sqrt(np.average((x-mu)**2, axis=0, weights=w)); sd[sd == 0] = 1
    np.testing.assert_allclose(m['scale_mean'], mu, atol=1e-12, rtol=0)
    np.testing.assert_allclose(m['scale_sd'], sd, atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.asarray(m['scaled_coef'])/sd, m['beta'], atol=1e-10, rtol=0)


def main():
    r = read(OUT/'remedy_results.json'); protocol = read(OUT/'remedy_protocol.json')
    rows = read(OUT/'remedy_models_and_folds.json'); z = loadz(OUT/'remedy_scores.npz')
    oldz = loadz(OUT/'scores.npz'); oldr = read(OUT/'results.json'); d = loadz(OLD/'state_dataset.npz')
    folds = read(OLD/'folds.json')
    assert r['protocol_sha'] == sha(OUT/'remedy_protocol.json')
    assert r['models_sha'] == sha(OUT/'remedy_models_and_folds.json')
    assert r['scores_sha'] == sha(OUT/'remedy_scores.npz')
    assert protocol['dataset_sha'] == sha(OLD/'state_dataset.npz')
    assert protocol['source_results_sha'] == sha(OUT/'results.json')
    assert protocol['source_decomposition_sha'] == sha(OUT/'margin_decomposition.json')
    assert protocol['code_sha'] == sha(Path(__file__).with_name('remedy.py'))
    full_names = ['absolute_'+n for n in d['feature_names']] + ['delta_'+n for n in d['feature_names']]
    columns = [i for i,n in enumerate(full_names) if not n.endswith('yawn_frac')]
    assert r['column_indices'] == columns and len(columns) == 18
    assert r['feature_names'] == [full_names[i] for i in columns]
    x = {t:d['absolute_plus_enrolled20'][d['t'] == t][:, columns] for t in TIMES}
    y,s,keys = z['y'],z['subject'],z['key']
    for k in ['y','subject','key']:
        np.testing.assert_array_equal(z[k], oldz[k])
    replays = 0; scalers = 0; thresholds = 0; splits = 0; seen = set()
    for row in rows:
        t,u = row['train_time'], row['heldout_person']
        seen.add((t,u)); tr,te = np.asarray(row['train']),np.asarray(row['test'])
        np.testing.assert_array_equal(tr, np.flatnonzero(s != u))
        np.testing.assert_array_equal(te, np.flatnonzero(s == u))
        original = next(v for v in folds if (v['arm'],v['checkpoint'],v['heldout_person']) == ('enrolled10',t,u))
        new_splits = [{k:v[k] for k in ['train','validation']} for v in row['inner_models']]
        assert new_splits == original['inner_splits']
        scores = np.full(len(y), np.nan); used = []
        for im in row['inner_models']:
            a,b = np.asarray(im['train']),np.asarray(im['validation'])
            assert not set(s[a])&set(s[b]) and u not in s[a] and u not in s[b]
            assert set(a)|set(b) == set(tr) and not set(a)&set(b)
            check_scaler(im['model'], x[t][a], y[a], s[a]); scalers += 1
            scores[b] = expit(x[t][b]@np.asarray(im['model']['beta'])+im['model']['intercept'])
            used.extend(b); replays += 1; splits += 1
        assert sorted(used) == tr.tolist() and np.isnan(scores[te]).all()
        np.testing.assert_allclose(row['inner_scores'], scores[tr], atol=1e-12, rtol=0)
        # Reuse saved inner scores only after their numerical replay above.
        p = np.asarray(row['inner_scores'])
        cb = independent_budget(y[tr],p)
        assert cb == row['budget_choice']['threshold']
        assert row['budget_choice'] == choose_budget(y[tr],p)
        co = choose_threshold(y[tr],p,np.arange(len(tr)))
        assert co == row['original_choice']
        thresholds += 2
        for policy,c in [('budget20',cb),('original',co['threshold'])]:
            np.testing.assert_array_equal(z[f'cut_{t}_{policy}'][te], c)
        check_scaler(row['outer_model'],x[t][tr],y[tr],s[tr]); scalers += 1
        for test_t in TIMES:
            m = row['outer_model']
            p = expit(x[test_t][te]@np.asarray(m['beta'])+m['intercept'])
            np.testing.assert_allclose(z[f'p_{t}_{test_t}'][te],p,atol=1e-12,rtol=0); replays += 1
    assert len(rows) == len(seen) == 28 and scalers == r['fits'] == protocol['expected_fits'] == 112
    cells = 0
    for t in TIMES:
        for test_t in TIMES:
            for policy in ['original','budget20']:
                pred = z[f'p_{t}_{test_t}'] >= z[f'cut_{t}_{policy}']
                assert_counts(y,pred,r['matrices'][str(t)][str(test_t)][policy]); cells += 1
    a = z['p_120_120'] >= z['cut_120_budget20']
    b = oldz['p_enrolled10_120_120'] >= oldz['cut_enrolled10_120_budget20']
    cmp = r['primary_comparison']
    assert_counts(y,a,cmp['candidate18']); assert_counts(y,b,cmp['baseline10'])
    gains = {int(u):int(a[(s==u)&(y==1)].sum()-b[(s==u)&(y==1)].sum()) for u in np.unique(s)}
    largest = max(gains,key=lambda u:(gains[u],-u)); keep = s != largest
    assert cmp['largest_gain_person'] == largest
    assert_counts(y[keep],a[keep],cmp['without_largest_gain_person']['candidate18'])
    assert_counts(y[keep],b[keep],cmp['without_largest_gain_person']['baseline10'])
    assert list(keys[(b!=y)&(a==y)]) == cmp['fixed_errors']
    assert list(keys[(b==y)&(a!=y)]) == cmp['new_errors']
    p180 = z['p_120_180'] >= z['cut_120_budget20']
    parent = oldr['matrices']['absolute_plus_enrolled20']['120']['180']['budget20']
    ba180 = (p180[y==1].mean()+1-p180[y==0].mean())/2
    gates = dict(higher_tp_120=bool(a[y==1].sum() > b[y==1].sum()),
        fpr_120_at_most20=bool(a[y==0].mean() <= .2),
        tp_gain_survives_largest_person=bool(a[keep&(y==1)].sum() > b[keep&(y==1)].sum()),
        frozen120_at180_fpr_at_most20=bool(p180[y==0].mean() <= .2),
        frozen120_at180_ba_not_worse_than_parent20=bool(ba180 >= parent['pooled_ba']))
    assert gates == cmp['gates'] and all(gates.values()) == cmp['passes_all_gates']
    result = dict(status='passed', inner_splits=splits, saved_model_replays=replays,
        train_only_scalers=scalers, thresholds_checked=thresholds, metric_cells=cells,
        gates=gates, passes_all_gates=all(gates.values()), original_data_unchanged=True,
        results_sha=sha(OUT/'remedy_results.json'), code_sha=sha(Path(__file__)),
        independent_agents=False, external_validation=False)
    dump(OUT/'remedy_verification.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
