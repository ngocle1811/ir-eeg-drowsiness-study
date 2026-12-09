"""One registered mouth-proxy ablation; no parameter or threshold-budget sweep."""
from audit_common import *
from common import choose_threshold
from run_audit import metrics

ARM = 'absolute_plus_enrolled18_without_yawn'


def register():
    path = OUT/'remedy_protocol.json'
    if path.exists():
        raise RuntimeError('Remedy protocol already exists')
    assert read(OUT/'verification.json')['status'] == 'passed'
    dump(path, dict(status='registered_before_remedy_fits',
        date='2026-12-08', arm=ARM,
        reason='Frozen20-input score drift contains large mouth-proxy terms in sessions1-3 and4-3; the existing9-input ablation suggests testing removal from both absolute and enrolled blocks, once.',
        selection_disclosure='Motivated by the observed run03 diagnostics on a repeatedly used development cohort; not an independent confirmation.',
        source_results_sha=sha(OUT/'results.json'),
        source_decomposition_sha=sha(OUT/'margin_decomposition.json'),
        dataset_sha=sha(OLD/'state_dataset.npz'),
        hypothesis='Removing both yawn_frac columns may reduce cross-time instability while preserving any benefit of absolute measurements.',
        change='Delete absolute_yawn_frac and delta_yawn_frac only; retain other18 columns, C=.3, weighting, scaler, persons, splits and thresholds.',
        folds='Same14 outer-heldout people and3innerperson splits at120and180; refit all inner models for the new18-input representation.',
        policies=['original_BA', 'training_only_FPR_budget20percent'],
        primary='At120s compare18 vs enrolled10 with the same budget20 rule.',
        advancement=['Higher heldout TP than enrolled10 at120s',
            'Actual negative-session FPR<=.20 at120s',
            'TP gain remains after excluding the largest contributing person',
            'Frozen120model at180s: FPR<=.20 and sessionBA>=previous20-input counterpart under budget20'],
        reporting='Report every2x2time cell and both policies, including failed gates; no promoting a different threshold based on heldout labels.',
        stop='This is the sole registered remedy in run03; regardless of result, finalize the audit and independent-data contract.',
        interpretation='Binary pre-session KSS<=5 versus>=6; not time-varying KSS, futurePVT, verified yawning or sleep onset.',
        expected_fits=112, code_sha=sha(Path(__file__)),
        independent_agents=False))
    print('Registered the sole18-input mouth-proxy ablation', flush=True)


def main():
    if len(sys.argv) == 2 and sys.argv[1] == '--register':
        register()
        return
    protocol = read(OUT/'remedy_protocol.json')
    assert protocol['code_sha'] == sha(Path(__file__))
    assert protocol['source_results_sha'] == sha(OUT/'results.json')
    assert protocol['dataset_sha'] == sha(OLD/'state_dataset.npz')
    if (OUT/'remedy_results.json').exists() or (OUT/'remedy_scores.npz').exists():
        raise RuntimeError('Refuse to overwrite remedy results')
    d = loadz(OLD/'state_dataset.npz')
    data = {t: {k:v[d['t'] == t] for k,v in d.items() if k != 'feature_names'} for t in TIMES}
    names = d['feature_names'].tolist()
    full_names = ['absolute_'+n for n in names] + ['delta_'+n for n in names]
    keep_columns = [i for i,n in enumerate(full_names) if not n.endswith('yawn_frac')]
    assert len(keep_columns) == 18
    x = {t:data[t]['absolute_plus_enrolled20'][:, keep_columns] for t in TIMES}
    y, s, keys = (data[120][k] for k in ['label', 'subject', 'key'])
    old_folds = read(OLD/'folds.json'); previous = read(OUT/'results.json')
    oldz = loadz(OUT/'scores.npz')
    traces = []; payload = {}; matrices = {}; fits = 0
    for train_t in TIMES:
        probs = {t:np.full(len(y), np.nan) for t in TIMES}
        cuts = {policy:np.full(len(y), np.nan) for policy in ['original', 'budget20']}
        for u in np.unique(s):
            f = next(v for v in old_folds if (v['arm'],v['checkpoint'],v['heldout_person']) == ('enrolled10',train_t,u))
            tr, te = np.asarray(f['train']), np.asarray(f['test'])
            assert np.array_equal(tr, np.flatnonzero(s != u))
            assert np.array_equal(te, np.flatnonzero(s == u))
            inner_all = np.full(len(y), np.nan)
            inner_models = []
            for split in f['inner_splits']:
                a, b = np.asarray(split['train']), np.asarray(split['validation'])
                assert not set(s[a]) & set(s[b]) and u not in s[a] and u not in s[b]
                model = fit(x[train_t][a], y[a], s[a], keys[a])
                inner_all[b] = score(model, x[train_t][b])
                inner_models.append(dict(train=a, validation=b,
                    model={k:v for k,v in model.items() if k != 'weights'}))
                fits += 1
            assert np.isfinite(inner_all[tr]).all() and np.isnan(inner_all[te]).all()
            original = choose_threshold(y[tr], inner_all[tr], np.arange(len(tr)))
            budget = choose_budget(y[tr], inner_all[tr])
            cuts['original'][te] = original['threshold']; cuts['budget20'][te] = budget['threshold']
            model = fit(x[train_t][tr], y[tr], s[tr], keys[tr]); fits += 1
            for test_t in TIMES:
                probs[test_t][te] = score(model, x[test_t][te])
            traces.append(dict(arm=ARM, train_time=train_t, heldout_person=int(u),train=tr,test=te,
                inner_scores=inner_all[tr], inner_models=inner_models,
                original_choice=original, budget_choice=budget,
                outer_model={k:v for k,v in model.items() if k != 'weights'}))
        matrices[str(train_t)] = {}
        for test_t in TIMES:
            assert np.isfinite(probs[test_t]).all()
            matrices[str(train_t)][str(test_t)] = {}
            payload[f'p_{train_t}_{test_t}'] = probs[test_t]
            for policy in cuts:
                value = metrics(y, probs[test_t] >= cuts[policy], s, probs[test_t])
                matrices[str(train_t)][str(test_t)][policy] = value
                print('REMEDY', train_t, '->', test_t, policy, 'TP', value['tp'], 'FP', value['fp'], 'BA', value['pooled_ba'], flush=True)
        for policy, cut in cuts.items():
            payload[f'cut_{train_t}_{policy}'] = cut
    a = payload['p_120_120'] >= payload['cut_120_budget20']
    b = oldz['p_enrolled10_120_120'] >= oldz['cut_enrolled10_120_budget20']
    gains = [dict(person=int(u), tp_gain=int(a[(s == u)&(y == 1)].sum()-b[(s == u)&(y == 1)].sum()),
                  fp_change=int(a[(s == u)&(y == 0)].sum()-b[(s == u)&(y == 0)].sum())) for u in np.unique(s)]
    largest = max(gains, key=lambda r:(r['tp_gain'], -r['person']))['person']; subset = s != largest
    ma = metrics(y,a,s); mb = metrics(y,b,s)
    ra = metrics(y[subset],a[subset],s[subset]); rb = metrics(y[subset],b[subset],s[subset])
    at180 = matrices['120']['180']['budget20']
    parent180 = previous['matrices']['absolute_plus_enrolled20']['120']['180']['budget20']
    gates = dict(higher_tp_120=ma['tp'] > mb['tp'],
        fpr_120_at_most20=ma['fp']/ma['negative'] <= .2,
        tp_gain_survives_largest_person=ra['tp'] > rb['tp'],
        frozen120_at180_fpr_at_most20=at180['fp']/at180['negative'] <= .2,
        frozen120_at180_ba_not_worse_than_parent20=at180['pooled_ba'] >= parent180['pooled_ba'])
    np.savez_compressed(OUT/'remedy_scores.npz', **payload, y=y, subject=s, key=keys)
    dump(OUT/'remedy_models_and_folds.json', traces)
    dump(OUT/'remedy_results.json', dict(status='complete', fits=fits, arm=ARM,
        feature_names=[full_names[i] for i in keep_columns], column_indices=keep_columns,
        matrices=matrices, primary_comparison=dict(candidate18=ma, baseline10=mb,
            fixed_errors=keys[(b != y)&(a == y)], new_errors=keys[(b == y)&(a != y)],
            per_person=gains, largest_gain_person=largest,
            without_largest_gain_person=dict(candidate18=ra,baseline10=rb),
            paired_interval=paired_interval(y,a,b,s), gates=gates,
            passes_all_gates=all(gates.values())),
        protocol_sha=sha(OUT/'remedy_protocol.json'), scores_sha=sha(OUT/'remedy_scores.npz'),
        models_sha=sha(OUT/'remedy_models_and_folds.json'),
        limitations='Post-diagnostic exploratory ablation on reused people; no external confirmation or proven lead time.'))
    assert fits == protocol['expected_fits']
    print('DONE sole remedy', fits, 'fits; gate', all(gates.values()), flush=True)


if __name__ == '__main__':
    main()
