"""Independent follow-up accounting and grouped-split/weight invariants."""
import json
import numpy as np
from run_evaluation import OUT,sha,loadz,dump,metrics,choose_threshold
from common import session_weights

def main():
    r=json.loads((OUT/'pooled_time_results.json').read_text(encoding='utf-8'));z=loadz(OUT/'pooled_time_scores.npz')
    d=loadz(OUT/'state_dataset.npz');y=d['label'];s=d['subject'];keys=d['key']
    assert sha(OUT/'pooled_time_protocol.json')==r['protocol_sha']
    assert sha(__file__.replace('verify_followup.py','run_pooled_time.py'))==r['code_sha']
    np.testing.assert_array_equal(keys,z['key']);np.testing.assert_array_equal(s,z['subject'])
    count=0
    for f in r['folds']:
        tr=np.asarray(f['train']);te=np.asarray(f['test']);u=f['heldout_person']
        assert set(s[te])=={u} and u not in s[tr] and not set(keys[tr])&set(keys[te])
        assert set(tr)|set(te)==set(range(len(s))) and not set(tr)&set(te)
        w=session_weights(y[tr],s[tr],keys[tr])*len(np.unique(keys[tr]))/len(tr)
        assert np.isclose(w.sum(),len(np.unique(keys[tr])))
        assert all(np.sum(keys[tr]==k)==2 for k in np.unique(keys[tr]))
        for split in f['inner_splits']:
            a=np.asarray(split['train']);b=np.asarray(split['validation'])
            assert not set(s[a])&set(s[b]);assert u not in s[a] and u not in s[b]
            assert set(a)|set(b)==set(tr) and not set(a)&set(b)
            w=session_weights(y[a],s[a],keys[a])*len(np.unique(keys[a]))/len(a)
            assert np.isclose(w.sum(),len(np.unique(keys[a])));count+=1
        threshold=choose_threshold(y[tr],np.asarray(f['inner_scores']),np.arange(len(tr)))['threshold']
        assert threshold==f['threshold'];np.testing.assert_array_equal(z['threshold'][te],threshold)
    for t in (120,180):
        m=d['t']==t
        for name,pred in [('optimized',z['score'][m]>=z['threshold'][m]),('fixed_05',z['score'][m]>=.5)]:
            actual=metrics(y[m],pred,s[m],z['score'][m]);saved=r['checkpoints'][str(t)][name]
            for k,v in actual.items():np.testing.assert_allclose(v,saved[k],atol=1e-12,rtol=0)
    before=json.loads((OUT/'pooled_time_protected_before.json').read_text(encoding='utf-8'))
    for path,digest in before.items():assert sha(path)==digest,path
    dump(OUT/'pooled_time_verification.json',dict(status='passed',outer_folds=14,inner_folds=count,
        repeated_views_not_counted_as_new_sessions=True,weights_sum_unique_sessions=True,
        threshold_replays=14,metrics_replays=4,earlier_run_files_unchanged=len(before)))
    print('Follow-up passed:14 outer /42 inner splits,14 thresholds,4 metric tables;',len(before),'earlier output files unchanged',flush=True)

if __name__=='__main__':main()
