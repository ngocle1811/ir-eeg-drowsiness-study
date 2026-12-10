"""Replay accounting, split boundaries, thresholds, timing and protected hashes."""
import json
import numpy as np
from run_evaluation import OUT,sha,loadz,dump,metrics,choose_threshold,inputs

def main():
    results=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
    folds=json.loads((OUT/'folds.json').read_text(encoding='utf-8'))
    checks=json.loads((OUT/'data_checks.json').read_text(encoding='utf-8'))
    data=loadz(OUT/'state_dataset.npz');scores=loadz(OUT/'scores.npz')
    assert sha(OUT/'state_dataset.npz')==results['data_sha']==checks['dataset_sha']
    assert sha(OUT/'protocol.json')==results['protocol_sha']==checks['protocol_sha']
    assert sha(OUT/'scores.npz')==results['scores_sha']
    assert np.all(data['last_source_s']<data['t']) and np.all(data['mouth_ready_s']<data['t'])
    for key,t,ready in zip(data['key'],data['t'],data['reference_ready_s']):
        u=int(key.split('-')[0]);ref=checks['refs'][str(u)]
        assert ready==ref['ready_s']
        if key==ref['key']:assert ready<=t
        else:assert int(ref['key'].split('-')[1])<int(key.split('-')[1])
    threshold_replays=0;split_replays=0
    for fold in folds:
        t=fold['checkpoint'];m=data['t']==t;s=data['subject'][m];y=data['label'][m]
        tr=np.asarray(fold['train']);te=np.asarray(fold['test']);u=fold['heldout_person']
        assert set(s[te])=={u} and u not in s[tr]
        assert set(tr)|set(te)==set(range(len(s))) and not set(tr)&set(te)
        val=[]
        for split in fold['inner_splits']:
            a=np.asarray(split['train']);b=np.asarray(split['validation'])
            assert not set(s[a])&set(s[b]);assert u not in s[a] and u not in s[b]
            assert set(a)|set(b)==set(tr) and not set(a)&set(b);val.extend(b);split_replays+=1
        assert sorted(val)==sorted(tr.tolist())
        threshold=choose_threshold(y[tr],np.asarray(fold['inner_scores']),np.arange(len(tr)))['threshold']
        assert threshold==fold['threshold'];threshold_replays+=1
        np.testing.assert_array_equal(scores[f"{t}_{fold['arm']}_threshold"][te],threshold)
    metrics_replays=0
    for t in (120,180):
        m=data['t']==t;y=data['label'][m];s=data['subject'][m]
        np.testing.assert_array_equal(scores[f'{t}_keys'],data['key'][m])
        for name in inputs(data,m):
            p=scores[f'{t}_{name}_score'];cut=scores[f'{t}_{name}_threshold']
            for policy,pred in [('optimized',p>=cut),('fixed_05',p>=.5)]:
                r=metrics(y,pred,s,p);saved=results['checkpoints'][str(t)]['arms'][name][policy]
                for k,v in r.items():
                    if v is None:assert saved[k] is None
                    else:np.testing.assert_allclose(v,saved[k],atol=1e-12,rtol=0)
                metrics_replays+=1
    # Short independent extraction versus the matching prefix of the long extraction.
    probe=loadz(OUT/'probe_1-1.npz');long=loadz(OUT/'raw/1-1.npz');m=long['t']<10
    for k in ('t','frame','det_run','face','score','box','pts','mar_pfld'):
        np.testing.assert_array_equal(probe[k],long[k][m])
    manifests=['protected_manifest_before.json','evaluation_code_manifest.json'];protected={}
    for filename in manifests:protected.update(json.loads((OUT/filename).read_text(encoding='utf-8')))
    protected.update(checks['code_sha'])
    for path,digest in protected.items():assert sha(path)==digest,path
    extraction=json.loads((OUT/'extraction_manifest.json').read_text(encoding='utf-8'))
    for row in extraction['results']:
        assert sha(OUT/'raw'/f"{row['key']}.npz")==row['output_sha']
        raw=loadz(OUT/'raw'/f"{row['key']}.npz")
        assert not bool(raw['eye_inference_enabled']) and np.all(raw['t']<180)
        assert len(raw['t'])==row['samples'] and np.all(np.diff(raw['frame'])>0)
    summary=dict(status='passed',outer_folds=len(folds),inner_split_replays=split_replays,
        threshold_replays=threshold_replays,metric_replays=metrics_replays,
        raw_prefix_causal_checks=len(checks['causal_checks']),formula_checks=checks['exact_original_camera_formula_checks'],
        independent_10s_vs_180s_extraction_same=True,protected_files_unchanged=len(protected),
        raw_output_hashes=36,records=len(data['key']),fits=results['fits'],
        eye_probabilities_fabricated=False,no_external_validation=True)
    dump(OUT/'verification.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
