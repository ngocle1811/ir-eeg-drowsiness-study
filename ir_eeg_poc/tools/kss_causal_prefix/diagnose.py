"""Read-only error accounting after the registered comparison, without model search."""
import json
import numpy as np
from run_evaluation import OUT,loadz,dump,metrics

def main():
    data=loadz(OUT/'state_dataset.npz');scores=loadz(OUT/'scores.npz')
    check=json.loads((OUT/'data_checks.json').read_text(encoding='utf-8'))
    results=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
    diagnostics={}
    for t in (120,180):
        m=data['t']==t;y=data['label'][m];s=data['subject'][m];keys=data['key'][m]
        first=np.array([k==check['refs'][str(int(u))]['key'] for k,u in zip(keys,s)])
        high_reference=np.array([check['refs'][str(int(u))]['kss']>=6 for u in s])
        groups={'first_available_session':first,'later_sessions':~first,
            'reference_already_high':high_reference,'reference_low':~high_reference}
        r={}
        for name in ('enrolled9_without_yawn','enrolled10','absolute10','absolute_plus_enrolled20','schedule_only','schedule_plus_enrolled10','schedule_plus_absolute_enrolled20'):
            p=scores[f'{t}_{name}_score'];cut=scores[f'{t}_{name}_threshold'];pred=p>=cut
            r[name]=dict(groups={g:metrics(y[sel],pred[sel],s[sel]) for g,sel in groups.items()},
                high_initial_cases=[dict(key=k,kss=int(ks),prediction=int(pr),score=float(v),threshold=float(c)) for k,ks,pr,v,c in zip(keys[first&high_reference],data['kss'][m][first&high_reference],pred[first&high_reference],p[first&high_reference],cut[first&high_reference])],
                threshold_range=[float(cut.min()),float(cut.max())],
                wrong_sessions=keys[pred!=y])
        enrolled=scores[f'{t}_enrolled10_score']>=scores[f'{t}_enrolled10_threshold']
        transitions={}
        for name in ('absolute10','absolute_plus_enrolled20','enrolled9_without_yawn'):
            pred=scores[f'{t}_{name}_score']>=scores[f'{t}_{name}_threshold']
            transitions[name]=dict(fixed_errors=keys[(enrolled!=y)&(pred==y)],new_errors=keys[(enrolled==y)&(pred!=y)])
        diagnostics[str(t)]=dict(arms=r,vs_enrolled10=transitions,
            mouth_feature_nonzero_sessions=int((data['absolute10'][m,1]>0).sum()),
            mouth_feature_range=[float(data['absolute10'][m,1].min()),float(data['absolute10'][m,1].max())],
            feature_standard_deviations=dict(zip(data['feature_names'].tolist(),data['absolute10'][m].std(0))))
    dump(OUT/'diagnostics.json',diagnostics)
    print(json.dumps({t:dict(nonzero_mouth=d['mouth_feature_nonzero_sessions'],high_initial_cases=d['arms']['absolute_plus_enrolled20']['high_initial_cases'],transitions=d['vs_enrolled10']) for t,d in diagnostics.items()},default=lambda a:a.tolist()),flush=True)

if __name__=='__main__':main()
