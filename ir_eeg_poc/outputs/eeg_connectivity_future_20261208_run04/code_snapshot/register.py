from shared import *

def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists(): raise RuntimeError('Already registered')
    d,folds,cam,old=B.load_inputs()
    scopes,requested=B.make_scopes(folds)
    paths=list(B.SOURCE_FILES)+[PREV/'past_distill/scores.npz',PREV/'past_distill/protocol.json',
        PREV/'past_distill/teacher_targets.npz',PREV/'report/delivery_manifest.json',
        POC/'outputs/v3_2_pc_first_20261128/v2_ref_snapshot/sample_manifest_v2.csv']
    for key in np.unique(d['keys']): paths.append(POC/'data/DROZY/psg'/f'{key}.edf')
    for rel,meta in read(PREV/'report/delivery_manifest.json').items():
        p=PREV/rel
        assert sha(p)==meta['sha256'],p
        paths.append(p)
    dump(OUT/'protected_before.json',{str(p):sha(p) for p in set(paths)})
    dump(OUT/'protocol.json',dict(date='2026-12-08',status='registered_before_new_features_and_fits',
        hypothesis='Bandwise imaginary coherency may add information beyond EEG24 power for futurePVT and camera distillation.',
        historical='Earlier287 EEG features already included broadband logcov; new feature is bandwise imaginary coherency, not first-ever channel relation.',
        cohort=dict(rows=248,people=13,high=51,low=197,sessions=29),
        endpoint='Unchanged meanRT>=450ms in[t+30,t+60),>=3 valid completed responses',
        features='Cz,C3,C4,Pz; same causal1-45Hz filter and512to128Hz decimation; past30s; 6pairs x6bands mean absolute imaginary coherency =36 features.',
        spectrum='Welch/CSD Hann256samples,overlap128,constant detrend; abs(imag(Pxy/sqrt(Pxx*Pyy))); bands1-4,4-8,8-10,10-13,13-20,20-30Hz.',
        arms=ARMS,teacher='Fixed weighted logistic C=.3; matched POWER24 must replay run04',
        student='Same original10camera logistic; .7trueLabel+.3crossfittedTeacher; same weights/scaler; no heldout person used by any ancestor fit.',
        deployment_score='50/50 student + unchanged camera C_tree, directly comparable with F_MEAN; student alone and directteacher diagnostic.',
        controls=['hard F_MEAN','matched constant smoothing','POWER24','training-only cross-person same-session-order IC shuffle','POWER24+EOG17'],
        fit_sets=len(requested),scopes=len(scopes),
        expected_teacher_fits=4*len(requested),expected_student_fits=4*len(scopes),
        threshold='Primary ba; secondary recall_near_ba; reuse exact inner-person folds and old rules.',
        advance='Primary FUSED must either gain>=.02personBA with no extraFN, or reduceFN>=3 with noBA loss; FP no greater than F_MEAN. Also noBA loss or extraFN against POWER24,ICshuffled,and smoothing. Report EOG comparator; no neural-specific claim.',
        followup='One family only; no hyperparameter search; all outcomes reported.',
        limitations=['Historically exposed development people','No KSS-at-every-second labels','Not sleep-onset prediction','No independent agents']))
    dump(OUT/'status.json',dict(status='running',stage='registered'))
    print('Registered',len(requested),'teacher scopes;',len(scopes),'student scopes',flush=True)

if __name__=='__main__': main()
