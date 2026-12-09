from common_runtime import *
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse

def register():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'protocol.json').exists()
    old=read(PREFIX/'extraction_manifest.json');keys=old['sessions']
    protected=[BASE/'models_and_folds.json',BASE/'scores.npz',BASE/'results.json',
        PREFIX/'state_dataset.npz',PREFIX/'data_checks.json',PREFIX/'extraction_manifest.json',
        PREFIX/'folds.json',POC/'data/DROZY/KSS.txt',E.PFLD,E.YUNET,
        E.ORIGINAL/'features.py',E.ORIGINAL/'extract.py',
        POC/'tools/kss_causal_prefix/build_data.py',POC/'tools/kss_causal_prefix/run_extract.py',
        POC/'tools/kss_stability/audit_common.py',POC/'tools/kss_future_combination/common.py',
        POC/'outputs/recall_ba_20261206_run02/followup_scores.npz',
        POC/'outputs/brow_mouth_eye_forecast_20261206_run01/sample_manifest.json']
    for key in keys:
        protected.extend([PREFIX/'raw'/f'{key}.npz',E.DROZY/'videos_i8'/f'{key}.mp4',
            E.DROZY/'timestamps'/f'{key}.txt',E.DROZY/'pvt-rt'/f'{key}.csv'])
    dump(OUT/'protected_before.json',{str(p):sha(p) for p in protected})
    dump(OUT/'protocol.json',dict(status='registered_before_full_extraction_and_results',date='2026-12-09',
        sessions=keys,window_s=120,update_s=30,first_s=120,last_s=600,
        label='Unchanged pre-session KSS <=5 vs >=6; rolling scores do not establish time-varying true KSS or sleep onset.',
        features='Original10 dynamic, mean of three valid60s windows wholly within trailing120s, fixed session mouth reference from first720 valid samples. Personal reference from first3 valid windows of earliest available session, as historical model.',
        quality='Require all3 subwindows, each>=50% valid samples and>=10 observed samples; require enough elapsed timestamp coverage and mouth/personal references already available. Report missing predictions, never map missing to low.',
        camera='Re-extract up to600s with identical model hashes/runtime and original12Hz grid; require exact match against saved first180s extraction.',
        arms=['Frozen120 model and budget20 threshold, reused without fitting','Matched rolling-trained logistic C=.3; equal total training weight per person/class/session, sum weights equals number of training sessions'],
        threshold='Rolling: use each inner-validation session maximum score, choose existing budget20 rule on these session maxima. This controls any-alert training-session FPR, not continuous actual KSS FPR.',
        split='Outer leave-person-out; inner3 GroupKFold. All windows of a person remain together; never count overlapping windows as independent people.',
        fit_budget=64,
        metrics=['Per-time TP/FN/FP/TN and availability','Any-high per session, fraction-high per session, flips and first-high time','Person-cluster paired uncertainty','First-session versus retained-person-reference strata'],
        gate='Exploratory only: rolling candidate any-high TP>=14/20 and FP<=3/16, first120 TP>=12/20 and FP<=3/16, availability>=95%. No promotion to validated driving warning.',
        export='Export both models for research; all-person export never used to score development cohort. Replay uses correct person-heldout model.',
        demo='Replay first with separate archived F_MEAN PVT output; hide future answers until their target window has ended. Webcam KSS only, camera activated by user; no claim of live PVT inference without its feature path.',
        limitations=['Previously exposed14people','No dynamic KSS labels','Visible-light webcam differs from IR training','No independent agents'],
        no_teacher=True,no_new_manual_review=True))
    dump(OUT/'status.json',dict(status='running',stage='registered'))
    print('REGISTERED',flush=True)

def job(key):
    E.OUT=OUT
    result=E.extract(key,600)
    old=load(PREFIX/'raw'/f'{key}.npz');new=load(OUT/'raw'/f'{key}.npz')
    mask=new['t']<180
    for k in ['t','frame','det_run','face','score','box','pts','mar_pfld']:
        np.testing.assert_array_equal(new[k][mask],old[k])
    result['exact_prefix180_match']=True
    return result

def extract():
    p=read(OUT/'protocol.json');(OUT/'raw').mkdir(exist_ok=True)
    assert not (OUT/'extraction_manifest.json').exists() and not any((OUT/'raw').glob('*.npz'))
    results=[];start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures={pool.submit(job,k):k for k in p['sessions']}
        for f in as_completed(futures):
            r=f.result();results.append(r)
            dump(OUT/'extraction_progress.json',dict(done=len(results),total=len(p['sessions']),results=results))
            print('EXTRACT',len(results),'/36',r['key'],round(r['elapsed_s'],1),'s',flush=True)
    dump(OUT/'extraction_manifest.json',dict(status='complete',results=results,wall_s=time.perf_counter()-start,
        models={str(E.PFLD):sha(E.PFLD),str(E.YUNET):sha(E.YUNET)},
        source_code={str(x):sha(x) for x in [Path(__file__),POC/'tools/kss_causal_prefix/run_extract.py']}))
    dump(OUT/'status.json',dict(status='running',stage='extraction_complete'))
if __name__=='__main__':
    if '--register' in sys.argv:register()
    elif '--extract' in sys.argv:extract()
    else:raise ValueError('Use --register or --extract')
