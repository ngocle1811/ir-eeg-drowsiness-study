"""Lock the finite next-stage audit before computing new cross-time results."""
from audit_common import *

def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():raise RuntimeError('Protocol exists; refuse overwrite')
    previous=read(OLD/'artifact_manifest.json')
    protected={}
    for relative,digest in previous['files'].items():
        path=OLD/relative
        assert sha(path)==digest,path
        protected[str(path)]=digest
    for path in [OLD/'artifact_manifest.json',POC/'tools/kss_future_combination/common.py',
                 POC/'outputs/recall_ba_20261206_run02/code/threshold_rules.py']:
        protected[str(path)]=sha(path)
    dump(OUT/'protected_before.json',protected)
    dump(OUT/'protocol.json',dict(status='locked_before_new_cross_time_and_threshold_results',date='2026-12-08',
        purpose='Separate input-duration change from refitting and threshold-change effects, then compare two KSS candidates under a training-only false-positive budget',
        label='Unchanged pre-session self-report KSS<=5 vs>=6; no time-varying KSS labels and no future-event target',
        cohort='Same36 sessions/14 historically exposed people,20high/16low; exploratory development only',
        representations=ARMS,train_checkpoints=TIMES,test_checkpoints=TIMES,
        model='Reconstruct exact old fixed logistic C=.3 with train-only weighted StandardScaler; save parameters, then freeze them when switching test prefix',
        splits='Replay existing outer person-heldout folds; original inner3person predictions reused only after provenance and boundaries are checked',
        thresholds=['original_checkpoint_BA','training_only_FPR_budget20percent'],
        budget_rule='Among distinct inner prediction scores and all-negative endpoint, maximize session recall with inner negative-session FPR<=.20; tie: lower FPR then higher threshold. Actual outer FPR is measured, not guaranteed.',
        budget_reason='Provisional engineering comparison point near the prior20-input arm3/16 false-positive fraction; not a clinical safety threshold',
        primary_comparison='enrolled10 vs absolute_plus_enrolled20 at train120/test120 under the budget; enrolled9 is a mouth-feature ablation control',
        diagnostics=['2x2 matrix for fixed training checkpoint vs input checkpoint',
            'Sequential logit-margin decomposition: input120->180 under model120, model120->180 at input180, threshold120->180',
            'Decomposition is algebraic and path-dependent, not causal physiological inference',
            'Per-feature contribution changes, per-person errors, initially-high reference cases, schedule-discordant cases',
            'Compare fixed120 model at180s using old pre-session labels only as diagnostic'],
        advancement='No confirmation claim on this reused cohort. A candidate with higher heldout recall, actual low-session FPR<=.20, and gains not erased after excluding its biggest contributing person may be retained for external testing. Otherwise retain baseline and document why no winner is chosen.',
        prospective_gate='External testing needs independent people and timestamps of real KSS self-reports; no carried-forward session KSS as continuous ground truth',
        scope='No re-extraction, label edits, broad hyperparameter search, new teacher, or future-PVT model change',
        followup='At most one explicitly registered additional remedy if the diagnostic reveals a specific fixable mechanism; otherwise complete audit and prepare next-data contract',
        new_independent_agents=False))
    dump(OUT/'status.json',dict(status='running',stage='protocol_registered',scope='local stages1and2; external validation depends on compatible independent data'))
    print('Registered protocol; protected',len(protected),'earlier files',flush=True)

if __name__=='__main__':main()
