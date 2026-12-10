"""Lock this exploratory comparison before reconstructing the complete inputs."""
from run_extract import OUT,dump

def main():
    path=OUT/'protocol.json'
    if path.exists():raise RuntimeError('Protocol already registered')
    dump(path,dict(status='locked_before_full_extraction_and_fitting',date='2026-12-08',
        question='Does camera in the first120s contain binary KSS information beyond session-order schedule, and does personal subtraction remove useful absolute state?',
        label='Recorded pre-PVT self-reported KSS<=5 vs>=6; not continuous KSS, future RT, or sleep onset',
        primary_checkpoint_s=120,secondary_checkpoint_s=180,
        data='36 DROZY sessions /14 previously used people; exploratory leave-person-out, no independent validation',
        feature_source='Re-extracted first180s, historical YuNet/PFLD model hashes and crop/sample formulas; runtime versions differ',
        features=['mar_p95','yawn_frac','pitch_std','nod_rate','yaw_std','roll_std','motion','scale_std','brow_std','brow_p95'],
        yawn_feature_interpretation='Fraction of mouth aspect ratios above personal session mouth reference +0.15; not confirmed yawns',
        mouth_reference='Median first720 valid EMA mouth samples within current session; unavailable until720 valid samples have arrived',
        personal_reference='Median of first3 quality-valid60s windows, stride30s, of earliest available session, available only when all windows and mouth reference have arrived; no assumption this reference is alert',
        aggregation='Mean of all quality-valid60s windows ending by checkpoint; quality valid fraction>=0.5 and>=10 samples, as original',
        arms=['enrolled10','absolute10','absolute_plus_enrolled20','enrolled9_without_yawn','schedule_only','schedule_plus_enrolled10','schedule_plus_absolute_enrolled20'],
        schedule='One-hot session index1/2/3; diagnostic control only, not a deployment input',
        additional_controls=['Fixed session>=2 high rule','Training-only majority'],
        model='Fixed logistic C=.3; train-only weighted standardization; same class-person-session weighting as run01',
        splits='Outer leave-one-person-out; inner3 GroupKFold; no heldout people in model, scaling, or threshold selection; personal unlabelled past reference is permitted',
        thresholds='Max inner session-balanced accuracy with deterministic previously defined threshold_rules tie break; fixed0.5 also reported; do not choose on outer outputs',
        cohort='Same available sessions for paired camera/schedule comparisons at each checkpoint; report missing and full schedule-only counts separately if any',
        metrics=['Session balanced accuracy, TP/FN/FP/TN','Person-balanced accuracy','ROC AUC and Brier score','Per-person and schedule-discordant errors','Paired person bootstrap differences,5000 resamples, fixed seed20261208; exploratory intervals, no multiplicity correction'],
        primary_contrasts=['absolute_plus_enrolled20 minus enrolled10','schedule_plus_enrolled10 minus schedule_only','schedule_plus_absolute_enrolled20 minus schedule_only','enrolled10 minus enrolled9_without_yawn'],
        verification=['Raw input truncation and future-poison invariance','Exact camera formula equivalence to original source with eye computations excluded','Trusted cached enrolled windows comparison on matched edges','Replayed thresholds and person-separated folds','Protected input hashes unchanged'],
        decision='No model promotion from this reused small cohort. If no clear added camera information, report unresolved evidence and prioritize separation from schedule before additional teachers or future fusion.',
        no_new_review=True,no_teacher=True,no_new_independent_agents=True))
    print('Registered',path,flush=True)

if __name__=='__main__':main()
