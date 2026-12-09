"""Lock new exploratory recipes before their fits; preserve all run01 artifacts."""
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path

r=Path(__file__).resolve().parents[1]
old=r.parent/'brow_mouth_eye_forecast_20261206_run01'
p={
 'created_at_utc':datetime.now(timezone.utc).isoformat(),
 'user_priority':'Reduce missed positives and improve balanced accuracy; relax former FPR<=20% constraint',
 'scope':'Exploratory development on same 248 windows and 13 DROZY people; not independent validation',
 'target':'Past camera [t-60,t) -> mean PVT RT>=450ms in [t+30,t+60), unchanged',
 'selection':{'ba':'Max inner person BA, tie higher recall then lower threshold',
              'recall_near_ba':'Max inner person recall subject to BA >= its inner maximum -0.02, tie higher BA then lower threshold',
              'no_outer_tuning':True,'old_fpr_cap_removed':True},
 'no_refit_old_models':True,
 'reused_scores':['R0','R1','R2','R_selected','R3','R4'],
 'new_score_fusion':'F_OR = max(R0_probability,R1_probability); fixed, no learned blending weight',
 'new_camera_recipes':{
  'C_weighted':'Old X1 10 inputs; logistic C=.3; each person-class group equal mass within its class',
  'C_context':'40 inputs: absolute10, minus first60s baseline10, recent10s10, recent10s minus preceding50s10; same weighted logistic',
  'C_tree':'Same40 inputs and weights; ExtraTreesClassifier 256 trees, max_depth4, min_samples_leaf6, max_features1.0, random_state2026; no grid'},
 'weight_formula':'n/(2 * number_of_people_with_class_c * number_of_class_c_rows_for_this_person)',
 'teacher_stage':{'gate':'Use nested selection of fixed logistic candidates; run only if at least one new logistic earns useful development evidence after camera stage',
                  'sources':'Reuse strictly cross-fitted old X1+PVT teacher probabilities; no new teacher fitting',
                  'protected_pvt':'positive target=1, negative target=.5*q',
                  'matched_smoothing':'positive target=1, negative target=.5*mean(q among negative training rows)',
                  'matched_baseline':'Exactly same chosen no-teacher logistic and train weights in each outer fold',
                  'purpose':'Test positive-label protection and isolate sample-specific teacher guidance from matched mean smoothing'},
 'validation':'Same 13 outer person folds and 3 inner person folds, train-only imputation/scaling, past-only context, same sample order',
 'report':'All candidates and both operating policies; raw FN/FP, pooled BA and person BA, changes, participant bootstrap for final contrasts',
 'limits':['No new eye network','No raw video processing','No head signals','No EEG sweep','No hardware work','No shutdown'],
 'source_sha256':{f:hashlib.sha256((old/f).read_bytes()).hexdigest() for f in ('dataset.npz','split.json','code/evaluate_tabular.py')}
}
dest=r/'locked_protocol.json'
if dest.exists():raise RuntimeError('Protocol already exists')
dest.write_text(json.dumps(p,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(dest)
