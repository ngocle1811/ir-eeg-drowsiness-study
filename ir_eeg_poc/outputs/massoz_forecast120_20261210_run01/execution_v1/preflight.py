"""Check eligibility, splits, normalized inputs and evaluation isolation."""
import ast
import inspect
import json
import numpy as np
import torch
from data import ROOT,PREP,POC,read,dump,sha
from train import preprocessing,transform,train_network,groups,threshold

def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    d=dict(np.load(ROOT/"dataset.npz",allow_pickle=False))
    input_check=read(ROOT/"data_checks.json")
    assert input_check["physical_prefix_checks"]==217
    assert read(ROOT/"raw_frame_checks.json")["matched_every_saved_landmark"]
    assert read(PREP/"port_verification.json")["passed"]
    scopes=[]
    for p in np.unique(d["subjects"]):
        tr=np.flatnonzero(d["eligible"]&(d["subjects"]!=p))
        ev=np.flatnonzero(d["eligible"]&(d["subjects"]==p))
        assert not set(tr)&set(ev)
        assert set(d["subjects"][ev])=={p}
        for group in groups(d["subjects"][tr]):
            learn=tr[~np.isin(d["subjects"][tr],group)]
            val=tr[np.isin(d["subjects"][tr],group)]
            assert not set(d["subjects"][learn])&set(d["subjects"][val])
            assert p not in d["subjects"][learn] and p not in d["subjects"][val]
            scopes.append(dict(held_out=int(p),train_people=np.unique(d["subjects"][learn]),
                               validation_people=np.unique(d["subjects"][val])))
        for field in ("X_GEOMETRIC","X_AUTHORSEQ"):
            mean,std=preprocessing(d[field][tr])
            z=transform(d[field][ev],mean,std)
            assert z.shape==(len(ev),2,3600) and np.isfinite(z).all()
    rng=np.random.default_rng(348)
    x=rng.normal(size=(4,2,3600)).astype(np.float32)
    y=np.array([0,1,0,1]);people=np.array([2,2,3,3])
    ev=rng.normal(size=(2,2,3600)).astype(np.float32)
    score1,state1,meta1=train_network(x,y,people,ev,epochs=1)
    changed=ev.copy();changed[0]*=1000
    score2,state2,meta2=train_network(x,y,people,changed,epochs=1)
    for k in state1:torch.testing.assert_close(state1[k],state2[k],rtol=0,atol=0)
    np.testing.assert_array_equal(meta1["mean"],meta2["mean"])
    np.testing.assert_array_equal(meta1["std"],meta2["std"])
    np.testing.assert_array_equal(score1[1:],score2[1:])
    # Adversarial boundary: classification tie-breaking must not exceed inner budget.
    toy_y=np.array([0,0,0,0,0,1,1]);toy_p=np.array([.1,.2,.3,.4,.5,.45,.8])
    cut=threshold(toy_y,toy_p)
    assert ((toy_p>=cut)&(toy_y==0)).sum()/5<=.20
    files=[ROOT/name for name in ("data.py","train.py","check_inputs.py","preflight.py","protocol.json")]
    files += [PREP/"massoz_models.py",POC/"tools/forecast36_diagnosis/engine.py",ROOT/"dataset.npz"]
    for p in files:
        if p.suffix==".py":ast.parse(p.read_text(encoding="utf-8"))
    report=dict(passed=True,split_scopes=len(scopes),scopes=scopes,
        evaluation_input_change_does_not_change_training=True,
        evaluation_input_change_does_not_change_other_predictions=True,
        synthetic_one_epoch_numeric_checks=2,real_dataset_training_started=False,
        primary_geometry_has_timestamp_checks=True,author_sequence_is_supplementary=True,
        code_hashes={str(p):sha(p) for p in files})
    dump(ROOT/"preflight.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("code_hashes","scopes")}))

if __name__=="__main__":
    main()
