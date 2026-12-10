"""Final artifact, prediction, split and source-integrity checks."""
import csv
from datetime import datetime,timedelta
from pathlib import Path
import sys
import importlib.util
import numpy as np
import torch
from data import ROOT,PREP,POC,OLD,read,dump,sha
from train import transform,preprocessing,groups,threshold
analysis_spec=importlib.util.spec_from_file_location("massoz_execution_analysis",ROOT/"analyze.py")
analysis_module=importlib.util.module_from_spec(analysis_spec)
analysis_spec.loader.exec_module(analysis_module)
bootstrap_values=analysis_module.bootstrap_values
ARMS=analysis_module.ARMS
sys.path.insert(0,str(PREP))
from massoz_models import MassozInspiredForecast120

def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    d=dict(np.load(ROOT/"dataset.npz",allow_pickle=False))
    result=np.load(ROOT/"predictions.npz",allow_pickle=False)
    protocol_hash=sha(ROOT/"protocol.json")
    code_check=read(ROOT/"preflight.json")
    for path,expected in code_check["code_hashes"].items():assert sha(path)==expected,path
    for path,expected in read(ROOT/"source_hashes.json").items():assert sha(path)==expected,path
    replay=0;scopes=0;maximum=0.
    for person in np.unique(d["subjects"]):
        train=np.flatnonzero(d["eligible"]&(d["subjects"]!=person))
        ev=np.flatnonzero(d["eligible"]&(d["subjects"]==person))
        for arm in ARMS:
            stem=ROOT/"folds"/f"{arm}_{person}"
            f=np.load(stem.with_suffix(".npz"),allow_pickle=False)
            meta=read(stem.with_suffix(".json"))
            assert meta["protocol_sha256"]==protocol_hash
            np.testing.assert_array_equal(f["train"],train)
            np.testing.assert_array_equal(f["ev"],ev)
            assert np.isfinite(f["inner"][train]).all()
            assert np.isnan(f["inner"][ev]).all()
            assert float(f["threshold"])==threshold(d["y"][train],f["inner"][train])
            strict_train=train[d["strict_sync"][train]]
            assert float(f["strict_threshold"])==threshold(d["y"][strict_train],f["inner"][strict_train])
            for m,group in zip(meta["inner"],groups(d["subjects"][train])):
                learn=train[~np.isin(d["subjects"][train],group)]
                val=train[np.isin(d["subjects"][train],group)]
                np.testing.assert_array_equal(m["train"],learn)
                np.testing.assert_array_equal(m["validation"],val)
                assert person not in d["subjects"][learn] and person not in d["subjects"][val]
                scopes+=1
            if arm!="CAM36":
                field="X_"+arm
                mean,std=preprocessing(d[field][train])
                np.testing.assert_array_equal(mean,meta["outer"]["mean"])
                np.testing.assert_array_equal(std,meta["outer"]["std"])
                epoch=int(np.median([m["best_epoch"] for m in meta["inner"]]))
                assert epoch==meta["outer"]["best_epoch"]
                ckpt=torch.load(stem.with_suffix(".pt"),weights_only=True,map_location="cpu")
                model=MassozInspiredForecast120().eval()
                model.load_state_dict(ckpt["state_dict"],strict=True)
                x=torch.from_numpy(transform(d[field][ev],mean,std))
                with torch.no_grad():
                    actual=torch.cat([model(v).sigmoid() for v in x.split(32)]).numpy()
                diff=float(np.max(np.abs(actual-f["score"])))
                maximum=max(maximum,diff)
                np.testing.assert_allclose(actual,f["score"],rtol=1e-6,atol=1e-7)
                replay+=1
            np.testing.assert_array_equal(result[arm+"_p"][ev],f["score"])
    # Verify reference observations occur before every evaluated anchor in wall time.
    refs=read(ROOT/"references.json")
    def origin(key):
        first=(POC/"data/DROZY/pvt-rt"/(key+".csv")).read_text().splitlines()[0]
        return datetime.strptime(first,"%Y-%m-%d_%H.%M.%S.%f")
    for i in range(len(d["y"])):
        ref=refs[str(d["subjects"][i])]
        assert origin(ref["key"])+timedelta(seconds=120)<=origin(str(d["keys"][i]))+timedelta(seconds=float(d["t"][i]))
    # Validate the quadratic paired AUC calculation against direct weighted AUC.
    from sklearn.metrics import roc_auc_score
    people=np.unique(d["subjects"]);rng=np.random.default_rng(17)
    draws=rng.multinomial(len(people),np.ones(len(people))/len(people),size=8)
    for arm in ARMS:
        v=bootstrap_values(d,result[arm+"_p"],result[arm+"_threshold"],d["eligible"],draws)
        for i,m in enumerate(draws):
            w=m[np.searchsorted(people,d["subjects"][d["eligible"]])]
            if len(np.unique(d["y"][d["eligible"]][w>0]))<2:continue
            direct=roc_auc_score(d["y"][d["eligible"]],result[arm+"_p"][d["eligible"]],sample_weight=w)
            np.testing.assert_allclose(v["auc"][i],direct,atol=1e-14)
    # The original source/kết quả manifests predate this execution.
    original={}
    audit=POC/"outputs/massoz_precomparison_audit_20261210_run01"
    for name in ("source_hashes_before.json","B_source_hashes_before.json"):original.update(read(audit/name))
    for path,expected in original.items():assert sha(path)==expected,path
    report=dict(passed=True,completed_people=13,arms=3,neural_checkpoint_replays=replay,
                maximum_replay_difference=maximum,inner_scope_checks=scopes,
                reference_availability_checks=len(d["y"]),source_files_unchanged=len(original),
                code_and_protocol_unchanged=True,bootstrap_auc_checked_against_direct=True,
                primary_representation_time_verified=True,author_input_raw_time_verified=False,
                original_Massoz_reproduction=False,independent_new_people_validation=False)
    dump(ROOT/"final_verification.json",report)
    print(report)

if __name__=="__main__":
    main()
