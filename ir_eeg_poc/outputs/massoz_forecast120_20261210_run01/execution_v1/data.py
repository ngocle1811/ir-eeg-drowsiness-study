"""Locked, historical geometry; public author sequences are a separate arm."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
PREP=ROOT.parent
POC=PREP.parents[1]
OLD=POC/"outputs/forecast36_diagnosis_20261210_run01"
TRACE=POC/"outputs/fullface_eeg_distill_v2_20261126_run01/p1_fullface/traces"
sys.path.insert(0,str(PREP/"vendor"))
import torchfile

def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))

def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def dump(p,x):
    def enc(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,Path):return str(v)
        raise TypeError(type(v).__name__)
    Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=enc,allow_nan=False),encoding="utf-8")

def table(p,rows):
    with Path(p).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def geometry(z):
    points=z["landmarks_68"].astype(np.float64)
    extent=np.max(np.ptp(points,axis=1),axis=1)
    values=[]
    for k in (36,42):
        a=np.linalg.norm(points[:,k+1]-points[:,k+5],axis=1)
        b=np.linalg.norm(points[:,k+2]-points[:,k+4],axis=1)
        values.append((a+b)*.5*70/np.maximum(extent,1))
    value=np.stack(values,axis=1)
    eyes=points[:,36:48]
    good=(np.isin(z["status_code"],[0,1]) & np.isfinite(points).all((1,2))
          & (extent>=20) & (extent<=512)
          & (eyes[:,:,0]>=0).all(1) & (eyes[:,:,0]<512).all(1)
          & (eyes[:,:,1]>=0).all(1) & (eyes[:,:,1]<424).all(1))
    value[~good]=np.nan
    return value

def sample_geometry(z,cutoff):
    # Strictly less than cutoff, even when a source timestamp equals cutoff.
    grid=cutoff-120+np.arange(3600)/30
    source=z["source_s"]
    index=np.searchsorted(source,grid,side="right")-1
    safe=np.clip(index,0,len(source)-1)
    value=geometry(z)[safe].copy()
    supported=(index>=0)&(grid-source[safe]<=.1+1e-10)&(source[safe]<cutoff)
    value[~supported]=np.nan
    return value.T,safe,grid

def longest_false(mask):
    ends=np.flatnonzero(np.diff(np.r_[True,mask,True]))
    return int(np.max(ends[1::2]-ends[::2])) if len(ends) else 0

def quality(x):
    good=np.isfinite(x).all(0)
    a,b=good[:1800].mean(),good[1800:].mean()
    gap=longest_false(good)/30
    return bool(a>=.8 and b>=.8 and gap<=2),float(a),float(b),float(gap)

def load_trace(key):
    z=dict(np.load(TRACE/(key+".npz"),allow_pickle=False))
    ts=np.loadtxt(POC/"data/DROZY/timestamps"/(key+".txt"),usecols=(-1,))/1000
    np.testing.assert_array_equal(z["source_s"],ts[z["frame_index"]])
    assert (np.diff(z["source_s"])>0).all()
    return z

def build():
    if (ROOT/"dataset.npz").exists():
        raise FileExistsError("Dataset already locked; do not overwrite")
    d=dict(np.load(OLD/"common217.npz",allow_pickle=False))
    refs=read(POC/"outputs/kss_rolling_runtime_20261209_run01/references.json")
    mapping={x["local"]:x["sequence"] for x in read(PREP/"development_session_mapping.json")}
    keys=sorted(set(map(str,d["keys"]))|{refs[str(p)]["key"] for p in np.unique(d["subjects"])})
    traces={k:load_trace(k) for k in keys}
    author={k:torchfile.load(str(PREP/"upstream"/mapping[k]),force_8bytes_long=True) for k in keys}
    def author_window(key,t):
        indices=np.rint((t-120+np.arange(3600)/30)*30).astype(int)-1
        values=author[key][np.clip(indices,0,17999)].T.copy()
        values[:,indices<0]=np.nan
        return values.astype(np.float32)
    reference={}
    for person in np.unique(d["subjects"]):
        ref=refs[str(person)];key=ref["key"]
        assert ref["ready_s"]==120
        x,_,_=sample_geometry(traces[key],120)
        ok,a,b,gap=quality(x)
        reference[int(person)]=dict(key=key,ready_s=120,good=bool(min(a,b)>=.8),
            geometric_median=np.nanmedian(x,axis=1),author_median=np.nanmedian(author_window(key,120),axis=1))
    geom=[];published=[];rows=[];checks=0
    for i in range(len(d["y"])):
        key=str(d["keys"][i]);t=float(d["t"][i]);z=traces[key]
        x,index,grid=sample_geometry(z,t)
        ok,a,b,gap=quality(x)
        # Physically removing every future trace row must leave inputs identical.
        keep=z["source_s"]<t
        prefix={k:z[k][keep] for k in ("source_s","landmarks_68","status_code")}
        xp,_,_=sample_geometry(prefix,t)
        np.testing.assert_array_equal(x,xp);checks+=1
        ref=reference[int(d["subjects"][i])]
        assert int(ref["key"].split("-")[1])<=int(key.split("-")[1])
        assert ref["key"]!=key or t>=ref["ready_s"]
        x=x-ref["geometric_median"][:,None]
        y=author_window(key,t)-ref["author_median"][:,None]
        geom.append(x);published.append(y)
        rows.append(dict(index=i,sample_id=str(d["sample_ids"][i]),person=int(d["subjects"][i]),
            session=key,t=t,coverage_old60=a,coverage_recent60=b,max_missing_s=gap,
            reference_ok=ref["good"],eligible=bool(ok and ref["good"]),
            unique_source_frames=len(np.unique(index)),max_source_s=float(z["source_s"][index].max())))
    eligible=np.array([x["eligible"] for x in rows],bool)
    assert len(np.unique(d["subjects"][eligible]))==13,"A person has no eligible samples"
    np.savez_compressed(ROOT/"dataset.npz",**d,eligible=eligible,
        X_GEOMETRIC=np.array(geom,np.float32),X_AUTHORSEQ=np.array(published,np.float32))
    table(ROOT/"input_coverage.csv",rows)
    dump(ROOT/"references.json",reference)
    source_paths=[OLD/"common217.npz",POC/"outputs/kss_rolling_runtime_20261209_run01/references.json",
                  PREP/"massoz_models.py"]
    source_paths += [TRACE/(k+".npz") for k in keys]
    source_paths += [POC/"data/DROZY/timestamps"/(k+".txt") for k in keys]
    source_paths += [PREP/"upstream"/mapping[k] for k in keys]
    dump(ROOT/"source_hashes.json",{str(p):sha(p) for p in source_paths})
    dump(ROOT/"data_checks.json",dict(total=len(rows),eligible=int(eligible.sum()),
        excluded=int((~eligible).sum()),people=int(len(np.unique(d["subjects"][eligible]))),
        positive=int(d["y"][eligible].sum()),new_slow=int(((d["current_y"]==0)&(d["y"]==1)&eligible).sum()),
        physical_prefix_checks=checks,original_timestamp_mapping_verified=True,
        raw_video_extractor_is_frame_local="Reconstructed LockedFace.read; existing 15-frame equality verification",
        author_sequence_time_convention="row j (zero based) is assumed to be (j+1)/30 seconds, as public loader",
        author_sequence_raw_frame_mapping_verified=False,human_eyelid_labels_created=False))
    print(json.dumps(read(ROOT/"data_checks.json")),flush=True)

if __name__=="__main__":
    build()
