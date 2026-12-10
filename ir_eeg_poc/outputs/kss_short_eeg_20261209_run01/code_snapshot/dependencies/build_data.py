"""Causal camera-only reproduction of the ten Phong dynamic features."""
import ast
import importlib.util
import json
import pickle
import sys
from pathlib import Path
import numpy as np
from run_extract import OUT,POC,ORIGINAL,DROZY,sha
sys.path.insert(0,str(Path(__file__).parents[1]/'kss_future_combination'))
from common import dump,loadz

spec=importlib.util.spec_from_file_location('original_features',ORIGINAL/'features.py')
F=importlib.util.module_from_spec(spec);spec.loader.exec_module(F)
NAMES=F.FEATURE_SETS['dynamic']

def series(raw,cutoff):
    keep=raw['t']<cutoff
    d={k:raw[k][keep] for k in ('t','pts','box','face','mar_pfld')}
    pts=d['pts'];eye_l,eye_r=pts[:,36:42].mean(1),pts[:,42:48].mean(1)
    eyes_c=pts[:,36:48].mean(1);iod=np.linalg.norm(eye_l-eye_r,axis=1)
    pitch=(pts[:,30,1]-eyes_c[:,1])/iod;yaw=(pts[:,30,0]-eyes_c[:,0])/iod
    roll=np.degrees(np.arctan2(eye_r[:,1]-eye_l[:,1],eye_r[:,0]-eye_l[:,0]))
    brow=((eye_l[:,1]-pts[:,17:22,1].mean(1))+(eye_r[:,1]-pts[:,22:27,1].mean(1)))/(2*iod)
    box=d['box'];bw=np.maximum(box[:,2]-box[:,0],1)
    ctr=np.c_[(box[:,0]+box[:,2])/2,(box[:,1]+box[:,3])/2]/bw[:,None]
    return dict(t=d['t'],valid=d['face']&~np.isnan(pts[:,30,0]),mar=F.ema(d['mar_pfld']),
        pitch=F.ema(pitch),yaw=F.ema(yaw),roll=F.ema(roll),brow=F.ema(brow),ctr=ctr,scale=bw)

def window(S,a,b,base):
    m=(S['t']>=a)&(S['t']<b);v=S['valid'][m]
    if len(v)<10 or v.mean()<.5:return None
    mar,pitch,yaw,roll,brow,scale,ctr=(S[k][m][v] for k in ('mar','pitch','yaw','roll','brow','scale','ctr'))
    nod=F.hysteresis(pitch,np.nanmedian(pitch)+F.NOD_DELTA,np.nanmedian(pitch)+F.NOD_DELTA/2)
    return dict(mar_p95=np.nanpercentile(mar,95),yawn_frac=np.mean(mar>base+.15),
        pitch_std=np.nanstd(pitch),nod_rate=np.sum(np.diff(nod.astype(int))==1)/((b-a)/60),
        yaw_std=np.nanstd(yaw),roll_std=np.nanstd(roll),
        motion=np.nanmean(np.linalg.norm(np.diff(ctr,axis=0),axis=1)) if len(ctr)>2 else 0.,
        scale_std=np.nanstd(scale)/np.nanmean(scale),brow_std=np.nanstd(brow),
        brow_p95=np.nanpercentile(brow,95)-np.nanmedian(brow))

def prefix(raw,cutoff):
    S=series(raw,cutoff);valid=np.flatnonzero(S['valid'])
    if len(valid)<720:return dict(available=False,reason='fewer than720 valid mouth-reference samples',valid_samples=len(valid))
    base=float(np.nanmedian(S['mar'][valid[:720]]));ready=float(S['t'][valid[719]])
    if not np.isfinite(base):return dict(available=False,reason='mouth-reference median is nonfinite')
    rows=[];edges=[];coverage=[]
    for end in np.arange(60,cutoff+1e-6,30):
        f=window(S,end-60,end,base)
        if f is None:continue
        row=np.array([f[k] for k in NAMES]);assert np.isfinite(row).all()
        rows.append(row);edges.append([end-60,end]);m=(S['t']>=end-60)&(S['t']<end)
        coverage.append(float(S['valid'][m].mean()))
    return dict(available=bool(rows),X=np.array(rows),edges=np.array(edges),mouth_base=base,
        mouth_ready_s=ready,coverage=coverage,valid_samples=len(valid),last_source_s=float(S['t'][-1]))

def original_camera_oracle():
    # Retain the original feature expressions, remove eye-only expressions entirely.
    # No synthetic eye probabilities or closure events enter this verification.
    tree=ast.parse((ORIGINAL/'features.py').read_text(encoding='utf-8'))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='window_features')
    remove={'c','dur'};body=[]
    for node in fn.body:
        if isinstance(node,ast.Assign):
            names={n.id for target in node.targets for n in ast.walk(target) if isinstance(n,ast.Name)}
            if names&remove:continue
        if isinstance(node,ast.Return):
            node.value.keywords=[k for k in node.value.keywords if k.arg in NAMES]
        body.append(node)
    fn.body=body;module=ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]))
    namespace={**vars(F)};exec(compile(module,str(ORIGINAL/'features.py'),'exec'),namespace)
    return namespace['window_features']

def main():
    if (OUT/'state_dataset.npz').exists():raise RuntimeError('Dataset exists; refuse overwrite')
    manifest=json.loads((OUT/'extraction_manifest.json').read_text(encoding='utf-8'))
    assert manifest['status']=='complete'
    protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'));assert NAMES==protocol['features']
    raw={};full={};checks=[];oracle=original_camera_oracle();oracle_n=0
    for item in manifest['results']:
        key=item['key'];path=OUT/'raw'/f'{key}.npz';assert sha(path)==item['output_sha']
        r=loadz(path);raw[key]=r;f=prefix(r,180);full[key]=f
        assert f['available'],(key,f)
        S=series(r,180)
        for (a,b),row in zip(f['edges'],f['X']):
            orig=oracle(S,a,b,f['mouth_base'])
            np.testing.assert_allclose(row,[orig[n] for n in NAMES],atol=0,rtol=0);oracle_n+=1
        for cutoff in (120,180):
            p=prefix(r,cutoff);short={k:(v[r['t']<cutoff] if v.ndim and len(v)==len(r['t']) else v) for k,v in r.items()}
            q=prefix(short,cutoff)
            poison={k:v.copy() for k,v in r.items()};future=r['t']>=cutoff
            for k in ('pts','box','mar_pfld'):poison[k][future]=1e8
            poison['face'][future]=False;z=prefix(poison,cutoff)
            assert p['available']==q['available']==z['available']
            if p['available']:
                for other in (q,z):
                    for field in ('X','edges'):np.testing.assert_array_equal(p[field],other[field])
                    assert p['mouth_ready_s']==other['mouth_ready_s']
                if f['mouth_ready_s']<cutoff:
                    np.testing.assert_array_equal(p['X'],f['X'][f['edges'][:,1]<=cutoff])
            checks.append(dict(key=key,cutoff=cutoff,available=p['available'],truncation=True,future_poison=True))
    K=np.loadtxt(DROZY/'KSS.txt',dtype=int);refs={}
    for u in sorted({int(k.split('-')[0]) for k in raw}):
        key=min((k for k in raw if int(k.split('-')[0])==u),key=lambda k:int(k.split('-')[1]))
        f=full[key];assert len(f['X'])>=3,(key,'reference incomplete before180s')
        refs[u]=dict(key=key,ready_s=max(float(f['edges'][2,1]),f['mouth_ready_s']),
            baseline=np.median(f['X'][:3],axis=0),kss=int(K[u-1,int(key.split('-')[1])-1]))
    records=[];excluded=[]
    for key in raw:
        u,test=map(int,key.split('-'));ref=refs[u]
        for cutoff in (120,180):
            p=prefix(raw[key],cutoff)
            if not p['available'] or (key==ref['key'] and ref['ready_s']>cutoff):
                excluded.append(dict(key=key,t=cutoff,reason=p.get('reason','personal reference not ready')));continue
            x=p['X'].mean(0);delta=x-ref['baseline'];kss=int(K[u-1,test-1]);assert kss>0
            records.append(dict(key=key,subject=u,test=test,t=cutoff,kss=kss,label=int(kss>=6),
                absolute10=x,enrolled10=delta,absolute_plus_enrolled20=np.r_[x,delta],
                enrolled9_without_yawn=np.delete(delta,1),n_windows=len(p['X']),
                mouth_ready_s=p['mouth_ready_s'],reference_ready_s=ref['ready_s'],last_source_s=p['last_source_s']))
    data={k:np.asarray([r[k] for r in records]) for k in records[0]}
    np.savez_compressed(OUT/'state_dataset.npz',**data,feature_names=np.asarray(NAMES))
    # Trusted bag values are already enrolled; compare the same edges and ten columns.
    bags_path=POC/'outputs/phong_fair_comparison_v3_20261205/input/study_bags.pkl'
    prov=json.loads(bags_path.with_name('study_bags.provenance.json').read_text(encoding='utf-8'))
    assert sha(bags_path)==prov['bags_sha256'];bags=pickle.loads(bags_path.read_bytes())
    columns=[prov['feature_names'].index(n) for n in NAMES];diffs=[];paired=[]
    for b in bags:
        key=f"{b['subject']}-{b['test']}";f=full[key];reference=refs[int(b['subject'])]['baseline']
        rows=[]
        for edge,row in zip(f['edges'],f['X']):
            ix=np.flatnonzero(np.all(b['edges']==edge,axis=1))
            if len(ix):
                delta=row-reference-b['X'][ix[0],columns];rows.append(delta);diffs.append(delta)
        paired.append(dict(key=key,matched=len(rows),max_abs=float(np.max(np.abs(rows))) if rows else None))
    diff=np.asarray(diffs)
    dump(OUT/'cache_comparison.json',dict(matched_windows=len(diff),sessions=paired,per_feature={n:dict(
        max_abs=float(np.abs(diff[:,i]).max()),mean_abs=float(np.abs(diff[:,i]).mean()),
        matches_at_1e_6=int((np.abs(diff[:,i])<=1e-6).sum())) for i,n in enumerate(NAMES)},
        allclose_at_1e_6=bool(np.all(np.abs(diff)<=1e-6)),
        caveat='Same model hashes, runtime library versions differ. These are re-extracted features, not presumed bit-identical historical features.'))
    dump(OUT/'data_checks.json',dict(status='passed',records=len(records),excluded=excluded,
        checkpoints={str(t):dict(n=int((data['t']==t).sum()),positive=int(data['label'][data['t']==t].sum())) for t in (120,180)},
        refs=refs,mouth_reference=[dict(key=k,ready_s=f['mouth_ready_s'],base=f['mouth_base'],coverage=f['coverage']) for k,f in full.items()],
        causal_checks=checks,exact_original_camera_formula_checks=oracle_n,
        code_sha={str(p):sha(p) for p in [Path(__file__),ORIGINAL/'features.py',Path(__file__).parents[1]/'kss_future_combination/common.py']},
        dataset_sha=sha(OUT/'state_dataset.npz'),protocol_sha=sha(OUT/'protocol.json'),
        raw_manifest_sha=sha(OUT/'extraction_manifest.json')))
    print(json.dumps(dict(records=len(records),excluded=excluded,raw_truncation_and_poison=len(checks),formula_checks=oracle_n,cache_max_abs=float(np.abs(diff).max())),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
