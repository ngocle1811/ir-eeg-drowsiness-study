"""Exact historical joins, with checkpoint replay on original caches only."""
import csv
import sys
import time

import numpy as np
import torch

from utils import ROOT,CFG,read,save,csvsave,sha,metric,threshold


def historical(out):
    assert not (out/'E0_summary.json').exists()
    start=time.perf_counter();torch.set_num_threads(CFG['cpu_threads'])
    sys.path.insert(0,str(ROOT))
    from models import TinyCamera
    from sequence_train import TinySequence,transform_camera
    oi=ROOT/'outputs';og=oi/'sequence_extension'
    iw=read(oi/'windows.json');gw=read(og/'windows.json');splits=read(oi/'training/splits.json')
    image=np.load(oi/'windows.npz');geometry=np.load(og/'sequences.npz')
    assert str(image['config_sha256'])==sha(ROOT/'config.json')
    assert str(geometry['config_sha256'])==sha(ROOT/'sequence_config.json')
    ix_lookup={(r['key'],r['start_s'],r['end_s']):i for i,r in enumerate(iw)}
    assert len(ix_lookup)==len(iw)
    saved_i=list(csv.DictReader((oi/'training/predictions.csv').open(encoding='utf-8-sig')))
    saved_g=list(csv.DictReader((og/'training/predictions.csv').open(encoding='utf-8-sig')))
    ig=np.array([r['subject'] for r in iw]);gg=np.array([r['subject'] for r in gw]);gy=np.array([r['label'] for r in gw])
    predictions=[];results=[];joins=[];excluded=[];validation=[];replays=[]
    x=torch.tensor(image['images'].astype(np.float32)/255)
    for fold in splits:
        fid=fold['fold'];held=set(fold['validation_subjects']+fold['test_subjects'])
        eligible=[]
        for j,r in enumerate(gw):
            if r['subject'] not in held:
                continue
            group='validation' if r['subject'] in fold['validation_subjects'] else 'test'
            keys=[(r['key'],r['start_s']+5*k,r['start_s']+5*(k+1)) for k in range(6)]
            missing=[list(k) for k in keys if k not in ix_lookup]
            if missing:
                excluded.append(dict(fold=fid,group=group,key=r['key'],start_s=r['start_s'],end_s=r['end_s'],
                                     reason='missing_exact_5s_windows',missing_blocks=missing))
                continue
            block=[ix_lookup[k] for k in keys]
            assert all(iw[i]['subject']==r['subject'] and iw[i]['label']==r['label'] for i in block)
            eligible.append((j,block,group))
            joins.append(dict(fold=fid,group=group,subject=r['subject'],key=r['key'],start_s=r['start_s'],end_s=r['end_s'],
                              sequence_index=j,image_window_indices=block))
        for seed in [11,29]:
            ipath=oi/f'training/A_fold{fid}_seed{seed}.pt';gpath=og/f'training/A_seq_fold{fid}_seed{seed}.pt'
            if not ipath.exists() or not gpath.exists():
                save(out/'E0_unavailable.json',dict(reason='missing_checkpoint',image=str(ipath),geometry=str(gpath)))
                return
            a=torch.load(ipath,weights_only=False,map_location='cpu');g=torch.load(gpath,weights_only=False,map_location='cpu')
            assert set(a['train_subjects'])==set(g['train_subjects'])==set(fold['train_subjects'])
            mi=TinyCamera(a['mean'],a['std']);mi.load_state_dict(a['state_dict']);mi.eval()
            mg=TinySequence();mg.load_state_dict(g['state_dict']);mg.eval()
            gx=torch.from_numpy(transform_camera(geometry['camera'],np.array(g['normalizer_mean']),np.array(g['normalizer_std'])))
            with torch.inference_mode():
                pi=torch.cat([mi(b).softmax(-1)[:,1] for b in x.split(128)]).numpy()
                pg=torch.cat([mg(b).softmax(-1)[:,1] for b in gx.split(128)]).numpy()
            err_i=[abs(pi[int(r['index'])]-float(r['probability'])) for r in saved_i
                   if int(r['fold'])==fid and int(r['seed'])==seed and r['model']=='A']
            err_g=[abs(pg[int(r['index'])]-float(r['probability'])) for r in saved_g
                   if int(r['fold'])==fid and int(r['seed'])==seed and r['model']=='A_seq']
            assert err_i and err_g and max(err_i)<1e-6 and max(err_g)<1e-6
            replays.append(dict(fold=fid,seed=seed,image_predictions_checked=len(err_i),sequence_predictions_checked=len(err_g),
                                max_image_probability_difference=float(max(err_i)),max_sequence_probability_difference=float(max(err_g)),
                                image_checkpoint_sha256=sha(ipath),sequence_checkpoint_sha256=sha(gpath)))
            val=[(j,b) for j,b,gr in eligible if gr=='validation'];te=[(j,b) for j,b,gr in eligible if gr=='test']
            assert val and te and len(np.unique(gy[[j for j,b in val]]))==2
            vp=np.array([pi[b].mean() for j,b in val]);vy=gy[[j for j,b in val]]
            ith=threshold(vy,vp)
            validation.append(dict(fold=fid,seed=seed,validation_windows=len(val),test_windows=len(te),
                aggregate_threshold=ith,sequence_original_threshold=g['threshold'],
                aggregate_validation_metrics=metric(vy,vp>=ith)))
            for mode,probs,th in [('historical_A_mean6',np.array([pi[b].mean() for j,b in te]),ith),
                                  ('historical_A_seq',pg[[j for j,b in te]],g['threshold'])]:
                y=gy[[j for j,b in te]]
                results.append(dict(fold=fid,seed=seed,model=mode,threshold=th,**metric(y,probs>=th)))
                for (j,b),prob in zip(te,probs):
                    r=gw[j];predictions.append(dict(fold=fid,seed=seed,model=mode,subject=r['subject'],session=r['session'],key=r['key'],
                        window_id=f"{r['key']}@{int(r['end_s']):04d}",start_s=r['start_s'],end_s=r['end_s'],kss=r['kss'],
                        label=r['label'],probability=float(prob),prediction=int(prob>=th),threshold=th,
                        original_sequence_index=j,original_image_indices=b))
    save(out/'E0_results.json',results);csvsave(out/'E0_results.csv',results)
    save(out/'E0_predictions.json',predictions);csvsave(out/'E0_predictions.csv',predictions)
    save(out/'E0_validation.json',validation);save(out/'E0_checkpoint_replay.json',replays)
    save(out/'E0_exact_joins.json',joins);csvsave(out/'E0_excluded.csv',excluded)
    summary=dict(models={m:{k:dict(mean=float(np.mean([r[k] for r in results if r['model']==m])),
        std=float(np.std([r[k] for r in results if r['model']==m]))) for k in ['balanced_accuracy','macro_f1','high_recall','false_alarm_rate']}
        for m in ['historical_A_mean6','historical_A_seq']},unique_test_windows=len(set(r['window_id'] for r in predictions)),
        excluded_test_windows=sum(r['group']=='test' for r in excluded),exact_joins=len(joins),
        seconds=time.perf_counter()-start,not_a_controlled_architecture_comparison=True,
        warning='Old image samples nearest frames; old geometry ticks include right edge. Old models learned different datasets, normalization and epoch rules. This E0 is historical only and separate from the new causal half-open common index.')
    save(out/'E0_summary.json',summary);print('E0_complete',summary,flush=True)
