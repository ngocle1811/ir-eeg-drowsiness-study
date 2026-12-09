"""Export all frozen results and paired participant uncertainty without fitting."""
import json
import sys
from pathlib import Path
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/'brow_mouth_eye_forecast_20261206_run01'
sys.path.insert(0,str(OLD/'code'))
from evaluate_tabular import score_predictions

def read(path):return json.loads(path.read_text(encoding='utf-8'))
def dump(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def main():
    data=np.load(OLD/'dataset.npz',allow_pickle=False)
    y,s=data['y'],data['subjects'];ids=data['sample_ids']
    candidates={}
    reused=read(ROOT/'threshold_results.json')
    for arm,r in reused['arms'].items():
        p=np.asarray(r['outer_probability'])
        if r['original_fpr_cap'] is not None:
            q=r['original_fpr_cap'];candidates[arm+'_cap20']=(p,np.asarray(q['outer_decision']))
        for policy,q in r['policies'].items():candidates[arm+'_'+policy]=(p,np.asarray(q['outer_decision']))
    for name in ('new_camera','protected_teacher','followup'):
        cache=np.load(ROOT/(name+'_scores.npz'),allow_pickle=False)
        for k in ('sample_ids','y','subjects'):assert np.array_equal(cache[k],data[k])
        report=read(ROOT/(name+'_results.json'))
        for arm,v in report['evaluations'].items():
            for policy in v:
                candidates[arm+'_'+policy]=(cache[arm+'_probability'],cache[arm+'_'+policy+'_prediction'])
    summaries={}
    for arm,(p,d) in candidates.items():
        m=score_predictions(y,p,d,s);c=m['pooled']
        c['ba']=(c['recall']+1-c['fpr'])/2
        summaries[arm]=m
    # Same 2,000 resamples of entire participants for all paired contrasts.
    rng=np.random.default_rng(2026);people=np.unique(s)
    draws=rng.integers(len(people),size=(2000,len(people)))
    boot={}
    for arm,m in summaries.items():
        per=m['per_person']
        recall=np.array([x['recall'] if x['recall'] is not None else np.nan for x in per])
        fpr=np.array([x['fpr'] for x in per])
        count={k:np.array([x[k] for x in per]) for k in ('tp','fn','fp','tn')}
        r=np.nanmean(recall[draws],axis=1);f=np.nanmean(fpr[draws],axis=1)
        pr=count['tp'][draws].sum(axis=1)/(count['tp'][draws].sum(axis=1)+count['fn'][draws].sum(axis=1))
        pf=count['fp'][draws].sum(axis=1)/(count['fp'][draws].sum(axis=1)+count['tn'][draws].sum(axis=1))
        boot[arm]={'person_recall':r,'person_fpr':f,'person_ba':(r+1-f)/2,'pooled_ba':(pr+1-pf)/2}
    pairs=[('F_MEAN_ba','R3_cap20'),('F_MEAN_ba','R1_ba'),('F_MEAN_ba','C_weighted_ba'),
           ('F_MEAN_ba','C_tree_ba'),('C_weighted_ba','R1_ba'),('C_tree_ba','C_tree_base_ba'),
           ('T_protected_ba','T_selected_ba'),('T_protected_ba','T_smooth_ba')]
    paired={};changes={}
    for a,b in pairs:
        key=a+'_minus_'+b;paired[key]={}
        for metric in boot[a]:
            ma=summaries[a]['pooled']['ba'] if metric=='pooled_ba' else summaries[a][metric]
            mb=summaries[b]['pooled']['ba'] if metric=='pooled_ba' else summaries[b][metric]
            paired[key][metric]={'delta':ma-mb,'ci95':np.percentile(boot[a][metric]-boot[b][metric],[2.5,97.5]).tolist()}
        da,db=candidates[a][1],candidates[b][1]
        masks={'fixed_misses':(y==1)&(db==0)&(da==1),'new_misses':(y==1)&(db==1)&(da==0),
               'fixed_false_alarms':(y==0)&(db==1)&(da==0),'new_false_alarms':(y==0)&(db==0)&(da==1)}
        changes[key]={k:{'n':int(mask.sum()),'sample_ids':ids[mask].tolist(),
                         'by_person':{str(who):int((mask&(s==who)).sum()) for who in people if (mask&(s==who)).any()}}
                      for k,mask in masks.items()}
    common=(y==1)&(candidates['F_MEAN_ba'][1]==0)
    manifest=read(OLD/'sample_manifest.json')
    if isinstance(manifest,dict):
        records=manifest.get('samples',manifest.get('records',[]))
    else:records=manifest
    indexed={row.get('sample_id',f"F30_{row['key']}_t{int(row['t']):03d}"):row for row in records}
    remaining=[dict(sample_id=str(i),subject=int(w),t=float(t),label_record=indexed.get(str(i)))
               for i,w,t in zip(ids[common],s[common],data['t'][common])]
    result={'status':'complete','cohort':{'n':len(y),'positive':int(y.sum()),'negative':int((y==0).sum()),'people':len(people)},
        'scope':'Adaptive exploratory development, not independent external or onset validation',
        'primary_metric':'Person-mean balanced accuracy; pooled BA reported separately',
        'metrics':summaries,'paired_participant_bootstrap':{'draws':2000,'seed':2026,'conditional_on_frozen_predictions':True,'contrasts':paired},
        'changes':changes,'remaining_F_MEAN_misses':remaining,
        'best_observed_person_ba':max(summaries,key=lambda k:summaries[k]['person_ba']),
        'sources_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
             (ROOT/'threshold_results.json',ROOT/'new_camera_scores.npz',ROOT/'protected_teacher_scores.npz',ROOT/'followup_scores.npz')}}
    dump(ROOT/'all_results_summary.json',result)
    show=[('R3_cap20','Cũ: thầy PVT, trần 20%'),('R1_recall_near_ba','Cũ: đổi ngưỡng để bắt thêm'),
          ('C_weighted_ba','Mới: cân bằng theo người'),('C_tree_ba','Mới: cây + thông tin thời gian'),('F_MEAN_ba','Mới: ghép hai mô hình 50/50')]
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),layout='constrained')
    labels=[v for k,v in show]
    for i,(k,v) in enumerate(show):
        m=summaries[k];fn,fp=m['pooled']['fn'],m['pooled']['fp']
        axes[0].barh(i,fn,color='#d96b4b');axes[0].text(fn+.5,i,f'{fn}/51',va='center')
        axes[1].barh(i,m['person_ba']*100,color='#327b9b')
        axes[1].text(m['person_ba']*100+.5,i,f"{m['person_ba']:.2%} | nhầm {fp}/197",va='center',fontsize=9)
    axes[0].set_yticks(range(len(show)),labels);axes[1].set_yticks(range(len(show)),[])
    for ax in axes:ax.invert_yaxis();ax.spines[['top','right']].set_visible(False)
    axes[0].set_xlim(0,36);axes[1].set_xlim(0,96)
    axes[0].set_title('Bỏ sót — thấp hơn tốt hơn');axes[0].set_xlabel('Số đoạn phản ứng chậm bị bỏ sót')
    axes[1].set_title('BA theo người — cao hơn tốt hơn');axes[1].set_xlabel('Độ đúng cân bằng (%)')
    fig.suptitle('Cùng 248 cửa sổ / 13 người: ưu tiên bỏ sót và BA',fontsize=13)
    fig.savefig(ROOT/'so_sanh_bo_sot_va_ba.png',dpi=180);plt.close(fig)
    for k,v in show:
        m=summaries[k];c=m['pooled'];print(k,'FN',c['fn'],'FP',c['fp'],'BA_person',m['person_ba'],'BA_pool',c['ba'])
    print('best_observed',result['best_observed_person_ba'])
    print(json.dumps(paired['F_MEAN_ba_minus_R3_cap20'],indent=2))

if __name__=='__main__':main()
