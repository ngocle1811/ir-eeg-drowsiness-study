"""Consolidate frozen predictions, without fitting or selecting new models."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluate_tabular import score_predictions, paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    data = np.load(ROOT / 'dataset.npz', allow_pickle=False)
    camera = np.load(ROOT / 'camera/camera_predictions.npz', allow_pickle=False)
    sequence = np.load(ROOT / 'sequence/sequence_predictions.npz', allow_pickle=False)
    teachers = np.load(ROOT / 'teachers/teachers_predictions.npz', allow_pickle=False)
    reports = {name: read_json(ROOT / path) for name, path in {
        'camera':'camera/camera_results.json', 'sequence':'sequence/sequence_metrics.json',
        'teachers':'teachers/teachers_results.json'}.items()}
    for file, prefix in ((camera,''),(sequence,'outer_'),(teachers,'')):
        for key in ('sample_ids','subjects','y','keys'):
            assert np.array_equal(data[key], file[prefix+key]), key
    p = {a:camera[a+'_probability'] for a in ('R0','R1')}
    pred = {a:camera[a+'_prediction'] for a in ('R0','R1')}
    p['R2'],pred['R2']=sequence['outer_probability'],sequence['outer_prediction']
    for a in ('R_selected','R3','R4'):
        p[a],pred[a]=teachers[a+'_probability'],teachers[a+'_prediction']
    y, people = data['y'],data['subjects']
    scores={a:score_predictions(y,p[a],pred[a],people) for a in p}
    for a,m in scores.items():
        original = (reports['sequence']['metrics'] if a=='R2' else
                    reports['camera' if a in ('R0','R1') else 'teachers']['metrics'][a])
        assert original==m, a
        c=m['pooled']
        c['balanced_accuracy']=(c['recall']+1-c['fpr'])/2
        c['accuracy']=(c['tp']+c['tn'])/len(y)
    for i,a in enumerate(teachers['selected_camera']):
        assert teachers['R_selected_probability'][i]==p[str(a)][i]
        assert teachers['R_selected_prediction'][i]==pred[str(a)][i]
    pairs=[('R1','R0'),('R2','R1'),('R3','R_selected'),('R4','R_selected')]
    changes={}
    for candidate,base in pairs:
        a,b=pred[base],pred[candidate]
        masks={'fixed_misses':(y==1)&(a==0)&(b==1),
               'new_misses':(y==1)&(a==1)&(b==0),
               'fixed_false_alarms':(y==0)&(a==1)&(b==0),
               'new_false_alarms':(y==0)&(a==0)&(b==1)}
        changes[candidate+'_minus_'+base]={k:{'count':int(mask.sum()),
            'people':dict(Counter(str(x) for x in people[mask])),
            'sample_ids':data['sample_ids'][mask].tolist()} for k,mask in masks.items()}
    teacher_diagnostics={}
    for arm in ('R3','R4'):
        rows=[]
        for fold in reports['teachers']['folds']:
            q=fold['arms'][arm]['outer_teacher_audit']['teacher_oof']
            positive=np.array([v['probability'] for v in q if v['y']==1])
            negative=np.array([v['probability'] for v in q if v['y']==0])
            rows.append({'heldout_person':fold['heldout_subject'],
                'mean_q_positive':float(positive.mean()),'mean_q_negative':float(negative.mean()),
                'positive_q_below_half':float((positive<.5).mean()),
                'mean_positive_soft_target':float((.5+.5*positive).mean())})
        teacher_diagnostics[arm]={'scope':'Teacher cross-fitted scores within each outer training pool; overlapping pools, not independent new samples',
            'folds':rows,'mean_of_folds':{k:float(np.mean([v[k] for v in rows])) for k in rows[0] if k!='heldout_person'}}
    summary={'scope':'Exploratory future PVT, not onset detection or independent external validation',
        'n':len(y),'positive':int(y.sum()),'negative':int((y==0).sum()),
        'participants':len(np.unique(people)),
        'selected_camera_by_person':{str(f['heldout_subject']):f['selected_camera'] for f in reports['teachers']['folds']},
        'metrics':scores,'paired_bootstrap':paired_bootstrap(y,people,p,scores,pairs),
        'changes':changes,'teacher_target_diagnostics':teacher_diagnostics,
        'sha256':{str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in (ROOT/'dataset.npz',ROOT/'split.json',ROOT/'camera/camera_predictions.npz',
                               ROOT/'sequence/sequence_predictions.npz',ROOT/'teachers/teachers_predictions.npz')}}
    (ROOT/'results_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    labels=['R0: Mày + miệng','R1: Thêm mắt','R2: Mạng chuỗi','Trò đối chứng *','R3: Thầy PVT','R4: Thầy EEG']
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for ax,field,denom,title,color in zip(axes,['fn','fp'],[51,197],
            ['Bỏ sót phản ứng chậm tương lai','Báo nhầm phản ứng chậm tương lai'],['#d56647','#427eae']):
        vals=[scores[a]['pooled'][field] for a in p]
        ax.barh(labels,np.array(vals)/denom*100,color=color,height=.65)
        ax.invert_yaxis();ax.set_xlim(0,max(vals)/denom*100+14)
        for i,v in enumerate(vals):ax.text(v/denom*100+1,i,f'{v}/{denom} ({v/denom:.1%})',va='center',fontsize=9)
        ax.set_title(title);ax.set_xlabel('Tỷ lệ % — thấp hơn là tốt hơn')
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('DROZY: 248 cửa sổ, 13 người — dự báo phản ứng sau 30–60 giây',fontsize=13)
    fig.supxlabel('* Trò đối chứng: chọn bằng nhóm phát triển riêng mỗi lượt; cùng trò cho R3 và R4.',fontsize=9)
    fig.savefig(ROOT/'ket_qua_so_sanh.png',dpi=170)
    plt.close(fig)
    print(json.dumps({a:{'missed':m['pooled']['fn'],'false_alarms':m['pooled']['fp'],
        'pooled_BACC':m['pooled']['balanced_accuracy'],'person_BACC':m['person_ba']} for a,m in scores.items()},indent=2))


if __name__=='__main__':
    main()
