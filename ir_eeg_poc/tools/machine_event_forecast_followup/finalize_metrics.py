from common import *
from revised_targets import revised_context
from sklearn.metrics import roc_auc_score,average_precision_score

def summarize(pred,c,methods):
    results={};known=c['y']>=0
    rows,events,d=dataset();ids=np.arange(len(rows))
    for m in methods:
        entry=dict(auc=float(roc_auc_score(c['y'][known],pred[m][known])),
            average_precision=float(average_precision_score(c['y'][known],pred[m][known])),operating_points={},sensitivity={})
        for b in (1,5):
            entry['operating_points'][str(b)]=alarm_metrics(c,pred[m]-pred[f'{m}_threshold_{b}'],0,True)
        for name,ix,minimum in [('without14',ids[d['subject']!=14],1.),('duration1_2',ids,1.2)]:
            cc=make_context(rows,events,ix,minimum)
            entry['sensitivity'][name]=alarm_metrics(cc,pred[m][ix]-pred[f'{m}_threshold_5'][ix],0)
        results[m]=entry
    return results

def main():
    rows,events,d=dataset();ids=np.arange(len(rows));c=make_context(rows,events,ids)
    with np.load(RUN/'predictions.npz',allow_pickle=False) as z:final={k:z[k] for k in z.files}
    with np.load(RUN/'no_ecg_predictions.npz',allow_pickle=False) as z:
        for k in z.files:final[k]=z[k]
    # The final ECG row is explicitly diagnostic, not counted as a cleared teacher.
    for k in list(final):
        if k.startswith('ecg_teacher'):del final[k]
    with np.load(RUN/'corrected_predictions.npz',allow_pickle=False) as z:
        for k in z.files:
            if k.startswith('ecg_teacher'):final[k.replace('ecg_teacher','ecg_diagnostic')]=z[k]
    np.savez_compressed(RUN/'final_predictions.npz',**final)
    methods=[k for k in final if '_threshold_' not in k]
    results=summarize(final,c,methods)
    write(RUN/'final_results.json',results)
    with np.load(RUN/'revised_predictions.npz',allow_pickle=False) as z:rev={k:z[k] for k in z.files}
    with np.load(RUN/'revised_no_ecg_fusion.npz',allow_pickle=False) as z:
        for k in z.files:rev[k]=z[k]
    np.savez_compressed(RUN/'final_revised_predictions.npz',**rev)
    rc=revised_context(rows,events,ids);revres={}
    ix=ids[d['subject']!=14];rwithout=revised_context(rows,events,ix)
    for m in [k for k in rev if '_threshold_' not in k]:
        revres[m]=dict(revised={str(b):alarm_metrics(rc,rev[m]-rev[f'{m}_threshold_{b}'],0,True) for b in (1,5)},
            original70={str(b):alarm_metrics(c,rev[m]-rev[f'{m}_threshold_{b}'],0,True) for b in (1,5)},
            without14=alarm_metrics(rwithout,rev[m][ix]-rev[f'{m}_threshold_5'][ix],0))
    write(RUN/'final_revised_results.json',revres)
    write(RUN/'final_provenance.json',dict(unchanged='camera10, camera_long, hgb, eeg, eog, emg and camera_long_rank from initial run',
        fusion_and_students='no_ecg_predictions.npz, physiological teachers EEG/EOG/EMG, ECG excluded after visual quality audit',
        ecg_diagnostic='corrected_predictions.npz with ECG-v2, remains unvalidated and not used in final fusion/student',
        revised_fusion='revised_no_ecg_fusion.npz; same 77-event target sensitivity',
        initial_ecg_dependent_results='retained but superseded; not final evidence'))
    print('FINAL',json.dumps({m:{k:v['operating_points']['5'][k] for k in ('hits','events','false_alarms','false_alarms_per_proxy_hour','hits_at_least_5s','lead_median_s','active_fraction')} for m,v in results.items()}))
    print('REVISED',json.dumps({m:{k:v['revised']['5'][k] for k in ('hits','events','false_alarms','false_alarms_per_proxy_hour','hits_at_least_5s')} for m,v in revres.items()}))

if __name__=='__main__':main()
