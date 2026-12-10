"""Check report exports and finalized content hashes without retraining."""
from base import *
import csv


def main():
    manifest=read(OUT/'code_and_runtime_manifest.json')
    for p,h in manifest['code'].items():assert sha(Path(p))==h,p
    for p,h in manifest['outputs'].items():assert sha(OUT/p)==h,p
    with (OUT/'all_comparisons.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    counts=read(OUT/'comparison_counts.json')
    assert len(rows)==counts['table_rows_including_subgroups']
    assert len({r['group'] for r in rows})==counts['groups_count']
    for name in ['notes_latest_lead30','notes_latest_lead60','notes_blink_lead30','notes_blink_lead60']:
        assert any(r['group']=='human/'+name and r['preferred_version']=='True' for r in rows)
    for name in ['common217','expanded422']:
        assert any(r['group']=='auxiliary_latest_'+name and r['preferred_version']=='True' for r in rows)
    report=(OUT/'BAO_CAO_KET_QUA.md').read_text(encoding='utf-8')
    assert '@@' not in report and '21 nhóm kết quả' in report
    for p in ['ket_qua_tong_hop.png','dien_bien_bon_phien.png']:assert (OUT/p).stat().st_size>10000
    summary=read(OUT/'final_summary.json')
    assert summary['key_long_event']['camera43']==10
    assert summary['human_note_transfer_to_pvt']['notes_tp']==51
    gaps=read(OUT/'alarm_gap_sensitivity.json')
    for name,data in gaps.items():
        original=read(OUT/'events_cameraonly'/name/'results.json')['methods']
        for arm,policies in data['methods'].items():
            for metric in ['reference','human_known_positive']:
                for k in ['hits','events','episodes','false_alarms']:
                    assert policies['original_reset_at_missing'][metric][k]==original[arm+'_b5'][metric][k]
    assert gaps['hybrid5_30']['methods']['CAM43_LR']['bridge_up_to3s']['human_known_positive']['hits']==7
    assert gaps['hybrid5_30']['methods']['CAM43_LR']['merge_up_to10s']['human_known_positive']['hits']==6
    for policy,m in gaps['hybrid5_30']['methods']['CAM43_LR'].items():
        print('ALARM POLICY',policy,{p:[v['hits'],v['events']] for p,v in m['human_known_positive']['by_person'].items() if v['events']})
    print('FINAL ARTIFACT CHECK PASSED',len(manifest['code']),'code files;',len(manifest['outputs']),'artifacts;',len(rows),'comparison rows')
    print('VERIFICATION',read(OUT/'verification.json'))
    d=load(OUT/'human/O_ge1_lead30.npz')
    print('FULL FEATURE ROWS',{k:int(np.isfinite(d[k]).all(axis=1).sum()) for k in ['EYE','EEG','EOG','EMG','ECG','PVT','KSS']})


if __name__=='__main__':main()
