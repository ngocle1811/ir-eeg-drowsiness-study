"""Generate reviewable Vietnamese findings from frozen, recounted results."""
from base import *
import csv,platform,importlib.metadata
from datetime import datetime,timezone


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
        ['| '+' | '.join(str(x) for x in r)+' |' for r in rows])


def cm(m):
    return [f"{m['tp']}/{m['tp']+m['fn']}",f"{m['fp']}/{m['fp']+m['tn']}",
        f"{100*m['ba']:.2f}%" if m.get('ba') is not None else 'không xác định',
        f"{100*m['person_ba']:.2f}%" if m.get('person_ba') is not None else 'không xác định']


def result(name,root=OUT):return read(root/name/'results.json')['methods']


def comparisons():
    rows=[];counts={}
    paths=list((OUT/'human').glob('*/results.json'))+list(OUT.glob('auxiliary_*/results.json'))
    paths+=list((OUT/'events').glob('*/results.json'))+list((OUT/'events_cameraonly').glob('*/results.json'))
    for path in sorted(paths):
        name=path.parent.relative_to(OUT).as_posix();d=read(path)
        counts[name]=len(d['methods'])
        preferred=not (name.startswith('human/notes_lead') or
            (name.startswith('auxiliary_') and not name.startswith('auxiliary_latest_')))
        for arm,m in d['methods'].items():
            base=dict(round='rescue02',group=name,method=arm,preferred_version=preferred,
                result_file=str(path),diagnostic_only='notes_blink' in name)
            if 'all' in m:
                for scope in ['all','t120','new_positive','new_slow']:
                    if scope not in m:continue
                    q=m[scope]
                    r=dict(base,scope=scope,**{k:v for k,v in q.items() if k!='by_person'})
                    delta=m.get('versus_camera',{})
                    if scope=='all' and delta:
                        r.update(delta_ba=delta['delta'],delta_ci_low=delta['ci95'][0],delta_ci_high=delta['ci95'][1])
                    rows.append(r)
            else:
                r=dict(base,scope='event_episodes')
                for prefix,key in [('reference_','reference'),('human_','human_known_positive')]:
                    r.update({prefix+k:v for k,v in m[key].items() if not isinstance(v,(dict,list))})
                rows.append(r)
    oldteacher=[]
    for name in ['pvt','pvt_nonlinear','pvt_first120','pvt_expanded','pvt_expanded_tree','pvt_rich36','representation']:
        for arm,m in result(name,OLD).items():
            r=dict(round='original01',group=name,method=arm,scope='all',result_file=str(OLD/name/'results.json'),
                **{k:v for k,v in m['all'].items() if k!='by_person'})
            oldteacher.append(r)
    def write(name,rr):
        cols=list(dict.fromkeys(k for r in rr for k in r))
        with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rr)
    write('all_comparisons.csv',rows);write('teacher_pvt_reference.csv',oldteacher)
    dump(OUT/'comparison_counts.json',dict(groups=counts,groups_count=len(counts),
        model_group_comparisons=sum(counts.values()),table_rows_including_subgroups=len(rows),
        note='Correlated arms/subsets, not independent studies or independent samples.'))
    return counts,len(rows)


def plots():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    event=result('events_cameraonly/hybrid5_30');aux=result('auxiliary_latest_expanded422')
    fig,axes=plt.subplots(1,3,figsize=(17,6))
    ax=axes[0];xs=np.arange(3);width=.34
    gaps=read(OUT/'alarm_gap_sensitivity.json')['hybrid5_30']['methods']
    policies=['original_reset_at_missing','bridge_up_to3s','merge_up_to10s']
    for shift,arm,color,label in [(-width/2,'CAM10_LR_b5','#2563eb','Camera 10'),
        (width/2,'CAM43_LR_b5','#0f766e','Camera 43')]:
        yy=[gaps[arm.removesuffix('_b5')][p]['human_known_positive']['hits'] for p in policies]
        bars=ax.bar(xs+shift,yy,width,color=color,label=label)
        ax.bar_label(bars,labels=[f'{v}/28' for v in yy],padding=4)
    ax.set_xticks(xs,['Gộp ban đầu','Nối ngắt ≤3 giây','Gộp ≤10 giây'],rotation=14)
    ax.set_ylim(0,12);ax.set_ylabel('Số sự kiện đã báo trước')
    ax.set_title('Nhắm mắt dài: báo trước 5–30 giây\nGiữ mô hình, kiểm cách gộp cảnh báo');ax.legend()
    ax=axes[1];names=['Không nhãn phụ','Nhận xét buồn ngủ','O + nhận xét']
    for shift,metric,color,label,den in [(-width/2,'tp','#0f766e','Bắt đoạn chậm',95),
        (width/2,'fp','#b45309','Báo ở đoạn không chậm',327)]:
        vals=[aux[a]['all'][metric] for a in ['CAM10_TREE','AUX_NOTES_TREE','AUX_ALL_TREE']]
        bars=ax.bar(xs+shift,vals,width,color=color,label=label)
        ax.bar_label(bars,labels=[f'{v}/{den}' for v in vals],padding=4)
    ax.set_xticks(xs,names,rotation=14);ax.set_ylim(0,100)
    ax.set_title('PVT tương lai 30–60 giây\n422 cửa sổ của 13 người');ax.legend(loc='upper left',fontsize=8)
    ax=axes[2];m=result('human/notes_latest_lead30');ss=read(OUT/'sensitivity/results.json')
    vals=[m['CAM10']['all']['tp'],ss['notes_latest_lead30']['methods']['FROZEN_FIRST120_LR']['tp'],m['T_NUISANCE']['all']['tp']]
    bars=ax.bar(xs,vals,color=['#2563eb','#64748b','#b45309'],width=.6)
    ax.bar_label(bars,labels=[f'{v}/16; sai 0/15' for v in vals],padding=4,fontsize=9)
    ax.set_xticks(xs,['Camera cập nhật','Giữ nguyên đầu phiên','Chỉ giờ + thứ tự phiên'],rotation=14)
    ax.set_ylim(0,20);ax.set_title('Nhận xét buồn ngủ sau ≥30 giây\nĐiểm cao chưa chứng minh dự báo động')
    fig.suptitle('Kết quả thăm dò trên người đã dùng phát triển — chưa xác nhận độc lập',fontsize=14)
    fig.tight_layout(rect=(0,.06,1,.94))
    fig.text(.02,.015,'Nhắm mắt: giờ âm do máy xác định; không có giờ âm người duyệt. Nhận xét là biểu hiện quan sát, không phải ngủ sinh lý.',fontsize=10)
    for ext in ['png','svg']:fig.savefig(OUT/f'ket_qua_tong_hop.{ext}',dpi=170)
    plt.close(fig)
    d=load(OUT/'events_cameraonly/hybrid5_30/predictions.npz')
    h=read(OUT/'events_cameraonly/human_events.json')
    fig,axes=plt.subplots(8,1,figsize=(14,13),sharex=True,gridspec_kw={'height_ratios':[3,1]*4})
    for panel,key in enumerate(['4-2','4-3','7-3','9-3']):
        ax=axes[2*panel];track=axes[2*panel+1]
        ix=np.flatnonzero(d['keys']==key)
        chunks=np.split(ix,np.flatnonzero(np.diff(d['t'][ix])>1.001)+1)
        for arm,color,label in [('CAM10_LR','#2563eb','Camera 10'),('CAM43_LR','#0f766e','Camera 43')]:
            for j,chunk in enumerate(chunks):
                margin=d[arm+'_p'][chunk]-d[arm+'_threshold_b5'][chunk]
                ax.plot(d['t'][chunk],margin,color=color,lw=1,label=label if j==0 else None)
        ax.axhline(0,color='black',ls='--',lw=.8)
        for e in h:
            if e['session']==key:
                ax.axvspan(e['start_s'],e['end_s'],color='#eab308',alpha=.55)
                track.plot([e['start_s'],e['end_s']],[2,2],color='#b45309',lw=5,solid_capstyle='butt')
        for arm,y,color in [('CAM10_LR_b5',1,'#2563eb'),('CAM43_LR_b5',0,'#0f766e')]:
            starts=[r['t'] for r in event[arm]['human_known_positive']['alarms'] if r['key']==key]
            track.scatter(starts,[y]*len(starts),marker='^',color=color,s=24)
        track.set_yticks([0,1,2],['Báo 43','Báo 10','Nhãn mắt']);track.set_ylim(-.5,2.5)
        track.grid(axis='x',alpha=.15)
        ax.set_ylabel(f'Phiên {key}\nĐiểm − ngưỡng');ax.grid(alpha=.15)
    axes[0].legend(loc='upper left');axes[-1].set_xlabel('Giây tính từ đầu phiên; trống đường = thiếu đầu vào hợp lệ')
    axes[-1].set_xlim(120,600)
    fig.suptitle('Toàn bộ 4 phiên có nhãn mắt dài: vạch vàng là sự kiện người chấm\nTam giác ở hàng dưới là đầu đợt báo; đường điểm sát 0 có thể che những lần vượt ngưỡng rất nhỏ',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(OUT/'dien_bien_bon_phien.png',dpi=160);plt.close(fig)


def main():
    verification=read(OUT/'verification.json');assert verification['status']=='passed'
    counts,nrows=comparisons();plots()
    notes=result('human/notes_latest_lead30');aux=result('auxiliary_latest_expanded422')
    event=result('events_cameraonly/hybrid5_30');old=result('pvt_nonlinear',OLD)
    labels={'CAM10':'Camera 10, cây','S_CAMERA':'Trò học camera mạnh','S_EEG':'Trò học EEG',
        'S_EOG':'Trò học EOG','S_EMG':'Trò học EMG','S_ECG':'Trò học ECG','S_PVT':'Trò học PVT',
        'S_KSS':'Trò học KSS','S_EEG_PVT':'Trò học EEG + PVT','S_CAM_EEG':'Trò học camera + EEG',
        'S_EEG_EOG_EMG':'Trò học EEG + EOG + EMG'}
    teacher_rows=[]
    for a,label in labels.items():
        m=old[a];ci=m['versus_camera']['ci95']
        teacher_rows.append([label,*cm(m['all'])[:2],f"{m['versus_camera']['delta']*100:+.2f}",
            f"[{ci[0]*100:+.2f}; {ci[1]*100:+.2f}]"])
    human_rows=[]
    for name,label,arm in [('O_ge1_lead30','O ≥ 1, trước 30 giây','CAM10_TREE'),
        ('O_O2_lead30','O2, trước 30 giây','CAM10_TREE'),
        ('O_ge1_lead60','O ≥ 1, trước 60 giây','CAM10_TREE'),
        ('O_O2_lead60','O2, trước 60 giây','CAM10_TREE'),
        ('notes_latest_lead30','Nhận xét buồn ngủ, trước 30 giây','CAM10'),
        ('notes_latest_lead60','Nhận xét buồn ngủ, trước 60 giây','CAM10')]:
        m=result('human/'+name)[arm]['all'];human_rows.append([label,'cây' if arm.endswith('TREE') else 'tuyến tính',*cm(m)])
    evt_rows=[]
    for name,label in [('hybrid5_10','Nhắm ≥1 giây, trước 5–10 giây'),
        ('hybrid5_30','Nhắm ≥1 giây, trước 5–30 giây'),('blink1_5','Nhắm ≥0,12 giây, trước 1–5 giây')]:
        for arm,display in [('CAM10_LR_b5','Camera 10 tuyến tính'),('CAM43_LR_b5','Camera 43 tuyến tính'),
            ('CAM43_TREE_b5','Camera 43 cây')]:
            m=result('events_cameraonly/'+name)[arm];r=m['reference'];h=m['human_known_positive']
            evt_rows.append([label,display,f"{r['hits']}/{r['events']}",f"{h['hits']}/{h['events']}",
                f"{r['false_per_hour']:.2f}",r['episodes'],r['unscored_episodes']])
    person_rows=[]
    for p in ['4','7','9']:
        a=event['CAM10_LR_b5']['human_known_positive']['by_person'][p]
        b=event['CAM43_LR_b5']['human_known_positive']['by_person'][p]
        person_rows.append([p,a['events'],a['hits'],b['hits']])
    helper_rows=[]
    for a,label in [('CAM10_TREE','Không học nhãn quan sát phụ'),('AUX_O_TREE','Học mức O'),
        ('AUX_NOTES_TREE','Học nhận xét buồn ngủ mới nhất'),('AUX_ALL_TREE','Học cả O và nhận xét'),
        ('SH_ALL_TREE','Đối chứng: xáo đáp án các nhãn phụ')]:
        helper_rows.append([label,*cm(aux[a]['all'])])
    d=load(OUT/'human/O_ge1_lead30.npz')
    coverage=[]
    for field,label in [('EYE','Mắt gần đây'),('EEG','EEG'),('EOG','EOG'),('EMG','EMG'),('ECG','ECG'),('PVT','PVT'),('KSS','KSS')]:
        coverage.append([label,int(np.isfinite(d[field]).all(axis=1).sum()),len(d['y'])])
    gap_rows=[];gap_csv=[]
    gap_results=read(OUT/'alarm_gap_sensitivity.json')
    for name,data in gap_results.items():
        for arm,policies in data['methods'].items():
            for policy,m in policies.items():
                r=m['reference'];h=m['human_known_positive']
                gap_csv.append(dict(group=name,method=arm,alarm_policy=policy,threshold_refit=False,
                    human_hits=h['hits'],human_events=h['events'],reference_hits=r['hits'],reference_events=r['events'],
                    false_per_proxy_negative_hour=r['false_per_hour'],alarm_episodes=r['episodes'],unscored=r['unscored_episodes']))
                if name=='hybrid5_30' and arm in ['CAM10_LR','CAM43_LR']:
                    gap_rows.append([arm,policy,f"{h['hits']}/{h['events']}",r['episodes'],r['false_alarms']])
    with (OUT/'alarm_gap_comparisons.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(gap_csv[0]));w.writeheader();w.writerows(gap_csv)
    replacements={
        '@@TEACHERS@@':table(['Cùng trò cây, cùng 217 cửa sổ','Bắt chậm / 47','Báo sai / 170','Δ BA, điểm %','Khoảng 95% của Δ'],teacher_rows),
        '@@HUMAN@@':table(['Đích tương lai','Mô hình camera 10','Bắt dương','Báo sai','BA gộp','BA cân theo người'],human_rows),
        '@@EVENTS@@':table(['Đích','Mô hình','Bắt tham chiếu hỗn hợp','Bắt nhãn người đủ điều kiện','Báo / giờ âm máy','Tổng đợt báo','Đợt chưa chấm được'],evt_rows),
        '@@PEOPLE@@':table(['Người','Sự kiện người đủ điều kiện','Camera 10 bắt','Camera 43 bắt'],person_rows),
        '@@HELPERS@@':table(['Cùng trò cây, cùng 422 cửa sổ','Bắt chậm / 95','Báo sai / 327','BA gộp','BA cân theo người'],helper_rows),
        '@@COVERAGE@@':table(['Nguồn','Số hàng đủ toàn bộ đầu vào','Tổng hàng'],coverage),
        '@@GAPS@@':table(['Mô hình','Quy tắc gộp','Bắt nhãn người','Tổng đợt báo','Báo trên vùng âm máy'],gap_rows),
        '@@GROUPS@@':str(len(counts)),'@@ARMS@@':str(sum(counts.values())),'@@ROWS@@':str(nrows),
        '@@VERIFY_SOURCES@@':str(verification['source_hashes_rechecked']),
        '@@CAUSAL@@':str(verification['final_causal_checks'])}
    report=(Path(__file__).parent/'report_template.txt').read_text(encoding='utf-8')
    for key,value in replacements.items():report=report.replace(key,value)
    assert '@@' not in report
    (OUT/'BAO_CAO_KET_QUA.md').write_text(report,encoding='utf-8')
    (OUT/'BAO_CAO_KET_QUA.txt').write_text(report,encoding='utf-8-sig')
    summary=dict(status='completed_exploratory',groups=len(counts),model_group_comparisons=sum(counts.values()),
        notes_latest_total=102,human_eye_events=44,human_long_events=30,recent_approximate_short_blinks=30,
        key_long_event=dict(camera10=3,camera43=10,eligible_human_events=28,all_improvement_person4=True,
            false_per_proxy_negative_hour=event['CAM43_LR_b5']['reference']['false_per_hour'],
            lead_median_s=event['CAM43_LR_b5']['human_known_positive']['lead_median']),
        alarm_policy_sensitivity=dict(camera43_bridge3s_human_hits=7,camera43_merge10s_human_hits=6,
            camera10_bridge3s_human_hits=0,camera10_merge10s_human_hits=0,events=28,thresholds_refitted=False),
        teacher_benefit='not established by tested configurations',
        human_note_transfer_to_pvt=dict(baseline_tp=53,notes_tp=51,negative327_fp_both=66),
        deployment_or_new_people_confirmation=False,independent_agents_completed=0)
    dump(OUT/'final_summary.json',summary)
    packages={}
    for name in ['numpy','scipy','scikit-learn','matplotlib','pyedflib']:
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    files=list(Path(__file__).parent.glob('*.py'))+[Path(__file__).parent/'report_template.txt']
    files+=list((POC/'tools/forecast120_research').glob('*.py'))
    source_hashes={}
    for p in [OUT/'annotation_inventory.json',OUT/'recent_blink_mapping.json',
        OUT/'human/feature_audit.json',OUT/'events/feature_audit.json',OUT/'events_cameraonly/feature_audit.json']:
        source_hashes.update(read(p).get('source_hashes',{}))
    audit_files=sorted(OUT.glob('**/protocol.json'))+sorted(OUT.glob('**/*_protocol.json'))
    outputs=sorted(OUT.glob('**/results.json'))+sorted(OUT.glob('**/predictions.npz'))+audit_files
    for name in ['BAO_CAO_KET_QUA.md','all_comparisons.csv','teacher_pvt_reference.csv','final_summary.json',
        'verification.json','frequent_blink_note_audit.json','note_usage_audit.json','event_sensitivity.json',
        'event_person_supplement.json','ket_qua_tong_hop.png','ket_qua_tong_hop.svg','dien_bien_bon_phien.png']:
        outputs.append(OUT/name)
    outputs.extend([OUT/'alarm_gap_sensitivity.json',OUT/'alarm_gap_comparisons.csv'])
    manifest=dict(generated_utc=datetime.now(timezone.utc).isoformat(),python=sys.version,
        executable=sys.executable,platform=platform.platform(),packages=packages,
        code={str(p):sha(p) for p in files},original_source_hashes=source_hashes,
        outputs={str(p.relative_to(OUT)):sha(p) for p in outputs},
        retained_personal_reference=str(POC/'outputs/kss_rolling_runtime_20261209_run01/references.json'),
        reference_hash_at_finalization=sha(POC/'outputs/kss_rolling_runtime_20261209_run01/references.json'),
        limits=['No full video-to-feature runtime measured','No external agent review completed','No independent new-person validation'],
        no_original_label_or_main_model_overwrite=True)
    dump(OUT/'code_and_runtime_manifest.json',manifest)
    print('REPORT COMPLETE',len(counts),'groups',sum(counts.values()),'model-group comparisons',nrows,'rows',flush=True)


if __name__=='__main__':main()
