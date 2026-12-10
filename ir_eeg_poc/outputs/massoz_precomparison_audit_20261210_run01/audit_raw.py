"""Inspect locked cases; never fit a model or alter a source file."""
import sys
sys.dont_write_bytecode=True
from audit_ab import *
import ast,datetime,math
import cv2,pyedflib
from PIL import Image,ImageDraw
from types import SimpleNamespace
DATA=POC/'data/DROZY'
BASE=POC/'outputs/camera_eeg_target_study_20261125_run01'
EYE=POC/'outputs/brow_mouth_eye_forecast_20261206_run01'
def funcs(path,names,ns):
    tree=ast.parse(path.read_text(encoding='utf-8-sig'))
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
    return SimpleNamespace(**ns)
parser=funcs(BASE/'code/s0_run_audit.py',['parse_pvt_dt','parse_pvt_file','nearest_indices'],dict(datetime=datetime,Counter=Counter,np=np))
syncfun=funcs(BASE/'code/s0_verify_sync.py',['find_rising_crossings','find_falling_crossings'],dict(np=np))
eye=funcs(EYE/'code/build_dataset.py',['eye_series','summaries','coverage'],dict(np=np))
grid=(np.arange(96,dtype=np.float32)+.5)/96-.5
gx,gy=np.meshgrid(grid,grid)
cropper=funcs(EYE/'code/extract_resnet_eyes.py',['eye_crop'],dict(np=np,math=math,cv2=cv2,GRID_X=gx,GRID_Y=gy))
def rows(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
    cases=read(OUT/'B_selection_locked.json')['cases']
    d=load(OLD/'common217.npz')
    evrows=rows(BASE/'s0_dev_rt_events.csv')
    synch={r['key']:r for r in rows(BASE/'sync_audit.csv')}
    sources={};case_results=[];rt_results=[];frame_results=[];sheets=[]
    media=OUT/'media';media.mkdir(exist_ok=True)
    for key in sorted(set(c['key'] for c in cases)):
        selected=[c for c in cases if c['key']==key]
        video=DATA/'videos_i8'/f'{key}.mp4'
        tsfile=DATA/'timestamps'/f'{key}.txt'
        tracefile=POC/'outputs/fullface_eeg_distill_v2_20261126_run01/p1_fullface/traces'/f'{key}.npz'
        ecfile=EYE/'eye_cache'/f'{key}.npz'
        rawfile=DATA/'pvt-rt'/f'{key}.csv'
        edffile=DATA/'psg'/f'{key}.edf'
        for path in [video,tsfile,tracefile,ecfile,rawfile,edffile]:
            sources[str(path)]=sha(path)
        dump('B_source_hashes_before.json',sources)
        meta=read(EYE/'eye_cache'/f'{key}.json')
        for value in meta['inputs'].values():assert sha(POC/value['path'])==value['sha256']
        assert sha(ecfile)==meta['cache_sha256']
        ts=np.loadtxt(tsfile)[:,-1]/1000
        ec=load(ecfile);tr=load(tracefile);es=eye.eye_series(ec)
        np.testing.assert_array_equal(ec['t'],ts[ec['frame_index']])
        trace_index={int(f):i for i,f in enumerate(tr['frame_index'])}
        _,events,anomalies=parser.parse_pvt_file(rawfile)
        valid=[e for e in events if e['valid']]
        cached=[r for r in evrows if r['key']==key]
        with pyedflib.EdfReader(str(edffile)) as reader:
            labels=reader.getSignalLabels()
            cs=reader.readSignal(labels.index('Cam-Sync')); fs=reader.getSampleFrequency(labels.index('Cam-Sync'))
            ce=(np.flatnonzero(np.diff(cs>0)!=0)+1)/fs
            ps=reader.readSignal(labels.index('PVT')); pfs=reader.getSampleFrequency(labels.index('PVT'))
            se=syncfun.find_rising_crossings(ps,pfs,2000.)
            re=syncfun.find_falling_crossings(ps,pfs,-1000.)
            duration=reader.getFileDuration()
        capture=cv2.VideoCapture(str(video))
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT))==len(ts)
        for case in selected:
            t=case['t'];i=case['index'];sid=case['sample_id']
            future=[e for e in valid if e['stim_s']>=t+30 and e['resp_s']<t+60 and e['rt_s']>=.1]
            past=[e for e in valid if e['stim_s']>=t-60 and e['resp_s']<t and e['rt_s']>=.1]
            cf=[r for r in cached if float(r['stim_s'])>=t+30 and float(r['resp_s'])<t+60 and float(r['local_rt'])>=.1]
            a=np.array([[e['stim_s'],e['resp_s'],e['rt_s']] for e in future])
            b=np.array([[float(r[k]) for k in ('stim_s','resp_s','local_rt')] for r in cf])
            np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)
            assert len(future)>=3 and int(a[:,2].mean()>=.45)==case['label']
            assert np.isclose(a[:,2].mean(),d['mean_rt'][i],atol=1e-10)
            assert np.isclose(np.mean([e['rt_s'] for e in past]),d['PVT'][i,0],atol=1e-7)
            for e in future:
                stim_edge=float(se[parser.nearest_indices(se,np.array([e['stim_s']]))[0]])
                resp_edge=float(re[parser.nearest_indices(re,np.array([e['resp_s']]))[0]])
                rt_results.append(dict(sample_id=sid,raw_row=e['idx'],stim_s=e['stim_s'],resp_s=e['resp_s'],rt_ms=1000*e['rt_s'],stim_edf_s=stim_edge,resp_edf_s=resp_edge,stim_delta_ms=1000*(stim_edge-e['stim_s']),resp_delta_ms=1000*(resp_edge-e['resp_s'])))
            empty=dict(t=np.array([]),valid=np.array([],bool),brow=np.array([]),mar=np.array([]))
            e6=eye.summaries(empty,es,t-60,t,0)[4:].astype(np.float32)
            np.testing.assert_array_equal(e6,d['EYE6'][i])
            em=np.flatnonzero((ec['t']>=t-60)&(ec['t']<t)&ec['valid'])
            order=em[np.argsort(ec['p_pair'][em],kind='stable')]
            picks=[order[0],order[len(order)//2],order[-1]]
            panel=Image.new('RGB',(960,350),'white');draw=ImageDraw.Draw(panel)
            draw.text((10,5),sid+' | 3 selected frames, machine inspection only',fill='black')
            for j,ei in enumerate(picks):
                frame=int(ec['frame_index'][ei]);source=float(ec['t'][ei])
                capture.set(cv2.CAP_PROP_POS_FRAMES,frame)
                ok,im=capture.read()
                assert ok and round(capture.get(cv2.CAP_PROP_POS_FRAMES))==frame+1
                gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
                li=trace_index[frame];points=tr['landmarks_68'][li]
                assert tr['source_s'][li]==source
                cropL=cropper.eye_crop(gray,points[42:48].astype(np.float32))
                cropR=cropper.eye_crop(gray,points[36:42].astype(np.float32))
                assert cropL is not None and cropR is not None
                name=f'{sid}_{j+1}_f{frame}'
                cv2.imwrite(str(media/(name+'_source.png')),im)
                cv2.imwrite(str(media/(name+'_L.png')),cropL)
                cv2.imwrite(str(media/(name+'_R.png')),cropR)
                full=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));full.thumbnail((300,195))
                panel.paste(full,(j*320,40));panel.paste(Image.fromarray(cropL).convert('RGB'),(j*320+35,240));panel.paste(Image.fromarray(cropR).convert('RGB'),(j*320+150,240))
                draw.text((j*320+10,23),f'#{j+1} source={source:.3f}s frame={frame}',fill='black')
                delta=1000*(ce[parser.nearest_indices(ce,np.array([source]))[0]]-source)
                frame_results.append(dict(sample_id=sid,slot=j+1,frame_index=frame,source_s=source,decoder_position_after_read=int(capture.get(cv2.CAP_PROP_POS_FRAMES)),cam_sync_delta_ms=float(delta),p_left=float(ec['p_left'][ei]),p_right=float(ec['p_right'][ei]),p_pair=float(ec['p_pair'][ei]),source_png='media/'+name+'_source.png',L_png='media/'+name+'_L.png',R_png='media/'+name+'_R.png'))
            panel.save(media/(sid+'_observe_first.png'))
            sheets.append((sid,panel.copy()))
            q=a[:,2];loo=(q.sum()-q)/(len(q)-1)
            related=[r for r in rt_results if r['sample_id']==sid]
            offset=float(synch[key]['cam_med_ms'])/1000
            result=dict(**case,n_future=len(future),rt_ms=(q*1000).tolist(),mean_rt_ms=float(q.mean()*1000),loo_min_ms=float(loo.min()*1000),loo_max_ms=float(loo.max()*1000),loo_remains_at_least_three=bool(len(q)-1>=3),raw_rt_equal_cached=True,label_matches=True,eye6_equal=True,eye6=e6.tolist(),camera36=d['X36'][i].tolist(),eye_coverage=eye.coverage(ec['t'],ec['valid'],t-60,t,.25),source_dt_median_ms=float(np.median(np.diff(ts))*1000),eye_dt_median_ms=float(np.median(np.diff(ec['t']))*1000),future_stim_max_abs_error_ms=max(abs(r['stim_delta_ms']) for r in related),future_resp_max_abs_error_ms=max(abs(r['resp_delta_ms']) for r in related),eeg_past30_start_s=t-30+offset,eeg_past30_end_s=t+offset,edf_duration_s=duration,eeg_window_in_bounds=bool(0<=t-30+offset<t+offset<=duration),raw_pvt_parser_flags=anomalies,reviewer_type='machine',human_confirmed=False)
            case_results.append(result)
        capture.release()
        print('Raw checked:',key,flush=True)
    sheets.sort(key=lambda x:next(c['index'] for c in cases if c['sample_id']==x[0]))
    for j in range(4):
        page=Image.new('RGB',(960,1400),'white')
        for k,(_,im) in enumerate(sheets[j*4:(j+1)*4]):page.paste(im,(0,k*350))
        page.save(media/f'observe_page_{j+1}.png')
    dump('B_raw_case_results.json',case_results)
    csvout('B_reactions.csv',rt_results);csvout('B_frames.csv',frame_results)
    csvout('B_raw_summary.csv',[{k:v for k,v in r.items() if not isinstance(v,(list,dict))} for r in case_results])
    prior=rows(BASE/'s2_eye_audit/human_review_pack/clip_manifest.csv')
    overlap=[]
    for case in cases:
        for clip in prior:
            if clip['key']==case['key'] and float(clip['start_s'])<case['t'] and float(clip['end_s'])>case['t']-60:
                overlap.append(dict(sample_id=case['sample_id'],clip_id=clip['clip_id'],crops_image=clip['crops_image'],status='available diagnostic pack; no human confirmation assumed'))
    csvout('B_prior_pack_overlap.csv',overlap)
    dump('B_raw_verification.json',dict(cases=len(cases),people=len(set(c['person'] for c in cases)),frames=len(frame_results),responses=len(rt_results),all_raw_labels_match=True,all_eye6_match=True,source_frame_timestamp_exact=True,existing_camera30_prefix_checks_reused=217,training_executed=False,visual_review_pending=True))
    print(json.dumps(dict(cases=len(cases),frames=len(frame_results),responses=len(rt_results),prior_pack_overlap=len(overlap))))
if __name__=='__main__':main()
