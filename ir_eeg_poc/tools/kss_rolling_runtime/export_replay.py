"""Export heldout predictions and a frame-accurate media/PVT clock mapping."""
from common_runtime import *
import av


def clock_map(key):
    mod=E.original_module()
    ts=np.loadtxt(E.DROZY/'timestamps'/f'{key}.txt')
    t0=mod.pvt_t0(key)
    source=[(mod.ts_to_dt(r)-t0).total_seconds() for r in ts]
    with av.open(str(E.DROZY/'videos_i8'/f'{key}.mp4')) as container:
        stream=container.streams.video[0]
        pts=sorted(float(p.pts*p.time_base) for p in container.demux(stream) if p.pts is not None)
        assert len(pts)==len(source)==stream.frames,(key,'media packet/frame/timestamp mismatch')
        assert stream.start_time in (None,0),(key,'nonzero media start requires explicit handling')
        fps=float(stream.average_rate)
    assert np.all(np.diff(pts)>0) and np.all(np.diff(source)>0)
    # Equal counts plus constant PTS spacing establish a one-frame packet mapping.
    np.testing.assert_allclose(np.diff(pts),1/fps,atol=1e-4,rtol=0)
    return dict(media_s=pts,source_s=source,fps=fps,frames=len(pts),
                audit='packet/frame/timestamp counts agree; constant video PTS spacing verified')


def main():
    d=load(OUT/'rolling_dataset.npz');z=load(OUT/'scores.npz');result=read(OUT/'results.json')
    pvt=load(POC/'outputs/recall_ba_20261206_run02/followup_scores.npz')
    manifest={r['sample_id']:r for r in read(POC/'outputs/brow_mouth_eye_forecast_20261206_run01/sample_manifest.json')}
    sessions={};dest=OUT/'replay';dest.mkdir(exist_ok=True)
    for key in np.unique(d['key']):
        ix=np.flatnonzero(d['key']==key);rows=[]
        for i in ix:
            row=dict(t=int(d['t'][i]),available=bool(d['available'][i]),reason=str(d['reason'][i]),
                     input_start=int(d['t'][i]-120),input_end=int(d['t'][i]))
            if row['available']:
                for arm in ('frozen','rolling'):
                    row[arm]=dict(score=float(z[arm+'_p'][i]),threshold=float(z[arm+'_cut'][i]),
                                  high=bool(z[arm+'_p'][i]>=z[arm+'_cut'][i]))
            rows.append(row)
        future=[]
        for i in np.flatnonzero(pvt['keys']==key):
            m=manifest[str(pvt['sample_ids'][i])]
            assert m['key']==key and m['t']==pvt['t'][i] and m['y']==pvt['y'][i]
            future.append(dict(t=int(m['t']),input_start=m['input_start'],input_end=m['input_end'],
                target_start=m['label_start'],target_end=m['label_end'],sample_id=m['sample_id'],
                score=float(pvt['F_MEAN_probability'][i]),threshold=float(pvt['F_MEAN_ba_threshold'][i]),
                high=bool(pvt['F_MEAN_ba_prediction'][i]),
                answer=dict(mean_rt_ms=m['mean_future_rt_s']*1000,slow=bool(m['y']),n=m['n_label_responses'])))
        clock=clock_map(str(key))
        dump(dest/f'{key}.json',dict(key=str(key),kss=int(d['kss'][ix[0]]),
            retained_reference=bool(d['retained_reference'][ix[0]]),
            kss_rows=rows,pvt_rows=future,clock=clock,
            models='person-heldout KSS; archived person-heldout F_MEAN; no all-person export scores'))
        sessions[str(key)]=dict(kss=int(d['kss'][ix[0]]),pvt_forecasts=len(future),
                                last_source_s=clock['source_s'][-1],frames=clock['frames'])
    dump(dest/'index.json',dict(sessions=sessions,candidate_gate_passed=result['gate_passed'],
                               default_arm='frozen',evaluation='exploratory_prior_development_exposure'))
    print('REPLAY',len(sessions),'sessions; PVT',sum(r['pvt_forecasts'] for r in sessions.values()),flush=True)


if __name__=='__main__':main()
