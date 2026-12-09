"""Test real frame extraction equivalence without opening a webcam."""
from live_runtime import *
from export_replay import clock_map


def main():
    raw=load(PREFIX/'raw/1-1.npz')
    ref=reference_from(raw,120)
    a=rolling_vector(raw,120,ref)
    assert a['available']
    hist=load(PREFIX/'state_dataset.npz')
    i=np.flatnonzero((hist['key']=='1-1')&(hist['t']==120))[0]
    np.testing.assert_array_equal(a['x'],hist['enrolled10'][i])
    assert not rolling_vector(raw,119.99,ref)['available']
    assert not rolling_vector(raw,120,None)['available']
    assert not rolling_vector(raw,120,dict(baseline=ref['baseline'],ready_s=150))['available']
    noface={k:v.copy() for k,v in raw.items()};noface['face'][:]=False
    assert not rolling_vector(noface,120,ref)['available']
    keep=~((raw['t']>=80)&(raw['t']<90))
    missing={k:(v[keep] if v.ndim and len(v)==len(keep) else v) for k,v in raw.items()}
    assert not rolling_vector(missing,120,ref)['available']
    poisoned={k:v.copy() for k,v in raw.items()}
    for k in ('pts','box','mar_pfld'):poisoned[k][raw['t']>=120]=1e8
    np.testing.assert_array_equal(rolling_vector(poisoned,120,ref)['x'],a['x'])
    extractor=FrameExtractor();cap=cv2.VideoCapture(str(E.DROZY/'videos_i8/1-1.mp4'))
    sample=0;frame=-1;timings=[]
    try:
        while sample<60:
            assert cap.grab();frame+=1
            if frame!=raw['frame'][sample]:continue
            ok,pixels=cap.retrieve();assert ok
            begin=time.perf_counter()
            row,_=extractor.sample(pixels,float(raw['t'][sample]),sample)
            timings.append((time.perf_counter()-begin)*1000)
            for name in ('t','det_run','face','score','box','pts','mar_pfld'):
                np.testing.assert_array_equal(row[name],raw[name][sample],err_msg=name)
            sample+=1
    finally:cap.release()
    clock=clock_map('1-1')
    np.testing.assert_array_equal(np.asarray(clock['source_s'])[raw['frame']],raw['t'])
    live=LiveSession();assert not live.snapshot()['running'] and live.thread is None
    dump(OUT/'runtime_smoke.json',dict(status='passed',first120_exact_features=True,
        unknown_scenarios=5,future_poison=True,live_extractor_exact_frame_matches=sample,
        frame_media_clock_source_match=True,camera_opened=False,
        extraction_ms=dict(median=float(np.median(timings)),p95=float(np.percentile(timings,95))),
        limitation='Recorded IR frames; not a physical visible-light webcam or long-duration latency test.'))
    print('RUNTIME SMOKE PASSED',sample,'real frame matches; no camera opened',flush=True)


if __name__=='__main__':main()
