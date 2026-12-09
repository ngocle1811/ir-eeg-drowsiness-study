from feature_engine import *


def main():
    assert not (OUT/'rolling_dataset.npz').exists(), 'Refuse dataset overwrite'
    assert read(OUT/'extraction_manifest.json')['status'] == 'complete'
    historical=load(PREFIX/'state_dataset.npz')
    oldrefs=read(PREFIX/'data_checks.json')['refs']
    keys=read(OUT/'protocol.json')['sessions']
    raws={k:load(OUT/'raw'/f'{k}.npz') for k in keys}
    table=np.loadtxt(E.DROZY/'KSS.txt',dtype=int)
    refs={}
    for u in sorted({int(k.split('-')[0]) for k in keys}):
        key=min((k for k in keys if int(k.split('-')[0])==u),key=lambda k:int(k.split('-')[1]))
        ref=reference_from(raws[key],180)
        assert ref is not None
        np.testing.assert_array_equal(ref['baseline'],oldrefs[str(u)]['baseline'])
        assert ref['ready_s']==oldrefs[str(u)]['ready_s']
        refs[u]=dict(key=key,**ref)
    records=[];details=[];causal=[];matches=0;formula_matches=0
    for key,raw in raws.items():
        u,test=map(int,key.split('-'));ref=refs[u];retained=key!=ref['key']
        for end in range(120,601,30):
            result=rolling_vector(raw,end,ref,retained)
            if end==120:
                legacy=K.prefix(raw,120)
                ix=np.flatnonzero((historical['key']==key)&(historical['t']==120))
                np.testing.assert_array_equal(legacy['X'].mean(0)-ref['baseline'],historical['enrolled10'][ix[0]])
                formula_matches+=1
            if end in (120,150,300,600):
                short=raw_prefix(raw,end)
                other=rolling_vector(short,end,ref,retained)
                poison={k:v.copy() for k,v in raw.items()}
                future=raw['t']>=end
                for name in ('pts','box','mar_pfld'):poison[name][future]=1e8
                poison['face'][future]=False
                poisoned=rolling_vector(poison,end,ref,retained)
                for check in (other,poisoned):
                    assert result['available']==check['available']
                    if result['available']:np.testing.assert_array_equal(result['x'],check['x'])
                causal.append(dict(key=key,t=end,available=result['available'],truncation=True,future_poison=True))
            if end==120 and result['available']:
                ix=np.flatnonzero((historical['key']==key)&(historical['t']==120))
                assert len(ix)==1
                np.testing.assert_array_equal(result['x'],historical['enrolled10'][ix[0]])
                matches+=1
            records.append(dict(key=key,subject=u,test=test,t=end,kss=int(table[u-1,test-1]),
                y=int(table[u-1,test-1]>=6),available=result['available'],
                x=result.get('x',np.full(10,np.nan)),retained_reference=retained,
                reason=result['reason']))
            details.append(dict(key=key,t=end,**{k:v for k,v in result.items() if k not in ('x','absolute10')}))
    dataset={k:np.asarray([r[k] for r in records]) for k in records[0]}
    np.savez_compressed(OUT/'rolling_dataset.npz',**dataset,feature_names=np.asarray(K.NAMES))
    dump(OUT/'rolling_details.json',details)
    dump(OUT/'references.json',refs)
    dump(OUT/'data_checks.json',dict(status='passed',records=len(records),
        available=int(dataset['available'].sum()),first120_exact_matches=matches,
        first120_legacy_formula_matches=formula_matches,
        quality=QUALITY,causal_checks=causal,dataset_sha=sha(OUT/'rolling_dataset.npz'),
        source_hashes={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')}))
    dump(OUT/'status.json',dict(status='running',stage='features_complete'))
    print('FEATURES',len(records),'available',dataset['available'].sum(),'first120 matches',matches,flush=True)


if __name__=='__main__':main()
