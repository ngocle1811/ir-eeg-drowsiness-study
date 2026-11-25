"""Bounded paired image-detail comparisons on already reviewed clips. No provider calls."""
import re
from .storage import require,digest,sha,now
from .core import ACTIVE,ACCEPTED
from .transforms import transform_clip


def variants_for(x):
    if 'variants' not in x:
        scales=x.get('scales',[])
        require(len(scales)==2 and len(set(scales))==2 and all(type(s) in {float,int} and .05<=s<1 for s in scales),'Chọn hai tỷ lệ giảm khác nhau trong khoảng 0,05 đến dưới 1.')
        return [dict(scenario_id='Q10',parameters=dict(scale=s,seed=0)) for s in scales]
    require('scales' not in x,'Chọn variants hoặc scales, không dùng đồng thời.')
    variants=x['variants'];require(type(variants) is list and len(variants)==2,'Mỗi lô chỉ có hai phép biến đổi cho cặp nguồn.')
    result=[]
    for v in variants:
        require(set(v)=={'scenario_id','parameters'},'Sai trường phép biến đổi.')
        scenario=v['scenario_id'];p=dict(v['parameters'])
        require(type(p.get('seed',0)) is int and 0<=p.get('seed',0)<2**31,'Mã khởi tạo rung cần số nguyên không âm.')
        p.setdefault('seed',0)
        if scenario=='Q08':
            require(set(p)=={'max_translation_px','seed'} and type(p['max_translation_px']) is int and 1<=p['max_translation_px']<=32,'Biên rung phải từ 1 đến 32 điểm ảnh.')
        elif scenario=='I04':
            require(set(p)=={'drop_every','seed'} and type(p['drop_every']) is int and 2<=p['drop_every']<=120,'Khoảng bỏ khung cần số nguyên từ 2 đến 120.')
        elif scenario=='Q10':
            require(set(p)=={'scale','seed'} and type(p['scale']) in {float,int} and .05<=p['scale']<1,'Tỷ lệ giảm chi tiết không hợp lệ.')
        else:require(False,'Chỉ Q08, Q10 hoặc I04 được biến đổi cục bộ.')
        result.append(dict(scenario_id=scenario,parameters=p))
    require(len({digest(v) for v in result})==2,'Hai phép biến đổi phải khác nhau.')
    return result


def prepare(w,x):
    require(re.fullmatch(r'[A-Za-z0-9_-]{1,60}',x['id']),'Mã so sánh cục bộ không hợp lệ.')
    require(not any(a['state'] in ACTIVE for a in w.store.all('attempt')),'Còn video đang gửi; chờ đối soát trước.')
    parents=x.get('parent_clip_ids',[]);variants=variants_for(x)
    require(len(parents)==2 and len(set(parents))==2,'Chọn đúng hai clip nguồn riêng cho cùng phép biến đổi.')
    existing=next((b for b in w.store.all('local_review_batch') if b['id']==x['id']),None)
    if existing:require(existing['input_hash']==digest(x),'Mã lô đã được dùng với nội dung khác.')
    sources=[];reviews=[]
    for cid in parents:
        c=w.store.get('clip',cid);r=w.store.get('review',cid)
        require(c['technical']['passed'] and (c['synthetic'] or c['fixture']) and sha(c['path'])==c['sha256'],'Clip nguồn đã đổi hoặc không hợp lệ.')
        require(r['reviewer_type']=='human' and r['decision'] in ACCEPTED and r['viewed'] and r['confirmed'] and
            r['task_eligibility'].get('eyes')=='eligible' and not r.get('severe_artifacts'),'Cần hai clip đã được người thật xác nhận vùng mắt dùng được.')
        w.check_sources(c['source_ids']);sources.append(c);reviews.append(r)
    if existing is None:
        existing=w.store.put('local_review_batch',dict(id=x['id'],input_hash=digest(x),parent_clip_ids=parents,
            scales=x.get('scales',[]),variants=variants,clip_ids=[],items=[],parent_review_snapshots=reviews,status='preparing',
            created_at=now(),provider_calls=0,charged_credits=0,new_independent_subjects=False),0)
    for variant in variants:
        for parent in sources:
            def same(i):
                parameters=i.get('parameters',dict(scale=i.get('scale'),seed=0))
                return i['parent_clip_id']==parent['id'] and i.get('scenario_id','Q10')==variant['scenario_id'] and parameters==variant['parameters']
            if any(same(i) for i in existing['items']):continue
            c=transform_clip(w,dict(clip_id=parent['id'],**variant))
            c.update(local_review_batch_id=x['id'],new_independent_real_subject=False)
            if parent.get('requested_persona_id'):c.update(requested_persona_id=parent['requested_persona_id'],identity_consistency=parent.get('identity_consistency','unverified'))
            w.store.put('clip',c,c['version'])
            item=dict(clip_id=c['id'],parent_clip_id=parent['id'],**variant)
            if variant['scenario_id']=='Q10':item['scale']=variant['parameters']['scale']
            existing['clip_ids'].append(c['id']);existing['items'].append(item)
            existing=w.store.put('local_review_batch',existing,existing['version'])
    existing['status']='review_pending'
    return w.store.put('local_review_batch',existing,existing['version'])
