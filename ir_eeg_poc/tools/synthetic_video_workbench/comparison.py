"""So hai luồng trên cùng nguồn; nhãn nội dung và xác nhận đầu vào tách riêng.

Các kind mới dùng nguyên Store/version/history/transaction của workbench.
Không suy nhãn từ prompt, không chạy nhà cung cấp, không thay quyết định cũ.
"""
import math
from pathlib import Path

from .storage import require, digest, sha, now, ident, write, read

BRANCHES = ('image', 'coordinates')


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def frame_digest(frames):
    # Moving a verified PNG into the live asset root does not change its pixels.
    normalized=[]
    for row in frames:
        item=dict(row)
        if 'input_images' in item:
            item['input_images']=[{k:v for k,v in img.items() if k!='path'} for img in item['input_images']]
        normalized.append(item)
    return digest(normalized)


def pipeline_digest(spec):
    normalized=dict(spec)
    for key in ('landmark_schema_evidence','phong_equivalence_evidence'):
        if isinstance(normalized.get(key),dict):
            normalized[key]={k:v for k,v in normalized[key].items() if k!='path'}
    return digest(normalized)


def scope_check(clip, scope):
    require(isinstance(scope, dict), 'Cần phạm vi khung hoặc đoạn đã xem.')
    frames = scope.get('frame_indices', [])
    intervals = scope.get('intervals', [])
    require(frames or intervals, 'Chưa ghi phạm vi đã xem.')
    require(all(isinstance(i, int) and 0 <= i < clip['technical']['decoded_frames'] for i in frames), 'Khung nằm ngoài video.')
    for span in intervals:
        a, b = span['start'], span['end']
        require(finite(a) and finite(b) and 0 <= a < b <= clip['technical']['duration_s'] + 1e-6, 'Đoạn nằm ngoài video.')
        require(not any(g['start'] - clip['technical']['first_pts'] < b and g['end'] - clip['technical']['first_pts'] > a for g in clip['technical'].get('gaps', [])), 'Chia đoạn tại khoảng mất ảnh.')


class Comparison:
    def __init__(self, workbench):
        self.w = workbench
        self.s = workbench.store

    def pipeline(self, x):
        spec = x['spec']
        require(spec.get('branch') in BRANCHES and spec.get('pipeline_version') and spec.get('crop_version'), 'Cần luồng, phiên bản xử lý và phiên bản cắt.')
        require(spec.get('model_sha256') and len(spec['model_sha256']) == 64, 'Cần SHA-256 của mô hình thực.')
        require(spec.get('preprocessing') and spec.get('eye_order'), 'Cần chuẩn bị ảnh và thứ tự mắt.')
        if x.get('model_path'):
            require(sha(self.w.allowed(x['model_path'])) == spec['model_sha256'], 'Tệp mô hình không khớp hash.')
        if spec.get('configuration_status'):
            require(spec['configuration_status'] in {'model_received','reference','desktop_checked','phong_verified'}, 'Sai mức kiểm cấu hình.')
            require(spec.get('preprocessing_sha256') == digest(spec['preprocessing']), 'Mã băm chuẩn bị ảnh không khớp.')
            require(spec.get('usage_scope') and spec.get('equivalence_status') in {'unverified_esp','verified_phong'}, 'Cần phạm vi dùng và trạng thái đối chiếu ESP.')
            if spec['configuration_status'] == 'phong_verified' or spec['equivalence_status'] == 'verified_phong':
                evidence=spec.get('phong_equivalence_evidence')
                require(isinstance(evidence,dict) and evidence.get('path') and evidence.get('sha256') and evidence.get('source')=='Phong', 'Đối chiếu Phong cần tệp bằng chứng thực và nguồn Phong.')
                require(sha(self.w.allowed(evidence['path']))==evidence['sha256'], 'Bằng chứng đối chiếu Phong đã đổi.')
            if spec.get('landmark_schema_evidence'):
                evidence=spec['landmark_schema_evidence']
                require(evidence.get('path') and evidence.get('sha256') and sha(self.w.allowed(evidence['path']))==evidence['sha256'], 'Căn cứ sơ đồ điểm thiếu hoặc đã đổi.')
        pid = 'pipeline_' + pipeline_digest(spec)[:24]
        with self.s.connect(True) as db:
            previous = next((r for r in self.s.all('pipeline', db) if r['id'] == pid), None)
            if previous:
                return previous
            return self.s.put('pipeline', dict(id=pid, spec=spec, model_path=x.get('model_path'), provenance=x.get('provenance', 'unknown')), 0, db)

    def annotate(self, x):
        """Nháp không cần mốc; nhãn mắt rõ chỉ khi người thật xác nhận phạm vi."""
        with self.s.connect(True) as db:
            c = self.s.get('clip', x['clip_id'], db)
            require(x.get('reviewer_id', '').strip(), 'Cần tên người nhận xét.')
            require(x.get('reviewer_type') in {'human', 'codex_assisted', 'machine'}, 'Sai loại người nhận xét.')
            labels = x.get('eye_labels', [])
            for label in labels:
                scope_check(c, dict(intervals=[label]))
                require(label.get('state') in {'open', 'closed', 'unknown'}, 'Sai trạng thái cặp mắt.')
                require(label.get('visibility','unknown') in {'visible','partially_visible','occluded','unknown'}, 'Sai độ nhìn rõ cặp mắt.')
            confirmed = bool(x.get('confirmed'))
            require(not confirmed or (x['reviewer_type'] == 'human' and x.get('viewed') and labels), 'Xác nhận nhãn cần người thật xem và có đoạn mắt cụ thể.')
            r = dict(id=c['id'], clip_id=c['id'], clip_sha256=c['sha256'], note=x.get('note', ''),
                     reviewer_id=x['reviewer_id'], reviewer_type=x['reviewer_type'], viewed=bool(x.get('viewed')),
                     confirmed=confirmed, eye_labels=labels, assisted_by=x.get('assisted_by', []),
                     observer_O=None, self_reported_KSS=None)
            old = next((r for r in self.s.all('content_annotation', db) if r['id'] == c['id']), None)
            require(not (old and old['reviewer_type'] == 'human' and x['reviewer_type'] != 'human'), 'Không ghi đè nhận xét người thật bằng đề xuất máy.')
            return self.s.put('content_annotation', r, int(x['version']), db)

    def input_review(self, x):
        with self.s.connect(True) as db:
            c = self.s.get('clip', x['clip_id'], db)
            p = self.s.get('pipeline', x['pipeline_id'], db)
            scope_check(c, x['scope'])
            require(x.get('reviewer_id') and x.get('reviewer_type') in {'human', 'codex_assisted', 'machine'}, 'Cần người nhận xét và loại người/máy.')
            require(x.get('decision') in {'usable', 'unusable', 'unknown'}, 'Sai nhận xét ảnh đầu vào.')
            require(x['decision'] != 'usable' or (x['reviewer_type'] == 'human' and x.get('confirmed')), 'Chỉ người thật xác nhận vùng cắt dùng được.')
            extracted = [e for e in self.s.all('extraction', db) if e['clip_id'] == c['id'] and e['pipeline_id'] == p['id'] and e['clip_sha256'] == c['sha256']]
            if x['decision'] == 'usable':
                successful = {r['frame_index'] for e in extracted for r in e['frames'] if r['status'] == 'ok'}
                require(set(x['scope'].get('frame_indices', [])) <= successful, 'Phạm vi xác nhận có khung chưa trích thành công đúng phiên bản.')
                for item in x.get('evidence', []):
                    if item.get('path') and item.get('sha256'):
                        require(sha(self.w.allowed(item['path'])) == item['sha256'], 'Ảnh bằng chứng đã đổi.')
            rid = 'input_' + digest([c['id'], c['sha256'], p['id'], x['scope']])[:24]
            r = dict(id=rid, clip_id=c['id'], clip_sha256=c['sha256'], pipeline_id=p['id'], scope=x['scope'],
                     decision=x['decision'], note=x.get('note', ''), reviewer_id=x['reviewer_id'], reviewer_type=x['reviewer_type'],
                     confirmed=bool(x.get('confirmed')), evidence=x.get('evidence', []), provenance=x.get('provenance'),
                     extraction_versions=[dict(id=e['id'],frames_sha256=frame_digest(e['frames'])) for e in extracted])
            return self.s.put('input_review', r, int(x.get('version', 0)), db)

    def extraction(self, x):
        """Đọc đầu ra xuất sẵn hoặc nhận cùng bản ghi từ runner trên video."""
        with self.s.connect(True) as db:
            c = self.s.get('clip', x['clip_id'], db)
            p = self.s.get('pipeline', x['pipeline_id'], db)
            require(x['clip_sha256'] == c['sha256'], 'Đầu ra không khớp clip.')
            require(sha(c['path']) == c['sha256'], 'Video đã đổi.')
            rows = x['frames']
            require(rows, 'Cần hàng khung; giữ cả hàng thất bại.')
            requested=[r['frame_index'] for r in rows]
            require(all(isinstance(i,int) and 0<=i<c['technical']['decoded_frames'] for i in requested), 'Khung ngoài video.')
            # Validate one sequential decode, including variable dimensions and exact PTS.
            import av
            from . import media
            entries={}
            requested_set=set(requested)
            with av.open(c['path']) as video:
                for i,frame in enumerate(video.decode(video=0)):
                    if i in requested_set:
                        entries[i]=dict(media.time_entry(frame,i,None),width=frame.width,height=frame.height)
                    if i>=max(requested_set):
                        break
            require(len(entries)==len(requested_set), 'Không giải mã đủ khung đã khai báo.')
            seen = set()
            for r in rows:
                i = r['frame_index']
                require(isinstance(i, int) and 0 <= i < c['technical']['decoded_frames'] and i not in seen, 'Khung trùng hoặc ngoài video.')
                seen.add(i)
                require(r['status'] in {'ok', 'missing_face', 'invalid_points', 'crop_error', 'missing_output'}, 'Sai trạng thái khung.')
                require(finite(r.get('capture_seconds')), 'Cần thời gian chụp theo nguồn.')
                entry=entries[i]
                require(abs(entry['presentation_seconds'] - r['capture_seconds']) < 1e-5, 'Khung và thời gian nguồn không khớp.')
                if r.get('pts_ticks') is not None:
                    from fractions import Fraction
                    require(r['pts_ticks']==entry['pts_ticks'] and Fraction(r['time_base'])==Fraction(entry['time_base']), 'PTS/time_base không khớp khung nguồn.')
                if r.get('inference_capture_seconds') is not None:
                    require(finite(r['inference_capture_seconds']) and r['inference_capture_seconds'] <= r['capture_seconds'], 'Thời gian nguồn tính mô hình không hợp lệ.')
                    r['result_age_seconds'] = r['capture_seconds'] - r['inference_capture_seconds']
                else:
                    r['result_age_seconds'] = None
                if r.get('processing_ms') is not None:
                    require(finite(r['processing_ms']) and r['processing_ms'] >= 0, 'Thời gian xử lý không hợp lệ.')
                if p['spec']['branch'] == 'coordinates' and r['status'] == 'ok':
                    spec = p['spec']
                    require(spec.get('point_count') and spec.get('index_base') in {0, 1}, 'Chưa biết số/thứ tự điểm; không diễn giải PFLD.')
                    if spec.get('configuration_status'):
                        require(isinstance(spec.get('mirrored'),bool) and spec.get('laterality'), 'Cần quy tắc lật và tên nhóm điểm.')
                        if r.get('eye_ratios') is not None:
                            require(spec.get('point_order') and spec.get('landmark_schema_evidence'), 'Phép đo mắt cần căn cứ sơ đồ điểm đã lưu.')
                        require(spec.get('confidence_output') is not None or r.get('landmark_confidence') is None, 'Mô hình không có đầu ra độ tin cậy điểm.')
                    else:
                        require(spec.get('point_order'), 'Chưa biết số/thứ tự điểm; không diễn giải PFLD.')
                        require(isinstance(spec.get('mirrored'), bool) and spec.get('laterality') and spec.get('phong_equivalence_evidence'), 'Chưa xác minh lật gương/trái phải hoặc phiên bản Phong.')
                    require(r.get('coordinate_system') in {'source_pixels', 'normalized', 'model_pixels', 'face_pixels'}, 'Cần hệ tọa độ.')
                    require(len(r.get('points', [])) == spec['point_count'], 'Không đủ số điểm.')
                    require(all(len(pt) == 2 and all(finite(v) for v in pt) for pt in r['points']), 'Điểm không hữu hạn.')
                    require(r['coordinate_system'] == 'source_pixels' or r.get('to_source_affine'), 'Thiếu phép đổi về ảnh gốc.')
                    if r['coordinate_system'] != 'source_pixels':
                        matrix = r['to_source_affine']
                        require(len(matrix)==2 and all(len(v)==3 and all(finite(n) for n in v) for v in matrix), 'Phép đổi tọa độ phải là ma trận affine 2×3 hữu hạn.')
                        require(abs(matrix[0][0]*matrix[1][1]-matrix[1][0]*matrix[0][1])>1e-12, 'Phép đổi tọa độ không khả nghịch.')
                        r['raw_points'] = r['points']
                        r['raw_coordinate_system'] = r['coordinate_system']
                        r['points'] = [[a*x+b*y+c0 for a,b,c0 in matrix] for x,y in r['points']]
                        r['coordinate_system'] = 'source_pixels'
                    width,height = entry['width'],entry['height']
                    if not all(0 <= pt[0] < width and 0 <= pt[1] < height for pt in r['points']):
                        r['status'] = 'invalid_points'
                        r['reason'] = 'points_outside_source_image'
                r.setdefault('face_box', None)
                r.setdefault('points', None)
                r.setdefault('coordinate_system', None)
                r.setdefault('inference_capture_seconds', None)
                r.setdefault('inference_finished_seconds', None)
                r.setdefault('processing_ms', None)
            rid = 'extraction_' + digest([c['id'], p['id'], x.get('run_version', 'v1')])[:24]
            return self.s.put('extraction', dict(id=rid, clip_id=c['id'], clip_sha256=c['sha256'], pipeline_id=p['id'],
                             frames=rows, source_mode=x.get('source_mode', 'exported_output'), provenance=x.get('provenance', 'unknown')), int(x.get('version', 0)), db)

    def generation_need(self, x):
        for key in ('id', 'scenario_id', 'question', 'evidence', 'control_group', 'source_groups', 'purpose', 'stop_rule'):
            require(x.get(key), 'Yêu cầu sinh thiếu: ' + key)
        require(x.get('basis') in {'missing_examples', 'measured_error'}, 'Phân biệt thiếu ví dụ và lỗi đã đo.')
        return self.s.put('generation_need', {k: v for k, v in x.items() if k not in {'version', 'updated_at'}}, int(x.get('version', 0)))

    def manifest(self):
        with self.s.connect() as db:
            # One SQLite read transaction: lists cannot straddle a writer commit.
            db.execute('BEGIN')
            data = {k: self.s.all(k, db) for k in ('clip', 'review', 'content_annotation', 'pipeline', 'input_review', 'extraction', 'source', 'task')}
        reviews = {r['clip_id']: r for r in data['review']}
        annotations = {r['clip_id']: r for r in data['content_annotation']}
        result = []
        groups = source_components(data)
        held_out=set(map(str,self.w.config.get('held_out_subject_ids',[])))
        blocked_sources={s['id'] for s in data['source'] if s.get('split') in {'held_out','final_test'} or str(s.get('subject_id')) in held_out}
        blocked_components={groups[c['id']] for c in data['clip'] if any(s in {'held_out','final_test'} for s in c.get('source_splits',[])) or
                            bool(set(map(str,c.get('subject_ids',[]))) & held_out) or bool(set(c.get('source_ids',[])) & blocked_sources)}
        for c in data['clip']:
            content = reviews.get(c['id'])
            annotation = annotations.get(c['id'])
            for branch in BRANCHES:
                pipelines = [p for p in data['pipeline'] if p['spec']['branch'] == branch]
                for p in pipelines or [None]:
                    inputs = [r for r in data['input_review'] if p and r['clip_id'] == c['id'] and r['pipeline_id'] == p['id'] and r['clip_sha256'] == c['sha256']]
                    extracts = [r for r in data['extraction'] if p and r['clip_id'] == c['id'] and r['pipeline_id'] == p['id'] and r['clip_sha256'] == c['sha256']]
                    reason = 'chưa có đầu ra tọa độ cho cấu hình này' if branch == 'coordinates' and p else 'chưa có đầu ra PFLD của Phong' if branch == 'coordinates' else 'chưa trích đầu vào phiên bản này'
                    reasons = [] if extracts else [reason]
                    if not annotation or not annotation['confirmed']:
                        reasons.append('chưa có nhãn mắt theo thời gian đã xác nhận')
                    if not any(r['decision'] == 'usable' and r['confirmed'] for r in inputs):
                        reasons.append('chưa xác nhận ảnh đầu vào đúng phiên bản/phạm vi')
                    legacy_verified = bool(content and content.get('crop_contract_verified') and content.get('crop_contract_hash') == digest(c.get('crop_contract')))
                    result.append(dict(clip_id=c['id'], path=c['path'], clip_sha256=c['sha256'], branch=branch, pipeline_id=p['id'] if p else None,
                        crop_version=p['spec']['crop_version'] if p else 'unknown', model_sha256=p['spec']['model_sha256'] if p else None,
                        content_review=content, content_annotation=annotation, input_reviews=inputs,
                        extraction_ids=[r['id'] for r in extracts], source_groups=c.get('source_groups', []), subject_ids=c.get('subject_ids', []),
                        parent_clip_id=c.get('parent_clip_id'), synthetic=c.get('synthetic'), fixture=c.get('fixture', False),
                        source_component=groups[c['id']], split='development' if c.get('source_groups') else 'unassigned',
                        final_real_test_eligible=False, legacy_crop_verified=legacy_verified,
                        readiness=dict(content_review=True, input_review=bool(extracts), eye_training=False, forecast_evaluation=False),
                        training_scope=eligible_scopes(c, annotation, inputs, extracts),
                        missing=reasons, observer_O=None, self_reported_KSS=None))
                    result[-1]['configuration_status']=p['spec'].get('configuration_status','legacy_unclassified') if p else 'missing'
                    result[-1]['equivalence_status']=p['spec'].get('equivalence_status','unknown') if p else 'unknown'
                    result[-1]['usage_scope']=p['spec'].get('usage_scope',[]) if p else []
                    if p and p['spec'].get('configuration_status'):
                        if 'eye_training' not in p['spec']['usage_scope']:
                            result[-1]['training_scope']=[]
                            result[-1]['missing'].append('cấu hình chỉ dùng khảo sát, chưa mở phạm vi học')
                        if branch=='coordinates' and not p['spec'].get('landmark_schema_evidence'):
                            result[-1]['missing'].append('chưa có căn cứ sơ đồ điểm để đo mắt')
                        if result[-1]['equivalence_status']=='unverified_esp':
                            result[-1]['missing'].append('cấu hình máy tính tham khảo, chưa đối chiếu ESP')
                    source_blocked = not c.get('source_groups') or groups[c['id']] in blocked_components
                    if source_blocked:
                        result[-1]['training_scope'] = []
                        result[-1]['missing'].append('nguồn chưa chia hoặc thuộc nhóm giữ lại; không đưa vào học')
                        result[-1]['split'] = 'held_out_or_unassigned'
                    result[-1]['readiness']['eye_training'] = bool(result[-1]['training_scope'])
                    if not result[-1]['training_scope'] and not result[-1]['missing']:
                        result[-1]['missing'].append('chưa có giao hợp lệ giữa nhãn mắt, phiên bản đầu ra và phạm vi ảnh đã xác nhận')
        return result

    def export(self):
        rows = self.manifest()
        out = self.w.root / 'exports' / ident('comparison')
        out.mkdir(parents=True)
        write(out / 'comparison_manifest.json', dict(schema='two_stream_v1', at=now(), rows=rows))
        from .core import csv_out
        csv_out(out / 'comparison_manifest.csv', rows)
        for branch in BRANCHES:
            write(out / (branch + '_eye_training.json'), [r for r in rows if r['branch'] == branch and r['readiness']['eye_training']])
        return dict(path=str(out), rows=len(rows), clips=len({r['clip_id'] for r in rows}))


def eligible_scopes(clip, annotation, reviews, extractions):
    """Chỉ giao phần giao nhau của nhãn, xác nhận ảnh và khung chạy thành công."""
    if not annotation or not annotation['confirmed'] or annotation['clip_sha256'] != clip['sha256'] or clip.get('fixture'):
        return []
    result = []
    for extraction in extractions:
        fingerprint=frame_digest(extraction['frames'])
        for row in extraction['frames']:
            if row['status'] != 'ok':
                continue
            t, i = row['capture_seconds'], row['frame_index']
            label = next((l for l in annotation['eye_labels'] if l['start'] <= t < l['end'] and l['state'] != 'unknown'), None)
            checked = any(r['decision'] == 'usable' and r['confirmed'] and
                          any(v['id']==extraction['id'] and v['frames_sha256']==fingerprint for v in r.get('extraction_versions', [])) and
                          (i in r['scope'].get('frame_indices', []) or any(s['start'] <= t < s['end'] for s in r['scope'].get('intervals', []))) for r in reviews)
            if label and checked and label.get('visibility','visible')=='visible':
                result.append(dict(frame_index=i, capture_seconds=t, pair_state=label['state'], annotation_version=annotation['version'], extraction_id=extraction['id']))
    return result


def source_components(data):
    """Liên thông theo người, nguồn, tham chiếu, cha và nhân vật; không chia khung."""
    parents = {}
    def find(a):
        parents.setdefault(a, a)
        if parents[a] != a:
            parents[a] = find(parents[a])
        return parents[a]
    def union(a, b):
        parents[find(b)] = find(a)
    tasks = {t['id']: t for t in data.get('task', [])}
    for c in data['clip']:
        cid = 'clip:' + c['id']
        find(cid)
        task = tasks.get(c.get('task_id'), {})
        for key, prefix in [('source_groups', 'group:'), ('subject_ids', 'person:'), ('source_ids', 'source:')]:
            for v in c.get(key, []):
                union(cid, prefix + str(v))
        if c.get('parent_clip_id'):
            union(cid, 'clip:' + c['parent_clip_id'])
        for rid in task.get('reference_ids', []):
            union(cid, 'reference:' + rid)
        if task.get('requested_persona_id'):
            union(cid, 'persona:' + task['requested_persona_id'])
    members = {}
    for a in parents:
        members.setdefault(find(a), []).append(a)
    return {c['id']: 'group_' + digest(sorted(members[find('clip:' + c['id'])]))[:16] for c in data['clip']}
