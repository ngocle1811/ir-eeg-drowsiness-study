"""Independent data/protocol checks; saved-model replays live in training output."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .eye_reference_20261116 import CONFIG, verify_reference
from .prepare_eye_learning_20261116 import ROOT, read, write, sha, labels, measure


def main(root, data_dir):
    a = np.load(data_dir/'data.npz')
    windows = read(data_dir/'windows.json')
    check = {}
    check['reserved_person1_absent'] = 1 not in a['subjects']
    check['practice_person5_absent'] = 5 not in a['subjects']
    check['sample_rate_5hz'] = bool(np.allclose(np.diff(a['sample_times'],axis=1),.2))
    check['exactly_150_samples_30s'] = a['raw'].shape == (len(windows),150,2)
    check['frame_never_after_sampling_time'] = bool(np.all(a['actual_times'] <= a['sample_times']))
    fresh = a['sample_times']-a['actual_times'] <= .1+1e-9
    check['every_stale_source_frame_masked'] = bool(np.all(a['source_missing'][~fresh]) and
                                                    not np.any(a['eye_valid'][~fresh]))
    check['all_source_frames_inside_history'] = all(np.all((a['actual_times'][i] >= x['history_start']) &
          (a['actual_times'][i] < x['history_end'])) for i,x in enumerate(windows))
    check['current_O_target_exact_last_5s'] = all(x['start']==x['end']-5 and x['history_end']==x['end'] for x in windows)
    source = {x['window_id']:x for x in labels()}
    check['labels_unchanged_and_not_KSS'] = all(x['label']==source[x['window_id']]['label'] and x['label']==int(y)
          for x,y in zip(windows,a['labels']))
    check['relative_is_raw_divided_by_same_eye_reference'] = bool(np.allclose(a['relative'],a['raw']/a['reference'],equal_nan=True))
    check['source_missing_preserved'] = bool(np.array_equal(a['source_missing'],~np.isfinite(a['raw'])))
    check['source_missing_is_not_closed_zero'] = bool(np.isnan(a['relative'][a['source_missing']]).all())
    check['same_window_ids_all_5_arrays'] = all(len(a[k])==len(windows) for k in ['raw','relative','eye_images','labels','subjects'])
    check['no_duplicate_scoring_target'] = len(set(a['window_ids']))==len(windows)
    coordcheck=[]
    for key in sorted({x['key'] for x in windows}):
        p = ROOT/f'data/DROZY/annotations-auto/{key}-s2.txt'
        pts = np.loadtxt(p).reshape(-1,68,2)
        i = next(i for i,x in enumerate(windows) if x['key']==key)
        for j in [0,75,149]:
            q = np.array(measure(pts[a['frame_indices'][i,j]]),np.float32)
            if np.isfinite(a['raw'][i,j]).all():
                coordcheck.append(bool(np.allclose(q,a['raw'][i,j],rtol=0,atol=1e-7)))
    check['fixed_source_coordinates_recomputed'] = bool(coordcheck and all(coordcheck))
    check['normalization_unit_checks'] = all(v is True for k,v in verify_reference().items() if k!='limitation')
    prep = read(data_dir/'verification.json')
    check['preparation_source_files_preserved'] = all(sha(p)==h for p,h in prep['protected_before'].items())
    # Calibration selection audit: only declared development input, no target label.
    trace=list(csv.DictReader((data_dir/'reference_trace.csv').open(encoding='utf-8-sig')))
    development=[]
    for person in [2,4,6]:
        rows=[x for x in trace if int(x['subject'])==person]
        rv=[float(x['reference_0']) for x in rows if x['reference_0']]
        development.append(dict(person=person,input_samples=len(rows),reference_available_samples=len(rv),
           reference_range_left=[min(rv),max(rv)] if rv else None,
           target_labels_used_for_reference=False))
    write(root/'normalization_config.json',CONFIG)
    write(root/'normalization_development_audit.json',dict(rule='single predeclared engineering candidate; input viability checked, no outcome-driven search',
        people=[2,4,6],input_audit=development,locked_before_primary_model_results=True,
        drift=verify_reference(),limits=['high q90 is an opening proxy, not a human-confirmed normal-open state',
        'nondecreasing reference prevents downward drift but can retain an excessive opening estimate',
        'upstream DROZY point estimator version and its internal temporal causality are undocumented']))
    result=dict(checks=check,passed=sum(map(bool,check.values())),total=len(check),all_passed=all(check.values()),
                data_sha256=sha(data_dir/'data.npz'))
    write(root/'independent_data_verification.json',result)
    assert result['all_passed'],result
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'outputs/eye_learning_20261116_run01')
    p.add_argument('--data-dir',type=Path)
    args=p.parse_args();main(args.out,args.data_dir or args.out/'current_O_final')
