"""Reconcile saved labels, sampling, subject IDs and historical artifacts."""
from collections import Counter

import numpy as np
import torch

from utils import ROOT,read,save,sha


def audit(out):
    sessions=read(ROOT/'outputs/sessions.json');iw=read(ROOT/'outputs/windows.json')
    sw=read(ROOT/'outputs/sequence_extension/windows.json')
    ic=read(ROOT/'config.json');sc=read(ROOT/'sequence_config.json')
    split=read(ROOT/'outputs/training/splits.json');ssplit=read(ROOT/'outputs/sequence_extension/training/splits.json')
    assert all({k:r[k] for k in ['fold','train_subjects','validation_subjects','test_subjects']}==
               {k:s[k] for k in ['fold','train_subjects','validation_subjects','test_subjects']} for r,s in zip(split,ssplit))
    future=at_or_after_score=total=0
    for s in sessions:
        if not s['usable']:
            continue
        ts=np.loadtxt(ROOT/s['timestamp'])[:,-1]/1000
        for w in [r for r in iw if r['key']==s['key']]:
            ix=np.array([int(v) for v in w['frame_indices'].split(';')]);actual=ts[ix]
            target=w['start_s']+(np.arange(ic['frames_per_window'])+.5)*ic['window_seconds']/ic['frames_per_window']
            total+=len(ix);future+=int(sum(actual>target));at_or_after_score+=int(sum(actual>=w['end_s']))
    checkpoints=[]
    for f in split:
        for seed in ic['training_seeds']:
            for folder,name,config in [('training','A',ic),('sequence_extension/training','A_seq',sc)]:
                path=ROOT/f"outputs/{folder}/{name}_fold{f['fold']}_seed{seed}.pt"
                d=torch.load(path,weights_only=False,map_location='cpu')
                assert d['config']==config and d['train_subjects']==f['train_subjects']
                checkpoints.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=sha(path),config_matches=True,
                                        train_subjects_match=True,selected_epoch=d['epoch'],threshold=d['threshold']))
    result=dict(kss_rule='1..5 ->0; 7..9 ->1; 6/0 excluded',original_subjects=14,
        old_usable_sessions=sum(s['usable'] for s in sessions),old_image_windows=len(iw),old_sequence_windows=len(sw),
        all_42_slots=[{k:s[k] for k in ['key','subject','session','kss','label','status','usable']} for s in sessions],
        old_subject_splits=[{k:f[k] for k in ['fold','train_subjects','validation_subjects','test_subjects']} for f in split],
        old_image_sampling=dict(rule='nearest to 5 bin centres over 5 seconds, max distance 0.10s',
            sampled_frames=total,frames_after_own_target=future,frames_at_or_after_score_time=at_or_after_score,
            distinction='future relative to internal requested sample time, not necessarily future relative to end-of-window prediction'),
        old_sequence_sampling='5Hz ticks (start,end], latest-past frame; includes right boundary by design',
        old_sequence_requires_eeg=True,old_sequence_camera_row_valid_flag_includes_MAR=True,
        old_sequence_training_QC_uses_EAR_only=True,
        new_technical_changes=['half-open history [start,end), 5Hz bin centres, latest-past sample, same frame index for image and EAR',
            'camera eligibility independent of EEG sync; add 4-2,5-3,6-3',
            'QC depends on face crop, timestamps and two EAR channels; legacy sequence training also checked EAR only, despite its broader per-row display-valid flag',
            'three complete inner folds and refit on all development subjects; BA as primary selection metric instead of historical Macro-F1'],
        research_limits=['KSS per session is not a per-frame sleep/blink label','14 reused subjects; all new evaluations exploratory',
            'offline provided automatic landmarks, unknown online causal performance of their original tracker',
            'IR eyes small; manual landmark audit does not establish causal source of prediction errors','no on-board P4 measurements'],
        checkpoints=checkpoints)
    save(out/'legacy_audit.json',result)
    print('legacy_audit',dict(image_future_internal_target=future,image_future_score=at_or_after_score,checked_checkpoints=len(checkpoints)),flush=True)


if __name__=='__main__':
    from utils import HERE
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=HERE/'artifacts')
    audit(parser.parse_args().out.resolve())
