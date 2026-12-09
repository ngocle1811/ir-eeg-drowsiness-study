"""Summarize downloaded public metadata; no EEG download, fitting or scoring."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
manifest = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
raw = [r for r in manifest if r['path'].endswith('_eeg.eeg')]
extra = [r['path'] for r in manifest if any(s in r['path'].lower() for s in ('electrode', 'coordsystem', 'montage', 'layout'))]
channels = list(csv.DictReader((HERE / 'sub-AB39AE_task-pvt_channels.tsv').read_text(encoding='utf-8').splitlines(), delimiter='\t'))
report = dict(
    status='metadata_review_complete_frozen_EEG_transfer_not_yet_compatible',
    version='on007605/v1.0.0', n_manifest_files=len(manifest), n_pvt_raw_recordings=len(raw),
    raw_total_bytes=sum(r['size'] for r in raw), raw_bytes_downloaded=0,
    camera_video_files_in_manifest=[r['path'] for r in manifest if r['path'].lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))],
    montage_mapping_files_in_manifest=extra, sample_subject='sub-AB39AE', sample_n_channels=len(channels),
    sample_channels_generic_labels=all(r['name'].startswith('BrainVision RDA_') for r in channels),
    reference_in_readme='Nose; sample JSON says REF', reference_required_by_DROZY_EEG24='A1 mastoid',
    event_example='Trial start and BP with onsets in seconds; two Experiment start events in inspected record. Practice/main-block boundary needs clarification.',
    no_model_scores_computed=True,
    missing_for_frozen_teacher_external_test=[
        'Verified mapping from numbered RDA electrodes to Cz,C3,C4,Pz and a compatible reference; do not guess a generic cap layout.',
        'Resolve sample-rate metadata difference: header effective1000.023446Hz versus JSON nominal1000Hz for sample/event alignment.',
        'Confirm trial/response marker meanings and practice/main-block boundaries.'],
    conclusion='Open EEG/PVT is accessible, but not yet a matched frozen-teacher evaluation. No camera is present; teacher testing cannot establish transfer to a camera-only student.',
    source_urls=['https://nemar.org/dataset/on007605', 'https://data.nemar.org/on007605/v1.0.0/manifest.json', 'https://data.nemar.org/on007605/v1.0.0/README.md'])
report['source_sha256'] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                           for f in HERE.iterdir() if f.is_file() and f.name != 'feasibility_audit.json'}
(HERE / 'feasibility_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}, ensure_ascii=False, indent=2))
