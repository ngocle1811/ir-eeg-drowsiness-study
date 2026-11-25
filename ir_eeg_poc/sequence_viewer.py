"""Publish the local viewer; data exports are separate from model training."""
import json
from scipy.signal import butter, sosfilt_zi
from common import ROOT, save_json
from sequence_viewer_data import export_display_data

DEST = ROOT/'outputs/sequence_extension'


def main():
    export_display_data()
    index_path = DEST/'viewer_data/index.json'
    if not index_path.exists():
        raise RuntimeError('Run sequence_viewer_data.py first to export display data')
    index = json.loads(index_path.read_text(encoding='utf-8'))
    sos = butter(4, [.5, 30], btype='bandpass', fs=512, output='sos')
    ntaps = 2*len(sos)+1-min(int((sos[:,2]==0).sum()), int((sos[:,5]==0).sum()))
    index['display_filter'] = dict(fs=512, low_hz=.5, high_hz=30,
        design='butter(4, [0.5, 30], bandpass); sosfiltfilt; odd extension',
        sos=sos.tolist(), zi=sosfilt_zi(sos).tolist(), padlen=3*ntaps,
        offline_only=True)
    template = (ROOT/'sequence_viewer_template.html').read_text(encoding='utf-8')
    payload = json.dumps(index, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    script = (ROOT/'sequence_viewer.js').read_text(encoding='utf-8')
    result = template.replace('__INDEX__', payload.replace('</', '<\\/')).replace('__SCRIPT__', script)
    target = DEST/'feature_timeline.html'
    target.write_text(result, encoding='utf-8')
    save_json(DEST/'viewer_manifest.json', dict(
        sessions=[s['session'] for s in index['sessions']],
        kss6_sessions=[s['session'] for s in index['sessions'] if s['kss']==6],
        uncertain_sync_sessions=[s['session'] for s in index['sessions'] if not s['sync']['aligned']],
        training_included_sessions=[s['session'] for s in index['sessions'] if s['training_included']],
        missing=index['missing'], raw_encoding=index['raw_encoding'],
        external_dependencies=[], local_data_directory='viewer_data',
        html_bytes=target.stat().st_size,
        display_data_bytes=sum(s['bytes'] for s in index['sessions']),
        display_filter=index['display_filter'],
        training_outputs_modified=False))
    print(f"viewer_sessions {len(index['sessions'])}; html_bytes {target.stat().st_size}", flush=True)


if __name__=='__main__':
    main()
