"""Freeze completed artifacts only after checking previous data and code snapshots."""
from audit_common import *
import ast


def main():
    if (OUT/'artifact_manifest.json').exists():
        raise RuntimeError('Completed manifest exists; refuse to change the frozen run')
    assert read(OUT/'status.json')['status'] == 'complete'
    assert read(OUT/'verification.json')['status'] == 'passed'
    assert read(OUT/'remedy_verification.json')['status'] == 'passed'
    protected = read(OUT/'protected_before.json')
    protected.update(read(OUT/'code_before.json'))
    for filename in ['protected_manifest_before.json','evaluation_code_manifest.json']:
        protected.update(read(OLD/filename))
    protected.update(read(OLD/'data_checks.json')['code_sha'])
    for path,digest in protected.items():
        assert sha(path) == digest, path
    source_files = sorted(Path(__file__).parent.glob('*.py'))
    for path in source_files:
        ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
        assert sha(path) == sha(OUT/'code'/path.name), path
    for path,digest in read(OUT/'runtime_and_dependencies.json')['dependencies'].items():
        assert sha(path) == digest
        assert sha(OUT/'code/dependencies'/Path(path).name) == digest
    summary = read(OUT/'summary.json')
    assert summary['fits']['total'] == read(OUT/'results.json')['fits'] + read(OUT/'remedy_results.json')['fits']
    assert summary['gates'] == dict(candidate20=False,candidate18=False,
        remedy_details=read(OUT/'remedy_results.json')['primary_comparison']['gates'])
    assert not summary['external_validation'] and not summary['production_model_promoted']
    for path in OUT.glob('*.json'):
        read(path)
    for filename in ['KET_QUA_VA_HUONG_TIEP.txt','BUOC_TIEP_THEO.txt']:
        txt = (OUT/filename).read_text(encoding='utf-8')
        assert len(txt)>2000 and '\ufffd' not in txt
        assert 'KSS' in txt and 'người mới' in txt
    result = dict(status='passed',protected_files_unchanged=len(protected),
        source_snapshots=len(source_files),dependency_snapshots=3,
        summary_matches_results=True,external_validation=False,production_model_promoted=False,
        no_raw_data_or_historical_predictions_changed=True,finalizer_sha=sha(Path(__file__)))
    dump(OUT/'final_integrity.json',result)
    paths = sorted(p for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    dump(OUT/'artifact_manifest.json',dict(status='frozen',date='2026-12-08',
        files={p.relative_to(OUT).as_posix():sha(p) for p in paths},
        excludes=['artifact_manifest.json itself'],source_dataset_sha=sha(OLD/'state_dataset.npz'),
        purpose='Freeze exploratory local audit; no external-confirmation or safety claim'))
    final = read(OUT/'artifact_manifest.json')
    for relative,digest in final['files'].items():
        assert sha(OUT/relative) == digest
    print(json.dumps(dict(**result,frozen_artifacts=len(final['files'])),ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
