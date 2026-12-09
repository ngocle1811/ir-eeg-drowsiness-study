"""Freeze the code snapshot and link the completed report to measured results."""
import ast
import json
import shutil
from pathlib import Path
from run_evaluation import OUT,sha,dump

def main():
    def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
    summary=read('summary.json');primary=read('results.json');followup=read('pooled_time_results.json')
    assert summary['report_sha']==sha(OUT/'KET_QUA_VA_HUONG_TIEP.txt')
    assert summary['research_fits']==primary['fits']+followup['fits']
    for t in ('120','180'):
        for name,table in summary['main_tables'][t].items():assert table==primary['checkpoints'][t]['arms'][name]['optimized']
        assert summary['followup_tables'][t]==followup['checkpoints'][t]['optimized']
    for name in ('verification.json','pooled_time_verification.json','solver_audit.json'):assert read(name)['status']=='passed'
    for name in ('protected_manifest_before.json','pooled_time_protected_before.json'):
        for path,digest in read(name).items():assert sha(path)==digest,path
    report=(OUT/'KET_QUA_VA_HUONG_TIEP.txt').read_text(encoding='utf-8')
    assert 'KHÔNG phải số giây báo trước' in report and '36 phiên thuộc 14 người' in report
    dest=OUT/'code';dest.mkdir(exist_ok=True)
    scripts=sorted(Path(__file__).parent.glob('*.py'))
    for path in scripts:
        ast.parse(path.read_text(encoding='utf-8'));target=dest/path.name
        if target.exists():assert sha(target)==sha(path)
        else:shutil.copy2(path,target)
    artifacts={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='artifact_manifest.json'}
    dump(OUT/'artifact_manifest.json',dict(status='complete',files=artifacts,code_files=len(scripts),
        report_result_consistency=True,protected_inputs_still_unchanged=True))
    print('Finalized:',len(scripts),'source files;',len(artifacts),'artifact hashes; report matches results',flush=True)

if __name__=='__main__':main()
