import os,sys,tempfile,pickle,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
P=Path(__file__).parent

def main():
    import legacy_runner as r
    r.setup('D:/test_cam/ir_eeg_poc/data/DROZY',P/'_check_cache')
    import study
    rng=np.random.default_rng(9);bags=[]
    for s in range(1,9):
        for y in [0,1]:bags.append(dict(subject=s,test=y+1,kss=5+y,y=y,X=rng.normal(0,1,(19,33))))
    with tempfile.TemporaryDirectory() as td:
        td=Path(td);path=td/'study_bags.pkl';path.write_bytes(pickle.dumps(bags))
        with ProcessPoolExecutor(max_workers=1) as pool:
            result=pool.submit(study.fold,(str(path),str(td),'dynamic__both',1)).result(timeout=120)
        assert len(result['predictions'])==2
        # Exercise the report writer using explicit synthetic predictions, never research scores.
        for name in study.BRANCHES:
            for s in range(1,9):
                r.dump(td/'study_folds'/f'{name}_{s}.json',dict(predictions={str(i):[.7,.3] if b['y']==0 else [.3,.7] for i,b in enumerate(bags) if b['subject']==s},neural_fit_notes=[]))
        study.init(path);study.export(td)
        assert len(json.loads((td/'study_metrics.json').read_text()))==26
        assert (td/'study_comparisons.json').exists() and (td/'NGHIEN_CUU.txt').exists()
        report=json.loads((P/'VALIDATION.json').read_text());report.update(multiprocess_fold_passed=True,all_26_branch_report_export_passed_on_synthetic_fixture=True)
        (P/'VALIDATION.json').write_text(json.dumps(report,indent=2))
    print('Multiprocess fold and all 26 report exports passed (synthetic fixtures only)')

if __name__=='__main__':main()
