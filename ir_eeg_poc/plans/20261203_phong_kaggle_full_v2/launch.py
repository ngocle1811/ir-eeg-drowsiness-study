import os,sys,argparse,json
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[n]='1'
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'original'))
import legacy_runner as r

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data');ap.add_argument('--out',required=True);ap.add_argument('--jobs',type=int,default=2);ap.add_argument('--features',default='');ap.add_argument('--cpu',action='store_true');ap.add_argument('--preflight-only',action='store_true');ap.add_argument('--replication-only',action='store_true');ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    import accelerated
    if a.smoke:
        r.verify_source();print(json.dumps(accelerated.smoke(out,not a.cpu),indent=2));return
    if not a.data:raise RuntimeError('Cần --data')
    r.preflight(a.data,out,a.features)
    if a.preflight_only:print('PREFLIGHT OK: 36 phiên; Python',sys.version);return
    from study import BRANCHES
    r.dump(out/'RESEARCH_PLAN.json',dict(controlled_branches=BRANCHES,teacher_factors='camera/PVT/EEG factorial with two equally weighted parts',capacity='same dynamic10 inputs: linear, tanh4, tanh16; 3 seeds',original_replication='unchanged verify.py grid/LOSO',scope_exclusions=['no historical CNN/ResNet retraining','no old PVT-target experiment rerun'],gpu='PFLD, YuNet with reference parity check; CPU video decode and regressions'))
    # Existing stage runner does all extraction and the original nested two-score replication.
    sys.argv=['legacy_runner.py','--data',a.data,'--out',str(out),'--jobs',str(a.jobs),'--extract-jobs','1']
    if a.features:sys.argv += ['--features',a.features]
    if a.cpu:sys.argv += ['--cpu']
    r.main()
    if not a.replication_only:
        import study;study.run(a.data,out,a.jobs)
    print('ALL_REQUESTED_WORK_COMPLETE',flush=True)

if __name__=='__main__':main()
