"""Launch steps with UTF-8 logs; avoid PowerShell treating stderr as failures."""
import argparse, subprocess, sys, os, datetime
from common import *

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('step',choices=['audit','smoke','prepare','train','export','verify','report','all']); ap.add_argument('--extract',action='store_true'); args=ap.parse_args()
    steps={'audit':[['audit_data.py']+(['--extract'] if args.extract else [])],
           'smoke':[['prepare.py','--smoke'],['train.py','--smoke'],['export_models.py','--smoke']],
           'prepare':[['prepare.py']], 'train':[['train.py']], 'export':[['export_models.py']],
           'verify':[['test_pipeline.py']], 'report':[['final_report.py']]}
    order=['audit','smoke','prepare','train','export','verify','report'] if args.step=='all' else [args.step]
    for name in order:
        for command in steps[name]:
            tag=Path(command[0]).stem+('_smoke' if '--smoke' in command else '')
            logfile=OUT/f'{tag}.log'; print(f'Đang chạy {command}; log: {logfile}',flush=True); begin=time.perf_counter()
            env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
            with logfile.open('w',encoding='utf-8') as f:
                result=subprocess.run([sys.executable,'-u',*command],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
            record=dict(command=command,returncode=result.returncode,seconds=time.perf_counter()-begin,log=str(logfile.relative_to(ROOT)))
            with (OUT/'commands.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(record,ensure_ascii=False)+'\n')
            print(record,flush=True)
            if result.returncode:
                print(logfile.read_text(encoding='utf-8')[-6000:]); raise SystemExit(result.returncode)

if __name__=='__main__': main()
