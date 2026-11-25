"""Execute selected new stages with UTF-8 logs and exact child exit status.

Does not run the legacy pipeline. Pilot image review remains a real separate gate.
"""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import subprocess
import sys
import time

from common import ROOT,save_json
from sequence_features import DEST


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stages',nargs='+',choices=['pilot','extract','build','train','environment','viewer','export','verify','browser','report'])
    args=p.parse_args()
    commands={'pilot':['sequence_features.py','pilot'],'extract':['sequence_features.py','all'],
        'build':['sequence_features.py','build'],'train':['sequence_train.py'],
        'environment':['sequence_train.py','--environment-only'],'viewer':['sequence_viewer.py'],
        'export':['sequence_export.py'],'verify':['sequence_verify.py'],
        'browser':['sequence_browser_check.py'],'report':['sequence_report.py']}
    DEST.mkdir(exist_ok=True);history=[]
    for stage in args.stages:
        cmd=[sys.executable,*commands[stage]];t=time.perf_counter()
        stamp=datetime.now(ZoneInfo('Asia/Bangkok')).isoformat()
        result=subprocess.run(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        log=DEST/f'{stage}_verified_run.log';log.write_bytes(result.stdout)
        row=dict(start_local=stamp,timezone='Asia/Bangkok',command=cmd,stage=stage,
            exit_code=result.returncode,seconds=time.perf_counter()-t,log=log.name)
        with (DEST/'commands.jsonl').open('a',encoding='utf-8') as f:
            import json
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
        history.append(row);print(stage,'exit',result.returncode,'seconds',round(row['seconds'],3),flush=True)
        if result.returncode:
            print(result.stdout.decode('utf-8',errors='replace')[-5000:]);raise SystemExit(result.returncode)


if __name__=='__main__':main()
