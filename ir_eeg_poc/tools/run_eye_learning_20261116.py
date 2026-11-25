"""Reproduce the locked eye comparison in a NEW output directory, offline."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from .prepare_eye_learning_20261116 import ROOT, write


def main(out):
    out = out.resolve()
    if out.exists():
        raise FileExistsError(f'Choose a new output directory: {out}')
    out.mkdir(parents=True)
    data = out/'current_O_final'
    steps = [
      ['tools.eye_label_inventory_20261116','--output',str(out/'inventory')],
      ['tools.prepare_eye_learning_20261116','--out',str(data)],
      ['tools.verify_eye_learning_20261116','--out',str(out),'--data-dir',str(data)],
      ['tools.eye_current_O_train_20261116','--data-dir',str(data),'--out',str(data/'training_run01')],
      ['tools.eye_current_O_train_20261116','--data-dir',str(data),'--out',str(data/'training_run01'),'--verify-only'],
      ['tools.eye_state_compare_20261116','--out',str(out/'eye')],
      ['tools.eye_learning_handoff_20261116','--out',str(out)],
      ['tools.report_eye_learning_20261116','--out',str(out)],
    ]
    log=[]
    for step in steps:
        begin=time.perf_counter()
        command=[sys.executable,'-m',*step]
        print('RUN',subprocess.list2cmdline(command),flush=True)
        result=subprocess.run(command,cwd=ROOT,check=False)
        log.append(dict(module=step[0],args=step[1:],returncode=result.returncode,
                        elapsed_seconds=time.perf_counter()-begin))
        write(out/'execution_log.json',log)
        if result.returncode:
            raise RuntimeError(f'Step failed: {step[0]}; see execution_log.json')
    print('COMPLETE',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out)
