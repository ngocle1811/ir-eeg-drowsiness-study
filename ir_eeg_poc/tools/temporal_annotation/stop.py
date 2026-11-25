import argparse
import json
import urllib.request
from pathlib import Path

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parents[1]);a=p.parse_args()
    state=a.bundle/'work/running.json'
    if state.exists():
        url=json.loads(state.read_text('utf-8'))['url']
        with urllib.request.urlopen(url+'/api/bootstrap',timeout=5) as f:token=json.load(f)['token']
        req=urllib.request.Request(url+'/api/shutdown',data=b'{}',headers={'Content-Type':'application/json','X-App-Token':token})
        urllib.request.urlopen(req,timeout=10).read()
