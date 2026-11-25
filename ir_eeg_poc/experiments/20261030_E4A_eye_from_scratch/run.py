import argparse
from pathlib import Path
from utils import HERE,freeze

def main():
    p=argparse.ArgumentParser();p.add_argument('step',choices=['preview','lock','prepare','check','pilot','select','evaluate','analyze','verify'])
    p.add_argument('--out',type=Path,default=HERE/'artifacts');a=p.parse_args();out=a.out.resolve();freeze(out)
    if a.step in ['preview','lock','prepare']:
        from data import development_preview,lock,prepare
        {'preview':development_preview,'lock':lock,'prepare':prepare}[a.step](out)
    elif a.step=='check':
        from checks import preflight
        preflight(out)
    elif a.step in ['pilot','select','evaluate']:
        from training import pilot,select,evaluate
        {'pilot':pilot,'select':select,'evaluate':evaluate}[a.step](out)
    elif a.step=='analyze':
        from analysis import analyze
        analyze(out)
    else:
        from verify import verify
        verify(out)

if __name__=='__main__':main()
