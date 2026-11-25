import argparse
from pathlib import Path

from utils import HERE, freeze


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['prepare','pilot','select','evaluate','e0','analyze','verify'])
    p.add_argument('--out',type=Path,default=HERE/'artifacts')
    a=p.parse_args();a.out=a.out.resolve();freeze(a.out)
    if a.stage=='prepare':
        from data import prepare
        prepare(a.out)
    elif a.stage in ['pilot','select','evaluate']:
        from training import pilot,select,evaluate
        {'pilot':pilot,'select':select,'evaluate':evaluate}[a.stage](a.out)
    elif a.stage=='e0':
        from historical import historical
        historical(a.out)
    elif a.stage=='analyze':
        from analysis import analyze
        analyze(a.out)
    else:
        from verify import verify
        verify(a.out)


if __name__=='__main__':
    main()
