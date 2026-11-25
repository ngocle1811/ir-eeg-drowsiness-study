"""Reproduce the two reviewed-data comparisons into a fresh output folder.

Does not modify the original results. --prepare-only copies the frozen inputs
and scripts without fitting any model.
"""
import argparse,json,shutil,subprocess,sys
from pathlib import Path
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr,'reconfigure'):sys.stderr.reconfigure(encoding='utf-8')
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'outputs/post_review_20261118_run01'

def prepare(destination):
    if destination.exists():raise ValueError('Thư mục đầu ra đã tồn tại; chọn một tên mới để giữ kết quả cũ')
    scripts=[SOURCE/'experiments'/name for name in ('common.py','run_A.py','run_B.py','verify_and_report.py')]
    required=[SOURCE/'data/manifest.json',*scripts]
    if any(not p.is_file() for p in required):raise ValueError('Thiếu bộ dữ liệu đã chốt hoặc mã thí nghiệm; cần chép đầy đủ artifacts theo README')
    destination.mkdir(parents=True)
    shutil.copytree(SOURCE/'data',destination/'data')
    (destination/'experiments').mkdir()
    for p in scripts:shutil.copyfile(p,destination/'experiments'/p.name)
    commands=[[sys.executable,str(destination/'experiments'/name)] for name in ('run_A.py','run_B.py','verify_and_report.py')]
    (destination/'reproduction_commands.json').write_text(json.dumps(commands,indent=2),encoding='utf-8')
    return commands

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--prepare-only',action='store_true');ap.add_argument('--stage',choices=('A','all'),default='all');args=ap.parse_args()
    destination=args.out if args.out.is_absolute() else ROOT/args.out
    # Worker scripts resolve project root from their output-directory depth.
    if destination.resolve().parent!=(ROOT/'outputs').resolve():ap.error('--out cần là một thư mục con trực tiếp của ir_eeg_poc/outputs')
    try:commands=prepare(destination)
    except (ValueError,OSError) as e:ap.exit(2,str(e)+'\n')
    if args.prepare_only:print('Đã chuẩn bị, chưa huấn luyện: '+str(destination));return
    for command in commands[:1 if args.stage=='A' else len(commands)]:subprocess.run(command,cwd=ROOT,check=True)
    print('Hoàn tất: '+str(destination))
if __name__=='__main__':main()
