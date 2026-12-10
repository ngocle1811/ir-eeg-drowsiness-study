"""Read-only integrity and publication-scope check of the completed review pack."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import warnings
from completion_guard import require_complete

HERE=Path(__file__).resolve().parent
RUN=Path('ir_eeg_poc/outputs/massoz_forecast120_20261210_run01/execution_v1')
FORBIDDEN={'.edf','.avi','.mp4','.mov','.mat','.npz','.npy','.pt','.pth','.net','.onnx',
           '.joblib','.sqlite','.sqlite3','.db','.pem','.key'}
SECRETS=[re.compile(r'\bgh[pousr]_[A-Za-z0-9]{30,}\b'),
         re.compile(r'\bgithub_pat_[A-Za-z0-9_]{30,}\b'),
         re.compile(r'\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{35,}\b'),
         re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def verify(root):
    manifest=read(HERE/'MANIFEST.json');errors=[];names=set();syntax=0;json_count=0
    for row in manifest['files']:
        name=row['path'];p=root/name
        if name in names:errors.append('Duplicate path: '+name)
        names.add(name)
        if not p.resolve().is_relative_to(root) or not p.is_file():
            errors.append('Missing/unsafe file: '+name);continue
        if p.suffix.lower() in FORBIDDEN or p.name in {'.env','kaggle.json'}:
            errors.append('Forbidden publication type: '+name)
        if sha(p)!=row['sha256'] or p.stat().st_size!=row['bytes']:
            errors.append('Hash/size mismatch: '+name)
        if row['bytes']>5_000_000:errors.append('File exceeds 5 MB: '+name)
        try:text=p.read_text(encoding='utf-8-sig')
        except UnicodeDecodeError:
            if p.suffix.lower() not in {'.png','.pdf'}:errors.append('Unexpected binary: '+name)
            continue
        if any(pattern.search(text) for pattern in SECRETS):errors.append('Secret-like pattern; value withheld: '+name)
        if p.suffix=='.py':
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',SyntaxWarning);ast.parse(text,filename=name)
                syntax+=1
            except SyntaxError:errors.append('Python syntax: '+name)
        if p.suffix=='.json':
            try:json.loads(text);json_count+=1
            except ValueError:errors.append('Invalid JSON: '+name)
    docs=[root/'README.md',*HERE.glob('*.md'),root/RUN/'BAO_CAO_SO_SANH.md']
    links=0
    for p in docs:
        for target in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8-sig')):
            if target.startswith(('http://','https://','mailto:','#')):continue
            target=target.split('#',1)[0]
            links+=1
            if target and not (p.parent/target).exists():
                errors.append(f'Broken current-document link: {p.relative_to(root)} -> {target}')
    try:require_complete(root/RUN)
    except (RuntimeError,KeyError,FileNotFoundError) as e:errors.append('Completion gate: '+str(e))
    locked=read(root/RUN/'preflight.json')['code_hashes']
    locked_checks=0;unpublished_locked=[]
    for original,expected in locked.items():
        normal=original.replace('\\','/')
        if '/ir_eeg_poc/' not in normal:raise ValueError('Unrecognized frozen code path')
        rel='ir_eeg_poc/'+normal.split('/ir_eeg_poc/',1)[1]
        if Path(rel).suffix in {'.npz','.npy','.pt','.pth'}:
            unpublished_locked.append(rel)
            continue
        if not (root/rel).is_file() or sha(root/rel)!=expected:errors.append('Locked code changed: '+rel)
        locked_checks+=1
    amendments=read(HERE/'PUBLICATION_AMENDMENTS.json')
    for row in amendments['changes']:
        if sha(root/row['path'])!=row['after_sha256']:errors.append('Amendment target mismatch: '+row['path'])
        if sha(root/row['original'])!=row['before_sha256']:errors.append('Amendment original mismatch: '+row['path'])
    # Historical artifact hashes refer to the retained original report source.
    expected=read(root/RUN/'artifact_hashes.json')['report.py']
    if sha(HERE/'historical/report_before_completion_guard.py')!=expected:
        errors.append('Original report no longer matches historical artifact hash')
    return dict(passed=not errors,files=len(names),python_syntax_checked=syntax,json_parsed=json_count,
        current_document_links_checked=links,locked_code_hashes_checked=locked_checks,
        unpublished_locked_data=unpublished_locked,
        completion_gate_checked=True,errors=errors,new_training=False,
        limits='Integrity/publication check only; other inherited files and links in historical reports are outside this link scan. Common secret-pattern scan is not exhaustive.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HERE.parents[1]);parser.add_argument('--output',type=Path)
    args=parser.parse_args();result=verify(args.root.resolve())
    rendered=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if args.output:args.output.write_text(rendered,encoding='utf-8')
    print(rendered);raise SystemExit(0 if result['passed'] else 1)
