"""Refresh review scripts/docs and both publication ledgers in a prepared staging tree."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

HERE=Path('handoff/2026-12-10-massoz-completed')
OLD=Path('handoff/2026-12-10-research-review')
EXCLUDED={'MANIFEST.json','VALIDATION.json','PUBLISH_RECEIPT.json','PUBLICATION_AMENDMENTS.json'}


def refresh(root,stage):
    if not stage.is_relative_to(root/'tmp') or not (stage/HERE/'MANIFEST.json').is_file():
        raise ValueError('Expected a prepared workspace staging tree')
    for p in (root/HERE).iterdir():
        if p.is_file() and p.suffix in {'.py','.md','.json'} and p.name not in EXCLUDED:
            shutil.copyfile(p,stage/HERE/p.name)
    def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
    def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    current=read(stage/HERE/'MANIFEST.json');legacy=read(stage/OLD/'MANIFEST.json')
    rows={r['path']:r for r in current['files'] if r['path']!=(OLD/'MANIFEST.json').as_posix()}
    for p in (stage/HERE).rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and not (p.parent==stage/HERE and p.name in {'MANIFEST.json','VALIDATION.json','PUBLISH_RECEIPT.json'}):
            name=p.relative_to(stage).as_posix();rows.setdefault(name,{'path':name,'role':'review_evidence'})
    for name,row in rows.items():
        p=stage/name;row.update(sha256=digest(p),bytes=p.stat().st_size)
    # The older checker only accepts PNG binaries; keep its ledger at that scope.
    legacy['files']=[r for _,r in sorted(rows.items()) if not r['path'].endswith('.pdf')]
    (stage/OLD/'MANIFEST.json').write_text(json.dumps(legacy,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    p=stage/OLD/'MANIFEST.json'
    rows[(OLD/'MANIFEST.json').as_posix()]=dict(path=(OLD/'MANIFEST.json').as_posix(),sha256=digest(p),bytes=p.stat().st_size,role='updated_legacy_manifest')
    current['files']=[r for _,r in sorted(rows.items())]
    (stage/HERE/'MANIFEST.json').write_text(json.dumps(current,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'files':len(rows),'bytes':sum(r['bytes'] for r in rows.values())}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path);p.add_argument('--stage',required=True,type=Path)
    args=p.parse_args();refresh(args.root.resolve(),args.stage.resolve())
