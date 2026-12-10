"""Check local writing, pinned artifacts and original source integrity."""
from pathlib import Path
import ast
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).resolve().parent
AUDIT=ROOT.parent/"massoz_precomparison_audit_20261210_run01"
def sha(p):
    with Path(p).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def main():
    before={}
    for name in ("source_hashes_before.json","B_source_hashes_before.json"):
        before.update(json.loads((AUDIT/name).read_text(encoding="utf-8-sig")))
    changed=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n,(path,digest) in enumerate(zip(before,pool.map(sha,before)),1):
            if digest!=before[path]:changed.append(path)
            if n%100==0:print("Checked original files:",n,flush=True)
    assert not changed,changed
    for p in ROOT.glob("*.py"):ast.parse(p.read_text(encoding="utf-8"))
    rows=json.loads((ROOT/"development_session_mapping.json").read_text())
    assert len(rows)==29 and len({x["local"] for x in rows})==29
    downloads=json.loads((ROOT/"download_manifest.json").read_text())
    for d in downloads:
        p=ROOT/"upstream"/d["path"]
        assert p.stat().st_size==d["bytes"] and sha(p)==d["sha256"],p
    links=0
    for name in ("VIET_QUYEN_TRUOC.md","TRANG_THAI_SO_SANH.md"):
        for link in re.findall(r"\]\(([^)]+)\)",(ROOT/name).read_text(encoding="utf-8")):
            if "://" not in link:
                assert (ROOT/link).exists(),link
                links+=1
    numerical=json.loads((ROOT/"port_verification.json").read_text())
    assert numerical["passed"] and not numerical["training_executed"]
    report=dict(preparation_checks_passed=True,comparison_complete=False,
                source_files_verified_unchanged=len(before),changed_sources=changed,
                local_links_checked=links,downloaded_artifacts_verified=len(downloads),
                mapped_development_sessions=29,training_executed=False,
                prepare_executed=False,human_labels_modified=False,
                ready_for_primary_forecast_comparison=False)
    (ROOT/"preparation_verification.json").write_text(json.dumps(report,indent=2))
    manifest={str(p.relative_to(ROOT)):sha(p) for p in ROOT.rglob("*")
              if p.is_file() and p.name!="artifact_hashes.json" and "__pycache__" not in p.parts}
    (ROOT/"artifact_hashes.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps(report))
if __name__=="__main__":
    main()

