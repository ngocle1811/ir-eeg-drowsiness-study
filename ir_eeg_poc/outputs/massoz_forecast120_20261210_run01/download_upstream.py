"""Download only public, pinned Massoz artifacts; verify every Git blob."""
from pathlib import Path
import hashlib
import json
import urllib.request

ROOT = Path(__file__).resolve().parent
COMMIT = "1b17171090311f7171d0ac37f9e9081700fb1d07"
TREE = {x["path"]: x for x in json.loads((ROOT/"upstream_tree.json").read_text())}
MAPPING = json.loads((ROOT/"development_session_mapping.json").read_text())
paths = [x["sequence"] for x in MAPPING]
paths += ["models/ieye2eld/ieye2eld_0.20510455.net"]
manifest = []
for path in paths:
    target = ROOT/"upstream"/path
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://raw.githubusercontent.com/QMassoz/mts-drowsiness/{COMMIT}/{path}"
    if not target.exists():
        with urllib.request.urlopen(url, timeout=45) as response:
            data = response.read(75_000_000)
        blob = hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        assert len(data) == TREE[path]["size"] and blob == TREE[path]["sha"], path
        target.write_bytes(data)
    data = target.read_bytes()
    blob = hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
    assert len(data) == TREE[path]["size"] and blob == TREE[path]["sha"], path
    manifest.append(dict(path=path,url=url,bytes=len(data),git_blob=blob,sha256=hashlib.sha256(data).hexdigest()))
    print(f"Verified {path} ({len(data)} bytes)", flush=True)
(ROOT/"download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

