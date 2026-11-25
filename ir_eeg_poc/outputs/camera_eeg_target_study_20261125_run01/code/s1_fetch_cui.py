"""Fetch Figshare metadata for Cui unbalanced v1 (16586957), download raw dataset, and fetch Cui GitHub channel info."""
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(r"D:\test_cam\ir_eeg_poc")
EXT_DIR = ROOT / "data" / "external" / "cui_eeg"
EXT_DIR.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "outputs" / "camera_eeg_target_study_20261125_run01"

FIGSHARE_API = "https://api.figshare.com/v2/articles/16586957"
GITHUB_API_CONTENTS = "https://api.github.com/repos/cuijiancorbin/EEG-based-Cross-Subject-Driver-Drowsiness-Recognition-with-an-Interpretable-CNN/contents"


def fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 research-audit"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_text(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 research-audit"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="replace")


def download_file(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 research-audit"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as fh:
        total = int(resp.headers.get("Content-Length", "0") or 0)
        done = 0
        h = hashlib.sha256()
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            h.update(chunk)
            done += len(chunk)
            if total and done % (30 * 1024 * 1024) < 1024 * 1024:
                print(f"  downloaded {done/1e6:.1f} / {total/1e6:.1f} MB", flush=True)
    return done, h.hexdigest()


def main():
    print("1. Fetching Figshare metadata for Cui unbalanced v1 (16586957)...", flush=True)
    meta = fetch_json(FIGSHARE_API)
    (EXT_DIR / "figshare_16586957_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("  Title:", meta.get("title"), flush=True)
    print("  Version:", meta.get("version"), "License:", meta.get("license", {}).get("name"), flush=True)
    print("  Files:", [(f["name"], f["size"], f.get("computed_md5")) for f in meta.get("files", [])], flush=True)

    print("\n2. Fetching Cui GitHub repo file list & README/code...", flush=True)
    gh_files = fetch_json(GITHUB_API_CONTENTS)
    gh_dir = EXT_DIR / "github_ref"
    gh_dir.mkdir(exist_ok=True)
    (gh_dir / "contents.json").write_text(json.dumps(gh_files, indent=2), encoding="utf-8")
    for item in gh_files:
        name = item["name"]
        if item["type"] == "file" and (name.endswith((".py", ".md", ".txt", ".m")) and item["size"] < 200_000):
            txt = fetch_text(item["download_url"])
            (gh_dir / name).write_text(txt, encoding="utf-8")
            print(f"  Saved GitHub file: {name} ({len(txt)} chars)", flush=True)

    print("\n3. Downloading Figshare files...", flush=True)
    for f in meta.get("files", []):
        dest = EXT_DIR / f["name"]
        if dest.exists() and dest.stat().st_size == f["size"]:
            print(f"  Already exists with exact size: {dest.name} ({dest.stat().st_size} bytes)", flush=True)
            continue
        print(f"  Downloading {f['name']} ({f['size']/1e6:.1f} MB) from {f['download_url']}...", flush=True)
        nbytes, sha256 = download_file(f["download_url"], dest)
        print(f"  Done: {nbytes} bytes, sha256={sha256}", flush=True)

    # Also fetch Figshare metadata ONLY (not downloading 16.6GB!) for Cao v3 (7666055) to verify 30-channel order/reference/units
    print("\n4. Fetching Cao v3 metadata ONLY (7666055) for channel/unit verification...", flush=True)
    cao_meta = fetch_json("https://api.figshare.com/v2/articles/7666055")
    (EXT_DIR / "figshare_7666055_cao_meta_only.json").write_text(json.dumps(cao_meta, indent=2), encoding="utf-8")
    print("  Cao Title:", cao_meta.get("title"), flush=True)
    print("  Cao small text/doc files:", [(f["name"], f["size"]) for f in cao_meta.get("files", []) if f["size"] < 5_000_000], flush=True)
    for f in cao_meta.get("files", []):
        if f["size"] < 5_000_000 and any(f["name"].lower().endswith(ext) for ext in (".txt", ".md", ".pdf", ".csv", ".loc", ".ced", ".xlsx", ".m", ".docx")):
            dest = EXT_DIR / f"cao_doc_{f['name']}"
            if not dest.exists():
                nbytes, sha256 = download_file(f["download_url"], dest)
                print(f"  Saved Cao doc: {dest.name} ({nbytes} bytes, sha256={sha256})", flush=True)


if __name__ == "__main__":
    main()
