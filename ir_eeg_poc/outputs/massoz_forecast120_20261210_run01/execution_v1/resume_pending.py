"""Resume unfinished people in fresh processes; do not modify the locked trainer."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parent
ARMS = ("CAM36", "GEOMETRIC", "AUTHORSEQ")
PEOPLE = list(range(2, 15))


def complete(person):
    return all((ROOT / "folds" / f"{arm}_{person}{suffix}").exists()
               for arm in ARMS
               for suffix in ((".npz", ".json") if arm == "CAM36" else (".npz", ".json", ".pt")))


def verify_locked():
    from data import read, sha
    checks = read(ROOT / "preflight.json")
    assert checks["passed"]
    for manifest in (checks["code_hashes"], read(ROOT / "source_hashes.json")):
        for path, expected in manifest.items():
            assert sha(path) == expected, path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--person", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--legacy-people", type=int, nargs="*", default=[2, 3, 4, 5])
    args = parser.parse_args()
    verify_locked()
    if args.person is not None:
        from train import run_fold
        run_fold(args.person, list(ARMS))
        return
    legacy = set(args.legacy_people)
    pending = [p for p in PEOPLE if p not in legacy and not complete(p)]
    active = {}
    started = time.monotonic()
    last = None
    log_dir = ROOT / "execution_logs"
    log_dir.mkdir(exist_ok=True)
    while pending or active or any(not complete(p) for p in legacy):
        for person, (process, handle) in list(active.items()):
            code = process.poll()
            if code is not None:
                handle.close()
                del active[person]
                if code != 0 or not complete(person):
                    raise RuntimeError(f"Person {person} failed; see execution_logs/person_{person}.log")
                print(json.dumps(dict(person=person,completed=True)), flush=True)
        legacy_active = [p for p in legacy if not complete(p)]
        while pending and len(active) + len(legacy_active) < args.workers:
            person = pending.pop(0)
            if complete(person):
                continue
            handle = (log_dir / f"person_{person}.log").open("a", encoding="utf-8")
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                        "--person", str(person)],
                                       cwd=str(ROOT), stdout=handle, stderr=subprocess.STDOUT,
                                       env=env, creationflags=0x08000000 if os.name == "nt" else 0)
            active[person] = (process, handle)
            print(json.dumps(dict(person=person,started=True,pid=process.pid)), flush=True)
        state = dict(completed_people=[p for p in PEOPLE if complete(p)],
                     legacy_running_people=sorted(legacy_active),
                     fresh_running_people=sorted(active), pending_people=pending)
        (ROOT / "resume_progress.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        marker = json.dumps(state)
        if marker != last:
            print(marker, flush=True)
            last = marker
        if time.monotonic() - started > 8 * 3600:
            raise TimeoutError("Resume timeout; inspect existing jobs before restarting")
        time.sleep(5)
    assert all(complete(p) for p in PEOPLE)
    verify_locked()
    payload = dict(state="completed", people=PEOPLE, arms=list(ARMS),
                   execution="fresh_process_per_person_after_pool_thread_initialization_failure",
                   locked_training_code_unchanged=True)
    temporary = ROOT / "training_completion.tmp"
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(ROOT / "training_completion.json")
    print("TRAINING_COMPLETED_ALL_39", flush=True)


if __name__ == "__main__":
    main()
