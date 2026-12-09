"""Record the agreed reduced protocol before viewing real model scores."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

root = Path(__file__).resolve().parents[1]
protocol = {
    "locked_at_utc": datetime.now(timezone.utc).isoformat(),
    "scope": "Exploratory development on previously used DROZY participants 2-14",
    "target": "Past camera [t-60,t) predicts mean valid RT >=450ms in [t+30,t+60); not an observed drowsiness onset",
    "cohort": {"windows": 248, "positive": 51, "negative": 197, "participants": 13},
    "split": "13 outer person holdouts; 3 disjoint inner person folds each",
    "threshold": "Maximize inner person-mean recall with inner person-mean FPR <=0.20; lower FPR then higher threshold break ties. No outer tuning.",
    "stages": {
        "R0": "4 eyebrow/mouth summaries, fixed logistic C=0.3",
        "R1": "R0 plus 6 frozen eye summaries, same logistic C=0.3",
        "R2": "One existing causal TCN-GRU, 30 epochs, seeds 11/29/47; inspect R0/R1 changed cases first if eyes do not help",
        "R3": "Selected camera student, camera+past-PVT teacher, beta=0.5",
        "R4": "Same student, camera+past-EEG teacher, beta=0.5"
    },
    "teacher_selection": "Choose camera using only inner person-held-out scores per outer fold; match no-teacher baseline. If R2 is run, integrate it into that selection before teacher scoring.",
    "report": "Pooled confusion counts and person-mean recall/FPR/BACC, paired bootstrap by participant, observed outer FPR even if above cap",
    "limits": ["No new-eye training", "No head inputs", "No hyperparameter grid", "No claim of independent new-person validation", "No shutdown"],
    "sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in
               ("dataset.npz", "split.json", "code/evaluate_tabular.py", "code/evaluate_sequence.py")},
}
dest = root / "locked_protocol.json"
if dest.exists():
    raise RuntimeError("Existing protocol is immutable")
dest.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(dest)
