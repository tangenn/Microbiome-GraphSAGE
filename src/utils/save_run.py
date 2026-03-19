# src/utils/save_run.py
import json
import time
from pathlib import Path

def make_run_dir(root: Path, exp_name: str):
    ts = time.strftime("%Y%m%d-%H%M%S")
    out_dir = root / "experiments" / exp_name / ts
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir

def save_json(path: Path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)