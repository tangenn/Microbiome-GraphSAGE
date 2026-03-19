from pathlib import Path
from datetime import datetime
import json


def make_run_dir(project_root: Path, experiment_name: str) -> Path:
    """
    Create experiments/<experiment_name>/<timestamp>/
    """
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = project_root / "experiments" / experiment_name / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)