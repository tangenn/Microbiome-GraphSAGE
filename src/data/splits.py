# src/data/splits.py
import json
import numpy as np
from sklearn.model_selection import train_test_split

def create_split(y, seed=22, test_size=0.2, val_size=0.2):
    idx = np.arange(len(y))

    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, random_state=seed, stratify=y
    )

    train_idx, val_idx = train_test_split(
        train_idx,
        test_size=val_size,
        random_state=seed,
        stratify=y[train_idx],
    )

    return {
        "seed": seed,
        "train_idx": train_idx.tolist(),
        "val_idx": val_idx.tolist(),
        "test_idx": test_idx.tolist(),
    }

def save_split(split, path):
    with open(path, "w") as f:
        json.dump(split, f, indent=2)

def load_split(path):
    with open(path, "r") as f:
        return json.load(f)