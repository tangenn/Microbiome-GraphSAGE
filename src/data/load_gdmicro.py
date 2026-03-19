# src/data/load_gdmicro.py
from pathlib import Path
import numpy as np
import pandas as pd

def load_gdmicro(dataset_name: str, data_root: Path):
    """
    Load GDMicro-style microbiome dataset.

    Expected files:
      data_root/2_OTU/{dataset_name}_features.csv
      data_root/2_OTU/{dataset_name}_labels.csv
    """
    feat_path = data_root / "2_OTU" / f"{dataset_name}_features.csv"
    label_path = data_root / "2_OTU" / f"{dataset_name}_labels.csv"

    if not feat_path.exists():
        raise FileNotFoundError(feat_path)
    if not label_path.exists():
        raise FileNotFoundError(label_path)

    X_df = pd.read_csv(feat_path)
    y_df = pd.read_csv(label_path)

    X = X_df.values.astype(np.float32)

    # robust label extraction
    if y_df.shape[1] == 1:
        y_raw = y_df.iloc[:, 0].values
    else:
        y_raw = y_df.iloc[:, -1].values

    classes, y = np.unique(y_raw, return_inverse=True)

    info = {
        "n_samples": len(y),
        "n_features": X.shape[1],
        "classes": classes.tolist(),
        "class_counts": np.bincount(y).tolist(),
    }

    return X, y, info