from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances


DistanceMetric = Literal["cosine", "euclidean", "manhattan"]
Transform = Literal["none", "log1p"]


@dataclass
class GraphConfig:
    dataset: str
    k: int = 10
    metric: DistanceMetric = "cosine"
    transform: Transform = "log1p"
    symmetrize: bool = True
    save_distance: bool = True


def load_features_csv(features_path: Path) -> np.ndarray:
    """
    Load features saved without header (your 2_OTU/*.csv format).
    Returns X: (N, F) float32.
    """
    df = pd.read_csv(features_path, header=None)
    X = df.values.astype(np.float32)
    return X


def apply_transform(X: np.ndarray, transform: Transform) -> np.ndarray:
    if transform == "none":
        return X
    if transform == "log1p":
        return np.log1p(X)
    raise ValueError(f"Unknown transform: {transform}")


def compute_distance_matrix(X: np.ndarray, metric: DistanceMetric) -> np.ndarray:
    if metric == "manhattan":
        metric_sklearn = "manhattan"
    else:
        metric_sklearn = metric  # cosine, euclidean
    D = pairwise_distances(X, metric=metric_sklearn).astype(np.float32)
    np.fill_diagonal(D, np.inf)
    return D


def knn_adjacency(D: np.ndarray, k: int, symmetrize: bool = True) -> np.ndarray:
    """
    Build kNN adjacency from distance matrix D (N,N), where smaller = closer.
    Returns A (N,N) with 0/1 int8 entries.
    """
    N = D.shape[0]
    A = np.zeros((N, N), dtype=np.int8)

    nn_idx = np.argsort(D, axis=1)[:, :k]  # (N,k)
    rows = np.arange(N)[:, None]
    A[rows, nn_idx] = 1

    if symmetrize:
        A = np.maximum(A, A.T)

    np.fill_diagonal(A, 0)
    return A


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def build_and_save_graph(
    data_root: Path,
    out_graph_dir: Path,
    cfg: GraphConfig,
) -> dict:
    """
    Build a sample-similarity graph from OTU/features csv and save outputs.

    Expects:
      data_root/2_OTU/{dataset}_features.csv   OR  data_root/2_OTU/GDMicro_T2D_features.csv naming
    We will support both:
      - if cfg.dataset already includes 'GDMicro_T2D', we use that directly.
    """
    out_graph_dir.mkdir(parents=True, exist_ok=True)

    # Resolve feature file
    candidates = [
        data_root / "2_OTU" / f"{cfg.dataset}_features.csv",
        data_root / "2_OTU" / f"{cfg.dataset}features.csv",
        data_root / "2_OTU" / f"{cfg.dataset}.csv",
        data_root / "2_OTU" / "GDMicro_T2D_features.csv" if cfg.dataset == "GDMicro_T2D" else None,
    ]
    candidates = [p for p in candidates if p is not None]

    features_path = None
    for p in candidates:
        if p.exists():
            features_path = p
            break
    if features_path is None:
        raise FileNotFoundError(
            "Could not find features csv. Tried:\n" + "\n".join(str(p) for p in candidates)
        )

    X = load_features_csv(features_path)
    X_used = apply_transform(X, cfg.transform)

    D = compute_distance_matrix(X_used, cfg.metric)
    A = knn_adjacency(D, k=cfg.k, symmetrize=cfg.symmetrize)

    deg = A.sum(axis=1)
    stats = {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "metric": cfg.metric,
        "transform": cfg.transform,
        "k": int(cfg.k),
        "symmetrize": bool(cfg.symmetrize),
        "edges_directed": int(A.sum()),
        "degree_min": int(deg.min()),
        "degree_mean": float(deg.mean()),
        "degree_max": int(deg.max()),
        "isolated_nodes": int((deg == 0).sum()),
        "features_path": str(features_path),
    }

    # Save files
    adj_path = out_graph_dir / f"{cfg.dataset}_adj_knn{cfg.k}_{cfg.metric}_{cfg.transform}.csv"
    pd.DataFrame(A).to_csv(adj_path, index=False)

    dist_path = None
    if cfg.save_distance:
        dist_path = out_graph_dir / f"{cfg.dataset}_dist_{cfg.metric}_{cfg.transform}.csv"
        pd.DataFrame(D).to_csv(dist_path, index=False)

    cfg_path = out_graph_dir / f"{cfg.dataset}_graph_config_knn{cfg.k}_{cfg.metric}_{cfg.transform}.json"
    save_json(cfg_path, {"config": asdict(cfg), "stats": stats})

    stats["adj_path"] = str(adj_path)
    stats["dist_path"] = None if dist_path is None else str(dist_path)
    stats["config_path"] = str(cfg_path)

    return stats


if __name__ == "__main__":
    # Example CLI-style usage (edit paths if you run as a script)
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    DATA_ROOT = PROJECT_ROOT / "external" / "boosting-graphsage" / "data"
    OUT_DIR = PROJECT_ROOT / "data" / "graphs"

    cfg = GraphConfig(dataset="GDMicro_T2D", k=10, metric="cosine", transform="log1p", symmetrize=True)
    stats = build_and_save_graph(DATA_ROOT, OUT_DIR, cfg)
    print(json.dumps(stats, indent=2))