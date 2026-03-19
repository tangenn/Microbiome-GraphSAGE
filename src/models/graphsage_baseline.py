from __future__ import annotations

import copy
from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from torch_geometric.data import Data

from src.graphsage.model import GraphSAGE


@dataclass
class GraphSAGEConfig:
    embed_dim: int = 64
    num_layers: int = 2
    lr: float = 1e-3
    num_epochs: int = 300
    eval_every: int = 10
    patience: int = 10  # early stop checks (each check is eval_every epochs)


def build_subgraph_for_node(
    features_train: torch.Tensor,
    adj_train: torch.Tensor,
    features_node: torch.Tensor,
    neighbor_node: np.ndarray,
) -> Data:
    """
    Create a small subgraph with node 0 = target node, nodes 1..k = its neighbors in train set.
    Edges: target<->neighbor + neighbor-neighbor edges if they exist in adj_train.
    """
    features_neighbor = features_train[neighbor_node]
    x = torch.cat([features_node.unsqueeze(0), features_neighbor], dim=0)

    num_neighbors = len(neighbor_node)
    new_edges = []

    # connect target to each neighbor (undirected)
    for i in range(1, num_neighbors + 1):
        new_edges.append([0, i])
        new_edges.append([i, 0])

    # connect neighbors among themselves if edge exists in training adjacency
    for i in range(num_neighbors):
        for j in range(i + 1, num_neighbors):
            if adj_train[neighbor_node[i], neighbor_node[j]].item() == 1:
                new_edges.append([i + 1, j + 1])
                new_edges.append([j + 1, i + 1])

    edge_index = torch.tensor(new_edges, dtype=torch.long).t().contiguous()
    return Data(x=x, edge_index=edge_index)


@torch.no_grad()
def predict_probs_for_nodes(
    model: GraphSAGE,
    features_train: torch.Tensor,
    adj_train: torch.Tensor,
    features_nodes: torch.Tensor,
    neighbor_lists: List[np.ndarray],
    device: str,
) -> np.ndarray:
    model.eval()
    probs = []

    for features_node, neighbor_node in zip(features_nodes, neighbor_lists):
        sub = build_subgraph_for_node(features_train, adj_train, features_node, neighbor_node)
        sub = sub.to(device)
        out = model(sub.x, sub.edge_index)
        p = torch.softmax(out, dim=1)[0, 1].item()
        probs.append(p)

    return np.array(probs, dtype=np.float32)


def train_graphsage_baseline(
    features_train: torch.Tensor,
    features_val: torch.Tensor,
    features_test: torch.Tensor,
    labels_train: torch.Tensor,
    labels_val: torch.Tensor,
    labels_test: torch.Tensor,
    edge_index_train: torch.Tensor,
    neighbor_val: List[np.ndarray],
    neighbor_test: List[np.ndarray],
    adj_train: torch.Tensor,
    cfg: GraphSAGEConfig,
    device: str = "cpu",
) -> Tuple[GraphSAGE, Dict]:
    """
    Trains GraphSAGE on training nodes only, selects best checkpoint by val AUC,
    then evaluates on test.
    """
    num_feats = features_train.shape[1]
    model = GraphSAGE(num_feats, cfg.embed_dim, 2, num_layers=cfg.num_layers).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    criterion = nn.CrossEntropyLoss()

    best_state = None
    best_val_auc = -1.0
    no_improve = 0

    # Move tensors
    features_train = features_train.to(device)
    labels_train = labels_train.to(device)
    edge_index_train = edge_index_train.to(device)
    adj_train = adj_train.to(device)

    # val/test features stay on CPU; we move subgraphs in predict fn

    for epoch in range(1, cfg.num_epochs + 1):
        model.train()
        optimizer.zero_grad()
        out_train = model(features_train, edge_index_train)
        loss = criterion(out_train, labels_train)
        loss.backward()
        optimizer.step()

        if epoch % cfg.eval_every == 0:
            train_probs = torch.softmax(out_train, dim=1)[:, 1].detach().cpu().numpy()
            train_auc = roc_auc_score(labels_train.detach().cpu().numpy(), train_probs)

            val_probs = predict_probs_for_nodes(
                model=model,
                features_train=features_train.detach().cpu(),
                adj_train=adj_train.detach().cpu(),
                features_nodes=features_val,
                neighbor_lists=neighbor_val,
                device=device,
            )
            val_auc = roc_auc_score(labels_val.numpy(), val_probs)

            if val_auc > best_val_auc + 1e-6:
                best_val_auc = float(val_auc)
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1

            print(f"Epoch {epoch:03d} | loss {loss.item():.4f} | train_auc {train_auc:.4f} | val_auc {val_auc:.4f}")

            if no_improve >= cfg.patience:
                print("Early stopping.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Final evaluation
    model.eval()

    # Train metrics (AUC, acc, f1) on training nodes (direct)
    with torch.no_grad():
        out_train = model(features_train, edge_index_train)
        train_prob = torch.softmax(out_train, dim=1)[:, 1].cpu().numpy()
        train_pred = out_train.argmax(dim=1).cpu().numpy()

    y_train_np = labels_train.cpu().numpy()
    train_auc = float(roc_auc_score(y_train_np, train_prob))
    train_acc = float(accuracy_score(y_train_np, train_pred))
    train_f1 = float(f1_score(y_train_np, train_pred))

    # Val/Test via subgraph inference
    val_prob = predict_probs_for_nodes(model, features_train.cpu(), adj_train.cpu(), features_val, neighbor_val, device)
    test_prob = predict_probs_for_nodes(model, features_train.cpu(), adj_train.cpu(), features_test, neighbor_test, device)

    val_auc = float(roc_auc_score(labels_val.numpy(), val_prob))
    test_auc = float(roc_auc_score(labels_test.numpy(), test_prob))

    # threshold 0.5 for acc/f1
    test_pred = (test_prob >= 0.5).astype(int)
    test_acc = float(accuracy_score(labels_test.numpy(), test_pred))
    test_f1 = float(f1_score(labels_test.numpy(), test_pred))

    metrics = {
        "model": "graphsage",
        "best_val_auc": best_val_auc,
        "train_auc": train_auc,
        "train_acc": train_acc,
        "train_f1": train_f1,
        "val_auc": val_auc,
        "test_auc": test_auc,
        "test_acc": test_acc,
        "test_f1": test_f1,
        "config": asdict(cfg),
    }
    return model, metrics