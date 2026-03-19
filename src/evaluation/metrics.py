# src/evaluation/metrics.py
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

def evaluate_classification(y_true, y_pred, y_proba=None, num_classes=2):
    metrics = {}
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))

    avg = "binary" if num_classes == 2 else "macro"
    metrics["f1"] = float(f1_score(y_true, y_pred, average=avg))

    if num_classes == 2 and y_proba is not None:
        metrics["auc"] = float(roc_auc_score(y_true, y_proba))
    else:
        metrics["auc"] = None

    return metrics