# Brain MRI Pipeline - Copyright (c) 2026 Nazim Badache
# MIT License - https://github.com/i710M3D/brain-mri-pipeline

"""Metrics with the fixes from the review: hard-mask Dice, correctly named detection metrics."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def dice(pred, target, empty_score=1.0):
    """Dice on binary masks. Two empty masks count as a perfect match (healthy slice, nothing predicted)."""
    pred, target = np.asarray(pred).astype(bool), np.asarray(target).astype(bool)
    total = pred.sum() + target.sum()
    if total == 0:
        return empty_score
    return 2.0 * np.logical_and(pred, target).sum() / total


def iou(pred, target, empty_score=1.0):
    pred, target = np.asarray(pred).astype(bool), np.asarray(target).astype(bool)
    union = np.logical_or(pred, target).sum()
    if union == 0:
        return empty_score
    return np.logical_and(pred, target).sum() / union


def detection_metrics(scores, labels, threshold):
    """labels: 1 = tumor, 0 = healthy. Note: 'specificity' is what the original notebook printed as 'precision'."""
    scores, labels = np.asarray(scores), np.asarray(labels).astype(int)
    preds = (scores > threshold).astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    out = {
        "threshold": float(threshold),
        "accuracy": (tp + tn) / max(len(labels), 1),
        "recall": tp / max(tp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "specificity": tn / max(tn + fp, 1),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }
    if len(set(labels.tolist())) == 2:
        out["auroc"] = float(roc_auc_score(labels, scores))
    return out


def best_threshold(scores, labels):
    """Youden's J on a VALIDATION set. Never pick the threshold on the test set."""
    fpr, tpr, thr = roc_curve(labels, scores)
    return float(thr[np.argmax(tpr - fpr)])
