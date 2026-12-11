"""Metrics suited to extreme class imbalance, and cost-based threshold selection.

Accuracy is nearly useless here: when 99.87% of transactions are legitimate, "always say legit"
scores 99.87%. We use precision-recall metrics and, because missing a 5M fraud is not the same as
missing a 50 one, amount-weighted results as well.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thr[int(np.argmax(f1))])


def cost_optimal_threshold(y: np.ndarray, p: np.ndarray, amount: np.ndarray, review_cost: float) -> float:
    """Threshold that maximises *net savings* = fraud value caught - review_cost x alerts raised.

    Every alert costs ``review_cost`` (analyst time, customer friction) whether or not it is fraud.
    Sorting by score makes this one cumulative sum instead of a search over thresholds.
    """
    order = np.argsort(-p, kind="stable")
    caught = np.cumsum((amount * y)[order])
    net = caught - review_cost * np.arange(1, len(p) + 1)
    k = int(np.argmax(net))
    if net[k] <= 0:  # no alerting policy pays for itself
        return float(np.inf)
    return float(p[order][k])


def summarise(y: np.ndarray, p: np.ndarray, amount: np.ndarray, threshold: float, review_cost: float = 0.0) -> dict:
    """Threshold-free metrics plus everything at a chosen threshold."""
    pred = p >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    fraud_value = float(amount[y == 1].sum())
    caught_value = float(amount[pred & (y == 1)].sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "alerts": tp + fp,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "fraud_value_caught_pct": caught_value / fraud_value if fraud_value else 0.0,
        "net_savings": caught_value - review_cost * (tp + fp),
    }


def recall_at_precision(y: np.ndarray, p: np.ndarray, min_precision: float = 0.9) -> float:
    """Highest recall achievable while keeping precision >= ``min_precision``."""
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= min_precision
    return float(rec[ok].max()) if ok.any() else 0.0


def baseline_always_legit(y: np.ndarray) -> dict:
    """What the useless 'predict everything legit' model scores - the bar accuracy must beat."""
    return {"accuracy": float(np.mean(y == 0)), "recall": 0.0}
