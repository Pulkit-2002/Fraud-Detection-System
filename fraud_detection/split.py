"""Train / validation / test splitting.

Fraud models are deployed on *future* transactions, so the honest test is a **time-based** split:
train on the earliest hours, tune the decision threshold on the next block, and report results on
the latest block that was never touched. A random split (what the original notebook used) lets the
model see transactions from the same period it is graded on, which can make results look better (or just
different) than they will be in deployment.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Split:
    train: np.ndarray  # positional row indices
    val: np.ndarray
    test: np.ndarray


def time_split(step: pd.Series | np.ndarray, train_frac: float = 0.6, val_frac: float = 0.2) -> Split:
    """Split rows by ``step`` so that train < val < test in time (all rows of one step stay together)."""
    step = np.asarray(step)
    if not 0 < train_frac < 1 or not 0 < val_frac < 1 or train_frac + val_frac >= 1:
        raise ValueError("train_frac and val_frac must be in (0, 1) and sum to less than 1.")
    c_train = np.quantile(step, train_frac, method="higher")
    c_val = np.quantile(step, train_frac + val_frac, method="higher")
    idx = np.arange(len(step))
    return Split(idx[step <= c_train], idx[(step > c_train) & (step <= c_val)], idx[step > c_val])


def random_split(y: np.ndarray, train_frac: float = 0.6, val_frac: float = 0.2, seed: int = 0) -> Split:
    """Stratified random split (for comparison with the time split)."""
    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "test": []}
    for cls in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == cls))
        a, b = int(len(idx) * train_frac), int(len(idx) * (train_frac + val_frac))
        parts["train"].append(idx[:a])
        parts["val"].append(idx[a:b])
        parts["test"].append(idx[b:])
    return Split(*(np.sort(np.concatenate(parts[k])) for k in ("train", "val", "test")))


def undersample_negatives(y: np.ndarray, idx: np.ndarray, ratio: int, seed: int = 0) -> np.ndarray:
    """Keep every fraud row and at most ``ratio`` legitimate rows per fraud row (training data only).

    Makes training on millions of rows fast. Probabilities are no longer calibrated afterwards,
    which is why thresholds are chosen on the untouched validation block.
    """
    if ratio <= 0:
        return idx
    rng = np.random.default_rng(seed)
    pos = idx[y[idx] == 1]
    neg = idx[y[idx] == 0]
    keep = min(len(neg), ratio * max(len(pos), 1))
    return np.sort(np.concatenate([pos, rng.choice(neg, keep, replace=False)]))
