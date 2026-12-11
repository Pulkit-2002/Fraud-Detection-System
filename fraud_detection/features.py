"""Feature engineering.

Design rules (each fixes a problem in the original notebook):

* Customer IDs are never used as numbers. Label-encoding ``nameOrig``/``nameDest`` and adding
  them (the old ``TransactionPath``) produces meaningless values.
* Everything is vectorised; the old ``DataFrame.apply(axis=1)`` over 6.3M rows takes minutes.
* ``isFraud`` is never used to build a feature, and history features only look at the *past*,
  so nothing leaks from the future or from the label.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import TYPES


def _signed_log(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def build_features(df: pd.DataFrame, use_history: bool = True) -> pd.DataFrame:
    """Return a float32 feature matrix aligned with ``df``'s index.

    Balance-consistency features are the key signal in this data: for an honest transaction
    ``old - amount == new`` for the sender and ``old + amount == new`` for the receiver.
    Takeover fraud empties the sender's account, and PaySim fraud often leaves the receiver's
    balance untouched.
    """
    amount = df["amount"].to_numpy(dtype="float64")
    old_o = df["oldbalanceOrg"].to_numpy(dtype="float64")
    new_o = df["newbalanceOrig"].to_numpy(dtype="float64")
    old_d = df["oldbalanceDest"].to_numpy(dtype="float64")
    new_d = df["newbalanceDest"].to_numpy(dtype="float64")
    typ = df["type"].astype(str).to_numpy()
    dest = df["nameDest"].astype(str)

    feats = {f"type_{t}": (typ == t) for t in TYPES}
    feats["log_amount"] = np.log1p(amount)
    feats["log_oldbalance_orig"] = np.log1p(old_o)
    feats["log_oldbalance_dest"] = np.log1p(old_d)
    feats["orig_balance_error"] = _signed_log(old_o - amount - new_o)
    feats["dest_balance_error"] = _signed_log(old_d + amount - new_d)
    feats["orig_emptied"] = (new_o == 0) & (old_o > 0)
    feats["amount_over_balance"] = np.clip(amount / (old_o + 1.0), 0, 10)
    feats["dest_is_merchant"] = dest.str.startswith("M").to_numpy()
    feats["dest_balance_untouched"] = (old_d == 0) & (new_d == 0)
    feats["hour_of_day"] = (df["step"].to_numpy() % 24)
    if use_history:
        # how many earlier transactions already went to this destination (causal: past rows only)
        order = np.argsort(df["step"].to_numpy(), kind="stable")
        prior = np.empty(len(df), dtype="float64")
        prior[order] = dest.iloc[order].groupby(dest.iloc[order].to_numpy(), sort=False).cumcount().to_numpy()
        feats["log_dest_prior_txns"] = np.log1p(prior)
    return pd.DataFrame(feats, index=df.index).astype("float32")
