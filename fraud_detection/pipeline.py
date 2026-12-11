"""End-to-end experiment: features -> time split -> train several models -> honest evaluation."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import evaluate as ev
from .data import validate
from .features import build_features
from .models import candidates
from .split import Split, random_split, time_split, undersample_negatives


@dataclass
class Results:
    summary: dict
    metrics: pd.DataFrame            # one row per model, test-set results
    best_model: str
    importance: pd.Series            # permutation importance of the best model
    vif_raw: pd.Series
    vif_engineered: pd.Series
    split_comparison: pd.DataFrame | None
    y_test: np.ndarray = field(repr=False, default=None)
    amount_test: np.ndarray = field(repr=False, default=None)
    test_scores: dict = field(repr=False, default_factory=dict)
    models: dict = field(repr=False, default_factory=dict)
    thresholds: dict = field(repr=False, default_factory=dict)
    feature_names: list = field(repr=False, default_factory=list)


def vif(frame: pd.DataFrame) -> pd.Series:
    """Variance inflation factors from the inverse correlation matrix (no statsmodels needed).

    VIF_i = 1 / (1 - R_i^2); values above ~10 signal serious collinearity.
    """
    corr = np.corrcoef(frame.to_numpy(dtype="float64"), rowvar=False)
    return pd.Series(np.diag(np.linalg.pinv(corr)), index=frame.columns)


def dataset_summary(df: pd.DataFrame) -> dict:
    y = df["isFraud"].to_numpy()
    by_type = df.groupby("type", observed=True)["isFraud"].agg(["size", "sum"])
    by_type.columns = ["transactions", "fraud"]
    out = {
        "rows": int(len(df)),
        "fraud": int(y.sum()),
        "fraud_rate": float(y.mean()),
        "steps": int(df["step"].max() - df["step"].min() + 1),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "by_type": by_type,
        "fraud_amount_total": float(df.loc[df.isFraud == 1, "amount"].sum()),
        "fraud_amount_median": float(df.loc[df.isFraud == 1, "amount"].median()),
        "legit_amount_median": float(df.loc[df.isFraud == 0, "amount"].median()),
        "always_legit_accuracy": ev.baseline_always_legit(y)["accuracy"],
    }
    if "isFlaggedFraud" in df:  # the rule that was already in place
        flagged = df["isFlaggedFraud"].to_numpy() == 1
        out["rule_flags"] = int(flagged.sum())
        out["rule_recall"] = float((flagged & (y == 1)).sum() / max(y.sum(), 1))
    return out


def _fit_and_score(models, X, y, split: Split, neg_ratio, seed):
    train_idx = undersample_negatives(y, split.train, neg_ratio, seed)
    Xtr, ytr = X.iloc[train_idx], y[train_idx]
    fitted, val_scores, test_scores, fit_seconds = {}, {}, {}, {}
    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(Xtr, ytr)
        fit_seconds[name] = time.perf_counter() - t0
        fitted[name] = model
        val_scores[name] = model.predict_proba(X.iloc[split.val])[:, 1]
        test_scores[name] = model.predict_proba(X.iloc[split.test])[:, 1]
    return fitted, val_scores, test_scores, fit_seconds, len(train_idx)


def run(df: pd.DataFrame, *, neg_ratio: int = 50, review_cost: float = 50.0, seed: int = 0, fast: bool = False,
        use_history: bool = True, compare_random_split: bool = True, n_jobs: int = -1) -> Results:
    df = validate(df).reset_index(drop=True)
    y = df["isFraud"].to_numpy()
    amount = df["amount"].to_numpy()
    X = build_features(df, use_history)
    split = time_split(df["step"])
    if y[split.train].sum() == 0 or y[split.val].sum() == 0 or y[split.test].sum() == 0:
        raise ValueError("Train, validation and test blocks must each contain fraud; use more data (--nrows) or a longer period.")

    models = candidates(seed, n_jobs, fast)
    fitted, val_s, test_s, secs, n_train = _fit_and_score(models, X, y, split, neg_ratio, seed)

    rows, thresholds = [], {}
    yv, av, yt, at = y[split.val], amount[split.val], y[split.test], amount[split.test]
    for name in fitted:
        t_f1 = ev.best_f1_threshold(yv, val_s[name])                      # chosen on validation, applied to test
        t_cost = ev.cost_optimal_threshold(yv, val_s[name], av, review_cost)
        thresholds[name] = {"f1": t_f1, "cost": t_cost}
        m_f1 = ev.summarise(yt, test_s[name], at, t_f1, review_cost)
        m_cost = ev.summarise(yt, test_s[name], at, t_cost, review_cost)
        rows.append({
            "model": name,
            "val_pr_auc": ev.summarise(yv, val_s[name], av, t_f1)["pr_auc"],
            "test_pr_auc": m_f1["pr_auc"], "test_roc_auc": m_f1["roc_auc"],
            "precision": m_f1["precision"], "recall": m_f1["recall"], "f1": m_f1["f1"],
            "recall_at_90_precision": ev.recall_at_precision(yt, test_s[name], 0.9),
            "fraud_value_caught_pct": m_f1["fraud_value_caught_pct"],
            "alerts": m_f1["alerts"], "tp": m_f1["tp"], "fp": m_f1["fp"], "fn": m_f1["fn"],
            "cost_policy_net_savings": m_cost["net_savings"],
            "cost_policy_recall": m_cost["recall"], "cost_policy_alerts": m_cost["alerts"],
            "fit_seconds": secs[name],
        })
    metrics = pd.DataFrame(rows).set_index("model")
    best = str(metrics["val_pr_auc"].idxmax())  # model choice uses validation only, never the test block

    # permutation importance on the test block (all fraud rows + a sample of legit rows)
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(yt == 1)[:2000]
    neg = rng.choice(np.flatnonzero(yt == 0), min(20_000, int((yt == 0).sum())), replace=False)
    sub = split.test[np.concatenate([pos, neg])]
    pi = permutation_importance(fitted[best], X.iloc[sub], y[sub], scoring="average_precision",
                                n_repeats=3, random_state=seed, n_jobs=1)
    importance = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)

    raw_cols = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
    cont = [c for c in X.columns if not c.startswith("type_") and X[c].nunique() > 2]
    sample = np.random.default_rng(seed).choice(len(df), min(len(df), 500_000), replace=False)
    vif_raw = vif(df.iloc[sample][raw_cols]).sort_values(ascending=False)
    vif_eng = vif(X.iloc[sample][cont]).sort_values(ascending=False)

    comparison = None
    if compare_random_split:  # how much does a random split flatter the best model?
        rs = random_split(y, seed=seed)
        f2, v2, t2, _, _ = _fit_and_score({best: candidates(seed, n_jobs, fast)[best]}, X, y, rs, neg_ratio, seed)
        thr = ev.best_f1_threshold(y[rs.val], v2[best])
        m_rand = ev.summarise(y[rs.test], t2[best], amount[rs.test], thr)
        m_time = ev.summarise(yt, test_s[best], at, thresholds[best]["f1"])
        comparison = pd.DataFrame({"time-based split": m_time, "random split": m_rand}).loc[
            ["pr_auc", "roc_auc", "precision", "recall", "f1"]]

    return Results(
        summary={**dataset_summary(df), "n_train_rows": n_train, "neg_ratio": neg_ratio, "review_cost": review_cost,
                 "test_rows": int(len(split.test)), "test_fraud": int(yt.sum()),
                 "train_steps": (int(df['step'].iloc[split.train].min()), int(df['step'].iloc[split.train].max())),
                 "test_steps": (int(df['step'].iloc[split.test].min()), int(df['step'].iloc[split.test].max()))},
        metrics=metrics, best_model=best, importance=importance, vif_raw=vif_raw, vif_engineered=vif_eng,
        split_comparison=comparison, y_test=yt, amount_test=at, test_scores=test_s, models=fitted,
        thresholds=thresholds, feature_names=list(X.columns),
    )
