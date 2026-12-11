"""Charts (each returns the Figure and saves it when ``path`` is given)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve


def _done(fig, path):
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=140, bbox_inches="tight")
    return fig


def plot_pr_curves(res, path=None):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, p in res.test_scores.items():
        prec, rec, _ = precision_recall_curve(res.y_test, p)
        ax.plot(rec, prec, lw=2 if name == res.best_model else 1.2,
                label=f"{name} (PR-AUC {res.metrics.loc[name, 'test_pr_auc']:.3f})")
    ax.axhline(res.y_test.mean(), color="grey", ls="--", lw=1, label=f"No skill ({res.y_test.mean():.2%})")
    ax.set(xlabel="Recall (share of fraud caught)", ylabel="Precision (share of alerts that are fraud)",
           title="Precision-recall on the held-out future period", xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    return _done(fig, path)


def plot_confusion(res, path=None):
    m = res.metrics.loc[res.best_model]
    cm = np.array([[int(len(res.y_test) - res.y_test.sum() - m.fp), int(m.fp)], [int(m.fn), int(m.tp)]])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=13,
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Predicted legit", "Predicted fraud"])
    ax.set_yticks([0, 1], ["Actually legit", "Actually fraud"])
    ax.set_title(f"{res.best_model}: held-out test block")
    return _done(fig, path)


def plot_importance(res, top: int = 10, path=None):
    imp = res.importance.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(imp.index, imp.values, color="#3b6ea5")
    ax.set(title=f"What drives {res.best_model}'s predictions",
           xlabel="Drop in PR-AUC when the feature is shuffled (permutation importance)")
    ax.grid(axis="x", alpha=0.3)
    return _done(fig, path)
