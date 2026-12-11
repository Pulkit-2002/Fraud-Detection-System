"""Candidate models. All expose ``fit`` / ``predict_proba``."""
from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def candidates(seed: int = 0, n_jobs: int = -1, fast: bool = False) -> dict:
    """The original notebook compared only a Decision Tree and a Random Forest, then asserted that
    XGBoost/boosting/logistic regression "won't give good precision and recall" without testing them.
    Here all four families are trained and compared on identical data."""
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=seed)),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=seed),
        "Random Forest": RandomForestClassifier(
            n_estimators=60 if fast else 200, min_samples_leaf=2, max_features="sqrt",
            n_jobs=n_jobs, random_state=seed),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=100 if fast else 300, learning_rate=0.1, random_state=seed),
    }
