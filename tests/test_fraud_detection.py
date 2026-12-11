import json

import numpy as np
import pandas as pd
import pytest

from fraud_detection import data, evaluate, features, pipeline, report, split


@pytest.fixture(scope="module")
def df():
    return data.simulate(30_000, fraud_rate=0.02, seed=1)


# ------------------------------- data ------------------------------------ #
def test_simulated_data_has_expected_schema_and_fraud_story(df):
    data.validate(df)
    assert list(df.columns[:10]) == data.REQUIRED
    assert set(df.loc[df.isFraud == 1, "type"].astype(str)) <= {"TRANSFER", "CASH_OUT"}
    drained = (df.newbalanceOrig == 0) & (df.oldbalanceOrg > 0)
    assert drained[df.isFraud == 1].mean() > 0.7 > drained[df.isFraud == 0].mean()


def test_simulation_is_reproducible():
    pd.testing.assert_frame_equal(data.simulate(2000, seed=3), data.simulate(2000, seed=3))


def test_validate_rejects_bad_input(df):
    with pytest.raises(ValueError, match="missing required columns"):
        data.validate(df.drop(columns=["amount"]))
    with pytest.raises(ValueError, match="no fraud"):
        data.validate(df.assign(isFraud=0))
    with pytest.raises(ValueError, match="Unknown transaction types"):
        data.validate(df.assign(type="WIRE"))
    bad = df.copy()
    bad.loc[0, "amount"] = np.nan
    with pytest.raises(ValueError, match="Missing values"):
        data.validate(bad)


def test_load_csv_roundtrip_and_helpful_missing_file_error(df, tmp_path):
    path = tmp_path / "Fraud.csv"
    df.to_csv(path, index=False)
    loaded = data.load_csv(path)
    assert len(loaded) == len(df) and loaded["isFraud"].sum() == df["isFraud"].sum()
    assert len(data.load_csv(path, nrows=100)) == 100
    with pytest.raises(FileNotFoundError, match="kaggle"):
        data.load_csv(tmp_path / "nope.csv")


# ------------------------------ features --------------------------------- #
def test_features_never_use_the_label_or_customer_ids(df):
    X = features.build_features(df)
    banned = {"isFraud", "isFlaggedFraud", "nameOrig", "nameDest", "step"}
    assert not banned & set(X.columns)
    assert not X.isna().any().any() and np.isfinite(X.to_numpy()).all()
    # flipping every label must not change a single feature
    pd.testing.assert_frame_equal(X, features.build_features(df.assign(isFraud=1 - df.isFraud)))


def test_balance_error_is_zero_for_consistent_transactions():
    df = pd.DataFrame({
        "step": [1], "type": pd.Categorical(["TRANSFER"], categories=data.TYPES), "amount": [100.0],
        "nameOrig": ["C1"], "oldbalanceOrg": [500.0], "newbalanceOrig": [400.0],
        "nameDest": ["C2"], "oldbalanceDest": [50.0], "newbalanceDest": [150.0], "isFraud": [0]})
    X = features.build_features(df)
    assert X.loc[0, "orig_balance_error"] == 0 and X.loc[0, "dest_balance_error"] == 0
    assert X.loc[0, "orig_emptied"] == 0 and X.loc[0, "type_TRANSFER"] == 1


def test_destination_history_counts_only_the_past():
    n = 6
    df = pd.DataFrame({
        "step": [5, 1, 3, 2, 4, 6], "type": pd.Categorical(["TRANSFER"] * n, categories=data.TYPES),
        "amount": [1.0] * n, "nameOrig": [f"C{i}" for i in range(n)], "oldbalanceOrg": [10.0] * n,
        "newbalanceOrig": [9.0] * n, "nameDest": ["X", "X", "Y", "X", "Y", "X"],
        "oldbalanceDest": [0.0] * n, "newbalanceDest": [1.0] * n, "isFraud": [0, 1, 0, 0, 0, 0]})
    prior = np.expm1(features.build_features(df)["log_dest_prior_txns"]).round().astype(int).tolist()
    # chronological order: step1 X(0), step2 X(1), step3 Y(0), step4 Y(1), step5 X(2), step6 X(3)
    assert prior == [2, 0, 0, 1, 1, 3]


# -------------------------------- split ---------------------------------- #
def test_time_split_is_chronological_and_disjoint(df):
    s = split.time_split(df["step"])
    steps = df["step"].to_numpy()
    assert steps[s.train].max() < steps[s.val].min() <= steps[s.val].max() < steps[s.test].min()
    assert len(s.train) + len(s.val) + len(s.test) == len(df)
    assert not (set(s.train) & set(s.val)) and not (set(s.val) & set(s.test))


def test_random_split_is_stratified(df):
    y = df["isFraud"].to_numpy()
    s = split.random_split(y)
    rates = [y[i].mean() for i in (s.train, s.val, s.test)]
    assert max(rates) - min(rates) < 0.003
    assert len(set(s.train) | set(s.val) | set(s.test)) == len(df)


def test_undersampling_keeps_all_fraud_and_only_training_rows(df):
    y = df["isFraud"].to_numpy()
    s = split.time_split(df["step"])
    idx = split.undersample_negatives(y, s.train, ratio=10)
    assert set(idx) <= set(s.train)
    assert y[idx].sum() == y[s.train].sum()
    assert (y[idx] == 0).sum() == 10 * y[idx].sum()
    assert np.array_equal(split.undersample_negatives(y, s.train, ratio=0), s.train)


# ------------------------------- evaluate -------------------------------- #
def test_cost_threshold_matches_brute_force():
    rng = np.random.default_rng(0)
    p = rng.random(500)
    y = (rng.random(500) < p * 0.3).astype(int)
    amount = rng.lognormal(6, 1, 500)
    cost = 40.0
    t = evaluate.cost_optimal_threshold(y, p, amount, cost)
    net = lambda th: (amount * y)[p >= th].sum() - cost * (p >= th).sum()  # noqa: E731
    best = max(net(th) for th in np.unique(p))
    assert net(t) == pytest.approx(best)


def test_cost_threshold_is_infinite_when_alerts_never_pay():
    y = np.array([0, 0, 1, 0])
    assert evaluate.cost_optimal_threshold(y, np.array([.1, .2, .3, .4]), np.array([1., 1., 5., 1.]), 100.0) == np.inf


def test_summary_counts_and_always_legit_baseline():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.array([.9, .2, .8, .1, .1, .1, .1, .1, .1, .1])
    m = evaluate.summarise(y, p, np.arange(1, 11, dtype=float), 0.5, review_cost=1.0)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 7)
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert m["fraud_value_caught_pct"] == pytest.approx(1 / 3)  # amounts 1 and 2; caught the amount-1 case
    assert m["net_savings"] == pytest.approx(1 - 2)
    assert evaluate.baseline_always_legit(y)["accuracy"] == 0.8


def test_roc_auc_uses_scores_not_hard_labels():
    """Regression: the old notebook fed 0/1 predictions to roc_curve, collapsing the curve to one point."""
    y = np.array([0, 0, 0, 1, 1, 1])
    soft = np.array([.1, .2, .6, .5, .8, .9])
    hard = (soft > .5).astype(float)
    assert evaluate.summarise(y, soft, np.ones(6), .5)["roc_auc"] > evaluate.summarise(y, hard, np.ones(6), .5)["roc_auc"]


# ------------------------------ pipeline --------------------------------- #
@pytest.fixture(scope="module")
def res(df):
    return pipeline.run(df, fast=True, n_jobs=1, seed=0)


def test_pipeline_learns_much_more_than_chance(res, df):
    base_rate = res.y_test.mean()
    assert res.metrics["test_pr_auc"].max() > 10 * base_rate
    assert res.best_model in res.metrics.index
    assert res.metrics.loc[res.best_model, "recall"] > 0.5


def test_best_model_is_chosen_on_validation_not_test(res):
    assert res.best_model == res.metrics["val_pr_auc"].idxmax()


def test_vif_flags_known_collinearity():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    frame = pd.DataFrame({"a": a, "b": a + rng.normal(scale=0.05, size=5000), "c": rng.normal(size=5000)})
    v = pipeline.vif(frame)
    assert v["a"] > 100 and v["b"] > 100 and v["c"] < 1.1


def test_balance_features_remove_most_of_the_raw_collinearity(res):
    assert res.vif_raw.max() > 3 * res.vif_engineered.max()


def test_report_contains_every_question_and_is_honest_about_unused_methods(res):
    text = report.build_report(res, synthetic=True)
    for q in range(1, 9):
        assert f"**{q}." in text
    assert "SIMULATED" in text
    assert "SHAP, RFE and grid search were **not** used" in text
    assert res.best_model in text


def test_pipeline_rejects_data_without_fraud_in_every_block(df):
    few = df[df.isFraud == 0].copy()
    few.iloc[:2, few.columns.get_loc("isFraud")] = 1  # two frauds, both in the earliest block
    with pytest.raises(ValueError, match="must each contain fraud"):
        pipeline.run(few.sort_values("step").reset_index(drop=True), fast=True, n_jobs=1)


# ---------------------------------- CLI ---------------------------------- #
def test_cli_demo_end_to_end(tmp_path, capsys):
    from fraud_detection.cli import main

    out = tmp_path / "out"
    assert main(["--demo", "--demo-rows", "20000", "--fast", "--out-dir", str(out), "--no-split-comparison"]) == 0
    printed = capsys.readouterr().out
    assert "SIMULATED" in printed and "Best on validation" in printed
    for name in ("report.md", "pr_curves.png", "confusion_matrix.png", "feature_importance.png", "model_comparison.csv"):
        assert (out / name).stat().st_size > 0
    assert json.loads((out / "summary.json").read_text())["synthetic_data"] is True


def test_cli_csv_input(df, tmp_path):
    from fraud_detection.cli import main

    csv = tmp_path / "Fraud.csv"
    df.to_csv(csv, index=False)
    assert main(["--csv", str(csv), "--nrows", "20000", "--fast", "--out-dir", str(tmp_path / "o"),
                 "--no-split-comparison"]) == 0
    assert "Fraud detection report" in (tmp_path / "o" / "report.md").read_text()
