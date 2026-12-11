"""Builds ``report.md``: results plus answers to the case's eight questions, filled with the *actual* numbers."""
from __future__ import annotations

import pandas as pd

# feature -> (plain-language meaning, why it is plausible, what a company could do about it)
FACTORS = {
    "orig_balance_error": ("sender's balance does not change by exactly the amount sent",
                           "honest transfers obey old - amount = new; mismatches indicate manipulated or system-driven movements",
                           "reconcile balances in real time and alert on mismatches"),
    "dest_balance_error": ("receiver's balance does not change by exactly the amount received",
                           "money that never appears at the destination suggests pass-through or mule accounts",
                           "monitor destination accounts that do not retain funds"),
    "orig_emptied": ("transaction leaves the sender with a zero balance",
                     "takeover fraud drains the whole account in one go",
                     "step-up authentication or a short hold on full-balance transfers/cash-outs"),
    "amount_over_balance": ("amount as a share of the sender's balance",
                            "fraudsters take everything they can, honest customers usually keep a buffer",
                            "tighten limits relative to balance for new payees"),
    "log_amount": ("transaction size", "large transfers are what takeover fraud targets", "amount-based limits and review queues"),
    "log_oldbalance_orig": ("sender's balance before the transaction", "fraud targets accounts that hold money",
                            "extra protection on high-balance accounts"),
    "log_oldbalance_dest": ("receiver's balance before the transaction", "mule accounts tend to be empty or fresh",
                            "risk-score new or empty receiving accounts"),
    "dest_balance_untouched": ("receiver's balance shows no change", "an unusual pattern in this data for fraudulent cash-outs",
                               "treat 'no balance movement at destination' as a data-quality and fraud signal"),
    "dest_is_merchant": ("receiver is a merchant", "fraud in this data does not go to merchants", "focus monitoring on person-to-person flows"),
    "log_dest_prior_txns": ("how many earlier transactions went to the same receiver",
                            "a few accounts receiving many transfers is the signature of mule accounts",
                            "velocity limits and watch-lists on receiving accounts"),
    "hour_of_day": ("hour of the day", "fraud can follow a different daily rhythm from normal activity", "time-aware thresholds"),
}
for _t in ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"):
    FACTORS[f"type_{_t}"] = (f"transaction type {_t}", "fraud is concentrated in a few transaction types",
                             "apply the strictest controls to the risky types")


def _pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def _table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = [fmt.get(c, lambda v: f"{v:,.3f}" if isinstance(v, float) else f"{v:,}")(row[c]) for c in cols]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def build_report(res, synthetic: bool = False) -> str:
    s, m, best = res.summary, res.metrics, res.best_model
    b = m.loc[best]
    top = list(res.importance.head(5).index)
    by_type = s["by_type"].copy()
    by_type["fraud rate"] = by_type["fraud"] / by_type["transactions"]
    by_type.index.name = "type"
    metrics_view = m[["test_pr_auc", "test_roc_auc", "precision", "recall", "f1", "recall_at_90_precision",
                      "fraud_value_caught_pct", "alerts", "fit_seconds"]].rename(columns={
        "test_pr_auc": "PR-AUC", "test_roc_auc": "ROC-AUC", "recall_at_90_precision": "recall @ 90% precision",
        "fraud_value_caught_pct": "fraud value caught", "fit_seconds": "fit (s)"})
    fmt = {"alerts": lambda v: f"{int(v):,}", "fraud value caught": lambda v: _pct(v),
           "precision": lambda v: _pct(v), "recall": lambda v: _pct(v), "f1": lambda v: f"{v:.3f}",
           "recall @ 90% precision": lambda v: _pct(v), "fit (s)": lambda v: f"{v:.1f}"}

    # collinearity wording must follow the numbers, not assume the outcome
    worst = res.vif_engineered.head(2)
    if worst.iloc[0] <= 10:
        vif_note = f"All engineered features are below the usual VIF threshold of 10 (max {worst.iloc[0]:.1f})."
    else:
        vif_note = (f"Some collinearity remains between {' and '.join(f'`{k}`' for k in worst.index)} "
                    f"(VIF {worst.iloc[0]:.1f} and {worst.iloc[1]:.1f}; the usual threshold is 10). It is kept because they carry "
                    "different information and tree-based models are not harmed by it; it would only blur coefficient "
                    "interpretation in logistic regression.")
    # transaction-type explanations come from the data, not from assumptions
    for t, row in by_type.iterrows():
        rate = row["fraud"] / row["transactions"] if row["transactions"] else 0
        FACTORS[f"type_{t}"] = (
            f"transaction type {t}",
            f"no fraud occurs in {t} transactions in this data" if row["fraud"] == 0
            else f"{t} transactions carry a fraud rate of {_pct(rate, 2)}",
            FACTORS[f"type_{t}"][2])

    out = []
    if synthetic:
        out.append("> **These results come from SIMULATED data** (`--demo`) and only demonstrate the pipeline. "
                   "Run it on `Fraud.csv` for real results.\n")
    out.append("# Fraud detection report\n")
    out.append("## 1. Data\n")
    out.append(f"* {s['rows']:,} transactions over {s['steps']} hourly steps; **{s['fraud']:,} fraud ({_pct(s['fraud_rate'], 3)})**.")
    out.append(f"* A model that always answers \"legit\" is **{_pct(s['always_legit_accuracy'], 2)} accurate** and catches no fraud, "
               "so accuracy is not used to judge models here.")
    out.append(f"* Median amount: fraud {s['fraud_amount_median']:,.0f} vs legitimate {s['legit_amount_median']:,.0f}; "
               f"total fraud value {s['fraud_amount_total']:,.0f}.")
    if "rule_flags" in s:
        out.append(f"* The existing rule (`isFlaggedFraud`) raised {s['rule_flags']:,} flags and caught "
                   f"**{_pct(s['rule_recall'], 2)}** of fraud, which is the bar a model has to beat.")
    out.append("\n" + _table(by_type, {"fraud rate": lambda v: _pct(v, 3), "transactions": lambda v: f"{int(v):,}",
                                       "fraud": lambda v: f"{int(v):,}"}) + "\n")

    out.append("## 2. Method\n")
    out.append(f"* **Time-based split**: train on steps {s['train_steps'][0]}-{s['train_steps'][1]}, tune thresholds on the next block, "
               f"report on the final unseen block (steps {s['test_steps'][0]}-{s['test_steps'][1]}: "
               f"{s['test_rows']:,} transactions, {s['test_fraud']:,} fraud).")
    out.append(f"* Training uses all fraud plus {s['neg_ratio']} legitimate rows per fraud row ({s['n_train_rows']:,} rows); "
               "validation and test keep the real class balance.")
    out.append("* Four model families are compared on identical data; the model is **chosen on validation PR-AUC**, never on the test block.\n")

    out.append("## 3. Results on the held-out future period\n")
    out.append("Threshold chosen to maximise F1 on the validation block.\n")
    out.append(_table(metrics_view, fmt) + "\n")
    out.append(f"**Best model: {best}** - catches {_pct(b['recall'])} of fraud ({_pct(b['fraud_value_caught_pct'])} of fraud *value*) "
               f"with precision {_pct(b['precision'])}; {int(b['fp']):,} false alerts versus {int(b['tp']):,} true detections.\n")
    out.append(f"With a review cost of {s['review_cost']:,.0f} per alert, the cost-optimal policy for {best} raises "
               f"{int(b['cost_policy_alerts']):,} alerts, catches {_pct(b['cost_policy_recall'])} of fraud and nets "
               f"{b['cost_policy_net_savings']:,.0f} (fraud value caught minus review costs).\n")
    if res.split_comparison is not None:
        sc = res.split_comparison
        diff = sc.loc["pr_auc", "random split"] - sc.loc["pr_auc", "time-based split"]
        direction = "flatters" if diff > 0.005 else "understates" if diff < -0.005 else "matches"
        out.append(f"**Time-based vs random split** (same model, PR-AUC {sc.loc['pr_auc', 'time-based split']:.3f} vs "
                   f"{sc.loc['pr_auc', 'random split']:.3f}): on this data a random split {direction} the model. "
                   "The time-based number is the one to trust because it mimics deployment on future transactions.\n")
        out.append(_table(res.split_comparison.T, {c: (lambda v: f"{v:.3f}") for c in res.split_comparison.index}) + "\n")

    out.append("## 4. Answers to the case questions\n")
    out.append("**1. Data cleaning (missing values, outliers, multi-collinearity).** "
               f"{s['missing_values']} missing values and {s['duplicate_rows']} duplicate rows. Extreme amounts are real (fraud is "
               "about large transfers), so outliers were kept; tree-based models are insensitive to them and the log transform tames "
               "them for logistic regression. The raw balance columns are heavily collinear (VIF "
               + ", ".join(f"{k} {v:,.0f}" for k, v in res.vif_raw.head(4).items())
               + "), so they were replaced by balance-consistency features. " + vif_note + "\n")
    out.append(f"**2. The model.** {best} chosen from Logistic Regression, Decision Tree, Random Forest and Gradient Boosting "
               "by validation PR-AUC. Trees capture the rule-like structure of takeover fraud (drained account, odd destination balance) "
               "without manual thresholds. Imbalance is handled by keeping all fraud rows and sub-sampling legitimate ones for training, "
               "then choosing the alert threshold on untouched validation data.\n")
    out.append("**3. Variable selection.** Features were engineered from the raw columns (balance-consistency errors, emptied-account flag, "
               "amount relative to balance, merchant flag, destination history), customer IDs were dropped, and collinearity was checked with VIF (see answer 1). "
               "Importance was then measured by shuffling each feature on held-out data (below). SHAP, RFE and grid search were **not** used.\n")
    out.append(f"**4. Performance.** PR-AUC {b['test_pr_auc']:.3f}, ROC-AUC {b['test_roc_auc']:.3f}, precision {_pct(b['precision'])}, "
               f"recall {_pct(b['recall'])}, F1 {b['f1']:.3f}; {_pct(b['recall_at_90_precision'])} of fraud can be caught while keeping "
               "precision at 90% or better. Judged on a future period the model never saw.\n")
    out.append("**5. Key predictors** (permutation importance, most to least important):\n")
    for i, f in enumerate(top, 1):
        meaning = FACTORS.get(f, (f, "", ""))[0]
        out.append(f"{i}. `{f}` - {meaning} (importance {res.importance[f]:.3f})")
    out.append("\n**6. Do they make sense?**\n")
    for f in top:
        _, why, _ = FACTORS.get(f, ("", "no domain note recorded", ""))
        out.append(f"* `{f}`: {why}.")
    out.append("\nCaveat: this is a *simulated* dataset (PaySim), so signals like \"the account is emptied\" reflect how the simulator creates fraud. "
               "The data has no location, device or login information, so those cannot be assessed here.\n")
    out.append("**7. Prevention measures suggested by the findings.**\n")
    seen = set()
    for f in top:
        action = FACTORS.get(f, ("", "", ""))[2]
        if action and action not in seen:
            seen.add(action)
            out.append(f"* {action} (driven by `{f}`).")
    out.append("* Plus the basics: multi-factor authentication for new payees, monitoring and periodic audits, staff training, "
               "and retraining the model regularly because fraudsters adapt.\n")
    out.append("**8. How to tell whether the measures work.** Track on a rolling basis: fraud value caught and fraud value lost per week, "
               "alert precision (analyst hit rate), recall at the team's review capacity, false-alert rate per 1,000 customers, and net savings "
               "after review costs. Compare against a holdout group or the period before the change, and watch for score drift "
               "(falling PR-AUC on recent data) as the cue to retrain.\n")
    out.append("## 5. What drives the model\n")
    out.append(_table(res.importance.head(10).to_frame("importance").rename_axis("feature"), {"importance": lambda v: f"{v:.4f}"}) + "\n")
    return "\n".join(out)
