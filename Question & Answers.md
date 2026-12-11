# Questions & Answers

These answers describe **what the code in this repository actually does**. Numbers that depend on the data are produced by running the
project (`python -m fraud_detection --csv Fraud.csv` writes `outputs/report.md` with every answer filled in). The only real-data figures quoted
here come from the first version of the notebook and are labelled as such.

**Context.** The dataset is the PaySim simulation of mobile-money transactions: 6,362,620 rows x 11 columns, of which 8,213 (0.129%) are fraud.
Fraud in the simulation is an account takeover: the fraudster transfers the victim's balance to another account and cashes it out.

---

### 1. Data cleaning: missing values, outliers, multi-collinearity

* **Missing values:** none (checked in both versions). The pipeline validates the schema and rejects missing values, unknown transaction types and files without fraud.
* **Outliers:** amounts are extremely skewed, but large amounts are the very thing fraud is about, so they are kept. Tree models are insensitive to them and features use `log1p` so linear models cope.
* **Multi-collinearity:** the raw balances are almost duplicates of each other (first-version VIFs: `oldbalanceOrg` 577, `newbalanceOrig` 583, `oldbalanceDest` 73, `newbalanceDest` 85; values above ~10 are a problem). They are replaced by balance-consistency features (`old - amount - new` for the sender, `old + amount - new` for the receiver). The generated report states the remaining VIFs.

### 2. Describe your fraud detection model

Four model families are trained on identical data and compared: logistic regression, decision tree, random forest and gradient boosting. The winner is chosen on **validation** PR-AUC, never on the test block.
Imbalance is handled by training on all fraud rows plus a sample of legitimate ones, then choosing the alert threshold on a validation block that keeps the real class balance.
(The first version compared only a decision tree and a random forest and claimed XGBoost, bagging, neural networks and logistic regression "won't give good precision and recall" without testing them; that claim has been dropped.)

### 3. How were variables selected?

* **Engineered, not dropped:** balance-consistency errors, "account emptied" flag, amount relative to balance, merchant-destination flag, "destination balance untouched" flag, hour of day, and how many earlier transactions went to the same receiver (past rows only, so nothing leaks).
* **Customer IDs are not used as numbers.** The first version label-encoded them and added them together (`TransactionPath`), which has no meaning.
* **Collinearity** was checked with VIF; **importance** was measured by shuffling each feature on held-out data (permutation importance).
* SHAP, recursive feature elimination and grid search are **not** part of this project (the first version's text said they were, but the code never ran them).

### 4. Demonstrate the performance of the model

Evaluation is on the **latest block of time**, which the models never saw (a time-based split: train on early hours, tune on the next block, test on the last). The first version used a random 70/30 split (its text said 80/20).

* **Accuracy is not used as a headline**: always answering "legit" is 99.87% accurate.
* **Reported:** PR-AUC, ROC-AUC (computed from scores; the first version fed 0/1 labels to `roc_curve`, which collapses the curve to a single point), precision, recall, F1, recall at 90% precision, and the share of fraud *value* caught.
* **Money view:** thresholds can be chosen to maximise net savings = fraud value caught - review cost x alerts.
* **First-version result on the real data** (random forest): precision 0.96 but recall 0.70, meaning 723 of 2,435 fraud cases in its test set were missed. High precision alone hides that 30% of fraud got through, which is why recall and fraud value are reported too.

### 5. What are the key factors that predict fraud?

Read them from `outputs/report.md` (section 5) after running on the real file. In this data the candidate signals are the ones the columns can express: whether the sender's account is emptied, how far the balances deviate from `old -/+ amount = new`, the amount relative to the sender's balance, the transaction type, whether the receiver's balance moves, and how often the receiver has been used before.
**Not available in this data** (the first version listed them anyway): transaction location, device, source of the request, organisation legitimacy.

### 6. Do these factors make sense?

For takeover fraud, yes: the fraudster takes everything available (amount close to the balance, account emptied), and the money is passed through accounts that are new, empty or reused. The generated report explains each top factor. One caveat applies to all of them: the data is *simulated*, so these signals reflect how the simulator creates fraud and may be easier or different from real payment fraud.

### 7. Prevention measures when updating the infrastructure

* Step-up authentication or a short hold on full-balance transfers and cash-outs, especially to new payees.
* Real-time balance reconciliation, alerting when sender or receiver balances do not move as expected.
* Velocity limits and watch-lists for receiving accounts that suddenly collect many transfers (mule accounts).
* Strictest controls on the transaction types where fraud occurs.
* The basics: multi-factor authentication, monitoring and audits, staff training, regular model retraining because fraudsters adapt.

### 8. How would you tell whether the measures work?

Track weekly: fraud value lost and fraud value caught, alert precision (analyst hit rate), recall at the team's review capacity, false alerts per 1,000 customers, and net savings after review costs. Compare with a holdout group or the period before the change, and treat a falling PR-AUC on recent data as the signal to retrain.
