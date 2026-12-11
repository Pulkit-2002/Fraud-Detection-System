# Fraud Detection System

**Can we spot fraudulent transactions for a financial company, and turn what the model learns into an action plan?**

This is a case study: build a model on the Kaggle *Fraudulent Transactions Data* (a [PaySim](https://github.com/EdgarLopezPhD/PaySim) simulation, **6,362,620 transactions x 11 columns**, 0.13% fraud),
estimate it on earlier data, test it on later data, and interpret the results into prevention advice.

This repository does that end to end, and is careful about *how* a fraud model should be judged:

| Principle | How it is applied here |
|---|---|
| Accuracy is meaningless at 0.13% fraud | "Always legit" scores 99.87%. Models are judged on PR-AUC, precision, recall, and fraud *value* caught |
| Test on the future, not a shuffle | Train on early hours, tune the threshold on the next block, report on the last block |
| Compare, don't assume | Logistic regression, decision tree, random forest and gradient boosting on identical data |
| Money matters | Alert threshold chosen to maximise fraud value caught minus review cost |
| No leakage | Customer IDs are never used as numbers; history features use only past transactions |
| Claims must match code | The answers in `Question & Answers.md` describe only what is implemented |

<p align="center">
  <img src="docs/demo_pr_curves.png" width="520" alt="Precision-recall curves">
  <img src="docs/demo_feature_importance.png" width="400" alt="Feature importance"><br>
  <sub>Output on <b>simulated demo data</b>, not the real dataset or real results.</sub>
</p>

## Quick start

```bash
git clone https://github.com/Pulkit-2002/Fraud-Detection-System
cd Fraud-Detection-System
pip install -r requirements.txt

# 1. get the data (470 MB): https://www.kaggle.com/datasets/chitwanmanchanda/fraudulent-transactions-data
#    save it here as Fraud.csv
python -m fraud_detection --csv Fraud.csv           # full run
python -m fraud_detection --csv Fraud.csv --nrows 1000000 --fast   # quick trial

# no data yet? simulated stand-in (NOT real results):
python -m fraud_detection --demo
```

Outputs go to `outputs/`: `report.md` (results **and** the answers to the case's eight questions, filled with your actual numbers),
`model_comparison.csv`, `feature_importance.csv`, and charts. For a narrated walkthrough open `Fraud_Detection.ipynb`
(set `USE_DEMO_DATA = True` to run without the file).

Options: `--review-cost 50` (cost of one alert), `--neg-ratio 50` (legit rows per fraud row in training, `0` = all), `--no-history`, `--seed`, `--help`.

## Pipeline

1. **Validate** the schema; reject missing values, unknown types and files with no fraud.
2. **Features**: balance-consistency errors (`old - amount - new` for sender, `old + amount - new` for receiver), account-emptied flag, amount relative to balance, merchant-destination flag, destination-balance-untouched flag, hour of day, number of earlier transactions to the same receiver.
3. **Time-based split** into train / validation / test blocks; training keeps every fraud row and a sample of legitimate rows (fast, and thresholds are tuned on untouched validation data).
4. **Train and compare** four model families; choose the best on *validation* PR-AUC.
5. **Evaluate** on the test block; pick thresholds by F1 and by net savings; permutation importance; VIF before/after feature engineering; time-split vs random-split comparison.
6. **Report**: `report.md` with the answers to the case questions.

Tested at the real dataset's size (6.36M rows, simulated): the full run takes about 45 seconds and peaks around 3.2 GB of RAM on a 2-core machine.

## What was wrong with the first version

* `Fraud_Detection.ipynb` was **invalid JSON** (a trailing comma), so GitHub and Jupyter could not open it.
* ROC/AUC was computed from hard 0/1 predictions instead of probabilities, which collapses the curve to a single point.
* "Accuracy 99.96%" was presented as evidence although always answering "legit" gets 99.87%. Its random forest had precision 0.96 but **recall 0.70**, so 723 of 2,435 fraud cases in its test set slipped through.
* Customer IDs were label-encoded and **added together** (`TransactionPath`); row-by-row `apply` over 6.3M rows was extremely slow.
* The written answers described SHAP, recursive feature elimination, grid search, an 80/20 split, and predictors such as location and device. The code ran none of those, the split was 70/30, and the dataset has no location or device columns.
* It claimed XGBoost, bagging, neural networks and logistic regression "won't give good precision and recall" without trying them.

## Project layout

```
fraud_detection/
  data.py      load, validate, simulate PaySim-style data
  features.py  leak-safe vectorised features
  split.py     time-based / random split, training under-sampling
  models.py    the four candidate models
  evaluate.py  PR metrics, cost-optimal threshold
  pipeline.py  the experiment, VIF, permutation importance
  report.py    report.md with the answers to the eight questions
  plots.py, cli.py
tests/         22 tests, including regression tests for the first version's mistakes
Fraud_Detection.ipynb      narrated walkthrough (valid notebook)
Question & Answers.md      the case answers, matching the code
```

Run the tests with `python -m pytest`.

## Limitations

* The data is **simulated**. Signals such as "the account is emptied" reflect how the simulator creates fraud, and results on it do not transfer automatically to a real payment system.
* Simulated demo output (`--demo`, the images above) only shows the workflow. **I could not download the real dataset while building this**, so run the pipeline on `Fraud.csv` yourself to get genuine numbers.
* Fraudsters adapt; a deployed model needs monitoring and retraining. This is an educational case study, not a production fraud system.
