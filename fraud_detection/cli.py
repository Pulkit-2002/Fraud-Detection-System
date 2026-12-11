"""python -m fraud_detection --csv Fraud.csv   |   python -m fraud_detection --demo"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from . import data, pipeline, plots, report  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m fraud_detection",
                                description="Train and honestly evaluate fraud models on PaySim-style data.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", help="path to Fraud.csv (Kaggle: chitwanmanchanda/fraudulent-transactions-data)")
    src.add_argument("--demo", action="store_true", help="use SIMULATED data (offline demo; not real results)")
    p.add_argument("--demo-rows", type=int, default=120_000)
    p.add_argument("--nrows", type=int, help="read only the first N rows of the CSV (quick trial)")
    p.add_argument("--neg-ratio", type=int, default=50, help="legit rows kept per fraud row when training (0 = keep all)")
    p.add_argument("--review-cost", type=float, default=50.0, help="cost of reviewing one alert, in the data's currency")
    p.add_argument("--fast", action="store_true", help="smaller models for a quick run")
    p.add_argument("--no-history", action="store_true", help="drop the destination-history feature")
    p.add_argument("--no-split-comparison", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="outputs")
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    df = data.simulate(a.demo_rows, seed=a.seed) if a.demo else data.load_csv(a.csv, a.nrows)
    if a.demo:
        print("NOTE: using SIMULATED data - numbers below only demonstrate the pipeline.\n")
    res = pipeline.run(df, neg_ratio=a.neg_ratio, review_cost=a.review_cost, seed=a.seed, fast=a.fast,
                       use_history=not a.no_history, compare_random_split=not a.no_split_comparison)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plots.plot_pr_curves(res, out / "pr_curves.png")
    plots.plot_confusion(res, out / "confusion_matrix.png")
    plots.plot_importance(res, path=out / "feature_importance.png")
    res.metrics.to_csv(out / "model_comparison.csv")
    res.importance.to_csv(out / "feature_importance.csv", header=["importance"])
    (out / "report.md").write_text(report.build_report(res, synthetic=a.demo))
    (out / "summary.json").write_text(json.dumps({
        "best_model": res.best_model, "synthetic_data": bool(a.demo),
        "rows": res.summary["rows"], "fraud": res.summary["fraud"],
        "test_metrics": res.metrics.loc[res.best_model].to_dict()}, indent=2, default=float))

    cols = ["test_pr_auc", "precision", "recall", "f1", "recall_at_90_precision", "fraud_value_caught_pct", "alerts"]
    print(res.metrics[cols].to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\nBest on validation: {res.best_model}")
    print("Top features:", ", ".join(res.importance.head(5).index))
    print(f"Report and charts written to {out.resolve()}/")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
