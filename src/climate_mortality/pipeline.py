"""Run the reproducible training, grouped validation, and prediction workflow."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import joblib
import pandas as pd

from .data import load_csvs, require_valid_inputs, TARGET
from .features import engineer_features
from .modeling import nested_grouped_cv, tune_and_fit_final_model, make_official_submission
from .reporting import create_eda_figures


def run_pipeline(train_path: str | Path, test_path: str | Path,
                 output_dir: str | Path = ".") -> dict:
    root = Path(output_dir)
    reports = root / "reports"
    figures = reports / "figures"
    models = root / "models"
    outputs = root / "outputs"
    for directory in (reports, figures, models, outputs):
        directory.mkdir(parents=True, exist_ok=True)

    train, test = load_csvs(train_path, test_path)
    audit = require_valid_inputs(train, test)
    (reports / "data_audit.json").write_text(
        json.dumps(audit, indent=2, default=str), encoding="utf-8"
    )
    create_eda_figures(train, figures)

    X = engineer_features(train)
    y = train[TARGET].astype(int)
    groups = train["location"].astype(str)
    nested = nested_grouped_cv(X, y, groups)
    nested.to_csv(reports / "nested_grouped_cv_metrics.csv", index=False)

    estimator, search_summary = tune_and_fit_final_model(X, y, groups)
    (models / "search_summary.json").write_text(
        json.dumps(search_summary, indent=2), encoding="utf-8"
    )
    joblib.dump(estimator, models / "climate_sensitive_hgb.joblib")

    submission = make_official_submission(test, estimator)
    submission.to_csv(outputs / "submission.csv", index=False)

    metrics = [
        "f1_at_0_5", "roc_auc", "official_weighted_score",
        "average_precision", "balanced_accuracy", "precision", "recall",
    ]
    summary = {
        "training_rows": int(len(train)),
        "test_rows": int(len(test)),
        "target_prevalence": float(y.mean()),
        "nested_grouped_cv_mean": nested[metrics].mean().to_dict(),
        "nested_grouped_cv_std": nested[metrics].std(ddof=1).to_dict(),
        "final_grouped_search": search_summary,
        "prediction_class_counts": {
            str(k): int(v) for k, v in submission["TargetF1"].value_counts().sort_index().items()
        },
        "submission_columns": submission.columns.tolist(),
    }
    (reports / "pipeline_run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/raw/train.csv")
    parser.add_argument("--test", default="data/raw/test.csv")
    parser.add_argument("--output", default=".")
    args = parser.parse_args()
    print(json.dumps(run_pipeline(args.train, args.test, args.output), indent=2))


if __name__ == "__main__":
    main()
