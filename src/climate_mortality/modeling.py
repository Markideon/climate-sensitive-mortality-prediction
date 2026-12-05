"""Location-aware classification, nested validation, and submission helpers."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .features import engineer_features


def official_weighted_score(y_true: Any, probability: np.ndarray) -> float:
    """Challenge score: 0.60 * F1 at threshold 0.5 + 0.40 * ROC-AUC."""
    y_true = np.asarray(y_true, dtype=int)
    probability = np.asarray(probability, dtype=float)
    prediction = (probability >= 0.5).astype(int)
    return float(0.60 * f1_score(y_true, prediction, zero_division=0)
                 + 0.40 * roc_auc_score(y_true, probability))


def _official_scorer(estimator: Any, X: pd.DataFrame, y: pd.Series) -> float:
    return official_weighted_score(y, estimator.predict_proba(X)[:, 1])


def build_hgb_pipeline(X: pd.DataFrame, parameters: dict | None = None) -> Pipeline:
    """Create a preprocessing + HistGradientBoosting classifier pipeline."""
    categorical = [c for c in ("zone", "gender") if c in X.columns]
    numeric = [c for c in X.columns if c not in categorical]
    transformers = []
    if categorical:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("categorical", categorical_pipeline, categorical))
    numeric_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    transformers.append(("numeric", numeric_pipeline, numeric))
    preprocessor = ColumnTransformer(transformers, remainder="drop")
    model_parameters = {
        "max_iter": 100,
        "learning_rate": 0.04,
        "max_leaf_nodes": 7,
        "min_samples_leaf": 10,
        "l2_regularization": 10.0,
        "random_state": 42,
        "early_stopping": True,
    }
    if parameters:
        model_parameters.update(parameters)
    return Pipeline([
        ("preprocess", preprocessor),
        ("model", HistGradientBoostingClassifier(**model_parameters)),
    ])


def nested_grouped_cv(
    X: pd.DataFrame, y: pd.Series, groups: pd.Series,
    outer_splits: int = 5, inner_splits: int = 3, n_iter: int = 4,
) -> pd.DataFrame:
    """Estimate performance on unseen location groups using nested grouped CV."""
    outer = StratifiedGroupKFold(n_splits=outer_splits, shuffle=True, random_state=2026)
    parameter_space = {
        "model__max_iter": [100, 150, 200, 250, 300],
        "model__learning_rate": [0.025, 0.04, 0.05, 0.075, 0.1],
        "model__max_leaf_nodes": [7, 11, 15, 21, 31],
        "model__min_samples_leaf": [10, 20, 30, 40, 50],
        "model__l2_regularization": [0.0, 0.1, 1.0, 3.0, 10.0],
    }
    rows = []
    for fold, (train_idx, valid_idx) in enumerate(outer.split(X, y, groups), start=1):
        inner = StratifiedGroupKFold(
            n_splits=inner_splits, shuffle=True, random_state=100 + fold
        )
        search = RandomizedSearchCV(
            build_hgb_pipeline(X), parameter_space, n_iter=n_iter,
            scoring=_official_scorer, cv=inner, random_state=200 + fold,
            n_jobs=1, refit=True, error_score="raise",
        )
        search.fit(X.iloc[train_idx], y.iloc[train_idx],
                   groups=groups.iloc[train_idx])
        probability = search.best_estimator_.predict_proba(X.iloc[valid_idx])[:, 1]
        prediction = (probability >= 0.5).astype(int)
        y_valid = y.iloc[valid_idx]
        tn, fp, fn, tp = confusion_matrix(y_valid, prediction, labels=[0, 1]).ravel()
        f1 = f1_score(y_valid, prediction, zero_division=0)
        auc = roc_auc_score(y_valid, probability)
        rows.append({
            "fold": fold,
            "validation_rows": int(len(valid_idx)),
            "validation_locations": int(groups.iloc[valid_idx].nunique()),
            "validation_positive_rate": float(y_valid.mean()),
            "f1_at_0_5": float(f1),
            "roc_auc": float(auc),
            "official_weighted_score": float(0.60 * f1 + 0.40 * auc),
            "average_precision": float(average_precision_score(y_valid, probability)),
            "balanced_accuracy": float(balanced_accuracy_score(y_valid, prediction)),
            "precision": float(precision_score(y_valid, prediction, zero_division=0)),
            "recall": float(recall_score(y_valid, prediction, zero_division=0)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        })
    return pd.DataFrame(rows)


def tune_and_fit_final_model(
    X: pd.DataFrame, y: pd.Series, groups: pd.Series, n_iter: int = 24,
) -> tuple[Pipeline, dict]:
    """Tune on all labelled rows using grouped CV, then refit the best pipeline."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=99)
    parameter_space = {
        "model__max_iter": [100, 150, 200, 250, 300],
        "model__learning_rate": [0.025, 0.04, 0.05, 0.075, 0.1],
        "model__max_leaf_nodes": [7, 11, 15, 21, 31],
        "model__min_samples_leaf": [10, 20, 30, 40, 50],
        "model__l2_regularization": [0.0, 0.1, 1.0, 3.0, 10.0],
    }
    search = RandomizedSearchCV(
        build_hgb_pipeline(X), parameter_space, n_iter=n_iter,
        scoring=_official_scorer, cv=cv, random_state=777,
        n_jobs=1, refit=True, error_score="raise",
    )
    search.fit(X, y, groups=groups)
    summary = {
        "best_grouped_cv_selection_score": float(search.best_score_),
        "candidates_evaluated": int(len(search.cv_results_["params"])),
        "best_parameters": search.best_params_,
    }
    return search.best_estimator_, summary


def make_official_submission(test_frame: pd.DataFrame, estimator: Any) -> pd.DataFrame:
    """Return the required ID, binary prediction, and unrounded probability fields."""
    X_test = engineer_features(test_frame)
    probability = estimator.predict_proba(X_test)[:, 1]
    return pd.DataFrame({
        "ID": test_frame["ID"].to_numpy(),
        "TargetF1": (probability >= 0.5).astype(int),
        "TargetRAUC": probability.astype(float),
    })
