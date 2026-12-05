"""Input loading and strict data-quality validation."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

TARGET = "is_climate_sensitive"
ID_COL = "ID"
PREDICTOR_COLUMNS = [
    "ID", "zone", "gender", "deathdate", "age", "avg_temperature",
    "max_temperature", "min_temperature", "precipitation", "latitude",
    "longitude", "location",
]
TRAIN_COLUMNS = PREDICTOR_COLUMNS + [TARGET]
NUMERIC_COLUMNS = [
    "age", "avg_temperature", "max_temperature", "min_temperature",
    "precipitation", "latitude", "longitude",
]


def load_csvs(train_path: str | Path, test_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load training and test CSV files without changing source values."""
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    return train, test


def audit_inputs(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Validate the supplied schemas and return a machine-readable audit.

    Errors indicate inputs that should stop modelling. Warnings identify facts
    that require interpretation but do not prevent a reproducible baseline.
    """
    errors: list[str] = []
    warnings: list[str] = []

    missing_train = sorted(set(TRAIN_COLUMNS) - set(train.columns))
    extra_train = sorted(set(train.columns) - set(TRAIN_COLUMNS))
    missing_test = sorted(set(PREDICTOR_COLUMNS) - set(test.columns))
    extra_test = sorted(set(test.columns) - set(PREDICTOR_COLUMNS))
    if missing_train:
        errors.append(f"Training file is missing columns: {missing_train}")
    if extra_train:
        warnings.append(f"Training file contains undocumented extra columns: {extra_train}")
    if missing_test:
        errors.append(f"Test file is missing columns: {missing_test}")
    if extra_test:
        warnings.append(f"Test file contains extra columns not expected by this project: {extra_test}")

    if missing_train or missing_test:
        return {"status": "failed", "errors": errors, "warnings": warnings}

    train = train[TRAIN_COLUMNS].copy()
    test = test[PREDICTOR_COLUMNS].copy()

    if train[ID_COL].isna().any() or test[ID_COL].isna().any():
        errors.append("ID contains missing values.")
    for name, frame in [("training", train), ("test", test)]:
        for col in ["ID", "zone", "gender", "deathdate", "location"]:
            blank = frame[col].astype("string").str.strip().eq("").fillna(False)
            if blank.any():
                errors.append(f"{name} column {col} contains {int(blank.sum())} blank strings.")
    if train[ID_COL].duplicated().any():
        errors.append("Training IDs are not unique.")
    if test[ID_COL].duplicated().any():
        errors.append("Test IDs are not unique.")
    id_overlap = int(train[ID_COL].isin(test[ID_COL]).sum())
    if id_overlap:
        errors.append(f"Training and test IDs overlap ({id_overlap} records).")

    if train.isna().any().any():
        cols = train.columns[train.isna().any()].tolist()
        errors.append(f"Training data contains missing values in: {cols}")
    if test.isna().any().any():
        cols = test.columns[test.isna().any()].tolist()
        errors.append(f"Test data contains missing values in: {cols}")

    target_values = sorted(pd.Series(train[TARGET]).dropna().unique().tolist())
    if target_values != [0, 1]:
        errors.append(f"Target must contain both binary values 0 and 1; found {target_values}.")

    date_train = pd.to_datetime(train["deathdate"], errors="coerce")
    date_test = pd.to_datetime(test["deathdate"], errors="coerce")
    if date_train.isna().any():
        errors.append(f"Training deathdate has {int(date_train.isna().sum())} invalid values.")
    if date_test.isna().any():
        errors.append(f"Test deathdate has {int(date_test.isna().sum())} invalid values.")

    for name, frame in [("training", train), ("test", test)]:
        for col in NUMERIC_COLUMNS:
            values = pd.to_numeric(frame[col], errors="coerce")
            if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
                errors.append(f"{name} column {col} has non-numeric or non-finite values.")
        if (frame["age"] < 0).any():
            errors.append(f"{name} age contains negative values.")
        if (frame["precipitation"] < 0).any():
            errors.append(f"{name} precipitation contains negative values.")
        if ((frame["latitude"] < -90) | (frame["latitude"] > 90)).any():
            errors.append(f"{name} latitude falls outside [-90, 90].")
        if ((frame["longitude"] < -180) | (frame["longitude"] > 180)).any():
            errors.append(f"{name} longitude falls outside [-180, 180].")
        invalid_temp_order = (
            (frame["min_temperature"] > frame["avg_temperature"])
            | (frame["avg_temperature"] > frame["max_temperature"])
        )
        if invalid_temp_order.any():
            errors.append(f"{name} has {int(invalid_temp_order.sum())} records violating min <= average <= max temperature.")

    train_locations = set(train["location"].astype(str))
    test_locations = set(test["location"].astype(str))
    location_overlap = train_locations & test_locations
    out_lat = int(((test["latitude"] < train["latitude"].min()) | (test["latitude"] > train["latitude"].max())).sum())
    out_lon = int(((test["longitude"] < train["longitude"].min()) | (test["longitude"] > train["longitude"].max())).sum())
    if len(location_overlap) < len(test_locations):
        warnings.append(
            f"Only {len(location_overlap)} of {len(test_locations)} test location names occur in training. "
            "Use location-grouped validation and report geographic generalization limits."
        )
    if out_lat or out_lon:
        warnings.append(
            f"Test coordinates outside training min/max: latitude={out_lat}, longitude={out_lon}. "
            "This indicates covariate-range shift; it is not a coordinate-validity error."
        )

    locations_with_both_classes = int(
        train.groupby("location")[TARGET].nunique().eq(2).sum()
    )
    target_counts = train[TARGET].value_counts().sort_index().to_dict()
    result = {
        "status": "passed" if not errors else "failed",
        "errors": errors,
        "warnings": warnings,
        "training": {
            "rows": int(len(train)),
            "columns": int(len(train.columns)),
            "unique_ids": int(train[ID_COL].nunique()),
            "duplicate_full_rows": int(train.duplicated().sum()),
            "missing_cells": int(train.isna().sum().sum()),
            "locations": int(train["location"].nunique()),
            "date_min": str(date_train.min().date()),
            "date_max": str(date_train.max().date()),
            "target_counts": {str(k): int(v) for k, v in target_counts.items()},
            "target_prevalence": float(train[TARGET].mean()),
            "locations_with_both_classes": locations_with_both_classes,
            "latitude_min": float(train["latitude"].min()),
            "latitude_max": float(train["latitude"].max()),
            "longitude_min": float(train["longitude"].min()),
            "longitude_max": float(train["longitude"].max()),
        },
        "test": {
            "rows": int(len(test)),
            "columns": int(len(test.columns)),
            "unique_ids": int(test[ID_COL].nunique()),
            "duplicate_full_rows": int(test.duplicated().sum()),
            "missing_cells": int(test.isna().sum().sum()),
            "locations": int(test["location"].nunique()),
            "date_min": str(date_test.min().date()),
            "date_max": str(date_test.max().date()),
            "latitude_min": float(test["latitude"].min()),
            "latitude_max": float(test["latitude"].max()),
            "longitude_min": float(test["longitude"].min()),
            "longitude_max": float(test["longitude"].max()),
        },
        "cross_split": {
            "overlapping_ids": id_overlap,
            "overlapping_location_names": int(len(location_overlap)),
            "test_locations_not_seen_in_training": int(len(test_locations - train_locations)),
            "test_latitude_outside_training_range_rows": out_lat,
            "test_longitude_outside_training_range_rows": out_lon,
        },
    }
    return result


def require_valid_inputs(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Raise a detailed error if input validation fails."""
    audit = audit_inputs(train, test)
    if audit["status"] != "passed":
        raise ValueError("Input validation failed:\n- " + "\n- ".join(audit["errors"]))
    return audit
