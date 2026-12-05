"""Deterministic feature engineering from fields present in the supplied CSVs."""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL_FEATURES = ["zone", "gender"]
CLIMATE_FEATURES = [
    "avg_temperature", "max_temperature", "min_temperature", "precipitation",
    "temperature_range", "mean_temp_position", "precipitation_log1p",
    "death_month_sin", "death_month_cos", "death_doy_sin", "death_doy_cos",
]


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create model inputs; remove raw identifier, location label and date.

    No additional climate observations are fabricated. All derived columns are
    calculated only from the supplied record-level fields.
    """
    required = {
        "ID", "zone", "gender", "deathdate", "age", "avg_temperature",
        "max_temperature", "min_temperature", "precipitation", "latitude",
        "longitude", "location",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Cannot engineer features; missing columns: {sorted(missing)}")

    work = frame.copy()
    death_date = pd.to_datetime(work["deathdate"], errors="raise")
    X = work.drop(
        columns=["ID", "location", "deathdate", "is_climate_sensitive"],
        errors="ignore",
    )
    X["death_year"] = death_date.dt.year.astype(float)
    X["death_month_sin"] = np.sin(2 * np.pi * death_date.dt.month / 12.0)
    X["death_month_cos"] = np.cos(2 * np.pi * death_date.dt.month / 12.0)
    X["death_doy_sin"] = np.sin(2 * np.pi * death_date.dt.dayofyear / 365.25)
    X["death_doy_cos"] = np.cos(2 * np.pi * death_date.dt.dayofyear / 365.25)
    X["temperature_range"] = X["max_temperature"] - X["min_temperature"]
    X["mean_temp_position"] = (
        (X["avg_temperature"] - X["min_temperature"])
        / X["temperature_range"].replace(0, np.nan)
    )
    X["precipitation_log1p"] = np.log1p(X["precipitation"].clip(lower=0))
    return X


def engineer_climate_only_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return weather and cyclical season features without demographics/year."""
    X = engineer_features(frame)
    return X[CLIMATE_FEATURES].copy()
