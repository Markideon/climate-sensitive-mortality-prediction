import numpy as np
import pandas as pd
import pytest

from climate_mortality.data import audit_inputs
from climate_mortality.features import engineer_features, engineer_climate_only_features
from climate_mortality.modeling import official_weighted_score


def sample_row(target=True):
    row = {
        "ID": "sample-1", "zone": "Rural", "gender": "Female",
        "deathdate": "2012-03-15", "age": 42,
        "avg_temperature": 22.0, "max_temperature": 27.0,
        "min_temperature": 18.0, "precipitation": 1.2,
        "latitude": 0.5, "longitude": 33.4, "location": "Sample, Uganda",
    }
    if target:
        row["is_climate_sensitive"] = 1
    return pd.DataFrame([row])


def test_feature_engineering_removes_identifiers_and_derives_range():
    X = engineer_features(sample_row())
    assert "ID" not in X.columns
    assert "location" not in X.columns
    assert "deathdate" not in X.columns
    assert "is_climate_sensitive" not in X.columns
    assert X.loc[0, "temperature_range"] == 9.0
    assert np.isfinite(X.loc[0, "death_month_sin"])


def test_climate_only_features_do_not_contain_demographics():
    X = engineer_climate_only_features(sample_row())
    assert "age" not in X.columns
    assert "gender" not in X.columns
    assert "death_year" not in X.columns
    assert "precipitation_log1p" in X.columns


def test_audit_accepts_valid_disjoint_train_and_test_ids():
    train = pd.concat([sample_row(), sample_row()], ignore_index=True)
    train.loc[1, "ID"] = "train-2"
    train.loc[1, "is_climate_sensitive"] = 0
    test = sample_row(target=False)
    test.loc[0, "ID"] = "test-1"
    test.loc[0, "location"] = "Other, Uganda"
    audit = audit_inputs(train, test)
    assert audit["status"] == "passed"
    assert audit["cross_split"]["overlapping_ids"] == 0


def test_audit_rejects_duplicate_training_ids():
    train = pd.concat([sample_row(), sample_row()], ignore_index=True)
    test = sample_row(target=False)
    audit = audit_inputs(train, test)
    assert audit["status"] == "failed"
    assert any("not unique" in message for message in audit["errors"])


def test_official_weighted_score_uses_fixed_threshold():
    score = official_weighted_score(
        np.array([0, 1, 0, 1]),
        np.array([0.4, 0.8, 0.2, 0.6]),
    )
    assert score == pytest.approx(1.0)
