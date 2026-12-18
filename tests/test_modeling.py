import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import pytest
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from customer_churn.data import load_data, feature_groups
from customer_churn.modeling import (
    PRIMARY_FEATURE_SET,
    _best_candidate_for_feature_set,
    _best_f1_threshold,
    grouped_split,
    make_pipeline,
)


def test_grouped_split_has_no_predictor_profile_overlap():
    df = load_data(ROOT / "data" / "raw" / "Customer Churn.csv")
    train, valid, test = grouped_split(df)
    groups = [set(feature_groups(part)) for part in (train, valid, test)]
    assert not groups[0] & groups[1]
    assert not groups[0] & groups[2]
    assert not groups[1] & groups[2]
    assert len(train) + len(valid) + len(test) == len(df)


def test_split_stratifies_both_classes():
    df = load_data(ROOT / "data" / "raw" / "Customer Churn.csv")
    for part in grouped_split(df):
        assert set(part.churn.unique()) == {0, 1}
        assert np.isfinite(part.churn.mean())


def test_grouped_split_is_reproducible():
    df = load_data(ROOT / "data" / "raw" / "Customer Churn.csv")
    first = grouped_split(df)
    second = grouped_split(df)
    for first_part, second_part in zip(first, second):
        assert first_part.index.tolist() == second_part.index.tolist()


def test_pipeline_rejects_target_as_predictor():
    with pytest.raises(ValueError, match="Target column 'churn'"):
        make_pipeline(["usage", "churn"], LogisticRegression())


def test_f1_threshold_uses_observed_scores_and_selects_maximum():
    y = np.array([0, 0, 1, 1])
    probabilities = np.array([0.10, 0.40, 0.35, 0.80])
    assert _best_f1_threshold(y, probabilities) == pytest.approx(0.35)


def test_primary_candidate_does_not_switch_to_higher_scoring_all_feature_set():
    comparison = pd.DataFrame([
        {"feature_set": PRIMARY_FEATURE_SET, "model": "Gradient boosting", "validation_pr_auc": 0.936},
        {"feature_set": "all documented predictors", "model": "Gradient boosting", "validation_pr_auc": 0.949},
    ])
    selected = _best_candidate_for_feature_set(comparison, PRIMARY_FEATURE_SET)
    assert selected["feature_set"] == PRIMARY_FEATURE_SET


def test_pipeline_probabilities_and_persistence(tmp_path):
    X = pd.DataFrame({"usage": [0, 1, 2, 3, 4, 5, 6, 7], "complaint": [0, 0, 0, 1, 0, 1, 1, 1]})
    y = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
    model = make_pipeline(list(X.columns), LogisticRegression(max_iter=500))
    model.fit(X, y)
    p = model.predict_proba(X)[:, 1]
    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()
    path = tmp_path / "pipeline.joblib"
    joblib.dump(model, path)
    reloaded = joblib.load(path)
    np.testing.assert_allclose(reloaded.predict_proba(X)[:, 1], p)
