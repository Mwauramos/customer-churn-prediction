import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from customer_churn.data import load_data, feature_groups
from customer_churn.modeling import grouped_split, make_pipeline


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
