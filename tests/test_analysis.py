from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from customer_churn.analysis import fairness_table


def test_age_group_metrics_are_not_estimated_without_class_support():
    test = pd.DataFrame({
        "age_group": [1] * 10 + [2] * 10,
        "churn": [0] * 10 + [1] + [0] * 9,
    })
    result = fairness_table(test, {
        "test": test,
        "test_probability": np.array([0.1] * 10 + [0.9] + [0.1] * 9),
        "threshold": 0.5,
    })

    no_churn = result.loc[result["age_group"] == 1].iloc[0]
    observed_churn = result.loc[result["age_group"] == 2].iloc[0]
    assert no_churn["churn_cases"] == 0
    assert pd.isna(no_churn["recall"])
    assert pd.isna(no_churn["precision"])
    assert observed_churn["churn_cases"] == 1
    assert np.isfinite(observed_churn["recall"])
