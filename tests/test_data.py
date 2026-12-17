import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from customer_churn.data import load_data, quality_summary, validate_data


def test_source_loads_and_validates():
    df = load_data(ROOT / "data" / "raw" / "Customer Churn.csv")
    assert df.shape == (3150, 14)
    assert validate_data(df)["target"] == "churn"
    assert df.isna().sum().sum() == 0


def test_duplicate_rows_are_reported_not_removed():
    df = load_data(ROOT / "data" / "raw" / "Customer Churn.csv")
    q = quality_summary(df)
    assert q["exact_duplicate_rows_beyond_first"] == 300
    assert len(df) == 3150


def test_source_target_is_binary():
    df = load_data(ROOT / "data" / "raw" / "Customer Churn.csv")
    assert set(df.churn.unique()) == {0, 1}


def test_source_has_no_negative_usage_or_value_fields():
    df = load_data(ROOT / "data" / "raw" / "Customer Churn.csv")
    fields = ["call_failure", "subscription_length", "charge_amount", "seconds_of_use",
              "frequency_of_use", "frequency_of_sms", "distinct_called_numbers", "age", "customer_value"]
    assert (df[fields] >= 0).all().all()
