from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DATA = ROOT / "data" / "raw" / "Customer Churn.csv"
TARGET = "churn"


def normalize_name(name: str) -> str:
    name = re.sub(r"\s+", " ", str(name).strip().lower())
    return re.sub(r"[^a-z0-9]+", "_", name).strip("_")


def load_data(path: str | Path = RAW_DATA) -> pd.DataFrame:
    """Load a copy of the source CSV and normalize headers only."""
    df = pd.read_csv(path)
    df.columns = [normalize_name(c) for c in df.columns]
    return df


def validate_data(df: pd.DataFrame) -> dict:
    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names found: {duplicates}")
    required = {
        "call_failure", "complains", "subscription_length", "charge_amount",
        "seconds_of_use", "frequency_of_use", "frequency_of_sms",
        "distinct_called_numbers", "age_group", "tariff_plan", "status",
        "age", "customer_value", TARGET,
    }
    missing_columns = sorted(required - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    unexpected_columns = sorted(set(df.columns) - required)
    if unexpected_columns:
        raise ValueError(f"Unexpected columns found: {unexpected_columns}")
    if df.empty:
        raise ValueError("Dataset has no rows")
    if df.isna().any().any():
        raise ValueError("Unexpected missing values found")
    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Churn must be binary and encoded as 0/1")
    valid_codes = {"complains": {0, 1}, "tariff_plan": {1, 2}, "status": {1, 2},
                   "age_group": {1, 2, 3, 4, 5}}
    for column, allowed in valid_codes.items():
        values = set(df[column].unique())
        if not values.issubset(allowed):
            raise ValueError(f"Unexpected code in {column}: {sorted(values - allowed)}")
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(f"Expected numeric columns; found {non_numeric}")
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite numeric values found")
    nonnegative = ["call_failure", "subscription_length", "charge_amount", "seconds_of_use",
                   "frequency_of_use", "frequency_of_sms", "distinct_called_numbers",
                   "age", "customer_value"]
    invalid = {c: int((df[c] < 0).sum()) for c in nonnegative if (df[c] < 0).any()}
    if invalid:
        raise ValueError(f"Negative values in nonnegative fields: {invalid}")
    return {"rows": len(df), "columns": len(df.columns), "target": TARGET}


def feature_groups(df: pd.DataFrame, target: str = TARGET) -> pd.Series:
    """Group identical predictor profiles so copies cannot cross data splits."""
    features = df.drop(columns=[target]).astype(str)
    keys = pd.util.hash_pandas_object(features, index=False).astype("uint64")
    return keys.astype(str)


def source_sha256(path: str | Path = RAW_DATA) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def quality_summary(df: pd.DataFrame) -> dict:
    groups = feature_groups(df)
    conflicting = df.assign(_group=groups).groupby("_group")[TARGET].nunique()
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_cells": int(df.isna().sum().sum()),
        "exact_duplicate_rows_beyond_first": int(df.duplicated().sum()),
        "unique_predictor_profiles": int(groups.nunique()),
        "profiles_with_conflicting_churn_labels": int((conflicting > 1).sum()),
        "churn_rate": float(df[TARGET].mean()),
        "class_counts": {str(k): int(v) for k, v in df[TARGET].value_counts().sort_index().items()},
        "charge_amount_values": sorted(int(x) for x in df["charge_amount"].unique()),
        "age_group_values": sorted(int(x) for x in df["age_group"].unique()),
    }
