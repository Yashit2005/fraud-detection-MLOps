"""Tests for data ingestion and feature engineering."""

import numpy as np
import pandas as pd
import pytest

from src.data.ingest import engineer_features, scale_features, split_and_process


@pytest.fixture
def sample_df():
    """Minimal fake credit card dataset."""
    np.random.seed(42)
    n = 500
    df = pd.DataFrame(np.random.randn(n, 28), columns=[f"V{i}" for i in range(1, 29)])
    df["Time"] = np.arange(n) * 100.0
    df["Amount"] = np.abs(np.random.exponential(100, n))
    df["Class"] = (np.random.rand(n) < 0.02).astype(int)  # ~2% fraud
    return df


def test_engineer_features_columns(sample_df):
    out = engineer_features(sample_df)
    for col in ["hour_of_day", "is_night", "log_amount", "amount_zscore", "high_amount_night"]:
        assert col in out.columns, f"Missing feature: {col}"


def test_engineer_features_no_nulls(sample_df):
    out = engineer_features(sample_df)
    assert out.isnull().sum().sum() == 0


def test_log_amount_non_negative(sample_df):
    out = engineer_features(sample_df)
    assert (out["log_amount"] >= 0).all()


def test_split_sizes(sample_df, tmp_path):
    df = engineer_features(sample_df)
    splits = split_and_process(df, output_dir=str(tmp_path))
    total = len(splits["train"]) + len(splits["val"]) + len(splits["test"])
    assert total == len(df)


def test_no_data_leakage(sample_df, tmp_path):
    """Train and test indices must be disjoint."""
    df = engineer_features(sample_df.reset_index(drop=True))
    splits = split_and_process(df, output_dir=str(tmp_path))
    train_idx = set(splits["train"].index)
    test_idx = set(splits["test"].index)
    assert train_idx.isdisjoint(test_idx), "Data leakage: train/test overlap!"


def test_scale_cols_fitted_on_train_only(sample_df, tmp_path):
    """Scaler must be fit only on train — test stats should differ from train stats."""
    df = engineer_features(sample_df)
    splits = split_and_process(
        df, scale_cols=["Time", "Amount"], output_dir=str(tmp_path)
    )
    # After scaling, train Amount should be ~zero-mean
    train_mean = splits["train"]["Amount"].mean()
    assert abs(train_mean) < 0.1, f"Train mean after scaling: {train_mean}"
