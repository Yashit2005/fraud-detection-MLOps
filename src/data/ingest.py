"""
Data ingestion + preprocessing for fraud detection pipeline.
Dataset: Kaggle Credit Card Fraud Detection
  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
"""

import os
import json
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import mlflow

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_raw_data(path: str) -> pd.DataFrame:
    """Load raw CSV and do basic sanity checks."""
    logger.info(f"Loading raw data from {path}")
    df = pd.read_csv(path)

    assert "Class" in df.columns, "Target column 'Class' not found"
    logger.info(f"Shape: {df.shape} | Fraud rate: {df['Class'].mean():.4f}")
    return df


def validate_data(df: pd.DataFrame) -> None:
    """Log data quality issues without crashing."""
    null_pct = df.isnull().mean()
    if null_pct.any():
        logger.warning(f"Nulls found:\n{null_pct[null_pct > 0]}")

    dup_count = df.duplicated().sum()
    if dup_count:
        logger.warning(f"Duplicate rows: {dup_count}")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature engineering on top of the V1-V28 PCA features.
    These are deliberately simple — the point is to show the pattern.
    """
    df = df.copy()

    # Time features
    df["hour_of_day"] = (df["Time"] % 86400) // 3600
    df["is_night"] = ((df["hour_of_day"] < 6) | (df["hour_of_day"] > 22)).astype(int)

    # Amount features
    df["log_amount"] = np.log1p(df["Amount"])
    df["amount_zscore"] = (df["Amount"] - df["Amount"].mean()) / df["Amount"].std()

    # Interaction: high amount at night
    df["high_amount_night"] = (
        (df["Amount"] > df["Amount"].quantile(0.9)) & (df["is_night"] == 1)
    ).astype(int)

    return df


def scale_features(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    cols_to_scale: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Fit scaler on train only — prevents data leakage."""
    scaler = StandardScaler()
    train[cols_to_scale] = scaler.fit_transform(train[cols_to_scale])
    val[cols_to_scale] = scaler.transform(val[cols_to_scale])
    test[cols_to_scale] = scaler.transform(test[cols_to_scale])
    return train, val, test, scaler


def split_and_process(
    df: pd.DataFrame,
    target_col: str = "Class",
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    scale_cols: list[str] | None = None,
    output_dir: str = "data/processed",
) -> dict:
    """Full split + scale pipeline. Returns dict of DataFrames."""
    if scale_cols is None:
        scale_cols = ["Time", "Amount", "log_amount"]

    # Stratified split to preserve fraud rate
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df[target_col], random_state=random_state
    )
    val_fraction = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=val_fraction,
        stratify=train_val[target_col],
        random_state=random_state,
    )

    logger.info(
        f"Split sizes — train: {len(train)}, val: {len(val)}, test: {len(test)}"
    )

    # Scale (fit on train only)
    existing_scale_cols = [c for c in scale_cols if c in train.columns]
    train, val, test, scaler = scale_features(train, val, test, existing_scale_cols)

    # Save
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    train.to_parquet(f"{output_dir}/train.parquet", index=False)
    val.to_parquet(f"{output_dir}/val.parquet", index=False)
    test.to_parquet(f"{output_dir}/test.parquet", index=False)
    # The serving API receives raw transaction fields, while models are trained
    # on engineered/scaled values. Persist the training-only statistics so
    # serving can reproduce that transformation exactly.
    preprocessing_stats = {
        "scaler_columns": existing_scale_cols,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "amount_mean": float(df["Amount"].mean()),
        "amount_std": float(df["Amount"].std()),
        "high_amount_cutoff": float(df["Amount"].quantile(0.9)),
    }
    Path(f"{output_dir}/preprocessing.json").write_text(
        json.dumps(preprocessing_stats, indent=2), encoding="utf-8"
    )
    logger.info(f"Saved processed splits to {output_dir}/")

    return {"train": train, "val": val, "test": test, "scaler": scaler}


def run_ingestion(raw_path: str, output_dir: str = "data/processed") -> dict:
    """Entry point for the data stage — call from main pipeline."""
    df = load_raw_data(raw_path)
    validate_data(df)
    df = engineer_features(df)
    splits = split_and_process(df, output_dir=output_dir)

    # Log data stats to MLflow
    with mlflow.start_run(run_name="data-ingestion", nested=True):
        mlflow.log_params(
            {
                "raw_rows": len(df),
                "fraud_rate": round(df["Class"].mean(), 4),
                "n_features": df.shape[1] - 1,
                "train_size": len(splits["train"]),
                "val_size": len(splits["val"]),
                "test_size": len(splits["test"]),
            }
        )

    return splits
