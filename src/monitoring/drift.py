"""
Data drift monitoring using Evidently AI.

Compares a reference dataset (training data) against current production data.
Generates an HTML report + JSON summary. Raises an alert if drift is detected.

Run this on a schedule (daily / weekly) against your production traffic logs.
"""

import json
import logging
from pathlib import Path

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset, DataQualityPreset, TargetDriftPreset
from evidently.report import Report

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TARGET = "Class"
DRIFT_THRESHOLD = 0.1  # fraction of drifted features that triggers an alert


def load_reference(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


def run_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    output_dir: str = "reports/drift",
    drift_threshold: float = DRIFT_THRESHOLD,
) -> dict:
    """
    Generate Evidently drift report and return a summary dict.

    Returns:
        {
            "drifted_features": [...],
            "drift_fraction": 0.12,
            "alert": True/False,
            "report_path": "..."
        }
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Drop target from features (monitor features separately from target)
    feature_cols = [c for c in reference.columns if c != TARGET]
    ref_features = reference[feature_cols]
    cur_features = current[feature_cols]

    # --- Feature drift report ---
    data_report = Report(metrics=[
        DataDriftPreset(),
        DataQualityPreset(),
    ])
    data_report.run(reference_data=ref_features, current_data=cur_features)

    report_path = f"{output_dir}/drift_report.html"
    data_report.save_html(report_path)
    logger.info(f"Drift report saved to {report_path}")

    # --- Target drift (if labels available in current) ---
    if TARGET in current.columns:
        target_report = Report(metrics=[TargetDriftPreset()])
        target_report.run(
            reference_data=reference[[*feature_cols, TARGET]],
            current_data=current[[*feature_cols, TARGET]],
            column_mapping=ColumnMapping(target=TARGET),
        )
        target_report.save_html(f"{output_dir}/target_drift_report.html")

    # --- Parse drift summary ---
    result = data_report.as_dict()
    drift_data = result["metrics"][0]["result"]

    drifted = [
        feat
        for feat, info in drift_data.get("drift_by_columns", {}).items()
        if info.get("drift_detected", False)
    ]
    n_features = len(feature_cols)
    drift_fraction = len(drifted) / n_features if n_features > 0 else 0.0
    alert = drift_fraction > drift_threshold

    summary = {
        "drifted_features": drifted,
        "n_drifted": len(drifted),
        "n_features": n_features,
        "drift_fraction": round(drift_fraction, 4),
        "alert": alert,
        "report_path": report_path,
    }

    # Save JSON summary
    json_path = f"{output_dir}/drift_summary.json"
    Path(json_path).write_text(json.dumps(summary, indent=2))

    if alert:
        logger.warning(
            f"DRIFT ALERT: {len(drifted)}/{n_features} features drifted "
            f"({drift_fraction:.1%}). Threshold: {drift_threshold:.1%}. "
            f"Drifted: {drifted}"
        )
    else:
        logger.info(
            f"No significant drift detected. "
            f"{len(drifted)}/{n_features} features drifted ({drift_fraction:.1%})."
        )

    return summary


def simulate_drift(reference: pd.DataFrame, shift: float = 2.0) -> pd.DataFrame:
    """
    Simulate production data drift for testing the monitor.
    Adds a mean shift to numeric columns.
    """
    current = reference.copy()
    num_cols = current.select_dtypes(include="number").columns.tolist()
    if TARGET in num_cols:
        num_cols.remove(TARGET)
    current[num_cols] = current[num_cols] + shift
    return current


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="data/processed/train.parquet")
    parser.add_argument("--current", default=None, help="Path to current data parquet")
    parser.add_argument("--simulate", action="store_true", help="Simulate drift for demo")
    parser.add_argument("--output", default="reports/drift")
    args = parser.parse_args()

    ref = load_reference(args.reference)

    if args.simulate or args.current is None:
        logger.info("Simulating drifted production data...")
        cur = simulate_drift(ref, shift=2.5)
    else:
        cur = pd.read_parquet(args.current)

    summary = run_drift_report(ref, cur, output_dir=args.output)
    print(json.dumps(summary, indent=2))
