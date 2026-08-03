"""
Main pipeline orchestrator.

Usage:
    python pipeline.py                          # run all stages
    python pipeline.py --stage data             # data only
    python pipeline.py --stage train            # train only (needs processed data)
    python pipeline.py --stage evaluate         # evaluate only
    python pipeline.py --stage monitor          # drift monitoring demo

Download dataset first:
    kaggle datasets download mlg-ulb/creditcardfraud -p data/raw/ --unzip
    # or manually place creditcard.csv in data/raw/
"""

import argparse
import logging
import os
from pathlib import Path

import mlflow
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def stage_data(cfg: dict) -> dict:
    from src.data.ingest import run_ingestion
    logger.info("=== STAGE: Data ingestion + feature engineering ===")
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    return run_ingestion(
        raw_path=cfg["raw_path"],
        output_dir=cfg["processed_path"],
    )


def stage_train(cfg: dict, splits: dict | None = None) -> dict:
    from src.models.train import run_training
    logger.info("=== STAGE: Model training + HPO ===")

    if splits is None:
        # Load from disk if not passed directly
        splits = {
            "train": pd.read_parquet(f"{cfg['processed_path']}train.parquet"),
            "val": pd.read_parquet(f"{cfg['processed_path']}val.parquet"),
            "test": pd.read_parquet(f"{cfg['processed_path']}test.parquet"),
        }

    return run_training(
        splits=splits,
        n_trials=cfg.get("n_trials", 30),
        experiment_name=cfg["experiment_name"],
        registry_name=cfg["registry_name"],
    )


def stage_evaluate(cfg: dict, training_output: dict | None = None):
    from src.evaluation.evaluate import evaluate_on_test
    logger.info("=== STAGE: Test set evaluation ===")

    test = pd.read_parquet(f"{cfg['processed_path']}test.parquet")

    if training_output is not None:
        # Use best model from training stage
        best_name = max(
            training_output["results"],
            key=lambda k: training_output["results"][k]["metrics"].get(
                "val_avg_precision", 0
            ),
        )
        model = training_output["results"][best_name]["model"]
    else:
        # Load from MLflow registry
        model = mlflow.pyfunc.load_model(cfg["model_uri"])

    mlflow.set_experiment(cfg["experiment_name"])
    with mlflow.start_run(run_name="test-evaluation"):
        metrics = evaluate_on_test(model, test, output_dir="reports/evaluation")

    logger.info(f"Final test metrics: {metrics}")
    return metrics


def stage_monitor(cfg: dict):
    from src.monitoring.drift import load_reference, run_drift_report, simulate_drift
    logger.info("=== STAGE: Drift monitoring (simulated) ===")
    ref = load_reference(f"{cfg['processed_path']}train.parquet")
    cur = simulate_drift(ref, shift=2.5)
    summary = run_drift_report(ref, cur, output_dir="reports/drift")
    return summary


def main():
    parser = argparse.ArgumentParser(description="ML Pipeline — Fraud Detection")
    parser.add_argument(
        "--stage",
        choices=["all", "data", "train", "evaluate", "monitor"],
        default="all",
    )
    parser.add_argument("--n-trials", type=int, default=30, help="Optuna HPO trials")
    parser.add_argument("--raw-path", default="data/raw/creditcard.csv")
    args = parser.parse_args()

    cfg = {
        "raw_path": args.raw_path,
        "processed_path": "data/processed/",
        "n_trials": args.n_trials,
        "experiment_name": "fraud-detection",
        "registry_name": "fraud-detector",
        "model_uri": os.getenv("MODEL_URI", "models:/fraud-detector/Production"),
    }

    mlflow.set_tracking_uri("mlruns")

    splits, training_output = None, None

    if args.stage in ("all", "data"):
        splits = stage_data(cfg)

    if args.stage in ("all", "train"):
        training_output = stage_train(cfg, splits=splits)

    if args.stage in ("all", "evaluate"):
        stage_evaluate(cfg, training_output=training_output)

    if args.stage in ("all", "monitor"):
        stage_monitor(cfg)

    logger.info("=== Pipeline complete ===")
    if args.stage in ("all", "train"):
        logger.info("Launch MLflow UI: mlflow ui --port 5000")


if __name__ == "__main__":
    main()
