"""
Model training with Optuna HPO + MLflow experiment tracking.

Supports: XGBoost, LightGBM, and a LogisticRegression baseline.
Every trial is logged to MLflow. Best model is registered in the Model Registry.
"""

import logging
from pathlib import Path

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm
import numpy as np
import optuna
import pandas as pd
import shap
import xgboost as xgb
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

TARGET = "Class"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_Xy(df: pd.DataFrame) -> tuple:
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y


def compute_scale_pos_weight(y_train: pd.Series) -> float:
    """XGBoost / LightGBM param to handle class imbalance."""
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    return round(neg / pos, 2)


def log_metrics(y_true, y_pred_proba, prefix: str = "") -> dict:
    metrics = {
        f"{prefix}roc_auc": roc_auc_score(y_true, y_pred_proba),
        f"{prefix}avg_precision": average_precision_score(y_true, y_pred_proba),
    }
    mlflow.log_metrics(metrics)
    return metrics


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------

def train_baseline(X_train, y_train, X_val, y_val) -> dict:
    logger.info("Training LogisticRegression baseline...")
    with mlflow.start_run(run_name="baseline-logreg", nested=True):
        clf = LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        )
        clf.fit(X_train, y_train)
        val_proba = clf.predict_proba(X_val)[:, 1]
        metrics = log_metrics(y_val, val_proba, prefix="val_")
        mlflow.sklearn.log_model(clf, "model")
        logger.info(f"Baseline — {metrics}")
    return {"model": clf, "metrics": metrics}


# ---------------------------------------------------------------------------
# XGBoost with Optuna
# ---------------------------------------------------------------------------

def xgb_objective(trial, X_train, y_train, X_val, y_val, scale_pos_weight):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "scale_pos_weight": scale_pos_weight,
        "eval_metric": "aucpr",
        "early_stopping_rounds": 50,
        "random_state": 42,
        "tree_method": "hist",
    }
    clf = xgb.XGBClassifier(**params)
    clf.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    val_proba = clf.predict_proba(X_val)[:, 1]
    return average_precision_score(y_val, val_proba)


def train_xgboost(
    X_train, y_train, X_val, y_val, n_trials: int = 50
) -> dict:
    logger.info(f"Tuning XGBoost — {n_trials} Optuna trials...")
    scale_pos_weight = compute_scale_pos_weight(y_train)

    with mlflow.start_run(run_name="xgboost-optuna", nested=True) as run:
        mlflow.log_param("n_optuna_trials", n_trials)

        study = optuna.create_study(direction="maximize")
        study.optimize(
            lambda trial: xgb_objective(
                trial, X_train, y_train, X_val, y_val, scale_pos_weight
            ),
            n_trials=n_trials,
        )

        # Log trial scores
        for t in study.trials:
            with mlflow.start_run(
                run_name=f"xgb-trial-{t.number}", nested=True
            ):
                mlflow.log_params(t.params)
                mlflow.log_metric("val_avg_precision", t.value)

        # Retrain best model keeping early stopping enabled to prevent overfitting
        best_params = {
            **study.best_params,
            "scale_pos_weight": scale_pos_weight,
            "eval_metric": "aucpr",
            "early_stopping_rounds": 50,
            "random_state": 42,
            "tree_method": "hist",
        }

        best_model = xgb.XGBClassifier(**best_params)
        best_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        val_proba = best_model.predict_proba(X_val)[:, 1]
        metrics = log_metrics(y_val, val_proba, prefix="val_")

        mlflow.log_params(best_params)
        mlflow.xgboost.log_model(best_model, "model")

        logger.info(f"XGBoost best — {metrics}")
        return {
            "model": best_model,
            "metrics": metrics,
            "study": study,
            "run_id": run.info.run_id,
        }


# ---------------------------------------------------------------------------
# LightGBM with Optuna
# ---------------------------------------------------------------------------

def lgb_objective(trial, X_train, y_train, X_val, y_val, scale_pos_weight):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 20, 150),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "scale_pos_weight": scale_pos_weight,
        "random_state": 42,
        "verbosity": -1,
    }
    clf = lgb.LGBMClassifier(**params)
    clf.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
    )
    val_proba = clf.predict_proba(X_val)[:, 1]
    return average_precision_score(y_val, val_proba)


def train_lightgbm(
    X_train, y_train, X_val, y_val, n_trials: int = 50
) -> dict:
    logger.info(f"Tuning LightGBM — {n_trials} Optuna trials...")
    scale_pos_weight = compute_scale_pos_weight(y_train)

    with mlflow.start_run(run_name="lightgbm-optuna", nested=True) as run:
        mlflow.log_param("n_optuna_trials", n_trials)

        study = optuna.create_study(direction="maximize")
        study.optimize(
            lambda trial: lgb_objective(
                trial, X_train, y_train, X_val, y_val, scale_pos_weight
            ),
            n_trials=n_trials,
        )

        best_params = {
            **study.best_params,
            "scale_pos_weight": scale_pos_weight,
            "random_state": 42,
            "verbosity": -1,
        }

        best_model = lgb.LGBMClassifier(**best_params)
        best_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
        )

        val_proba = best_model.predict_proba(X_val)[:, 1]
        metrics = log_metrics(y_val, val_proba, prefix="val_")

        mlflow.log_params(best_params)
        mlflow.lightgbm.log_model(best_model, "model")

        logger.info(f"LightGBM best — {metrics}")
        return {
            "model": best_model,
            "metrics": metrics,
            "study": study,
            "run_id": run.info.run_id,
        }


# ---------------------------------------------------------------------------
# SHAP explainability
# ---------------------------------------------------------------------------

def compute_shap(model, X_val: pd.DataFrame, output_dir: str = "reports/shap"):
    """Compute and save SHAP summary plot."""
    import matplotlib.pyplot as plt
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_val.sample(min(500, len(X_val)), random_state=42))

    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, X_val.sample(min(500, len(X_val)), random_state=42),
        show=False, plot_type="bar"
    )
    path = f"{output_dir}/shap_summary.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    mlflow.log_artifact(path)
    logger.info(f"SHAP plot saved to {path}")


# ---------------------------------------------------------------------------
# Model selection + registry
# ---------------------------------------------------------------------------

def select_and_register(
    results: dict,
    experiment_name: str,
    registry_name: str,
) -> str:
    """Pick best model by val avg_precision and push to Model Registry."""
    best_name = max(
        results,
        key=lambda k: results[k]["metrics"].get("val_avg_precision", 0),
    )
    best = results[best_name]
    logger.info(
        f"Best model: {best_name} — "
        f"avg_precision={best['metrics']['val_avg_precision']:.4f}"
    )

    # Register in MLflow Model Registry
    model_uri = f"runs:/{best['run_id']}/model"
    mv = mlflow.register_model(model_uri, registry_name)
    logger.info(f"Registered {registry_name} v{mv.version}")
    return model_uri


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_training(
    splits: dict,
    n_trials: int = 50,
    experiment_name: str = "fraud-detection",
    registry_name: str = "fraud-detector",
    output_dir: str = "reports",
) -> dict:
    mlflow.set_experiment(experiment_name)

    X_train, y_train = get_Xy(splits["train"])
    X_val, y_val = get_Xy(splits["val"])
    X_test, y_test = get_Xy(splits["test"])

    with mlflow.start_run(run_name="parent-run"):
        results = {}

        # 1. Baseline
        results["logreg"] = train_baseline(X_train, y_train, X_val, y_val)

        # 2. XGBoost + HPO
        results["xgboost"] = train_xgboost(
            X_train, y_train, X_val, y_val, n_trials=n_trials
        )

        # 3. LightGBM + HPO
        results["lightgbm"] = train_lightgbm(
            X_train, y_train, X_val, y_val, n_trials=n_trials
        )

        # 4. SHAP for best tree model
        best_tree = max(
            ["xgboost", "lightgbm"],
            key=lambda k: results[k]["metrics"].get("val_avg_precision", 0),
        )
        compute_shap(results[best_tree]["model"], X_val, output_dir=f"{output_dir}/shap")

        # 5. Register best model
        best_uri = select_and_register(results, experiment_name, registry_name)

    return {"results": results, "best_model_uri": best_uri}
