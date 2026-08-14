"""Small, validated web/API interface for the fraud model.

The trained model expects engineered and scaled values.  The public API accepts
only the original transaction fields and applies that same preparation before
asking the model for its fraud probability.
"""

import json
import os
import time
from io import BytesIO
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import mlflow.pyfunc
import mlflow.xgboost
import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import ConfigDict, Field, create_model
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data.ingest import engineer_features


BASE_FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
ENGINEERED_FEATURES = [
    "hour_of_day",
    "is_night",
    "log_amount",
    "amount_zscore",
    "high_amount_night",
]
MODEL_FEATURES = [*BASE_FEATURES, *ENGINEERED_FEATURES]
DEFAULT_THRESHOLD = float(os.getenv("FRAUD_THRESHOLD", "0.5"))
MODEL_URI = os.getenv("MODEL_URI", "models:/fraud-detector/Production")

# The interactive page is the same one published to GitHub Pages. Served here it
# detects the live API and scores through it instead of the exported trees.
UI_DIR = Path(os.getenv("FRAUD_UI_DIR", Path(__file__).resolve().parents[2] / "docs"))
UI_ASSETS = {"styles.css": "text/css", "app.js": "text/javascript", "model.js": "text/javascript"}

_MISSING_UI = """<!doctype html><meta charset="utf-8"><title>Fraud Checker</title>
<body style="font:16px/1.6 system-ui;max-width:40rem;margin:4rem auto;padding:0 1.5rem">
<h1>The interactive page is not available</h1>
<p>This build has no <code>docs/</code> directory, so only the JSON endpoints are served.
Point <code>FRAUD_UI_DIR</code> at the directory, or use
<a href="/docs">the OpenAPI docs</a> to call <code>/predict</code> directly.</p>
"""

# Pydantic generates a useful OpenAPI schema and rejects missing/non-numeric
# values before they can reach the model.
transaction_fields = {
    "Time": (Annotated[float, Field(ge=0, description="Seconds since the first transaction")], ...),
    "Amount": (Annotated[float, Field(ge=0, description="Transaction amount")], ...),
}
transaction_fields.update({
    f"V{i}": (Annotated[float, Field(description=f"Dataset PCA feature V{i}")], ...)
    for i in range(1, 29)
})
TransactionInput = create_model(
    "TransactionInput",
    __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
    **transaction_fields,
)
BatchInput = create_model("BatchInput", transactions=(list[TransactionInput], ...))

app = FastAPI(
    title="Credit Card Fraud Checker",
    version="2.0.0",
    description="Enter the same transaction fields used by the credit-card fraud dataset.",
)
state: dict[str, object] = {"model": None, "loaded_at": None, "load_error": None}


def _load_model() -> None:
    try:
        state["model"] = mlflow.xgboost.load_model(MODEL_URI)
    except Exception:
        try:
            state["model"] = mlflow.pyfunc.load_model(MODEL_URI)
        except Exception as error:
            state["load_error"] = str(error)
            return
    state["loaded_at"] = time.time()


_load_model()


@lru_cache(maxsize=1)
def _preprocessing_statistics() -> dict[str, object]:
    """Return the training statistics needed by legacy registered models.

    New runs write ``data/processed/preprocessing.json``.  The CSV fallback
    keeps the project's already-registered model usable: it reproduces the
    original deterministic split and scaler instead of inventing zero values.
    """
    stats_path = Path(os.getenv("PREPROCESSING_STATS_PATH", "data/processed/preprocessing.json"))
    if stats_path.exists():
        return json.loads(stats_path.read_text(encoding="utf-8"))

    raw_path = Path(os.getenv("RAW_DATA_PATH", "data/raw/creditcard.csv"))
    if not raw_path.exists():
        raise RuntimeError(
            "Preprocessing statistics are unavailable. Run the data stage or set "
            "PREPROCESSING_STATS_PATH; refusing to return an unreliable prediction."
        )

    # This mirrors the original ingestion implementation used for the current
    # registered models (feature engineering before the deterministic split).
    raw = engineer_features(pd.read_csv(raw_path))
    train_val, _ = train_test_split(raw, test_size=0.2, stratify=raw["Class"], random_state=42)
    train, _ = train_test_split(
        train_val,
        test_size=0.1 / (1 - 0.2),
        stratify=train_val["Class"],
        random_state=42,
    )
    scaler = StandardScaler().fit(train[["Time", "Amount", "log_amount"]])
    return {
        "scaler_columns": ["Time", "Amount", "log_amount"],
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "amount_mean": float(raw["Amount"].mean()),
        "amount_std": float(raw["Amount"].std()),
        "high_amount_cutoff": float(raw["Amount"].quantile(0.9)),
    }


def _prepare_transaction(transaction: TransactionInput) -> pd.DataFrame:
    """Create the exact 35-feature frame expected by the registered model."""
    stats = _preprocessing_statistics()
    row = pd.DataFrame([transaction.model_dump()])
    row["hour_of_day"] = (row["Time"] % 86400) // 3600
    row["is_night"] = ((row["hour_of_day"] < 6) | (row["hour_of_day"] > 22)).astype(int)
    row["log_amount"] = np.log1p(row["Amount"])
    row["amount_zscore"] = (row["Amount"] - stats["amount_mean"]) / stats["amount_std"]
    row["high_amount_night"] = (
        (row["Amount"] > stats["high_amount_cutoff"]) & (row["is_night"] == 1)
    ).astype(int)

    scaler_columns = list(stats["scaler_columns"])
    means = np.asarray(stats["scaler_mean"], dtype=float)
    scales = np.asarray(stats["scaler_scale"], dtype=float)
    row[scaler_columns] = (row[scaler_columns] - means) / scales
    return row[MODEL_FEATURES]


def _probability(frame: pd.DataFrame) -> float:
    model = state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="The fraud model is not loaded.")
    proba_method = getattr(model, "predict_proba", None)
    values = np.asarray(proba_method(frame)) if callable(proba_method) else np.array([])
    if values.size:
        probability = values[0, 1] if values.ndim == 2 and values.shape[1] > 1 else values.reshape(-1)[0]
    else:
        # MLflow pyfunc models commonly return a single probability column.
        probability = np.asarray(model.predict(frame)).reshape(-1)[0]
    probability = float(probability)
    if not 0 <= probability <= 1:
        raise RuntimeError("Loaded model returned a value outside the probability range.")
    return probability


def _predict(transaction: TransactionInput) -> dict[str, object]:
    try:
        probability = _probability(_prepare_transaction(transaction))
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {
        "fraud_probability": round(probability, 6),
        "fraud_probability_percent": round(probability * 100, 2),
        "is_fraud": probability >= DEFAULT_THRESHOLD,
        "threshold": DEFAULT_THRESHOLD,
    }


def _validate_csv_rows(frame: pd.DataFrame) -> list[TransactionInput]:
    missing = [column for column in BASE_FEATURES if column not in frame.columns]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"CSV is missing required columns: {', '.join(missing)}",
        )
    if frame.empty:
        raise HTTPException(status_code=422, detail="CSV has no transaction rows.")
    if len(frame) > 1000:
        raise HTTPException(status_code=400, detail="A CSV can contain at most 1,000 transactions.")
    try:
        return [TransactionInput.model_validate(row) for row in frame[BASE_FEATURES].to_dict("records")]
    except Exception as error:
        raise HTTPException(status_code=422, detail=f"CSV contains an invalid transaction: {error}") from error


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": state["model"] is not None}


@app.post("/predict")
def predict(transaction: TransactionInput = Body(...)):
    return _predict(transaction)


@app.post("/predict/batch")
def predict_batch(payload: BatchInput = Body(...)):
    if len(payload.transactions) > 1000:
        raise HTTPException(status_code=400, detail="A batch can contain at most 1,000 transactions.")
    return {"count": len(payload.transactions), "predictions": [_predict(tx) for tx in payload.transactions]}


@app.post("/predict/csv")
async def predict_csv(file: UploadFile = File(...)):
    """Score a CSV containing Time, Amount, and V1-V28 columns."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=422, detail="Upload a .csv file.")
    try:
        frame = pd.read_csv(BytesIO(await file.read()))
    except Exception as error:
        raise HTTPException(status_code=422, detail="The uploaded file is not a readable CSV.") from error
    transactions = _validate_csv_rows(frame)
    return {"count": len(transactions), "predictions": [_predict(transaction) for transaction in transactions]}


@app.post("/integrations/payment/transactions")
def score_payment_transaction(
    transaction: TransactionInput = Body(...),
    transaction_id: str | None = Header(default=None, alias="X-Transaction-ID"),
    api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    """Webhook-style endpoint for a payment system after it supplies model features."""
    expected_key = os.getenv("PAYMENT_INTEGRATION_API_KEY")
    if expected_key and api_key != expected_key:
        raise HTTPException(status_code=401, detail="Invalid payment integration API key.")
    return {"transaction_id": transaction_id, **_predict(transaction)}


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    page = UI_DIR / "index.html"
    if not page.exists():
        return HTMLResponse(_MISSING_UI, status_code=501)
    return FileResponse(page, media_type="text/html")


@app.get("/{asset}", include_in_schema=False)
def ui_asset(asset: str):
    """Serve the page's own CSS and JS, and nothing else under the root."""
    media_type = UI_ASSETS.get(asset)
    path = UI_DIR / asset
    if media_type is None or not path.exists():
        raise HTTPException(status_code=404, detail="Not found.")
    return FileResponse(path, media_type=media_type)
