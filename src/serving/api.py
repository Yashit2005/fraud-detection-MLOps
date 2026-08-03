import os
import traceback
import mlflow.xgboost
import mlflow.pyfunc
import xgboost as xgb
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Body

app = FastAPI(title="Fraud Detection API", version="1.0.0")

MODEL_URI = os.getenv("MODEL_URI", "models:/fraud-detector/3")

model = None
try:
    model = mlflow.xgboost.load_model(MODEL_URI)
except Exception:
    try:
        model = mlflow.pyfunc.load_model(MODEL_URI)
    except Exception as e:
        print(f"Model load error: {e}")

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict")
def predict(payload: dict = Body(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    
    try:
        df = pd.DataFrame([payload])
        
        # Get underlying raw model object
        raw_model = getattr(model, "_model_impl", model)
        
        # Extract expected column names safely
        expected_cols = None
        if hasattr(raw_model, "get_booster"):
            expected_cols = raw_model.get_booster().feature_names
        elif hasattr(raw_model, "feature_names_in_"):
            expected_cols = list(raw_model.feature_names_in_)

        # Align or force pad to 35 columns
        if expected_cols:
            for col in expected_cols:
                if col not in df.columns:
                    if "log" in col.lower() and "Amount" in df.columns:
                        df[col] = np.log1p(df["Amount"])
                    else:
                        df[col] = 0.0
            df = df[expected_cols]
        else:
            if "log_amount" not in df.columns and "Amount" in df.columns:
                df["log_amount"] = np.log1p(df["Amount"])
            while df.shape[1] < 35:
                df[f"feature_{df.shape[1]}"] = 0.0
            df = df.iloc[:, :35]

        # Predict probability
        if hasattr(raw_model, "predict_proba"):
            preds = raw_model.predict_proba(df)
            prob = float(preds[0][1] if preds.ndim > 1 and preds.shape[1] > 1 else preds[0])
        elif hasattr(raw_model, "get_booster"):
            dmatrix = xgb.DMatrix(df, feature_names=list(df.columns))
            preds = raw_model.get_booster().predict(dmatrix)
            prob = float(preds[0])
        else:
            preds = model.predict(df)
            prob = float(preds[0][1] if isinstance(preds, np.ndarray) and preds.ndim > 1 and preds.shape[1] > 1 else preds[0])
            
        return {
            "fraud_probability": round(prob, 6),
            "is_fraud": prob >= 0.5,
            "threshold": 0.5
        }
    except Exception as e:
        err_trace = traceback.format_exc()
        print(err_trace)
        raise HTTPException(status_code=500, detail={"error": str(e), "traceback": err_trace})