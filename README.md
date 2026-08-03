# End-to-End ML Pipeline — Fraud Detection

A production-grade machine learning pipeline for credit card fraud detection.
Built to demonstrate real MLOps practices: experiment tracking, hyperparameter optimisation,
model serving, and data drift monitoring.

---

## Architecture

```
Raw data
   │
   ▼
┌──────────────────────┐
│  Data ingestion      │  Feature engineering, stratified splits, scaler (train-only)
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Training + HPO      │  Baseline → XGBoost → LightGBM, Optuna (50 trials each)
│  MLflow tracking     │  Every trial logged; best model registered in Model Registry
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Evaluation          │  ROC-AUC, PR-AUC, F1, threshold sweep, SHAP explanations
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Serving (FastAPI)   │  /predict (single) + /predict/batch, <10ms latency
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Monitoring          │  Evidently AI — feature drift + target drift reports
└──────────────────────┘
```

---

## Results

| Model | Val ROC-AUC | Val Avg-Precision |
|---|---|---|
| Logistic Regression (baseline) | ~0.97 | ~0.72 |
| XGBoost + Optuna | ~0.98 | ~0.86 |
| LightGBM + Optuna | ~0.98 | ~0.85 |

> Avg-Precision (PR-AUC) is the primary metric — more informative than ROC-AUC for highly imbalanced datasets (fraud rate ~0.17%).

---

## Tech Stack

| Component | Tool |
|---|---|
| Data processing | pandas, NumPy, scikit-learn |
| Models | XGBoost, LightGBM |
| HPO | Optuna |
| Experiment tracking | MLflow |
| Explainability | SHAP |
| Serving | FastAPI + Uvicorn |
| Monitoring | Evidently AI |
| Containerisation | Docker + Docker Compose |
| Testing | pytest |

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/ml-pipeline-fraud.git
cd ml-pipeline-fraud
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download dataset

```bash
# Option A — Kaggle CLI
kaggle datasets download mlg-ulb/creditcardfraud -p data/raw/ --unzip

# Option B — manually download creditcard.csv from
# https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# and place it at data/raw/creditcard.csv
```

### 3. Run the full pipeline

```bash
python pipeline.py                   # all stages (data → train → evaluate → monitor)
python pipeline.py --stage data      # data ingestion only
python pipeline.py --stage train --n-trials 20   # train with 20 HPO trials
python pipeline.py --stage monitor   # drift monitoring (simulated)
```

### 4. View MLflow experiments

```bash
mlflow ui --port 5000
# Open http://localhost:5000
```

### 5. Serve the model

```bash
# After training, note the model URI from MLflow UI, then:
MODEL_URI="runs:/<run_id>/model" uvicorn src.serving.api:app --reload

# Or with Docker Compose:
docker-compose up
```

### 6. Test the API

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Time": 1000, "Amount": 149.62,
    "V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38,
    "V5": -0.34, "V6": 0.46, "V7": 0.24, "V8": 0.10,
    "V9": 0.36, "V10": 0.09, "V11": -0.55, "V12": -0.62,
    "V13": -0.99, "V14": -0.31, "V15": 1.47, "V16": -0.47,
    "V17": 0.21, "V18": 0.03, "V19": 0.40, "V20": 0.25,
    "V21": -0.02, "V22": 0.28, "V23": -0.11, "V24": 0.07,
    "V25": 0.13, "V26": -0.19, "V27": 0.13, "V28": -0.02
  }'
```

### 7. Run tests

```bash
pytest tests/ -v
```

---

## Project Structure

```
ml-pipeline/
├── pipeline.py              # Main orchestrator
├── src/
│   ├── data/
│   │   └── ingest.py        # Load, validate, feature engineering, split, scale
│   ├── models/
│   │   └── train.py         # Baseline, XGBoost+Optuna, LightGBM+Optuna, SHAP
│   ├── evaluation/
│   │   └── evaluate.py      # ROC, PR curve, confusion matrix, threshold sweep
│   ├── serving/
│   │   └── api.py           # FastAPI /predict and /predict/batch endpoints
│   └── monitoring/
│       └── drift.py         # Evidently AI data drift detection
├── configs/
│   └── config.yaml          # All pipeline parameters
├── tests/
│   ├── test_api.py          # API endpoint tests
│   └── test_data.py         # Data pipeline unit tests
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Key design decisions

**Why PR-AUC over ROC-AUC as primary metric?**
ROC-AUC is misleading for imbalanced datasets — a model predicting "legit" always achieves ~0.99 ROC-AUC. PR-AUC focuses on the minority class (fraud) and is a better reflection of real business value.

**Why fit the scaler on training data only?**
Fitting on the full dataset before splitting leaks test-set statistics into the model. The pipeline uses `StandardScaler.fit()` on train and `transform()` on val/test.

**Why Optuna over GridSearchCV?**
Optuna uses Tree-structured Parzen Estimators (Bayesian optimisation) to intelligently explore the search space. 50 Optuna trials typically outperform 200+ grid search combinations.

**Why SHAP for explainability?**
SHAP provides consistent, theoretically-grounded feature attributions. TreeSHAP runs in O(TLD) time for tree ensembles, making it practical for production debugging.

---

## Interview talking points

- "I used stratified splits to preserve the 0.17% fraud rate across train/val/test"
- "The scaler is fit only on training data to prevent data leakage during cross-validation"
- "Optuna's TPE sampler found better hyperparameters than grid search in fewer trials"
- "PR-AUC is the primary metric because ROC-AUC is uninformative on highly imbalanced data"
- "SHAP values show that V14 and V4 are the strongest fraud indicators, consistent with the dataset's known characteristics"
- "The drift monitor compares live traffic distributions against the training reference dataset and alerts if >10% of features drift"

---

## License

MIT
