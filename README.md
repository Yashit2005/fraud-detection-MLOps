# End-to-End ML Pipeline — Fraud Detection

### ▶ [Try the interactive demo →](https://yashit2005.github.io/fraud-detection-MLOps/)

No install, no backend. The trained XGBoost model is exported to the browser, so every
score on that page comes from the real Production model — pick one of seven ready-made
transactions or move any input and watch the probability change.

---

A production-grade machine learning pipeline for credit card fraud detection.
Built to demonstrate real MLOps practices: experiment tracking, hyperparameter optimisation,
model serving, and data drift monitoring.

---

## The demo

The page ships seven **real transactions from the held-out test split**, chosen to cover the
whole range of outcomes rather than just the flattering ones:

| Example | Scores | Actually |
|---|---|---|
| Everyday purchase | 0.001% | genuine |
| Large but genuine | 0.185% | genuine |
| Borderline — needs review | 48.4% | genuine |
| Flagged, actually genuine | 99.9% | genuine — a **false positive** |
| Confirmed fraud | 100.0% | fraud |
| Subtle fraud | 54.1% | fraud |
| Fraud the model misses | 0.0054% | fraud — a **false negative** |

Every input is editable: `Time`, `Amount` and the 28 PCA components each get a slider and a
number box. The panel on the right shows the fraud probability, the engineered features the
model actually consumes, and a per-input sensitivity ranking — the change in probability if
that one input were replaced by its dataset median. Moving the decision threshold re-labels
the same score, which makes the false-positive / false-negative trade-off concrete.

The same page is served by the FastAPI app at `/`. There it detects the live API and scores
through `POST /predict` and `POST /predict/batch` instead of the exported trees, and adds a
CSV upload panel wired to `POST /predict/csv`.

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
│  Serving (FastAPI)   │  /predict, /predict/batch, /predict/csv + interactive page
└──────────┬───────────┘
           │
           ├──────────────────────────────┐
           ▼                              ▼
┌──────────────────────┐      ┌──────────────────────┐
│  Monitoring          │      │  Static demo         │  Trees exported to JS,
│  Evidently AI        │      │  GitHub Pages        │  scored in the browser
└──────────────────────┘      └──────────────────────┘
```

---

## Results

Measured on the model currently registered as **Production** (`fraud-detector` v3, XGBoost +
Optuna, early-stopped at 329 of 379 boosting rounds):

| Model | Val ROC-AUC | Val Avg-Precision |
|---|---|---|
| Logistic Regression (baseline) | 0.969 | 0.633 |
| **XGBoost + Optuna** (registered) | **0.972** | **0.810** |

| Held-out test set | |
|---|---|
| Avg-Precision (PR-AUC) | 0.880 |
| F1 | 0.850 |

LightGBM is trained in the same run and selected against on validation Avg-Precision; XGBoost
won and is what the registry and the demo serve.

> Avg-Precision (PR-AUC) is the primary metric — more informative than ROC-AUC for highly
> imbalanced datasets (fraud rate ~0.173%).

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
git clone https://github.com/Yashit2005/fraud-detection-MLOps.git
```

```bash
cd fraud-detection-MLOps && python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
```

### 2. Download dataset

```bash
kaggle datasets download mlg-ulb/creditcardfraud -p data/raw/ --unzip
```

Or download `creditcard.csv` manually from
[Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it at
`data/raw/creditcard.csv`.

### 3. Run the full pipeline

```bash
python pipeline.py
```

```bash
python pipeline.py --stage data      # data ingestion only
```

```bash
python pipeline.py --stage train --n-trials 20   # train with 20 HPO trials
```

```bash
python pipeline.py --stage monitor   # drift monitoring (simulated)
```

### 4. View MLflow experiments

```bash
mlflow ui --port 5000
```

### 5. Serve the model and the interactive page

```bash
uvicorn src.serving.api:app --reload
```

Open <http://localhost:8000> for the page, or <http://localhost:8000/docs> for the OpenAPI
schema. `MODEL_URI` defaults to `models:/fraud-detector/Production`; set it to
`runs:/<run_id>/model` to serve a specific run. With Docker:

```bash
docker-compose up
```

### 6. Call the API directly

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"Time":1000,"Amount":149.62,"V1":-1.36,"V2":-0.07,"V3":2.54,"V4":1.38,"V5":-0.34,"V6":0.46,"V7":0.24,"V8":0.10,"V9":0.36,"V10":0.09,"V11":-0.55,"V12":-0.62,"V13":-0.99,"V14":-0.31,"V15":1.47,"V16":-0.47,"V17":0.21,"V18":0.03,"V19":0.40,"V20":0.25,"V21":-0.02,"V22":0.28,"V23":-0.11,"V24":0.07,"V25":0.13,"V26":-0.19,"V27":0.13,"V28":-0.02}'
```

### 7. Run tests

```bash
pytest tests/ -v
```

---

## Rebuilding and publishing the demo

`docs/model.js` holds the exported trees, the training-time preprocessing statistics, slider
ranges and the seven examples. Regenerate it after retraining:

```bash
python scripts/export_web_model.py
```

The script reads whichever version is marked **Production** in the local MLflow registry,
exports only the boosting rounds `predict` actually evaluates (early stopping means the
booster holds more than it uses), then replays the flattened trees against XGBoost over 400
held-out rows. It refuses to write the bundle if the two disagree by more than `1e-6`, so the
published page can never drift away from the served model. Current parity: **1.6e-08**.

To publish: **Settings → Pages → Source: Deploy from a branch → `main` / `/docs`**. GitHub
serves it at `https://<username>.github.io/<repo>/`.

---

## Project Structure

```
fraud-detection-MLOps/
├── pipeline.py              # Main orchestrator
├── src/
│   ├── data/ingest.py       # Load, validate, feature engineering, split, scale
│   ├── models/train.py      # Baseline, XGBoost+Optuna, LightGBM+Optuna, SHAP
│   ├── evaluation/evaluate.py  # ROC, PR curve, confusion matrix, threshold sweep
│   ├── serving/api.py       # FastAPI endpoints + the interactive page
│   └── monitoring/drift.py  # Evidently AI data drift detection
├── docs/                    # The GitHub Pages demo (also served by FastAPI at /)
│   ├── index.html
│   ├── app.js               # UI + in-browser tree walker
│   ├── styles.css
│   └── model.js             # Generated — exported trees, stats, examples
├── scripts/
│   └── export_web_model.py  # Model → browser bundle, with a parity check
├── configs/config.yaml      # All pipeline parameters
├── tests/                   # API and data pipeline tests
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Key design decisions

**Why PR-AUC over ROC-AUC as primary metric?**
ROC-AUC is misleading for imbalanced datasets — a model predicting "legit" always achieves ~0.99 ROC-AUC. PR-AUC focuses on the minority class (fraud) and is a better reflection of real business value.

**Why fit the scaler on training data only?**
Fitting on the full dataset before splitting leaks test-set statistics into the model. The pipeline uses `StandardScaler.fit()` on train and `transform()` on val/test, and persists those statistics to `data/processed/preprocessing.json` so serving reproduces the transformation exactly instead of guessing.

**Why Optuna over GridSearchCV?**
Optuna uses Tree-structured Parzen Estimators (Bayesian optimisation) to intelligently explore the search space. 50 Optuna trials typically outperform 200+ grid search combinations.

**Why SHAP for explainability?**
SHAP provides consistent, theoretically-grounded feature attributions. TreeSHAP runs in O(TLD) time for tree ensembles, making it practical for production debugging.

**Why does the demo run the model in the browser?**
A hosted API for a portfolio project is a cold-start and a monthly bill. Exporting the trees makes the demo instant, free and permanent — and because the export is verified against XGBoost before it is written, the numbers on the page are the model's own, not a re-implementation's.
