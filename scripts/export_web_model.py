"""Export the registered fraud model into a browser-runnable bundle.

The static demo under ``docs/`` has no backend, so the gradient-boosted trees,
the preprocessing statistics and a handful of real example transactions are
written to ``docs/model.js``.  Running this script again after retraining keeps
the demo in step with the model that serving actually uses.

    python scripts/export_web_model.py
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data.ingest import engineer_features

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

BASE_FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
ENGINEERED_FEATURES = [
    "hour_of_day",
    "is_night",
    "log_amount",
    "amount_zscore",
    "high_amount_night",
]
MODEL_FEATURES = [*BASE_FEATURES, *ENGINEERED_FEATURES]

# Bands the demo shows as ready-made examples, ordered as they appear in the UI.
EXAMPLE_SPECS = [
    {
        "id": "everyday",
        "label": "Everyday purchase",
        "blurb": "A small daytime card payment — the shape of traffic the model sees most often.",
        "actual": 0,
        "band": (0.0, 0.01),
        "prefer": "min",
    },
    {
        "id": "large-legit",
        "label": "Large but genuine",
        "blurb": "A high-value transaction that still looks normal once the PCA features are read.",
        "actual": 0,
        "band": (0.0, 0.05),
        "prefer": "amount",
    },
    {
        "id": "borderline",
        "label": "Borderline — needs review",
        "blurb": "Scores close to the decision threshold, where the cutoff you choose decides the outcome.",
        "actual": 0,
        "band": (0.25, 0.75),
        "prefer": "mid",
    },
    {
        "id": "false-positive",
        "label": "Flagged, actually genuine",
        "blurb": "A false positive: the model is confident, the label says otherwise. This is the cost of a low threshold.",
        "actual": 0,
        "band": (0.85, 1.0),
        "prefer": "max",
    },
    {
        "id": "fraud-caught",
        "label": "Confirmed fraud",
        "blurb": "A labelled fraudulent transaction the model catches with near-certainty.",
        "actual": 1,
        "band": (0.98, 1.0),
        "prefer": "max",
    },
    {
        "id": "fraud-subtle",
        "label": "Subtle fraud",
        "blurb": "Also fraud, but a weaker signal — it clears the threshold without the drama.",
        "actual": 1,
        "band": (0.5, 0.95),
        "prefer": "min",
    },
    {
        "id": "fraud-missed",
        "label": "Fraud the model misses",
        "blurb": "A false negative. No model catches everything, and pretending otherwise hides the trade-off.",
        "actual": 1,
        "band": (0.0, 0.5),
        "prefer": "min",
    },
]


def resolve_model_path(explicit: str | None) -> Path:
    """Find the Production model in the local MLflow registry."""
    if explicit:
        return Path(explicit)

    registry = Path("mlruns/models/fraud-detector")
    if not registry.exists():
        raise SystemExit("No local model registry found. Run `python pipeline.py --stage train` first.")

    import yaml

    candidates = []
    for meta_file in sorted(registry.glob("version-*/meta.yaml")):
        meta = yaml.safe_load(meta_file.read_text(encoding="utf-8"))
        candidates.append((meta.get("current_stage"), int(meta["version"]), meta["source"]))

    production = [c for c in candidates if c[0] == "Production"]
    chosen = max(production or candidates, key=lambda c: c[1])
    source = chosen[2].replace("file:///", "").replace("file://", "")
    for name in ("model.xgb", "model.json", "model.ubj"):
        path = Path(source) / name
        if path.exists():
            logger.info("Using registry version %s (%s)", chosen[1], chosen[0] or "None")
            return path
    raise SystemExit(f"No XGBoost artifact under {source}. The demo export needs an XGBoost model.")


def preprocessing_statistics(raw: pd.DataFrame) -> dict:
    """Reproduce the training-time split and scaler, exactly as serving does."""
    stats_path = Path("data/processed/preprocessing.json")
    if stats_path.exists():
        return json.loads(stats_path.read_text(encoding="utf-8"))

    train_val, _ = train_test_split(raw, test_size=0.2, stratify=raw["Class"], random_state=42)
    train, _ = train_test_split(
        train_val, test_size=0.1 / (1 - 0.2), stratify=train_val["Class"], random_state=42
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


def prepare(frame: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Turn raw transaction fields into the 35-column frame the model expects."""
    row = frame.copy()
    row["hour_of_day"] = (row["Time"] % 86400) // 3600
    row["is_night"] = ((row["hour_of_day"] < 6) | (row["hour_of_day"] > 22)).astype(int)
    row["log_amount"] = np.log1p(row["Amount"])
    row["amount_zscore"] = (row["Amount"] - stats["amount_mean"]) / stats["amount_std"]
    row["high_amount_night"] = (
        (row["Amount"] > stats["high_amount_cutoff"]) & (row["is_night"] == 1)
    ).astype(int)

    columns = list(stats["scaler_columns"])
    means = np.asarray(stats["scaler_mean"], dtype=float)
    scales = np.asarray(stats["scaler_scale"], dtype=float)
    row[columns] = (row[columns] - means) / scales
    return row[MODEL_FEATURES]


def tree_limit(booster: xgb.Booster) -> int:
    """How many trees ``predict`` actually evaluates.

    Training used early stopping, so the booster holds more rounds than the
    model scores with; exporting all of them would quietly disagree with
    serving.
    """
    best = booster.attributes().get("best_iteration")
    if best is None:
        return booster.num_boosted_rounds()
    return int(best) + 1


def compact_trees(booster: xgb.Booster, workdir: Path, limit: int) -> dict:
    """Flatten XGBoost's own serialisation into parallel arrays JS can walk.

    ``booster.save_model`` is used rather than ``get_dump`` because the dump
    prints rounded floats, and a threshold that moves in the seventh decimal is
    enough to send a borderline transaction down the wrong branch.

    Node ``i`` is a leaf when ``left[i] < 0``, and ``value[i]`` then holds the
    leaf weight; otherwise it holds the split threshold.  XGBoost's rule is
    ``x < threshold -> left``, with missing values following ``defaultLeft``.
    """
    native = workdir / "booster.json"
    booster.save_model(str(native))
    model = json.loads(native.read_text(encoding="utf-8"))["learner"]["gradient_booster"]["model"]

    feature, value, left, right, default_left, offsets = [], [], [], [], [], [0]

    for tree in model["trees"][:limit]:
        base = offsets[-1]
        lefts = tree["left_children"]
        rights = tree["right_children"]

        for node in range(len(lefts)):
            leaf = lefts[node] < 0
            feature.append(-1 if leaf else int(tree["split_indices"][node]))
            value.append(float(tree["split_conditions"][node]))
            left.append(-1 if leaf else base + lefts[node])
            right.append(-1 if leaf else base + rights[node])
            default_left.append(0 if leaf else int(tree["default_left"][node]))

        offsets.append(len(feature))

    native.unlink()
    return {
        "offsets": offsets,
        "feature": feature,
        "value": value,
        "left": left,
        "right": right,
        "defaultLeft": default_left,
    }


def replay(trees: dict, base_score: float, matrix: np.ndarray) -> np.ndarray:
    """Score rows with the compacted structure, mirroring the JavaScript walker.

    Both sides of every comparison are narrowed to float32, the precision
    XGBoost splits at.  The stored thresholds are the shortest decimals that
    round-trip as float32, so reading them as float64 lands a fraction away and
    sends near-threshold rows down the wrong branch — the browser does the same
    narrowing with a Float32Array.
    """
    rows = matrix.astype(np.float32)
    offsets = trees["offsets"]
    feature = trees["feature"]
    value = np.asarray(trees["value"], dtype=np.float32)
    left, right, default_left = trees["left"], trees["right"], trees["defaultLeft"]

    margins = np.full(len(rows), float(np.log(base_score / (1 - base_score))))
    for index, row in enumerate(rows):
        total = 0.0
        for tree in range(len(offsets) - 1):
            node = offsets[tree]
            while feature[node] >= 0:
                x = row[feature[node]]
                if np.isnan(x):
                    node = left[node] if default_left[node] else right[node]
                else:
                    node = left[node] if x < value[node] else right[node]
            total += value[node]
        margins[index] += total
    return 1 / (1 + np.exp(-margins))


def pick_examples(raw: pd.DataFrame, probabilities: np.ndarray) -> list[dict]:
    """Choose real transactions that land in each band the UI wants to show."""
    table = raw.reset_index(drop=True)
    scores = pd.Series(probabilities, index=table.index)
    chosen: list[dict] = []
    used: set[int] = set()

    for spec in EXAMPLE_SPECS:
        low, high = spec["band"]
        pool = table.index[
            (table["Class"] == spec["actual"]) & (scores >= low) & (scores <= high)
        ]
        pool = [i for i in pool if i not in used]
        if not pool:
            logger.warning("No transaction available for example '%s' — skipping", spec["id"])
            continue

        if spec["prefer"] == "max":
            position = max(pool, key=lambda i: scores[i])
        elif spec["prefer"] == "amount":
            position = max(pool, key=lambda i: table.loc[i, "Amount"])
        elif spec["prefer"] == "mid":
            position = min(pool, key=lambda i: abs(scores[i] - 0.5))
        else:
            position = min(pool, key=lambda i: scores[i])

        used.add(position)
        row = table.loc[position]
        chosen.append(
            {
                "id": spec["id"],
                "label": spec["label"],
                "blurb": spec["blurb"],
                "actual": int(row["Class"]),
                "expected": round(float(scores[position]), 6),
                "values": {name: round(float(row[name]), 6) for name in BASE_FEATURES},
            }
        )
        logger.info("%-22s p=%.4f  actual=%d", spec["id"], scores[position], int(row["Class"]))

    return chosen


def field_ranges(raw: pd.DataFrame) -> dict:
    """Slider bounds and a typical value for every input the demo exposes."""
    ranges = {}
    for name in BASE_FEATURES:
        column = raw[name]
        ranges[name] = {
            "min": round(float(column.quantile(0.001)), 4),
            "max": round(float(column.quantile(0.999)), 4),
            "median": round(float(column.median()), 4),
        }
    ranges["Time"] = {"min": 0.0, "max": 172800.0, "median": round(float(raw["Time"].median()), 1)}
    ranges["Amount"] = {"min": 0.0, "max": 2500.0, "median": round(float(raw["Amount"].median()), 2)}
    return ranges


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Path to an XGBoost artifact (defaults to the Production version)")
    parser.add_argument("--raw", default="data/raw/creditcard.csv")
    parser.add_argument("--output", default="docs/model.js")
    parser.add_argument("--check-rows", type=int, default=400, help="Rows used for the parity check")
    args = parser.parse_args()

    model_path = resolve_model_path(args.model)
    logger.info("Loading %s", model_path)
    classifier = xgb.XGBClassifier()
    classifier.load_model(str(model_path))
    booster = classifier.get_booster()

    raw = engineer_features(pd.read_csv(args.raw))
    stats = preprocessing_statistics(raw)

    # Score the held-out split only, so the examples are transactions the model
    # was never trained on.
    _, test = train_test_split(raw, test_size=0.2, stratify=raw["Class"], random_state=42)
    probabilities = classifier.predict_proba(prepare(test, stats))[:, 1]

    config = json.loads(booster.save_config())["learner"]["learner_model_param"]
    base_score = float(config["base_score"])

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    limit = tree_limit(booster)
    if limit < booster.num_boosted_rounds():
        logger.info("Early stopping — exporting %d of %d trees", limit, booster.num_boosted_rounds())
    trees = compact_trees(booster, output.parent, limit)

    # A silent mismatch here would show wrong numbers to every visitor, so check
    # the compacted trees against XGBoost itself before writing anything.
    sample = test.sample(min(args.check_rows, len(test)), random_state=7)
    expected = classifier.predict_proba(prepare(sample, stats))[:, 1]
    replayed = replay(trees, base_score, prepare(sample, stats).to_numpy())
    worst = float(np.max(np.abs(expected - replayed)))
    logger.info("Parity check over %d rows — largest difference %.2e", len(sample), worst)
    if worst > 1e-6:
        raise SystemExit(f"Compacted trees disagree with XGBoost by {worst:.3e}; refusing to publish.")

    bundle = {
        "features": MODEL_FEATURES,
        "baseScore": base_score,
        "trees": trees,
        "preprocessing": {
            "scalerColumns": list(stats["scaler_columns"]),
            "scalerMean": [round(float(v), 8) for v in stats["scaler_mean"]],
            "scalerScale": [round(float(v), 8) for v in stats["scaler_scale"]],
            "amountMean": round(float(stats["amount_mean"]), 8),
            "amountStd": round(float(stats["amount_std"]), 8),
            "highAmountCutoff": round(float(stats["high_amount_cutoff"]), 4),
        },
        "ranges": field_ranges(raw),
        "examples": pick_examples(test, probabilities),
        "meta": {
            "source": model_path.parent.name,
            "trees": len(trees["offsets"]) - 1,
            "rows": int(len(raw)),
            "fraudRate": round(float(raw["Class"].mean()), 6),
        },
    }

    payload = json.dumps(bundle, separators=(",", ":"))
    output.write_text(f"window.FRAUD_MODEL={payload};\n", encoding="utf-8")
    logger.info("Wrote %s (%.1f KB)", output, output.stat().st_size / 1024)


if __name__ == "__main__":
    main()
