"""
API tests using FastAPI's TestClient.
Run: pytest tests/ -v
"""

import pytest
import numpy as np
from unittest.mock import MagicMock, patch

# Sample valid transaction
SAMPLE_TX = {
    "Time": 1000.0, "Amount": 149.62,
    "V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38,
    "V5": -0.34, "V6": 0.46, "V7": 0.24, "V8": 0.10,
    "V9": 0.36, "V10": 0.09, "V11": -0.55, "V12": -0.62,
    "V13": -0.99, "V14": -0.31, "V15": 1.47, "V16": -0.47,
    "V17": 0.21, "V18": 0.03, "V19": 0.40, "V20": 0.25,
    "V21": -0.02, "V22": 0.28, "V23": -0.11, "V24": 0.07,
    "V25": 0.13, "V26": -0.19, "V27": 0.13, "V28": -0.02,
}


@pytest.fixture
def client():
    """Create test client with mocked model."""
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0.03])

    from src.serving.api import app, state
    state["model"] = mock_model
    state["loaded_at"] = 0.0

    from fastapi.testclient import TestClient
    return TestClient(app)


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_legit(client):
    resp = client.post("/predict", json=SAMPLE_TX)
    assert resp.status_code == 200
    body = resp.json()
    assert "fraud_probability" in body
    assert "is_fraud" in body
    assert body["is_fraud"] is False  # mock returns 0.03


def test_predict_fraud(client):
    """When model returns high probability, is_fraud should be True."""
    from src.serving.api import state
    state["model"].predict.return_value = np.array([0.92])
    resp = client.post("/predict", json=SAMPLE_TX)
    assert resp.status_code == 200
    assert resp.json()["is_fraud"] is True


def test_predict_missing_field(client):
    bad_tx = {k: v for k, v in SAMPLE_TX.items() if k != "V1"}
    resp = client.post("/predict", json=bad_tx)
    assert resp.status_code == 422  # Pydantic validation error


def test_predict_negative_amount(client):
    bad_tx = {**SAMPLE_TX, "Amount": -10}
    resp = client.post("/predict", json=bad_tx)
    assert resp.status_code == 422


def test_batch_predict(client):
    resp = client.post("/predict/batch", json={"transactions": [SAMPLE_TX, SAMPLE_TX]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2


def test_batch_too_large(client):
    txs = [SAMPLE_TX] * 1001
    resp = client.post("/predict/batch", json={"transactions": txs})
    assert resp.status_code == 400
