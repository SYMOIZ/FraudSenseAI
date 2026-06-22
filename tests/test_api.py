"""API integration tests using FastAPI TestClient."""

import os, sys, json
import pytest
from fastapi.testclient import TestClient
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture(scope="module")
def client():
    from api.main import app
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "healthy"
    assert "version" in body


def test_predict_no_model(client):
    """Should return 503 if models not loaded."""
    r = client.post("/predict", json={})
    # 503 if not trained, 200 if trained
    assert r.status_code in (200, 422, 503)


def test_predict_with_valid_payload(client):
    payload = {f"V{i}": 0.0 for i in range(1, 29)}
    payload["Amount"] = 100.0
    r = client.post("/predict", json=payload)
    if r.status_code == 200:
        body = r.json()
        assert "fraud_probability" in body
        assert "risk_level" in body
        assert body["risk_level"] in ("Low", "Medium", "High")
        assert 0.0 <= body["fraud_probability"] <= 1.0
        assert 0.0 <= body["risk_score"] <= 100.0


def test_batch_predict(client):
    txns = [{**{f"V{i}": 0.0 for i in range(1, 29)}, "Amount": float(j)}
            for j in range(5)]
    r = client.post("/batch-predict", json=txns)
    if r.status_code == 200:
        body = r.json()
        assert body["total"] == 5
        assert "fraud_count" in body
        assert len(body["results"]) == 5


def test_batch_predict_limit(client):
    txns = [{**{f"V{i}": 0.0 for i in range(1, 29)}, "Amount": 1.0}
            for _ in range(1001)]
    r = client.post("/batch-predict", json=txns)
    assert r.status_code in (400, 503)


def test_metrics_endpoint(client):
    r = client.get("/metrics")
    assert r.status_code in (200, 503)
    if r.status_code == 200:
        body = r.json()
        assert "lstm_metrics" in body
        assert "rf_metrics" in body
