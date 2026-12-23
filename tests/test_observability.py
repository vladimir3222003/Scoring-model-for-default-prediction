import json
import logging

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from pd_model.api.app import AsgiDuplicateFilter, JsonFormatter, app

client = TestClient(app)


def sample_value(name, labels=None):
    value = REGISTRY.get_sample_value(name, labels or {})
    return value if value is not None else 0.0


@pytest.fixture
def valid_payload():
    return {
        "LIMIT_BAL": 20000,
        "SEX": 2,
        "EDUCATION": 2,
        "MARRIAGE": 1,
        "AGE": 24,
        "PAY_0": 2,
        "PAY_2": 2,
        "PAY_3": 0,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        "BILL_AMT1": 3913,
        "BILL_AMT2": 3102,
        "BILL_AMT3": 689,
        "BILL_AMT4": 0,
        "BILL_AMT5": 0,
        "BILL_AMT6": 0,
        "PAY_AMT1": 0,
        "PAY_AMT2": 689,
        "PAY_AMT3": 0,
        "PAY_AMT4": 0,
        "PAY_AMT5": 0,
        "PAY_AMT6": 0,
    }


def test_metrics_endpoint_and_http_labels_have_no_query_data():
    labels = {"method": "GET", "path": "/health", "status": "200"}
    before = sample_value("http_requests_total", labels)

    client.get("/health?customer_id=secret-personal-id")
    response = client.get("/metrics")

    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]
    assert "http_request_duration_seconds_bucket" in response.text
    assert "ml_predictions_total" in response.text
    assert "ml_inference_duration_seconds_bucket" in response.text
    assert "customer_id" not in response.text
    assert "secret-personal-id" not in response.text
    assert sample_value("http_requests_total", labels) == pytest.approx(before + 1)


def test_predict_metrics_count_successful_inference(monkeypatch, valid_payload):
    def mock_predict_default(df):
        return {"predictions": [1], "default_probabilities": [0.7]}

    monkeypatch.setattr("pd_model.api.app.predict_default", mock_predict_default)

    http_labels = {"method": "POST", "path": "/predict", "status": "200"}
    requests_before = sample_value("http_requests_total", http_labels)
    predictions_before = sample_value("ml_predictions_total")
    duration_before = sample_value("ml_inference_duration_seconds_count")

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 200
    assert sample_value("http_requests_total", http_labels) == pytest.approx(
        requests_before + 1
    )
    assert sample_value("ml_predictions_total") == pytest.approx(predictions_before + 1)
    assert sample_value("ml_inference_duration_seconds_count") == pytest.approx(
        duration_before + 1
    )


def test_validation_error_increments_4xx_counter():
    labels = {"method": "POST", "path": "/predict", "status": "422"}
    before = sample_value("http_requests_total", labels)

    response = client.post("/predict", json={"LIMIT_BAL": -1})

    assert response.status_code == 422
    assert sample_value("http_requests_total", labels) == pytest.approx(before + 1)


def test_builtin_docs_route_uses_static_path_label():
    labels = {"method": "GET", "path": "/openapi.json", "status": "200"}
    before = sample_value("http_requests_total", labels)

    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert sample_value("http_requests_total", labels) == pytest.approx(before + 1)


def test_unknown_path_uses_bounded_label():
    labels = {"method": "GET", "path": "unmatched", "status": "404"}
    before = sample_value("http_requests_total", labels)

    response = client.get("/unknown-client-specific-path-987654")
    metrics_body = client.get("/metrics").text

    assert response.status_code == 404
    assert sample_value("http_requests_total", labels) == pytest.approx(before + 1)
    assert "/unknown-client-specific-path-987654" not in metrics_body


def test_unhandled_error_records_500_and_json_log(monkeypatch, valid_payload, caplog):
    def failing_predict(df):
        raise RuntimeError("synthetic model failure")

    monkeypatch.setattr("pd_model.api.app.predict_default", failing_predict)
    no_raise_client = TestClient(app, raise_server_exceptions=False)
    labels = {"method": "POST", "path": "/predict", "status": "500"}
    before = sample_value("http_requests_total", labels)

    with caplog.at_level(logging.ERROR, logger="pd_model.api"):
        response = no_raise_client.post("/predict", json=valid_payload)

    assert response.status_code == 500
    assert sample_value("http_requests_total", labels) == pytest.approx(before + 1)

    error_records = [
        r
        for r in caplog.records
        if r.name == "pd_model.api" and r.levelno == logging.ERROR
    ]
    assert len(error_records) == 1

    formatted = json.loads(JsonFormatter().format(error_records[0]))
    assert formatted["level"] == "ERROR"
    assert formatted["service"] == "pd-default-backend"
    assert formatted["path"] == "/predict"
    assert formatted["status_code"] == 500
    assert formatted["error_type"] == "RuntimeError"
    assert "timestamp" in formatted and "message" in formatted
    assert "synthetic model failure" in formatted["exception"]
    assert "default_probability" not in formatted
    assert str(valid_payload["LIMIT_BAL"]) not in formatted["message"]


def test_asgi_duplicate_filter_only_drops_uvicorn_duplicate():
    log_filter = AsgiDuplicateFilter()
    duplicate = logging.LogRecord(
        "uvicorn.error",
        logging.ERROR,
        __file__,
        1,
        "Exception in ASGI application\n",
        None,
        None,
    )
    other_uvicorn_error = logging.LogRecord(
        "uvicorn.error",
        logging.ERROR,
        __file__,
        1,
        "Application startup failed",
        None,
        None,
    )
    app_error = logging.LogRecord(
        "pd_model.api",
        logging.ERROR,
        __file__,
        1,
        "HTTP request failed",
        None,
        None,
    )

    assert log_filter.filter(duplicate) is False
    assert log_filter.filter(other_uvicorn_error) is True
    assert log_filter.filter(app_error) is True
