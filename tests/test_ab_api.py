import json

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from pd_model.api import app as app_module
from pd_model.monitoring import ab_testing, quality

client = TestClient(app_module.app)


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


@pytest.fixture(autouse=True)
def reset_ab_env(monkeypatch, tmp_path):
    for name in (
        "AB_TEST_ENABLED",
        "AB_MODEL_A",
        "AB_MODEL_B",
        "AB_VARIANT_B_SHARE",
        "INFERENCE_LOG_ENABLED",
        "INFERENCE_LOG_FEATURES_ENABLED",
        "INFERENCE_LOG_MAX_MB",
        "DRIFT_SUMMARY_PATH",
        "QUALITY_SUMMARY_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("INFERENCE_LOG_PATH", str(tmp_path / "isolated_inference.jsonl"))
    monkeypatch.setenv("MONITORING_LOG_SECRET_KEY", "api-test-secret")
    monkeypatch.setenv("MODEL_BACKEND", "gradient_boosting")


def sample_value(name, labels=None):
    value = REGISTRY.get_sample_value(name, labels or {})
    return value if value is not None else 0.0


def test_default_predict_keeps_response_contract(monkeypatch, valid_payload, tmp_path):
    log_path = tmp_path / "inference.jsonl"
    monkeypatch.setenv("INFERENCE_LOG_PATH", str(log_path))

    def fake_predict_default(df):
        return {"predictions": [1], "default_probabilities": [0.6449]}

    monkeypatch.setattr(app_module, "predict_default", fake_predict_default)

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 200
    assert response.json() == {"prediction": 1, "default_probability": 0.6449}
    assert set(response.json()) == {"prediction", "default_probability"}
    assert response.headers["x-model-variant"] == "gradient_boosting"
    assert response.headers["x-request-id"]
    assert not log_path.exists()

    schema = app_module.app.openapi()
    predict_spec = schema["paths"]["/predict"]["post"]
    assert predict_spec["responses"]["200"]["content"]["application/json"]["schema"][
        "$ref"
    ].endswith("PredictionResponse")
    assert "requestBody" in predict_spec


def test_ab_same_request_id_is_stable_and_logged(monkeypatch, valid_payload, tmp_path):
    log_path = tmp_path / "ab.jsonl"
    monkeypatch.setenv("AB_TEST_ENABLED", "true")
    monkeypatch.setenv("AB_VARIANT_B_SHARE", "0.5")
    monkeypatch.setenv("INFERENCE_LOG_PATH", str(log_path))

    def fake_model(df, model_name):
        if model_name == "onnx":
            return {"predictions": [1], "default_probabilities": [0.8]}
        return {"predictions": [0], "default_probabilities": [0.2]}

    monkeypatch.setattr(ab_testing, "predict_with_model", fake_model)

    repeated = [
        client.post(
            "/predict", json=valid_payload, headers={"X-Request-ID": "stable-1"}
        )
        for _ in range(6)
    ]
    assert all(r.status_code == 200 for r in repeated)
    variants = {r.headers["x-model-variant"] for r in repeated}
    bodies = {r.text for r in repeated}
    assert len(variants) == 1
    assert len(bodies) == 1

    for i in range(40):
        r = client.post(
            "/predict",
            json=valid_payload,
            headers={"X-Request-ID": f"batch-{i}"},
        )
        assert r.status_code == 200
        assert r.headers["x-request-id"] == f"batch-{i}"

    records = ab_testing.read_inference_log(log_path)
    assert len(records) == 46
    assert all(record["ab_enabled"] is True for record in records)
    assert {record["model_variant"] for record in records} == {
        "gradient_boosting",
        "onnx",
    }
    expected_by_key = {}
    for rid in ["stable-1"] + [f"batch-{i}" for i in range(40)]:
        expected_by_key[ab_testing.compute_request_key(rid)] = (
            ab_testing.choose_variant(rid, traffic_share_b=0.5)
        )
    for record in records:
        assert "request_id" not in record
        assert "features" not in record
        assert record["model_variant"] == expected_by_key[record["request_key"]]

    raw_text = log_path.read_text(encoding="utf-8")
    assert "api-test-secret" not in raw_text
    assert "stable-1" not in raw_text

    onnx_version = ab_testing.get_model_version("onnx")
    labels = {"model_variant": "onnx", "model_version": onnx_version}
    assert sample_value("ml_predictions_by_model_total", labels) > 0


def test_ab_share_boundaries(monkeypatch, valid_payload):
    monkeypatch.setenv("AB_TEST_ENABLED", "true")

    def fake_model(df, model_name):
        return {"predictions": [0], "default_probabilities": [0.1]}

    monkeypatch.setattr(ab_testing, "predict_with_model", fake_model)

    monkeypatch.setenv("AB_VARIANT_B_SHARE", "0")
    r_a = client.post(
        "/predict", json=valid_payload, headers={"X-Request-ID": "boundary"}
    )
    assert r_a.headers["x-model-variant"] == "gradient_boosting"

    monkeypatch.setenv("AB_VARIANT_B_SHARE", "1")
    r_b = client.post(
        "/predict", json=valid_payload, headers={"X-Request-ID": "boundary"}
    )
    assert r_b.headers["x-model-variant"] == "onnx"


def test_ab_unavailable_model_gives_503_without_fallback(monkeypatch, valid_payload):
    monkeypatch.setenv("AB_TEST_ENABLED", "true")
    monkeypatch.setenv("AB_VARIANT_B_SHARE", "1")
    calls = []

    def failing_model(df, model_name):
        calls.append(model_name)
        raise FileNotFoundError("missing onnx file")

    monkeypatch.setattr(ab_testing, "predict_with_model", failing_model)
    before_predictions = sample_value("ml_predictions_total")
    no_raise_client = TestClient(app_module.app, raise_server_exceptions=False)

    response = no_raise_client.post(
        "/predict",
        json=valid_payload,
        headers={"X-Request-ID": "fail-1"},
    )

    assert response.status_code == 503
    assert "onnx" in response.json()["detail"]
    assert response.headers["x-model-variant"] == "onnx"
    assert calls == ["onnx"]
    assert sample_value("ml_predictions_total") == pytest.approx(before_predictions)
    assert "missing onnx file" not in response.text


def test_invalid_ab_config_does_not_affect_disabled_ab(monkeypatch, valid_payload):
    def fake_predict_default(df):
        return {"predictions": [0], "default_probabilities": [0.2]}

    monkeypatch.setattr(app_module, "predict_default", fake_predict_default)
    monkeypatch.setenv("AB_TEST_ENABLED", "false")
    monkeypatch.setenv("AB_VARIANT_B_SHARE", "invalid")

    ok_response = client.post("/predict", json=valid_payload)
    assert ok_response.status_code == 200

    monkeypatch.setenv("AB_TEST_ENABLED", "true")
    bad_response = client.post("/predict", json=valid_payload)
    assert bad_response.status_code == 500
    assert "AB_VARIANT_B_SHARE" in bad_response.json()["detail"]


def test_inference_log_oserror_does_not_break_predict(
    monkeypatch, valid_payload, tmp_path
):
    blocker = tmp_path / "plain_file"
    blocker.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("INFERENCE_LOG_ENABLED", "true")
    monkeypatch.setenv("INFERENCE_LOG_PATH", str(blocker / "log.jsonl"))

    def fake_predict_default(df):
        return {"predictions": [0], "default_probabilities": [0.2]}

    monkeypatch.setattr(app_module, "predict_default", fake_predict_default)
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200


def test_long_request_id_rejected(monkeypatch, valid_payload):
    response = client.post(
        "/predict", json=valid_payload, headers={"X-Request-ID": "x" * 129}
    )
    assert response.status_code == 422


def test_prometheus_gauges_follow_label_availability(monkeypatch, tmp_path):
    drift_path = tmp_path / "drift_summary.json"
    quality_path = tmp_path / "quality_summary.json"

    drift_path.write_text(
        json.dumps(
            {
                "data_drift_detected": True,
                "drift_share": 0.25,
                "prediction_drift_detected": False,
                "generated_at_unix": 1700000000.0,
            }
        ),
        encoding="utf-8",
    )
    quality_path.write_text(
        json.dumps(
            {
                "model_name": "gradient_boosting",
                "labels_available": True,
                "generated_at_unix": 1700000001.0,
                "baseline": {"metrics": {"roc_auc": 0.8, "f1": 0.5}},
                "current": {"metrics": {"roc_auc": 0.6, "f1": 0.4}},
                "performance_degradation_detected": True,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DRIFT_SUMMARY_PATH", str(drift_path))
    monkeypatch.setenv("QUALITY_SUMMARY_PATH", str(quality_path))

    response = client.get("/metrics")
    assert response.status_code == 200
    assert sample_value("pd_data_drift_detected") == 1.0
    assert sample_value("pd_data_drift_share") == pytest.approx(0.25)
    assert sample_value("pd_prediction_drift_detected") == 0.0
    assert sample_value("pd_drift_report_timestamp_seconds") == pytest.approx(
        1700000000.0
    )
    assert sample_value("pd_model_labels_available") == 1.0
    roc_labels = {
        "model_variant": "gradient_boosting",
        "metric_name": "roc_auc",
        "period": "current",
    }
    assert sample_value("pd_model_quality_metric", roc_labels) == pytest.approx(0.6)
    decay_labels = {"model_variant": "gradient_boosting"}
    assert sample_value("pd_model_performance_decay_detected", decay_labels) == 1.0

    quality_path.write_text(
        json.dumps(
            {
                "labels_available": False,
                "generated_at_unix": 1700000002.0,
                "performance_degradation_detected": None,
            }
        ),
        encoding="utf-8",
    )
    assert client.get("/metrics").status_code == 200
    assert sample_value("pd_model_labels_available") == 0.0
    assert REGISTRY.get_sample_value("pd_model_quality_metric", roc_labels) is None
    assert (
        REGISTRY.get_sample_value("pd_model_performance_decay_detected", decay_labels)
        is None
    )

    drift_path.write_text("{broken", encoding="utf-8")
    assert client.get("/metrics").status_code == 200
    assert sample_value("pd_data_drift_detected") == 1.0


def test_ab_real_models_end_to_end_without_mocks(monkeypatch, valid_payload, tmp_path):
    import pandas as pd

    log_path = tmp_path / "real_ab.jsonl"
    monkeypatch.setenv("AB_TEST_ENABLED", "true")
    monkeypatch.setenv("AB_VARIANT_B_SHARE", "0.5")
    monkeypatch.setenv("INFERENCE_LOG_PATH", str(log_path))

    labels_rows = []
    variants = []
    for i in range(20):
        payload = dict(
            valid_payload,
            LIMIT_BAL=20000 + i * 7000,
            AGE=22 + i,
            PAY_0=(i % 3) - 1,
            BILL_AMT1=3913 + i * 1200,
        )
        response = client.post(
            "/predict",
            json=payload,
            headers={"X-Request-ID": f"real-{i}"},
        )
        assert response.status_code == 200
        body = response.json()
        assert set(body) == {"prediction", "default_probability"}
        variants.append(response.headers["x-model-variant"])
        labels_rows.append({"request_id": f"real-{i}", quality.TARGET: i % 2})

    assert set(variants) == {"gradient_boosting", "onnx"}

    records = ab_testing.read_inference_log(log_path)
    assert all("request_id" not in r and "features" not in r for r in records)
    assert "real-0" not in log_path.read_text(encoding="utf-8")

    labels_df = pd.DataFrame(labels_rows)
    evaluation = quality.evaluate_inference_log_with_labels(records, labels_df)
    assert evaluation["labels_available"] is True
    assert evaluation["matched_requests"] == 20
    assert set(evaluation["by_model_variant"]) == {
        "gradient_boosting",
        "onnx",
    }
    for variant, block in evaluation["by_model_variant"].items():
        assert block["model_version"] == ab_testing.get_model_version(variant)
        assert 0.0 <= block["metrics"]["accuracy"] <= 1.0
        assert 0.0 <= block["metrics"]["balanced_accuracy"] <= 1.0

    monkeypatch.setenv("MONITORING_LOG_SECRET_KEY", "wrong-secret")
    with pytest.raises(ValueError, match="Нет совпадений"):
        quality.evaluate_inference_log_with_labels(records, labels_df)


def test_log_without_secret_never_falls_back_to_raw_ids(
    monkeypatch, valid_payload, tmp_path
):
    log_path = tmp_path / "must_not_exist.jsonl"
    monkeypatch.setenv("INFERENCE_LOG_PATH", str(log_path))
    monkeypatch.delenv("MONITORING_LOG_SECRET_KEY")
    calls = []

    def spy_predict(df, model_name):
        calls.append(model_name)
        return {"predictions": [0], "default_probabilities": [0.3]}

    def spy_default(df):
        calls.append("default")
        return {"predictions": [0], "default_probabilities": [0.3]}

    monkeypatch.setattr(ab_testing, "predict_with_model", spy_predict)
    monkeypatch.setattr(app_module, "predict_default", spy_default)

    monkeypatch.setenv("AB_TEST_ENABLED", "true")
    r1 = client.post("/predict", json=valid_payload)
    assert r1.status_code == 500
    assert "MONITORING_LOG_SECRET_KEY" in r1.json()["detail"]
    assert calls == [] and not log_path.exists()

    monkeypatch.setenv("AB_TEST_ENABLED", "false")
    monkeypatch.setenv("INFERENCE_LOG_ENABLED", "true")
    r2 = client.post("/predict", json=valid_payload)
    assert r2.status_code == 500
    assert calls == [] and not log_path.exists()

    monkeypatch.setenv("INFERENCE_LOG_ENABLED", "false")
    r3 = client.post("/predict", json=valid_payload)
    assert r3.status_code == 200
    assert r3.json() == {"prediction": 0, "default_probability": 0.3}
    assert calls == ["default"] and not log_path.exists()


def test_features_logged_only_with_explicit_flag(monkeypatch, valid_payload, tmp_path):
    def fake_predict_default(df):
        return {"predictions": [1], "default_probabilities": [0.6]}

    monkeypatch.setattr(app_module, "predict_default", fake_predict_default)
    monkeypatch.setenv("INFERENCE_LOG_ENABLED", "true")

    default_log = tmp_path / "no_features.jsonl"
    monkeypatch.setenv("INFERENCE_LOG_PATH", str(default_log))
    assert client.post("/predict", json=valid_payload).status_code == 200
    record = ab_testing.read_inference_log(default_log)[0]
    assert "features" not in record
    assert "request_id" not in record

    explicit_log = tmp_path / "with_features.jsonl"
    monkeypatch.setenv("INFERENCE_LOG_PATH", str(explicit_log))
    monkeypatch.setenv("INFERENCE_LOG_FEATURES_ENABLED", "true")
    assert client.post("/predict", json=valid_payload).status_code == 200
    record2 = ab_testing.read_inference_log(explicit_log)[0]
    assert "request_id" not in record2
    assert set(record2["features"]) == set(valid_payload)
    assert record2["features"]["LIMIT_BAL"] == valid_payload["LIMIT_BAL"]
