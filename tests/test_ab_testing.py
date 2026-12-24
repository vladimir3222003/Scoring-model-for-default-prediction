import hashlib
import hmac
import json

import numpy as np
import pytest

from pd_model.monitoring import ab_testing


@pytest.fixture(autouse=True)
def clear_ab_env(monkeypatch):
    for name in (
        "AB_TEST_ENABLED",
        "AB_MODEL_A",
        "AB_MODEL_B",
        "AB_VARIANT_B_SHARE",
        "INFERENCE_LOG_ENABLED",
        "INFERENCE_LOG_FEATURES_ENABLED",
        "INFERENCE_LOG_MAX_MB",
        "INFERENCE_LOG_PATH",
        "MONITORING_LOG_SECRET_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_default_ab_settings_are_disabled():
    settings = ab_testing.get_ab_settings()
    assert settings["enabled"] is False
    assert settings["model_a"] == "gradient_boosting"
    assert settings["model_b"] == "onnx"
    assert settings["traffic_share_b"] == 0.5
    assert settings["log_enabled"] is False
    assert settings["log_features_enabled"] is False
    assert settings["log_max_mb"] == 50.0
    assert "secret_key" not in settings


def test_choose_variant_is_stable_for_same_request_id():
    choices = {
        ab_testing.choose_variant("request-123", traffic_share_b=0.5)
        for _ in range(200)
    }
    assert len(choices) == 1


def test_choose_variant_respects_traffic_share_and_boundaries():
    ids = [f"request-{i}" for i in range(4000)]
    b_count = sum(
        ab_testing.choose_variant(rid, traffic_share_b=0.7) == "onnx" for rid in ids
    )
    assert 0.67 < b_count / len(ids) < 0.73

    assert all(
        ab_testing.choose_variant(rid, traffic_share_b=0.0) == "gradient_boosting"
        for rid in ids[:50]
    )
    assert all(
        ab_testing.choose_variant(rid, traffic_share_b=1.0) == "onnx"
        for rid in ids[:50]
    )


def test_choose_variant_rejects_invalid_input():
    with pytest.raises(ValueError, match="request_id"):
        ab_testing.choose_variant("", traffic_share_b=0.5)
    with pytest.raises(ValueError, match="между 0.0 и 1.0"):
        ab_testing.choose_variant("id-1", traffic_share_b=1.2)


def test_model_versions_are_artifact_hashes():
    gb_version = ab_testing.get_model_version("gradient_boosting")
    onnx_version = ab_testing.get_model_version("onnx")
    assert len(gb_version) == 12
    assert len(onnx_version) == 12
    int(gb_version, 16)
    int(onnx_version, 16)
    assert gb_version != onnx_version
    with pytest.raises(ValueError):
        ab_testing.get_model_version("unknown")


def test_run_ab_prediction_uses_selected_variant(monkeypatch):
    calls = []

    def fake_predict(df, model_name):
        calls.append(model_name)
        return {"predictions": [1], "default_probabilities": [0.8]}

    monkeypatch.setattr(ab_testing, "predict_with_model", fake_predict)
    settings = {
        "enabled": True,
        "model_a": "gradient_boosting",
        "model_b": "onnx",
        "traffic_share_b": 1.0,
    }

    result, variant = ab_testing.run_ab_prediction(None, "req-1", settings)
    assert variant == "onnx"
    assert result["predictions"] == [1]
    assert calls == ["onnx"]


def test_run_ab_prediction_wraps_model_failure_without_fallback(monkeypatch):
    calls = []

    def failing_predict(df, model_name):
        calls.append(model_name)
        raise FileNotFoundError("missing artifact")

    monkeypatch.setattr(ab_testing, "predict_with_model", failing_predict)
    settings = {
        "enabled": True,
        "model_a": "gradient_boosting",
        "model_b": "onnx",
        "traffic_share_b": 1.0,
    }

    with pytest.raises(ab_testing.ModelUnavailableError) as error_info:
        ab_testing.run_ab_prediction(None, "req-1", settings)

    assert error_info.value.variant == "onnx"
    assert calls == ["onnx"]


def test_invalid_ab_config_rejected(monkeypatch):
    monkeypatch.setenv("AB_TEST_ENABLED", "true")
    monkeypatch.setenv("AB_VARIANT_B_SHARE", "not-a-number")
    with pytest.raises(ValueError, match="AB_VARIANT_B_SHARE"):
        ab_testing.get_ab_settings()

    monkeypatch.setenv("AB_VARIANT_B_SHARE", "0.5")
    monkeypatch.setenv("AB_MODEL_B", "gradient_boosting")
    with pytest.raises(ValueError, match="различаться"):
        ab_testing.get_ab_settings()


def test_hmac_key_requires_secret_and_never_returns_raw_id(monkeypatch):
    with pytest.raises(ValueError, match="MONITORING_LOG_SECRET_KEY"):
        ab_testing.compute_request_key("contract-123")

    monkeypatch.setenv("MONITORING_LOG_SECRET_KEY", "env-secret")
    with pytest.raises(ValueError, match="не должен быть пустым"):
        ab_testing.compute_request_key("contract-123", secret_key="  ")

    key = ab_testing.compute_request_key("contract-123")
    expected = hmac.new(b"env-secret", b"contract-123", hashlib.sha256).hexdigest()
    assert key == expected
    assert key != "contract-123" and "contract-123" not in key
    assert ab_testing.compute_request_key("contract-123") == key
    assert ab_testing.compute_request_key("contract-123", secret_key="other") != key


def test_build_inference_record_features_opt_in(monkeypatch):
    monkeypatch.setenv("MONITORING_LOG_SECRET_KEY", "build-secret")
    result = {
        "predictions": np.array([1]),
        "default_probabilities": np.array([0.75]),
    }

    record = ab_testing.build_inference_record(
        request_id="req-1",
        variant="onnx",
        model_version="abc123def456",
        result=result,
        ab_enabled=True,
    )
    assert "features" not in record
    assert "request_id" not in record
    assert record["request_key"] == ab_testing.compute_request_key("req-1")
    assert "build-secret" not in json.dumps(record)

    with_features = ab_testing.build_inference_record(
        request_id="req-1",
        variant="onnx",
        model_version="abc123def456",
        result=result,
        ab_enabled=True,
        features={"AGE": 30, "LIMIT_BAL": 50000.0},
    )
    assert with_features["features"] == {"AGE": 30, "LIMIT_BAL": 50000.0}

    monkeypatch.delenv("MONITORING_LOG_SECRET_KEY")
    with pytest.raises(ValueError, match="MONITORING_LOG_SECRET_KEY"):
        ab_testing.build_inference_record(
            request_id="req-1",
            variant="onnx",
            model_version="abc123def456",
            result=result,
            ab_enabled=True,
        )


def test_inference_log_write_and_read(tmp_path, monkeypatch):
    monkeypatch.setenv("MONITORING_LOG_SECRET_KEY", "log-secret")
    log_path = tmp_path / "nested" / "inference.jsonl"
    record = ab_testing.build_inference_record(
        request_id="req-1",
        variant="onnx",
        model_version="abc123def456",
        result={
            "predictions": np.array([1]),
            "default_probabilities": np.array([0.75]),
        },
        ab_enabled=True,
    )

    ab_testing.write_inference_log(record, log_path)
    ab_testing.write_inference_log(record, log_path)

    loaded = ab_testing.read_inference_log(log_path)
    assert len(loaded) == 2
    assert loaded[0]["prediction"] == 1
    assert isinstance(loaded[0]["prediction"], int)
    assert loaded[0]["default_probability"] == pytest.approx(0.75)
    assert "request_id" not in loaded[0]

    with open(log_path, "a", encoding="utf-8") as file:
        file.write("{broken json\n")
    with pytest.raises(ValueError, match="строка 3"):
        ab_testing.read_inference_log(log_path)


def test_inference_log_rotation_keeps_one_previous_file(tmp_path, monkeypatch):
    monkeypatch.setenv("MONITORING_LOG_SECRET_KEY", "rotate-secret")
    log_path = tmp_path / "inference.jsonl"

    last_key = None
    for i in range(20):
        record = ab_testing.build_inference_record(
            request_id=f"req-{i}",
            variant="onnx",
            model_version="abc123def456",
            result={"predictions": [0], "default_probabilities": [0.2]},
            ab_enabled=True,
        )
        last_key = record["request_key"]
        ab_testing.write_inference_log(record, log_path, max_bytes=1000)

    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == ["inference.jsonl", "inference.jsonl.1"]
    assert log_path.stat().st_size <= 1000
    current_records = ab_testing.read_inference_log(log_path)
    backup_records = ab_testing.read_inference_log(tmp_path / "inference.jsonl.1")
    assert len(current_records) > 0 and len(backup_records) > 0
    assert any(r["request_key"] == last_key for r in current_records)

    with pytest.raises(ValueError, match="max_bytes"):
        ab_testing.write_inference_log(record, log_path, max_bytes=0)


def test_invalid_log_max_mb_config(monkeypatch):
    monkeypatch.setenv("INFERENCE_LOG_MAX_MB", "not-a-number")
    assert ab_testing.get_ab_settings()["log_max_mb"] == 50.0

    monkeypatch.setenv("INFERENCE_LOG_ENABLED", "true")
    with pytest.raises(ValueError, match="INFERENCE_LOG_MAX_MB"):
        ab_testing.get_ab_settings()

    monkeypatch.setenv("INFERENCE_LOG_MAX_MB", "-5")
    with pytest.raises(ValueError, match="INFERENCE_LOG_MAX_MB"):
        ab_testing.get_ab_settings()
