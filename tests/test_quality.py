import numpy as np
import pandas as pd
import pytest

from pd_model.models.predict import predict_with_model
from pd_model.monitoring import ab_testing, quality


@pytest.fixture
def labeled_df():
    rng = np.random.default_rng(42)
    n = 60
    data = {
        "LIMIT_BAL": rng.uniform(10000, 200000, n),
        "SEX": rng.choice([1, 2], n),
        "EDUCATION": rng.choice([1, 2, 3], n),
        "MARRIAGE": rng.choice([1, 2], n),
        "AGE": rng.integers(21, 65, n),
        "PAY_0": rng.choice([-1, 0, 2], n),
        "PAY_2": 0,
        "PAY_3": 0,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        **{f"BILL_AMT{i}": rng.uniform(0, 50000, n) for i in range(1, 7)},
        **{f"PAY_AMT{i}": rng.uniform(0, 5000, n) for i in range(1, 7)},
    }
    df = pd.DataFrame(data)
    df[quality.TARGET] = [0, 1] * (n // 2)
    return df


def test_metrics_known_values():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    y_proba = np.array([0.1, 0.6, 0.8, 0.9])

    metrics = quality.calculate_classification_metrics(y_true, y_pred, y_proba)

    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(0.8)
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["balanced_accuracy"] == pytest.approx(0.75)


def test_metrics_invalid_and_single_class_inputs():
    with pytest.raises(ValueError, match="Длины"):
        quality.calculate_classification_metrics([0, 1], [0], [0.1])

    with pytest.raises(ValueError, match="бинарной|0 или 1"):
        quality.calculate_classification_metrics([0, 2], [0, 1], [0.2, 0.9])

    with pytest.raises(ValueError, match="пустой"):
        quality.calculate_classification_metrics([], [], [])

    with pytest.raises(ValueError, match="NaN"):
        quality.calculate_classification_metrics([0, 1], [0, 1], [0.1, np.nan])

    with pytest.raises(ValueError, match="Предсказанные классы"):
        quality.calculate_classification_metrics([0, 1], [0, 2], [0.1, 0.9])

    with pytest.raises(ValueError, match="от 0 до 1"):
        quality.calculate_classification_metrics([0, 1], [0, 1], [0.1, 1.5])

    single_class = quality.calculate_classification_metrics(
        [1, 1, 1], [1, 1, 1], [0.9, 0.8, 0.95]
    )
    assert single_class["roc_auc"] is None
    assert single_class["accuracy"] == pytest.approx(1.0)


def _fake_quality_predictor(df, model_name):
    y = df[quality.TARGET].to_numpy()
    is_baseline = df["period"].iloc[0] == "baseline"
    probabilities = np.where(y == 1, 0.9, 0.1)
    if not is_baseline and df["shifted"].iloc[0]:
        probabilities = np.where(y == 1, 0.05, 0.95)
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "predictions": predictions.tolist(),
        "default_probabilities": probabilities.tolist(),
    }


def test_quality_change_detects_decay(labeled_df, monkeypatch):
    monkeypatch.setattr(quality, "predict_with_model", _fake_quality_predictor)

    baseline = labeled_df.copy()
    baseline["period"] = "baseline"
    baseline["shifted"] = False

    current = labeled_df.iloc[20:40].copy()
    current["period"] = "current"
    current["shifted"] = True

    result = quality.evaluate_quality_change(
        baseline, current, model_name="gradient_boosting"
    )

    assert result["labels_available"] is True
    assert result["performance_degradation_detected"] is True
    assert set(result["degraded_metrics"]) == {"roc_auc", "f1"}
    assert result["metric_deltas"]["roc_auc"] == pytest.approx(-1.0)
    assert result["concept_drift_assessment"].startswith("suspected_concept_drift")


def test_quality_change_without_decay_on_disjoint_current(labeled_df, monkeypatch):
    monkeypatch.setattr(quality, "predict_with_model", _fake_quality_predictor)

    baseline = labeled_df.copy()
    baseline["period"] = "baseline"
    baseline["shifted"] = False

    current = labeled_df.copy()
    current["period"] = "current"
    current["shifted"] = False

    result = quality.evaluate_quality_change(baseline, current)
    assert result["performance_degradation_detected"] is False
    assert result["degraded_metrics"] == []
    assert (
        result["concept_drift_assessment"]
        == "no_quality_decay_detected_on_labeled_sample"
    )


def test_quality_change_rejects_self_comparison_and_missing_labels(
    labeled_df, monkeypatch
):
    monkeypatch.setattr(quality, "predict_with_model", _fake_quality_predictor)
    shuffled_same = labeled_df.sample(frac=1.0, random_state=7)

    with pytest.raises(ValueError, match="самим собой"):
        quality.evaluate_quality_change(labeled_df, shuffled_same)

    no_target = labeled_df.drop(columns=[quality.TARGET])
    with pytest.raises(ValueError, match="нет столбца"):
        quality.evaluate_quality_change(labeled_df, no_target)

    other = labeled_df.copy()
    other[quality.TARGET] = 1 - other[quality.TARGET]
    with pytest.raises(ValueError, match="drop_threshold"):
        quality.evaluate_quality_change(labeled_df, other, drop_threshold=-0.1)


def test_unlabeled_status_does_not_claim_quality_or_concept_drift():
    status = quality.unlabeled_quality_status("onnx")
    assert status["labels_available"] is False
    assert status["performance_degradation_detected"] is None
    assert status["concept_drift_assessment"] == "not_assessed_no_true_labels"


def test_split_labeled_dataset_is_disjoint_and_stratified(labeled_df):
    ref, cur = quality.split_labeled_dataset(labeled_df, reference_fraction=0.5)
    assert len(ref) + len(cur) == len(labeled_df)
    assert set(ref.index).isdisjoint(set(cur.index))
    assert ref[quality.TARGET].nunique() == 2
    assert cur[quality.TARGET].nunique() == 2


def test_compare_real_models_on_same_labeled_dataset(labeled_df):
    comparison = quality.compare_models_on_dataset(
        labeled_df, model_names=("gradient_boosting", "onnx")
    )

    assert comparison["rows"] == len(labeled_df)
    assert comparison["model_a"] == "gradient_boosting"
    assert comparison["model_b"] == "onnx"
    assert comparison["models"]["onnx"]["decision_threshold"] == pytest.approx(
        0.6238289475
    )

    metrics_a = comparison["models"]["gradient_boosting"]["metrics"]
    metrics_b = comparison["models"]["onnx"]["metrics"]
    assert set(metrics_a) == set(quality.METRIC_NAMES)
    assert set(metrics_b) == set(quality.METRIC_NAMES)
    for metric in quality.METRIC_NAMES:
        assert comparison["b_minus_a"][metric] == pytest.approx(
            metrics_b[metric] - metrics_a[metric]
        )


def test_compare_models_rejects_bad_arguments(labeled_df):
    with pytest.raises(ValueError, match="две разные"):
        quality.compare_models_on_dataset(labeled_df, model_names=("onnx", "onnx"))
    with pytest.raises(ValueError, match="модель"):
        predict_with_model(labeled_df, "unknown_model")


def test_inference_log_quality_join_with_hmac_and_version_checks(monkeypatch):
    monkeypatch.setenv("MONITORING_LOG_SECRET_KEY", "quality-secret")

    def log_row(rid, variant, version, pred, proba):
        return {
            "request_key": ab_testing.compute_request_key(rid),
            "model_variant": variant,
            "model_version": version,
            "prediction": pred,
            "default_probability": proba,
        }

    records = [
        log_row("r1", "gradient_boosting", "gb-v1", 0, 0.2),
        log_row("r2", "onnx", "onnx-v1", 1, 0.8),
        log_row("r3", "gradient_boosting", "gb-v1", 1, 0.7),
    ]
    labels = pd.DataFrame({"request_id": ["r1", "r2"], quality.TARGET: [0, 1]})

    result = quality.evaluate_inference_log_with_labels(records, labels)
    assert result["labels_available"] is True
    assert result["matched_requests"] == 2
    assert result["by_model_variant"]["gradient_boosting"]["model_version"] == "gb-v1"
    assert result["by_model_variant"]["gradient_boosting"]["metrics"]["f1"] == 0.0
    assert result["by_model_variant"]["onnx"]["metrics"]["f1"] == 1.0

    with_retries = [records[0], records[0], records[1], records[2]]
    retry_result = quality.evaluate_inference_log_with_labels(with_retries, labels)
    assert retry_result["matched_requests"] == 2

    conflicting = records + [log_row("r1", "gradient_boosting", "gb-v1", 1, 0.9)]
    with pytest.raises(ValueError, match="разные предсказания"):
        quality.evaluate_inference_log_with_labels(conflicting, labels)

    same_key_diff_version = records + [
        log_row("r1", "gradient_boosting", "gb-v2", 0, 0.2)
    ]
    with pytest.raises(ValueError, match="разные предсказания или версии"):
        quality.evaluate_inference_log_with_labels(same_key_diff_version, labels)

    mixed_versions = records + [log_row("r4", "gradient_boosting", "gb-v2", 1, 0.7)]
    labels_with_r4 = pd.DataFrame(
        {"request_id": ["r1", "r2", "r4"], quality.TARGET: [0, 1, 1]}
    )
    with pytest.raises(ValueError, match="смешаны версии"):
        quality.evaluate_inference_log_with_labels(mixed_versions, labels_with_r4)

    duplicate_labels = pd.concat([labels, labels.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="не должны повторяться"):
        quality.evaluate_inference_log_with_labels(records, duplicate_labels)

    other_labels = pd.DataFrame({"request_id": ["other"], quality.TARGET: [1]})
    with pytest.raises(ValueError, match="Нет совпадений"):
        quality.evaluate_inference_log_with_labels(records, other_labels)

    records_with_raw_id = [
        {**r, "request_id": rid} for r, rid in zip(records, ["r1", "r2", "r3"])
    ]
    monkeypatch.delenv("MONITORING_LOG_SECRET_KEY")
    with pytest.raises(ValueError, match="MONITORING_LOG_SECRET_KEY"):
        quality.evaluate_inference_log_with_labels(records_with_raw_id, labels)
