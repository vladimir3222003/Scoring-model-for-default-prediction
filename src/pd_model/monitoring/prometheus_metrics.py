import json
import os
from pathlib import Path

from prometheus_client import Counter, Gauge

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DRIFT_SUMMARY = PROJECT_ROOT / "reports" / "monitoring" / "drift_summary.json"
DEFAULT_QUALITY_SUMMARY = (
    PROJECT_ROOT / "reports" / "monitoring" / "quality_summary.json"
)

ML_PREDICTIONS_BY_MODEL = Counter(
    "ml_predictions_by_model_total",
    "Successful ML predictions grouped by model variant and version.",
    ["model_variant", "model_version"],
)

DATA_DRIFT_DETECTED = Gauge(
    "pd_data_drift_detected",
    "Data drift flag from the latest drift monitoring summary (0 or 1).",
)
DATA_DRIFT_SHARE = Gauge(
    "pd_data_drift_share",
    "Share of drifted input features from the latest drift monitoring summary.",
)
PREDICTION_DRIFT_DETECTED = Gauge(
    "pd_prediction_drift_detected",
    "Prediction drift flag from the latest drift monitoring summary (0 or 1).",
)
DRIFT_REPORT_TIMESTAMP = Gauge(
    "pd_drift_report_timestamp_seconds",
    "Unix timestamp of the latest drift summary (0 if no summary exists).",
)

MODEL_LABELS_AVAILABLE = Gauge(
    "pd_model_labels_available",
    "Whether true labels were present in the latest quality summary (0 or 1).",
)
MODEL_QUALITY = Gauge(
    "pd_model_quality_metric",
    "Labeled classification metrics from the latest quality summary.",
    ["model_variant", "metric_name", "period"],
)
MODEL_PERFORMANCE_DECAY = Gauge(
    "pd_model_performance_decay_detected",
    "Performance degradation flag (published only when true labels exist).",
    ["model_variant"],
)
QUALITY_REPORT_TIMESTAMP = Gauge(
    "pd_quality_report_timestamp_seconds",
    "Unix timestamp of the latest quality summary (0 if no summary exists).",
)


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return None


def _number_or_none(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number


def update_monitoring_gauges():
    drift_path = Path(os.getenv("DRIFT_SUMMARY_PATH", str(DEFAULT_DRIFT_SUMMARY)))
    if not drift_path.exists():
        DATA_DRIFT_DETECTED.set(0.0)
        DATA_DRIFT_SHARE.set(0.0)
        PREDICTION_DRIFT_DETECTED.set(0.0)
        DRIFT_REPORT_TIMESTAMP.set(0.0)
    else:
        drift_summary = _read_json(drift_path)
        if isinstance(drift_summary, dict):
            share = _number_or_none(drift_summary.get("drift_share"))
            timestamp = _number_or_none(drift_summary.get("generated_at_unix"))
            if share is not None:
                DATA_DRIFT_DETECTED.set(
                    1.0 if drift_summary.get("data_drift_detected") else 0.0
                )
                DATA_DRIFT_SHARE.set(share)
                PREDICTION_DRIFT_DETECTED.set(
                    1.0 if drift_summary.get("prediction_drift_detected") else 0.0
                )
            if timestamp is not None:
                DRIFT_REPORT_TIMESTAMP.set(timestamp)

    quality_path = Path(os.getenv("QUALITY_SUMMARY_PATH", str(DEFAULT_QUALITY_SUMMARY)))
    quality_summary = _read_json(quality_path)

    MODEL_QUALITY.clear()
    MODEL_PERFORMANCE_DECAY.clear()

    if not isinstance(quality_summary, dict):
        MODEL_LABELS_AVAILABLE.set(0.0)
        QUALITY_REPORT_TIMESTAMP.set(0.0)
        return

    labels_available = bool(quality_summary.get("labels_available", False))
    MODEL_LABELS_AVAILABLE.set(1.0 if labels_available else 0.0)
    timestamp = _number_or_none(quality_summary.get("generated_at_unix"))
    QUALITY_REPORT_TIMESTAMP.set(timestamp if timestamp is not None else 0.0)

    if not labels_available:
        return

    if "by_model_variant" in quality_summary:
        for variant, block in quality_summary["by_model_variant"].items():
            for metric_name, value in block.get("metrics", {}).items():
                number = _number_or_none(value)
                if number is not None:
                    MODEL_QUALITY.labels(variant, metric_name, "current").set(number)
        return

    variant = str(quality_summary.get("model_name", "unknown"))
    for period, source in (
        ("baseline", quality_summary.get("baseline") or {}),
        ("current", quality_summary.get("current") or {}),
    ):
        for metric_name, value in source.get("metrics", {}).items():
            number = _number_or_none(value)
            if number is not None:
                MODEL_QUALITY.labels(variant, metric_name, period).set(number)

    decay_flag = quality_summary.get("performance_degradation_detected")
    if decay_flag is not None:
        MODEL_PERFORMANCE_DECAY.labels(variant).set(1.0 if decay_flag else 0.0)
