import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from pd_model.models.predict import predict_with_model
from pd_model.monitoring.ab_testing import compute_request_key, get_log_secret_key

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TARGET = "default.payment.next.month"
METRIC_NAMES = [
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "accuracy",
    "balanced_accuracy",
]
DECAY_METRICS = ("roc_auc", "f1")


def calculate_classification_metrics(y_true, y_pred, y_proba):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_proba = np.asarray(y_proba, dtype=float)

    if y_true.size == 0:
        raise ValueError("Невозможно рассчитать метрики на пустой выборке")
    if len(y_true) != len(y_pred) or len(y_true) != len(y_proba):
        raise ValueError("Длины y_true, y_pred и y_proba не совпадают")
    if not set(np.unique(y_true)).issubset({0, 1}):
        raise ValueError("Целевая переменная должна принимать значения 0 или 1")
    if not set(np.unique(y_pred)).issubset({0, 1}):
        raise ValueError("Предсказанные классы должны быть 0 или 1")
    if not np.isfinite(y_proba).all():
        raise ValueError("Вероятности модели содержат NaN или бесконечные значения")
    if ((y_proba < 0) | (y_proba > 1)).any():
        raise ValueError("Вероятности модели должны быть от 0 до 1")

    unique_classes = np.unique(y_true)
    roc_auc = (
        float(roc_auc_score(y_true, y_proba)) if len(unique_classes) == 2 else None
    )

    return {
        "roc_auc": roc_auc,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def get_model_threshold(model_name):
    if model_name == "onnx":
        metadata_path = (
            PROJECT_ROOT
            / "models"
            / "production"
            / "neural_network"
            / "training_metadata.json"
        )
        with open(metadata_path, encoding="utf-8") as file:
            return float(json.load(file)["classification_threshold"])
    return 0.5


def unlabeled_quality_status(model_name="gradient_boosting"):
    return {
        "model_name": model_name,
        "labels_available": False,
        "baseline": None,
        "current": None,
        "metric_deltas": None,
        "performance_degradation_detected": None,
        "concept_drift_assessment": "not_assessed_no_true_labels",
        "explanation": (
            "Истинные целевые метки отсутствуют: ухудшение качества и concept "
            "drift не подтверждены и не опровергнуты. Доступны только data drift "
            "и prediction drift."
        ),
    }


def split_labeled_dataset(df, target_col=TARGET, reference_fraction=0.5, seed=42):
    if target_col not in df.columns:
        raise ValueError(f"В данных нет целевого столбца {target_col}")
    if not 0.1 <= reference_fraction <= 0.9:
        raise ValueError("reference_fraction должен быть между 0.1 и 0.9")

    reference_df, current_df = train_test_split(
        df,
        test_size=1.0 - reference_fraction,
        random_state=seed,
        stratify=df[target_col],
    )
    return reference_df, current_df


def evaluate_quality_change(
    reference_df,
    current_df,
    model_name="gradient_boosting",
    target_col=TARGET,
    drop_threshold=0.05,
):
    for name, df in (("reference", reference_df), ("current", current_df)):
        if target_col not in df.columns:
            raise ValueError(f"В {name} выборке нет столбца {target_col}")
        if df.empty:
            raise ValueError(f"{name} выборка пуста")

    if not np.isfinite(drop_threshold) or not 0 <= drop_threshold <= 1:
        raise ValueError("drop_threshold должен быть числом от 0 до 1")

    ref_rows = pd.util.hash_pandas_object(reference_df, index=False)
    cur_rows = pd.util.hash_pandas_object(current_df, index=False)
    if len(reference_df) == len(current_df) and np.array_equal(
        np.sort(ref_rows.to_numpy()), np.sort(cur_rows.to_numpy())
    ):
        raise ValueError(
            "Reference и current выборки совпадают: сравнение качества "
            "с самим собой некорректно"
        )

    ref_pred = predict_with_model(reference_df, model_name)
    cur_pred = predict_with_model(current_df, model_name)

    y_ref = reference_df[target_col].to_numpy()
    y_cur = current_df[target_col].to_numpy()
    baseline_metrics = calculate_classification_metrics(
        y_ref, ref_pred["predictions"], ref_pred["default_probabilities"]
    )
    current_metrics = calculate_classification_metrics(
        y_cur, cur_pred["predictions"], cur_pred["default_probabilities"]
    )

    deltas = {}
    for metric in METRIC_NAMES:
        base_value = baseline_metrics[metric]
        cur_value = current_metrics[metric]
        deltas[metric] = (
            float(cur_value - base_value)
            if base_value is not None and cur_value is not None
            else None
        )

    degraded_metrics = [
        metric
        for metric in DECAY_METRICS
        if deltas[metric] is not None and deltas[metric] < -drop_threshold
    ]
    decay_detected = bool(degraded_metrics)

    if decay_detected:
        assessment = "suspected_concept_drift_due_to_quality_decay"
        explanation = (
            "На размеченном current периоде зафиксировано снижение качества "
            "модели относительно размеченного baseline больше заданного порога. "
            "Это признак возможного concept drift (изменения P(y|X)), а не "
            "доказательство во всех сегментах. Проверьте также data drift."
        )
    else:
        assessment = "no_quality_decay_detected_on_labeled_sample"
        explanation = (
            "На размеченном current периоде снижение качества сверх порога не "
            "обнаружено относительно размеченного baseline. Это не исключает "
            "локальный concept drift в отдельных сегментах данных."
        )

    return {
        "model_name": model_name,
        "target_column": target_col,
        "labels_available": True,
        "baseline": {
            "rows": int(len(reference_df)),
            "positive_rate": float(np.mean(y_ref)),
            "metrics": baseline_metrics,
        },
        "current": {
            "rows": int(len(current_df)),
            "positive_rate": float(np.mean(y_cur)),
            "metrics": current_metrics,
        },
        "metric_deltas": deltas,
        "drop_threshold": float(drop_threshold),
        "degraded_metrics": degraded_metrics,
        "performance_degradation_detected": decay_detected,
        "concept_drift_assessment": assessment,
        "explanation": explanation,
    }


def compare_models_on_dataset(
    labeled_df,
    model_names=("gradient_boosting", "onnx"),
    target_col=TARGET,
):
    model_names = list(model_names)
    if len(model_names) != 2 or model_names[0] == model_names[1]:
        raise ValueError("Для сравнения укажите две разные модели")
    if target_col not in labeled_df.columns:
        raise ValueError(f"В данных нет целевого столбца {target_col}")
    if labeled_df.empty:
        raise ValueError("Размеченная выборка пуста")

    y_true = labeled_df[target_col].to_numpy()
    models_result = {}

    for name in model_names:
        result = predict_with_model(labeled_df, name)
        metrics = calculate_classification_metrics(
            y_true, result["predictions"], result["default_probabilities"]
        )
        models_result[name] = {
            "metrics": metrics,
            "mean_predicted_probability": float(
                np.mean(result["default_probabilities"])
            ),
            "decision_threshold": get_model_threshold(name),
        }

    model_a, model_b = model_names
    b_minus_a = {}
    for metric in METRIC_NAMES:
        value_a = models_result[model_a]["metrics"][metric]
        value_b = models_result[model_b]["metrics"][metric]
        b_minus_a[metric] = (
            float(value_b - value_a)
            if value_a is not None and value_b is not None
            else None
        )

    auc_a = models_result[model_a]["metrics"]["roc_auc"]
    auc_b = models_result[model_b]["metrics"]["roc_auc"]
    if auc_a is None or auc_b is None or auc_a == auc_b:
        better_auc = "tie"
    else:
        better_auc = model_a if auc_a > auc_b else model_b

    return {
        "target_column": target_col,
        "rows": int(len(labeled_df)),
        "positive_rate": float(np.mean(y_true)),
        "model_a": model_a,
        "model_b": model_b,
        "models": models_result,
        "b_minus_a": b_minus_a,
        "better_by_roc_auc": better_auc,
        "note": (
            "Обе модели оценены на одних и тех же строках с их штатными порогами "
            "классификации. Сравнение информационное, production-модель "
            "автоматически не переключается."
        ),
    }


def evaluate_inference_log_with_labels(records, labels_df, target_col=TARGET):
    records_df = pd.DataFrame(records)
    required_log_cols = {
        "request_key",
        "model_variant",
        "model_version",
        "prediction",
        "default_probability",
    }
    if records_df.empty or not required_log_cols.issubset(records_df.columns):
        raise ValueError(
            "Inference-лог пуст или не содержит нужных столбцов "
            "(нужны request_key и model_version, "
            "старый формат с request_id не поддерживается)"
        )
    if target_col not in labels_df.columns or "request_id" not in labels_df.columns:
        raise ValueError(f"В файле меток нужны столбцы request_id и {target_col}")

    get_log_secret_key()
    label_rows = labels_df[["request_id", target_col]].copy()
    label_rows["request_key"] = [
        compute_request_key(value) for value in label_rows["request_id"]
    ]
    if label_rows["request_key"].duplicated().any():
        raise ValueError("request_id в файле меток не должны повторяться")
    label_rows = label_rows[["request_key", target_col]]

    log_cols = [
        "request_key",
        "model_variant",
        "model_version",
        "prediction",
        "default_probability",
    ]
    unique_logs = records_df[log_cols].drop_duplicates()
    if unique_logs["request_key"].duplicated().any():
        raise ValueError(
            "Для одного request_key в логе есть разные предсказания или версии модели"
        )

    merged = label_rows.merge(unique_logs, on="request_key", how="inner")
    if merged.empty:
        raise ValueError(
            "Нет совпадений по ключу запроса между inference-логом и файлами меток "
            "(проверьте MONITORING_LOG_SECRET_KEY)"
        )

    by_variant = {}
    for variant, group in merged.groupby("model_variant"):
        versions = sorted(set(group["model_version"].dropna().astype(str)))
        if len(versions) != 1 or len(group) != group["model_version"].notna().sum():
            raise ValueError(
                f"Для варианта '{variant}' в оцениваемых записях смешаны версии "
                f"модели или отсутствует model_version: {versions}"
            )

        metrics = calculate_classification_metrics(
            group[target_col].to_numpy(),
            group["prediction"].to_numpy(),
            group["default_probability"].to_numpy(),
        )
        by_variant[str(variant)] = {
            "samples": int(len(group)),
            "model_version": versions[0],
            "metrics": metrics,
        }

    return {
        "labels_available": True,
        "matched_requests": int(len(merged)),
        "total_log_records": int(len(records_df)),
        "by_model_variant": by_variant,
        "explanation": (
            "Каждый вариант оценён на своих запросах (одна запись на request_key, "
            "одна model_version на вариант). При повторном запросе с тем же ID "
            "и тем же предсказанием повтор учитывается один раз."
        ),
    }
