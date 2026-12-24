import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import DriftedColumnsCount, ValueDrift

TARGET = "default.payment.next.month"
ID_COLUMN = "ID"
PROBABILITY_COLUMN = "default_probability"

RAW_FEATURES = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]
CATEGORICAL_FEATURES = ["SEX", "EDUCATION", "MARRIAGE"]


def _status_value(status):
    return getattr(status, "value", str(status))


def _parse_value_drift(item, metric_results):
    result = metric_results[item["id"]]
    drift_test = None
    for test in result.tests:
        if test.id == "drift":
            drift_test = test
            break

    if drift_test is None:
        raise ValueError("Evidently не вернул тест drift для ValueDrift")

    config = item["config"]
    return {
        "method": str(config["method"]),
        "threshold": float(config["threshold"]),
        "drift_score": float(item["value"]),
        "drift_detected": _status_value(drift_test.status) == "FAIL",
    }


def run_data_drift_report(
    reference_df,
    current_df,
    feature_columns,
    categorical_columns=None,
    drift_share=0.5,
):
    feature_columns = list(feature_columns)
    if not feature_columns:
        raise ValueError("Список признаков для Data Drift пуст")
    for excluded in (TARGET, ID_COLUMN):
        if excluded in feature_columns:
            raise ValueError(f"{excluded} не должен включаться в Data Drift")
    if not np.isfinite(drift_share) or not 0 < drift_share <= 1:
        raise ValueError("drift_share должен быть числом в диапазоне (0, 1]")

    for name, df in (("reference", reference_df), ("current", current_df)):
        if df.empty:
            raise ValueError(f"Dataset {name} пуст")
        missing = [c for c in feature_columns if c not in df.columns]
        if missing:
            raise ValueError(f"В dataset {name} отсутствуют признаки: {missing}")

    if categorical_columns is None:
        categorical_columns = [
            c
            for c in feature_columns
            if c in CATEGORICAL_FEATURES
            or not pd.api.types.is_numeric_dtype(reference_df[c])
        ]
    categorical_columns = [c for c in categorical_columns if c in feature_columns]
    numerical_columns = [c for c in feature_columns if c not in categorical_columns]

    ref_features = reference_df[feature_columns].copy()
    cur_features = current_df[feature_columns].copy()
    for col in categorical_columns:
        ref_features[col] = ref_features[col].astype(object)
        cur_features[col] = cur_features[col].astype(object)

    definition = DataDefinition(
        numerical_columns=numerical_columns,
        categorical_columns=categorical_columns,
    )
    ref_dataset = Dataset.from_pandas(ref_features, data_definition=definition)
    cur_dataset = Dataset.from_pandas(cur_features, data_definition=definition)

    metrics = [
        DriftedColumnsCount(columns=feature_columns, drift_share=drift_share)
    ] + [ValueDrift(column=column) for column in feature_columns]

    snapshot = Report(metrics, include_tests=True).run(cur_dataset, ref_dataset)

    items = snapshot.dict()["metrics"]
    count = int(round(items[0]["value"]["count"]))
    share = float(items[0]["value"]["share"])

    features = []
    for item in items[1:]:
        parsed = _parse_value_drift(item, snapshot.metric_results)
        features.append(
            {
                "feature": item["config"]["column"],
                "method": parsed["method"],
                "threshold": parsed["threshold"],
                "drift_score": parsed["drift_score"],
                "drift_detected": parsed["drift_detected"],
            }
        )

    summary = {
        "drifted_columns_count": count,
        "features_total": len(feature_columns),
        "drift_share": share,
        "drift_share_threshold": float(drift_share),
        "data_drift_detected": bool(share >= drift_share),
        "features": features,
    }
    return snapshot, summary


def run_prediction_drift_report(
    reference_df, current_df, probability_column=PROBABILITY_COLUMN
):
    for name, df in (("reference", reference_df), ("current", current_df)):
        if df.empty:
            raise ValueError(f"Dataset {name} пуст")
        if probability_column not in df.columns:
            raise ValueError(f"В {name} нет столбца {probability_column}")

    ref_series = reference_df[probability_column].to_numpy(dtype=float)
    cur_series = current_df[probability_column].to_numpy(dtype=float)
    if not np.isfinite(ref_series).all() or not np.isfinite(cur_series).all():
        raise ValueError("Вероятности содержат NaN или бесконечные значения")

    definition = DataDefinition(numerical_columns=[probability_column])
    ref_dataset = Dataset.from_pandas(
        reference_df[[probability_column]], data_definition=definition
    )
    cur_dataset = Dataset.from_pandas(
        current_df[[probability_column]], data_definition=definition
    )

    snapshot = Report([ValueDrift(column=probability_column)], include_tests=True).run(
        cur_dataset, ref_dataset
    )

    item = snapshot.dict()["metrics"][0]
    summary = _parse_value_drift(item, snapshot.metric_results)
    summary["prediction_drift_detected"] = summary.pop("drift_detected")
    summary["reference_mean_probability"] = float(np.mean(ref_series))
    summary["current_mean_probability"] = float(np.mean(cur_series))
    return snapshot, summary
