import json
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from pd_model.features.build_features import create_features

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = PROJECT_ROOT / "models" / "pd_model_gradient_boosting.joblib"
ONNX_DIR = PROJECT_ROOT / "models" / "production" / "neural_network"


@lru_cache(maxsize=1)
def load_model(model_path=str(MODEL_PATH)):
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Файл модели не найден: {model_path}")

    return joblib.load(model_path)


@lru_cache(maxsize=1)
def load_onnx_artifacts(model_dir=str(ONNX_DIR)):
    from pd_model.production.inference import (
        create_onnx_session,
        load_metadata,
        load_preprocessor,
    )

    model_dir = Path(model_dir)

    if not (model_dir / "mlp_fp32.onnx").exists():
        raise FileNotFoundError(
            f"ONNX-модель не найдена: {model_dir / 'mlp_fp32.onnx'}"
        )

    with open(model_dir / "feature_names.json", encoding="utf-8") as file:
        raw_features = json.load(file)["raw_features"]

    session = create_onnx_session(
        model_dir / "mlp_fp32.onnx",
        providers=["CPUExecutionProvider"],
    )
    preprocessor = load_preprocessor(model_dir)
    threshold = load_metadata(model_dir)["classification_threshold"]

    return session, preprocessor, raw_features, threshold


def predict_gb(df):
    model = load_model()

    # Создаём те же признаки, что и при обучении
    df = create_features(df)

    X = df.drop(columns=["default.payment.next.month", "ID"], errors="ignore")

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
        "predictions": predictions.tolist(),
        "default_probabilities": probabilities.tolist(),
    }


def predict_onnx_default(df):
    from pd_model.production.inference import predict_onnx

    session, preprocessor, raw_features, threshold = load_onnx_artifacts()

    df = create_features(df)[raw_features]
    features = preprocessor.transform(df).astype(np.float32)

    probabilities = predict_onnx(session, features)
    predictions = (probabilities >= threshold).astype(int)

    return {
        "predictions": predictions.tolist(),
        "default_probabilities": probabilities.tolist(),
    }


def predict_default(df):
    backend = os.getenv("MODEL_BACKEND", "gradient_boosting").lower()

    if backend == "gradient_boosting":
        return predict_gb(df)
    if backend == "onnx":
        return predict_onnx_default(df)

    raise ValueError(f"Неизвестный MODEL_BACKEND: {backend}")


def predict_with_model(df, model_name):
    predictors = {
        "gradient_boosting": predict_gb,
        "onnx": predict_onnx_default,
    }
    if model_name not in predictors:
        raise ValueError(f"Неизвестная модель: {model_name}")

    return predictors[model_name](df)
