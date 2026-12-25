import hashlib
import hmac
import json
import math
import os
import threading
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from pd_model.models.predict import predict_with_model

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_ARTIFACTS = {
    "gradient_boosting": PROJECT_ROOT / "models" / "pd_model_gradient_boosting.joblib",
    "onnx": PROJECT_ROOT / "models" / "production" / "neural_network" / "mlp_fp32.onnx",
}
DEFAULT_INFERENCE_LOG = PROJECT_ROOT / "reports" / "monitoring" / "inference_log.jsonl"
DEFAULT_LOG_MAX_MB = 50.0

_log_lock = threading.Lock()


class ModelUnavailableError(Exception):
    def __init__(self, variant):
        super().__init__(f"Модель варианта '{variant}' недоступна для inference")
        self.variant = variant


def env_flag(name, default=False):
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


@lru_cache(maxsize=8)
def get_model_version(model_name):
    if model_name not in MODEL_ARTIFACTS:
        raise ValueError(f"Неизвестный вариант модели: {model_name}")

    path = MODEL_ARTIFACTS[model_name]
    if not path.exists():
        raise FileNotFoundError(f"Файл модели не найден: {path}")

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest[:12]


def get_ab_settings():
    enabled = env_flag("AB_TEST_ENABLED", False)
    raw_share = os.getenv("AB_VARIANT_B_SHARE", "0.5")
    try:
        share_b = float(raw_share)
    except ValueError as exc:
        if enabled:
            raise ValueError("AB_VARIANT_B_SHARE должен быть числом от 0 до 1") from exc
        share_b = 0.5

    log_enabled = env_flag("INFERENCE_LOG_ENABLED", False)
    raw_max_mb = os.getenv("INFERENCE_LOG_MAX_MB", str(DEFAULT_LOG_MAX_MB))
    try:
        log_max_mb = float(raw_max_mb)
    except ValueError as exc:
        if enabled or log_enabled:
            raise ValueError(
                "INFERENCE_LOG_MAX_MB должен быть положительным числом"
            ) from exc
        log_max_mb = DEFAULT_LOG_MAX_MB
    if (not math.isfinite(log_max_mb) or log_max_mb <= 0) and (enabled or log_enabled):
        raise ValueError("INFERENCE_LOG_MAX_MB должен быть положительным числом")

    settings = {
        "enabled": enabled,
        "model_a": os.getenv("AB_MODEL_A", "gradient_boosting"),
        "model_b": os.getenv("AB_MODEL_B", "onnx"),
        "traffic_share_b": share_b,
        "log_enabled": log_enabled,
        "log_path": os.getenv("INFERENCE_LOG_PATH", str(DEFAULT_INFERENCE_LOG)),
        "log_features_enabled": env_flag("INFERENCE_LOG_FEATURES_ENABLED", False),
        "log_max_mb": log_max_mb,
    }
    if enabled:
        validate_ab_settings(settings)
    return settings


def validate_ab_settings(settings):
    model_a = settings["model_a"]
    model_b = settings["model_b"]
    share_b = settings["traffic_share_b"]

    if model_a not in MODEL_ARTIFACTS or model_b not in MODEL_ARTIFACTS:
        raise ValueError(
            f"Неизвестный вариант модели: ожидается один из {sorted(MODEL_ARTIFACTS)}"
        )
    if model_a == model_b:
        raise ValueError("AB_MODEL_A и AB_MODEL_B должны различаться")
    if not math.isfinite(share_b) or not 0.0 <= share_b <= 1.0:
        raise ValueError("AB_VARIANT_B_SHARE должен быть между 0.0 и 1.0")


def choose_variant(
    request_id,
    model_a="gradient_boosting",
    model_b="onnx",
    traffic_share_b=0.5,
):
    if request_id is None or str(request_id).strip() == "":
        raise ValueError("request_id не должен быть пустым")
    if not math.isfinite(traffic_share_b) or not 0.0 <= traffic_share_b <= 1.0:
        raise ValueError("traffic_share_b должен быть между 0.0 и 1.0")

    digest = hashlib.sha256(str(request_id).encode("utf-8")).hexdigest()
    bucket = int(digest[:16], 16) / float(1 << 64)
    return model_b if bucket < traffic_share_b else model_a


def run_ab_prediction(df, request_id, settings):
    validate_ab_settings(settings)
    variant = choose_variant(
        request_id,
        settings["model_a"],
        settings["model_b"],
        settings["traffic_share_b"],
    )

    try:
        result = predict_with_model(df, variant)
    except Exception as exc:
        raise ModelUnavailableError(variant) from exc

    return result, variant


def get_log_secret_key():
    secret = os.getenv("MONITORING_LOG_SECRET_KEY", "")
    if not secret.strip():
        raise ValueError(
            "Для inference-лога задайте непустой MONITORING_LOG_SECRET_KEY в окружении"
        )
    return secret


def compute_request_key(request_id, secret_key=None):
    if secret_key is None:
        secret_key = get_log_secret_key()
    elif not str(secret_key).strip():
        raise ValueError("Секретный ключ для HMAC не должен быть пустым")

    text = str(request_id).strip()
    if not text:
        raise ValueError("request_id не должен быть пустым")

    return hmac.new(
        str(secret_key).encode("utf-8"),
        text.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def build_inference_record(
    request_id, variant, model_version, result, ab_enabled, features=None
):
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_key": compute_request_key(request_id),
        "model_variant": variant,
        "model_version": model_version,
        "ab_enabled": bool(ab_enabled),
        "prediction": int(result["predictions"][0]),
        "default_probability": float(result["default_probabilities"][0]),
    }
    if features is not None:
        record["features"] = dict(features)
    return record


def write_inference_log(record, log_path, max_bytes=50 * 1024 * 1024):
    if max_bytes <= 0:
        raise ValueError("max_bytes должен быть больше 0")

    path = Path(log_path)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    line_size = len(line.encode("utf-8"))

    with _log_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        current_size = path.stat().st_size if path.exists() else 0
        if current_size > 0 and current_size + line_size > max_bytes:
            backup = path.with_name(path.name + ".1")
            os.replace(path, backup)
        with open(path, "a", encoding="utf-8") as file:
            file.write(line)


def read_inference_log(log_path):
    path = Path(log_path)
    if not path.exists():
        raise FileNotFoundError(f"Inference-лог не найден: {path}")

    records = []
    with open(path, encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Повреждённая JSON-строка {line_number} в {path}"
                ) from exc
    return records
