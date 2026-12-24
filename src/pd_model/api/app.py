import json
import logging
import logging.config
import os
import sys
import time
import uuid
from datetime import datetime, timezone

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from pd_model.models.predict import predict_default
from pd_model.monitoring.ab_testing import (
    MODEL_ARTIFACTS,
    ModelUnavailableError,
    build_inference_record,
    get_ab_settings,
    get_log_secret_key,
    get_model_version,
    run_ab_prediction,
    write_inference_log,
)
from pd_model.monitoring.prometheus_metrics import (
    ML_PREDICTIONS_BY_MODEL,
    update_monitoring_gauges,
)

SERVICE_NAME = os.getenv("SERVICE_NAME", "pd-default-backend")
STANDARD_METHODS = {
    "GET",
    "HEAD",
    "OPTIONS",
    "POST",
    "PUT",
    "PATCH",
    "DELETE",
}
STATIC_DOC_PATHS = {"/openapi.json", "/docs", "/redoc"}

HTTP_REQUESTS = Counter(
    "http_requests_total",
    "Total HTTP requests.",
    ["method", "path", "status"],
)
HTTP_REQUEST_DURATION = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds.",
    ["method", "path"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
ML_PREDICTIONS = Counter(
    "ml_predictions_total",
    "Total successful ML predictions.",
)
ML_INFERENCE_DURATION = Histogram(
    "ml_inference_duration_seconds",
    "ML inference latency in seconds.",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

logger = logging.getLogger("pd_model.api")


class JsonFormatter(logging.Formatter):
    def format(self, record):
        data = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "service": SERVICE_NAME,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in (
            "method",
            "path",
            "status_code",
            "duration_ms",
            "model_variant",
        ):
            if hasattr(record, key):
                data[key] = getattr(record, key)
        if record.exc_info:
            data["error_type"] = record.exc_info[0].__name__
            data["exception"] = self.formatException(record.exc_info)
        return json.dumps(data, ensure_ascii=False)


class AsgiDuplicateFilter(logging.Filter):
    def filter(self, record):
        is_uvicorn_duplicate = (
            record.name == "uvicorn.error"
            and record.getMessage().startswith("Exception in ASGI application")
        )
        return not is_uvicorn_duplicate


def configure_logging():
    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "filters": {"asgi_dedup": {"()": AsgiDuplicateFilter}},
            "formatters": {"json": {"()": JsonFormatter}},
            "handlers": {
                "stdout": {
                    "class": "logging.StreamHandler",
                    "stream": "ext://sys.stdout",
                    "formatter": "json",
                    "filters": ["asgi_dedup"],
                }
            },
            "root": {"handlers": ["stdout"], "level": "INFO"},
            "loggers": {
                "uvicorn": {
                    "handlers": ["stdout"],
                    "level": "INFO",
                    "propagate": False,
                },
                "uvicorn.error": {
                    "handlers": ["stdout"],
                    "level": "INFO",
                    "propagate": False,
                },
                "uvicorn.access": {
                    "handlers": ["stdout"],
                    "level": "WARNING",
                    "propagate": False,
                },
            },
        }
    )


configure_logging()

app = FastAPI(
    title="Credit Default Prediction API",
    description="API для прогнозирования вероятности дефолта клиента",
    version="1.0.0",
)


@app.middleware("http")
async def observe_requests(request: Request, call_next):
    start = time.perf_counter()
    status_code = 500
    exc_info = None
    model_variant = None

    try:
        response = await call_next(request)
        status_code = response.status_code
        model_variant = response.headers.get("x-model-variant")
        return response
    except Exception:
        exc_info = sys.exc_info()
        raise
    finally:
        route = request.scope.get("route")
        if route is not None:
            path = route.path
        elif request.url.path in STATIC_DOC_PATHS:
            path = request.url.path
        else:
            path = "unmatched"
        method = request.method if request.method in STANDARD_METHODS else "OTHER"
        elapsed = time.perf_counter() - start

        # /metrics исключён, чтобы scrape самого себя не искажал статистику API.
        if path != "/metrics":
            HTTP_REQUESTS.labels(method, path, str(status_code)).inc()
            HTTP_REQUEST_DURATION.labels(method, path).observe(elapsed)

            extra = {
                "method": method,
                "path": path,
                "status_code": status_code,
                "duration_ms": round(elapsed * 1000, 2),
            }
            if model_variant is not None:
                extra["model_variant"] = model_variant
            if exc_info is not None or status_code >= 500:
                logger.error("HTTP request failed", extra=extra, exc_info=exc_info)
            elif status_code >= 400:
                logger.warning("HTTP client error", extra=extra)
            elif path != "/health":
                logger.info("HTTP request completed", extra=extra)


class ClientData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    LIMIT_BAL: float = Field(ge=0)

    SEX: int = Field(ge=1, le=2)
    EDUCATION: int = Field(ge=0, le=6)
    MARRIAGE: int = Field(ge=0, le=3)
    AGE: int = Field(ge=18, le=100)

    PAY_0: int = Field(ge=-2, le=8)
    PAY_2: int = Field(ge=-2, le=8)
    PAY_3: int = Field(ge=-2, le=8)
    PAY_4: int = Field(ge=-2, le=8)
    PAY_5: int = Field(ge=-2, le=8)
    PAY_6: int = Field(ge=-2, le=8)

    BILL_AMT1: float
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float

    PAY_AMT1: float = Field(ge=0)
    PAY_AMT2: float = Field(ge=0)
    PAY_AMT3: float = Field(ge=0)
    PAY_AMT4: float = Field(ge=0)
    PAY_AMT5: float = Field(ge=0)
    PAY_AMT6: float = Field(ge=0)


class PredictionResponse(BaseModel):
    prediction: int
    default_probability: float


@app.get("/")
def root():
    return {"message": "Credit Default Prediction API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/metrics", include_in_schema=False)
def metrics():
    update_monitoring_gauges()
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse)
def predict(client: ClientData, request: Request, response: Response):
    try:
        settings = get_ab_settings()
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    log_requested = settings["enabled"] or settings["log_enabled"]
    if log_requested:
        try:
            get_log_secret_key()
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    request_id = request.headers.get("x-request-id", "").strip()
    if not request_id:
        request_id = str(uuid.uuid4())
    if len(request_id) > 128:
        raise HTTPException(
            status_code=422, detail="X-Request-ID не должен быть длиннее 128 символов"
        )

    client_data = pd.DataFrame([client.model_dump()])

    try:
        with ML_INFERENCE_DURATION.time():
            if settings["enabled"]:
                result, variant = run_ab_prediction(client_data, request_id, settings)
            else:
                result = predict_default(client_data)
                variant = os.getenv("MODEL_BACKEND", "gradient_boosting").lower()
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
            headers={"X-Model-Variant": exc.variant},
        ) from exc

    ML_PREDICTIONS.inc()
    model_version = (
        get_model_version(variant) if variant in MODEL_ARTIFACTS else "unknown"
    )
    ML_PREDICTIONS_BY_MODEL.labels(variant, model_version).inc()

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Model-Variant"] = variant
    response.headers["X-Model-Version"] = model_version

    if log_requested:
        log_features = client.model_dump() if settings["log_features_enabled"] else None
        record = build_inference_record(
            request_id=request_id,
            variant=variant,
            model_version=model_version,
            result=result,
            ab_enabled=settings["enabled"],
            features=log_features,
        )
        try:
            write_inference_log(
                record,
                settings["log_path"],
                max_bytes=settings["log_max_mb"] * 1024 * 1024,
            )
        except OSError as exc:
            logger.warning(
                f"Не удалось записать inference-лог: {type(exc).__name__}",
                extra={"model_variant": variant},
            )

    return {
        "prediction": result["predictions"][0],
        "default_probability": result["default_probabilities"][0],
    }
